"""Private split-program fidelity and native-worker evidence; no admission policy.

The AST comparison covers the complete original program, including its numerical
algorithms and output suffix. It proves preservation, not mathematical correctness.
The observed native path, target-size checks and ordinary gates remain separate.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import pickle
import random
import sys
from pathlib import Path
from types import FrameType
from typing import Any

from model_preflight.execution.neural_program_profile import (
    SplitProgramProfile,
    _functions,
    _one,
    _require,
    _same,
    extract_split_program_profile,
)
from model_preflight.execution.neural_workflow import NeuralWorkflowObserver, _rng
from model_preflight.execution.pinned_workflow import _code_sha256, _compiled


class _BoundPaths(ast.NodeTransformer):
    """The only allowed source edit is a literal sandbox path relocation."""

    def __init__(self, context_name: str) -> None:
        self.context_name = context_name

    def visit_Constant(self, node: ast.Constant) -> ast.expr:
        if type(node.value) is not str:
            return node
        value = node.value.removeprefix("./")
        for prefix, section, name in (("input", "resources", "input"),
                                      ("working", "paths", "scratch_dir"),
                                      ("submission", "paths", "output_dir")):
            if value == prefix or value.startswith(prefix + "/"):
                return ast.parse(
                    f"{self.context_name}[{section!r}][{name!r}] + {value[len(prefix):]!r}",
                    mode="eval").body
        return node

    def visit_JoinedStr(self, node: ast.JoinedStr) -> ast.AST:
        for index, value in enumerate(node.values):
            if isinstance(value, ast.Constant):
                changed = self.visit_Constant(value)
                if not isinstance(changed, ast.Constant):
                    node.values[index] = ast.FormattedValue(value=changed, conversion=-1)
            else:
                node.values[index] = self.visit(value)
        return node


def _all_rng() -> dict[str, str]:
    return {**_rng(), "python": hashlib.sha256(pickle.dumps(random.getstate())).hexdigest()}


def _declarations(body: list[ast.stmt]) -> None:
    constants = {node.targets[0].id for node in body if isinstance(node, ast.Assign)
                 and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                 and isinstance(node.value, ast.Constant)}
    for node in body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.Assign):
            _require(len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id in constants
                     and isinstance(node.value, ast.Constant), "effectful module assignment")
            continue
        methods = [node]
        if isinstance(node, ast.ClassDef):
            _require(not node.decorator_list and not node.keywords
                     and all(ast.unparse(base) in {"nn.Module", "Dataset"} for base in node.bases),
                     "effectful class construction")
            methods = node.body
        for method in methods:
            _require(isinstance(method, ast.FunctionDef) and not method.decorator_list
                     and method.returns is None, "effectful definition shell")
            assert isinstance(method, ast.FunctionDef)
            args = method.args
            _require(all(arg.annotation is None for arg in (
                *args.posonlyargs, *args.args, *args.kwonlyargs,
                *([args.vararg] if args.vararg else []), *([args.kwarg] if args.kwarg else []))),
                "effectful argument annotation")
            _require(all(value is None or isinstance(value, ast.Constant)
                         or isinstance(value, ast.Name) and value.id in constants
                         for value in [*args.defaults, *args.kw_defaults]),
                     "effectful default argument")


def _bridges(profile: SplitProgramProfile, submission: dict[str, Any],
             pipeline: dict[str, ast.FunctionDef], original: Path) -> None:
    n = profile.names
    roles = {role: symbol.split(":")[1] for role, symbol in submission["pipeline"].items()}
    train = pipeline[submission["entrypoint"].split(":")[1]]
    prepare_name = train.body[0].value.func.id  # type: ignore[attr-defined]
    prepare = pipeline[prepare_name]
    _require(len(prepare.args.args) == 1, "preparation bridge requires one context")
    ctx = prepare.args.args[0].arg
    _require(isinstance(prepare.body[0], ast.Assign)
             and isinstance(prepare.body[0].targets[0], ast.Name), "preparation cache key")
    assert isinstance(prepare.body[0], ast.Assign)
    assert isinstance(prepare.body[0].targets[0], ast.Name)
    key = prepare.body[0].targets[0].id
    guard = prepare.body[1]
    _require(isinstance(guard, ast.If) and isinstance(guard.body[0], ast.Assign),
             "preparation cache construction")
    assert isinstance(guard, ast.If) and isinstance(guard.body[0], ast.Assign)
    values = guard.body[0].targets[0].id  # type: ignore[attr-defined]
    _same(prepare, f"""def {prepare_name}({ctx}):
    {key} = '_prepared_' + {ctx}.get('mode', 'train')
    if {key} not in {ctx}:
        {values} = {{{n['contract']!r}: {ctx}, '__name__': {original.stem!r},
                    '__file__': str(Path(__file__).with_name({original.name!r}))}}
        {profile.preparation.loader_function}({profile.preparation.program_path.name!r}, {values})
        {ctx}[{key}] = {values}
    return {ctx}[{key}]
""")
    for role, loader in (("dataset", "train_loader"), ("validation_dataset", "valid_loader")):
        function = pipeline[roles[role]]
        _same(function, f"def {function.name}({ctx}):\n"
              f"    return {prepare_name}({ctx})[{n[loader]!r}].dataset")
    transform = pipeline[roles["transform"]]
    sample, context = (arg.arg for arg in transform.args.args)
    _same(transform, f"def {transform.name}({sample}, {context}):\n    return {sample}")
    forward = pipeline[roles["forward"]]
    model, batch, context = (arg.arg for arg in forward.args.args)
    _same(forward, f"def {forward.name}({model}, {batch}, {context}):\n"
          f"    return {model}(**{batch}['features'])")
    loss = pipeline[roles["loss"]]
    prediction, batch, context = (arg.arg for arg in loss.args.args)
    _same(loss, f"def {loss.name}({prediction}, {batch}, {context}):\n"
          f"    return {prepare_name}({context})[{n['criterion']!r}]"
          f"({prediction}, {batch}['target'])")


def prove_original_split(submission: dict[str, Any],
                         profile: SplitProgramProfile | None = None) -> dict[str, Any]:
    """Compare every original statement with its bound split-program counterpart.

    No candidate code is imported or executed. Source identity comes exclusively
    from the resolved contract, not an archived-node allowlist or a caller claim.
    """
    try:
        return _prove_original_split(submission, profile)
    except (AssertionError, AttributeError, IndexError, KeyError, OSError,
            SyntaxError, TypeError) as exc:
        raise ValueError("unsupported complete original split-program proof") from exc


def _prove_original_split(submission: dict[str, Any],
                          profile: SplitProgramProfile | None) -> dict[str, Any]:
    profile = profile or extract_split_program_profile(submission)
    _require(all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
                 for path, digest in profile.source_hashes.items()), "source changed before proof")
    n = profile.names
    loader = profile.program.loader_path
    pipeline_tree = ast.parse(loader.read_bytes())
    _declarations(pipeline_tree.body)
    alias = _one([alias for node in pipeline_tree.body if isinstance(node, ast.Import)
                  for alias in node.names if (alias.asname or alias.name) == n["original_alias"]],
                 "native source module")
    original = loader.with_name(alias.name + ".py")
    _require(str(original) in profile.source_hashes, "original source must be contract-pinned")
    tree = ast.parse(original.read_bytes())
    main = _one([node for node in tree.body if isinstance(node, ast.If)
                 and ast.dump(node.test) == ast.dump(ast.parse(
                     "__name__ == '__main__'", mode="eval").body)], "original main guard")
    _require(not main.orelse and tree.body[-1] is main, "main guard must be final and single-arm")
    _declarations(tree.body[:-1])
    if profile.single_holdout:
        _require(not any(isinstance(node, (ast.For, ast.While)) for node in main.body),
                 "single holdout cannot omit an original outer loop")
        fold = main
    else:
        fold = _one([node for node in main.body if isinstance(node, ast.For)], "original fold loop")
        _require(not fold.orelse, "unsupported fold else branch")
    boundary = _one([index for index, node in enumerate(fold.body)
                     if isinstance(node, ast.With)], "original diagnostics boundary")
    prefix = fold.body[:boundary]
    constructors = [_one([node for node in prefix if isinstance(node, ast.Assign)
                          and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                          and node.targets[0].id == n[role]], "original " + role)
                    for role in ("model", "optimizer", "scheduler")]
    positions = [prefix.index(node) for node in constructors]
    if profile.single_holdout:
        _require(positions == [positions[0], positions[0] + 1, positions[0] + 3],
                 "single-holdout constructors changed order")
        _same(prefix[positions[0] + 2], f"{n['criterion']} = nn.MSELoss()")
    else:
        _require(positions == list(range(positions[0], positions[0] + 3)),
                 "model/optimizer/scheduler construction must be consecutive")
    # Only these bookkeeping assignments move before model construction. They
    # must stay literal/read-only; arbitrary calls here can change RNG chronology.
    moved = prefix[positions[-1] + 1:]
    _require(len(moved) == (5 if profile.single_holdout else 4),
             "unreviewed statements moved across model construction")
    settings = moved[0]
    _require(isinstance(settings, ast.Assign) and isinstance(settings.value, ast.Dict),
             "native settings must be a dictionary literal")
    assert isinstance(settings, ast.Assign) and isinstance(settings.value, ast.Dict)
    _require(all(isinstance(key, ast.Constant) and type(key.value) is str
                 for key in settings.value.keys), "dynamic settings keys")
    quality_name = _one(list({value.func.value.id for value in settings.value.values
                             if isinstance(value, ast.Call)
                             and isinstance(value.func, ast.Attribute)
                             and value.func.attr == "get"
                             and isinstance(value.func.value, ast.Name)}),
                        "native precision metadata binding")
    allowed = {n['batch_size'], quality_name, f"len({n['train_loader']})"}
    if profile.single_holdout:
        allowed.add(n['seed'])
    else:
        allowed.update({n['fold'], f"{n['seed']} + {n['fold']}"})
    for node in settings.value.values:
        safe = isinstance(node, ast.Constant) or ast.unparse(node) in allowed
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            safe = (node.func.attr == "get" and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == quality_name and len(node.args) == 2
                    and not node.keywords and all(isinstance(value, ast.Constant)
                        and type(value.value) is str for value in node.args))
        _require(safe, "effectful settings construction")
    _same(moved[1], f"{n['best_score']} = -np.inf")
    _require(isinstance(moved[2], ast.Assign)
             and isinstance(moved[2].targets[0], ast.Name)
             and moved[2].targets[0].id == n["checkpoint_path"], "checkpoint assignment moved")
    if profile.single_holdout:
        _same(moved[3], f"{n['patience']} = {profile.patience}")
        _same(moved[4], f"{n['bad_epochs']} = 0")
        expected_preparation = copy.deepcopy(tree.body[:-1])
    else:
        _same(moved[3], f"{n['bad_epochs']} = 0")
        fold_index = main.body.index(fold)
        expected_preparation = copy.deepcopy(tree.body[:-1] + main.body[:fold_index])
        expected_preparation += ast.parse(
            f"{n['iterator']} = iter({ast.unparse(fold.iter)})\n"
            f"{ast.unparse(fold.target)} = next({n['iterator']})").body
    expected_preparation += copy.deepcopy([node for node in prefix if node not in constructors])
    mapping = {n["model"]: n["shared_forward"], n["criterion"]: n["shared_loss"]}
    changed: dict[str, int] = {"forward": 0, "loss": 0, "clip": 0}

    features = profile.features

    class Shared(ast.NodeTransformer):
        def visit_Assign(self, node: ast.Assign) -> ast.AST:
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                target = node.targets[0].id
                if target == n["prediction"]:
                    fields = ", ".join(f"{key!r}: {n['batch:' + key]}"
                                       for key in features)
                    changed["forward"] += 1
                    return ast.parse(f"{target} = {mapping[n['model']]}({n['model']}, "
                                     f"{{'features': {{{fields}}}}}, {n['contract']})").body[0]
                if target == n["loss"]:
                    changed["loss"] += 1
                    return ast.parse(f"{target} = {mapping[n['criterion']]}({n['prediction']}, "
                                     f"{{'target': {n['labels']}}}, {n['contract']})").body[0]
            return self.generic_visit(node)

        def visit_Expr(self, node: ast.Expr) -> ast.AST:
            if (isinstance(node.value, ast.Call)
                    and ast.unparse(node.value.func) == "torch.nn.utils.clip_grad_norm_"):
                changed["clip"] += 1
                return ast.Pass()
            return self.generic_visit(node)

    first = Shared().visit(ast.Module(body=copy.deepcopy(fold.body[boundary:]), type_ignores=[]))
    _require(changed == {"forward": 1, "loss": 1, "clip": 1}, "ambiguous shared substitutions")
    assert isinstance(first, ast.Module)
    if profile.single_holdout:
        expected_remaining = first.body
    else:
        later = copy.deepcopy(fold)
        later.iter = ast.Name(id=n["iterator"], ctx=ast.Load())
        expected_remaining = first.body + [later] + copy.deepcopy(main.body[fold_index + 1:])
    paths = _BoundPaths(n["contract"])
    for expected, path in ((expected_preparation, profile.preparation.program_path),
                           (expected_remaining, profile.program.program_path)):
        transformed = paths.visit(ast.Module(body=expected, type_ignores=[]))
        _require(ast.dump(transformed) == ast.dump(ast.parse(path.read_bytes())),
                 "complete original/split AST differs: " + path.name)
    _bridges(profile, submission, _functions(pipeline_tree), original)
    return {"status": "PASS", "scope": "complete original-to-split source equivalence",
            "source_hashes": dict(profile.source_hashes),
            "original_source": str(original), "folds": profile.folds,
            "maximum_epochs": profile.epochs, "cpu_batch_size": profile.cpu_batch,
            "target_batch_size": profile.target_batch,
            "precision_metadata_name": quality_name,
            "substitutions": ["literal input/output/checkpoint paths", "first-fold shared calls",
                              "native gradient clipping moved to verified optimizer pre-hook",
                              ("default mean MSE and five read-only bookkeeping assignments "
                               "moved before shared construction" if profile.single_holdout else
                               "consecutive constructors moved past four bookkeeping assignments")],
            "native_rng_restoration_added": False, "static_resolutions": [],
            "runtime_conditions": ["builtin precision metadata and native loader construction",
                                   "sampling leaves RNG unchanged before model construction",
                                   "prepared state and RNG remain unchanged before suffix entry"],
            "complete_workflow": False}


def _pilot_submission(submission: dict[str, Any], binding: Any) -> dict[str, Any]:
    _require(type(binding) is dict and set(binding)
             == {"kind", "loader", "preparation_program", "program"},
             "private neural source binding is incomplete")
    return {**submission, "workflow": {"native_program": copy.deepcopy(binding)}}


def execute_native_neural_workflow(submission: dict[str, Any], context: dict[str, Any],
                                   digest: str, evidence: dict[str, Any],
                                   request: dict[str, Any]) -> dict[str, Any]:
    """Worker-only pilot hook; stock sandbox/admission must precede this call.

    Do not call in a controller. No bounded optimizer update runs before the native
    entrypoint, and target-size evidence must use a different disposable worker.
    This returns scoped observations, never an admitted job or source resolution.
    """
    from model_preflight.execution.startup_pipeline import (
        StartupFailure,
        _invoke,
        prepare_pipeline,
    )

    def guard(condition: bool, message: str) -> None:
        if not condition:
            raise StartupFailure("RUN002", message, "coverage", "INCONCLUSIVE")

    try:
        bound_submission = _pilot_submission(submission, request["binding"])
        profile = extract_split_program_profile(bound_submission)
        proof = prove_original_split(bound_submission, profile)
        observer = NeuralWorkflowObserver(bound_submission, context, digest)
    except ValueError as exc:
        raise StartupFailure("RUN002", str(exc), "coverage", "INCONCLUSIVE") from exc
    guard(request.get("execute_full_native") is True and request.get("contract_sha256") == digest,
          "private full-native request was not bound to this contract")
    guard(sys.gettrace() is None, "native neural observer requires exclusive tracing")
    guard(not any(key.startswith("_prepared_") for key in context),
          "native workflow requires fresh preparation")
    loader_code, _ = _compiled(profile.program.loader_path, profile.program.loader_sha256)
    bridge_codes = {role: _one([value for value in loader_code.co_consts
                                if hasattr(value, "co_name") and value.co_name
                                == submission["pipeline"][role].split(":")[1]], role + " code")
                    for role in ("forward", "loss")}
    before: dict[str, str] = {}
    preparation_rng: dict[str, str] = {}
    model_bridge = submission["pipeline"]["model"].split(":")[1]
    boundaries: list[dict[str, Any]] = []

    def trace(frame: FrameType, event: str, arg: Any) -> Any:
        nonlocal preparation_rng
        relevant = observer.observe(frame, event, arg)
        if (event == "return" and frame.f_code.co_filename
                == str(profile.preparation.program_path) and frame.f_code.co_name == "<module>"
                and any(item["completed"] and item["program"]["path"]
                        == str(profile.preparation.program_path) for item in observer.executions)):
            quality = frame.f_locals.get(proof["precision_metadata_name"])
            guard(type(quality) is dict and all(type(key) is str for key in quality),
                  "moved settings require native builtin precision metadata")
            preparation_rng = _all_rng()
            boundaries.append({"boundary": "preparation_return", **preparation_rng})
        if (event == "call" and frame.f_code.co_filename == str(profile.program.loader_path)
                and frame.f_code.co_name == model_bridge):
            guard(bool(preparation_rng) and preparation_rng == _all_rng(),
                  "checker sampling changed RNG before native model construction")
            boundaries.append({"boundary": "model_construction", **_all_rng()})
        if (event == "call" and frame.f_code.co_filename == str(profile.program.program_path)
                and frame.f_code.co_name == "<module>"):
            guard(bool(before) and before == _all_rng(),
                  "entrypoint bridge changed native RNG before the suffix")
            for role in ("forward", "loss"):
                function = frame.f_locals.get(profile.names["shared_" + role])
                code = getattr(function, "__code__", None)
                guard(code is not None and _code_sha256(code) == _code_sha256(bridge_codes[role]),
                      "native suffix used another shared " + role + " implementation")
            boundaries.append({"boundary": "suffix_entry", **_all_rng()})
        if event == "call":
            frame.f_trace_lines = relevant
        return trace if relevant else None

    sys.settrace(trace)
    try:
        state = prepare_pipeline(submission, context, evidence, operator_mode="cpu_reference")
        observer.bind(state)
        before = _all_rng()
        _invoke("entrypoint", state.functions["entrypoint"], state, context)
        guard(sys.gettrace() is trace, "candidate replaced the native trace observer")
    finally:
        sys.settrace(None)
    guard([item["boundary"] for item in boundaries]
          == ["preparation_return", "model_construction", "suffix_entry"],
          "fresh native execution omitted or repeated a required preparation boundary")
    observed = observer.result()
    # A complete observed path plus source equivalence covers preservation of the
    # original numerical/output logic. It does not establish target batch shapes,
    # dependencies, resource identity, startup gates or independent fidelity.
    return {"status": "INCONCLUSIVE", "contract_sha256": digest,
            "private_request": request,
            "private_request_sha256": hashlib.sha256(json.dumps(
                request, sort_keys=True, allow_nan=False).encode()).hexdigest(),
            "scope": "fresh native CPU neural workflow, pending host evidence composition",
            "native_execution_status": observed["native_execution_status"],
            "original_source_equivalence": proof, "native_observations": observed,
            "entrypoint_rng": before, "rng_boundaries": boundaries, "static_resolutions": [],
            "source_preservation_scope": (
                "Complete pinned original preparation, numerical algorithms and output suffix "
                "are preserved; no independent model-quality or mathematical claim. The nested "
                "observer's generic external-semantic/RNG limits are addressed only by this "
                "exact source proof and observed preparation boundaries."),
            "remaining_obligations": ["current default source/hardware/dependency/startup gates",
                                      "unchanged real input and independent fidelity identities",
                                      "target-batch and all-fold width/tail software evidence",
                                      "host verification of the fresh worker and sandbox receipt"]}


def run_native_neural_probe(manifest: dict[str, Any], execution: Any,
                            timeout_seconds: float, *, binding: dict[str, Any],
                            execute_full_native: bool = False) -> Any:
    """Prepare one stock disposable worker request; host admission remains external."""
    from model_preflight.core.enums import StageStatus
    from model_preflight.core.results import StageResult
    from model_preflight.execution.subprocess_runner import SubprocessRunner
    from model_preflight.execution.worker_protocol import WorkerRequest

    digest = manifest["submission_contract_sha256"]
    submission = manifest["resolved_submission"]
    try:
        _require(execute_full_native is True,
                 "full native workflow was not explicitly enabled")
        prove_original_split(_pilot_submission(submission, binding))
    except ValueError as exc:
        return StageResult("startup", StageStatus.INCONCLUSIVE, evidence={
            "native_neural_unresolved": str(exc), "static_resolutions": []})
    private = {"contract_sha256": digest, "binding": copy.deepcopy(binding),
               "execute_full_native": True}
    request = WorkerRequest("startup", manifest, {"_neural_native_workflow": private})
    result = SubprocessRunner(execution)._run_once(request, timeout_seconds)
    if result.status is StageStatus.PASS:
        receipt = result.evidence.get("native_neural_workflow", {})
        result.status = StageStatus.INCONCLUSIVE
        result.evidence["native_neural_unresolved"] = (
            "native pilot evidence still requires current gates and target-shape composition"
            if receipt.get("contract_sha256") == digest
            and receipt.get("private_request_sha256") == hashlib.sha256(json.dumps(
                private, sort_keys=True, allow_nan=False).encode()).hexdigest()
            and receipt.get("native_execution_status") == "PASS" else
            "fresh native worker omitted complete contract-bound execution evidence")
    return result
