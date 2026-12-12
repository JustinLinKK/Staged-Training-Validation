from pathlib import Path

import pytest

from model_preflight.checks.source import run_static_checks
from model_preflight.manifest import load_manifest


def _manifest(tmp_path: Path, source: str):
    root = tmp_path / "candidate"
    root.mkdir()
    (root / "adapter.py").write_text(source, encoding="utf-8")
    path = tmp_path / "preflight.yaml"
    path.write_text(
        """
schema_version: 1
candidate: {id: static, root: ./candidate, adapter: adapter:CandidateAdapter}
task: {name: test}
scenarios: {train_batch_sizes: [8]}
target: {profile: nvidia/a10_24gb}
""",
        encoding="utf-8",
    )
    return load_manifest(path)


def test_static_cuda_and_batch_findings(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path,
        """
class CandidateAdapter:
    def build_model(self, context):
        value = tensor.cuda()
        return value.reshape(8, -1)
""",
    )
    result = run_static_checks(manifest)
    assert {item.code for item in result.diagnostics} == {"DEV002", "BAT001"}


def test_static_rejects_nonexistent_torch_backends_cuda_is_available(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path,
        """
import torch

def configure_tf32():
    if torch.backends.cuda.is_available():
        return True
    return False

class CandidateAdapter:
    pass
""",
    )
    result = run_static_checks(manifest)
    assert result.status.value == "FAIL"
    assert any(item.code == "SRC_TORCH_API001" for item in result.diagnostics)


def test_static_rejects_cuda_transfer_inside_multiprocess_dataloader_collate(
    tmp_path: Path,
) -> None:
    manifest = _manifest(
        tmp_path,
        """
import torch
from torch.utils.data import DataLoader

NUM_WORKERS = 4

def collate(samples, device):
    return torch.stack(samples).to(device)

def make_loader(dataset, device):
    return DataLoader(
        dataset,
        num_workers=NUM_WORKERS,
        collate_fn=lambda samples: collate(samples, device),
    )

class CandidateAdapter:
    pass
""",
    )
    result = run_static_checks(manifest)
    assert result.status.value == "FAIL"
    assert any(item.code == "SRC_DATALOADER_CUDA001" for item in result.diagnostics)


@pytest.mark.parametrize("source", [
    "class CandidateAdapter(:\n", "return 1\n", "continue\n", "def f(x, x): pass\n",
])
def test_syntax_error_is_confirmed(tmp_path: Path, source: str) -> None:
    result = run_static_checks(_manifest(tmp_path, source))
    assert result.status.value == "FAIL"
    assert result.diagnostics[0].code == "SRC001"


@pytest.mark.parametrize(("source", "classification"), [
    ("device = 'cuda' if torch.cuda.is_available() else 'cpu'", "informational"),
    ("if torch.cuda.is_available():\n    torch.cuda.manual_seed_all(42)", "informational"),
    ("if torch.cuda.is_available():\n    torch.cuda.empty_cache()", "informational"),
    ("if torch.cuda.is_available():\n    torch.cuda.empty_cache()\n    x = x.half()",
     "inconclusive"),
    ("from torch.utils.data import DataLoader\n"
     "DataLoader(data, pin_memory=torch.cuda.is_available())", "informational"),
    ("def DataLoader(data, pin_memory): pass\n"
     "DataLoader(data, pin_memory=torch.cuda.is_available())", "inconclusive"),
    ("if torch.cuda.is_available():\n    x = x.half()", "inconclusive"),
    ("if torch.cuda.is_available():\n    torch.cuda.manual_seed_all(compute())", "inconclusive"),
    ("def main():\n    if torch.cuda.is_available():\n        x = different_model()",
     "inconclusive"),
    ("import flash_attn", "inconclusive"),
    ("stream = torch.cuda.Stream()", "inconclusive"),
])
def test_cuda_availability_is_classified_by_use(tmp_path, source, classification):
    result = run_static_checks(_manifest(tmp_path, source + "\nclass CandidateAdapter: pass\n"))
    diagnostics = [d for d in result.diagnostics if d.code == "GPU003"]
    assert diagnostics
    assert all(d.classification.value == classification for d in diagnostics)


@pytest.mark.parametrize("body", [
    "    if torch.cuda.is_available():\n        return 'cuda'\n    return 'cpu'\n",
    "    try:\n        if torch.cuda.is_available():\n            return 'cuda'\n"
    "    except Exception:\n        pass\n    return 'cpu'\n",
])
def test_plain_device_selector_retains_unchecked_cuda_execution(tmp_path, body):
    from types import SimpleNamespace

    function = "def select_device():\n" + body
    result = run_static_checks(_manifest(
        tmp_path, "import torch\n" + function + "class CandidateAdapter: pass\n"))
    diagnostic = next(d for d in result.diagnostics if d.code == "GPU003")
    assert diagnostic.classification.value == "informational"
    assert diagnostic.evidence == {"availability_scope": "device_selection"}
    assert "CUDA execution remains untested" in diagnostic.message
    for available, expected in [(True, "cuda"), (False, "cpu")]:
        namespace = {"torch": SimpleNamespace(cuda=SimpleNamespace(
            is_available=lambda available=available: available))}
        exec(function, namespace)
        assert namespace["select_device"]() == expected


@pytest.mark.parametrize("prefix,suffix,signature,body", [
    ("torch.cuda.is_available = probe\n", "", "", ""),
    ("alias = torch.cuda\n", "", "", ""),
    ("from torch import cuda\n", "", "", ""),
    ("from plugin import *\n", "", "", ""),
    ("Exception = custom\n", "", "", ""),
    ("", "torch = backend\n", "", ""),
    ("", "exec(code)\n", "", ""),
    ("@decorate\n", "", "", ""),
    ("", "", "torch", ""),
    ("", "", "*args", ""),
    ("", "", "", "            torch.cuda.synchronize()\n"),
    ("", "", "", "            torch.zeros(1, device='cuda')\n"),
    ("", "", "", "            change_model()\n"),
])
def test_device_selector_rejects_mutation_and_additional_work(
    tmp_path, prefix, suffix, signature, body,
):
    source = ("import torch\n" + prefix + f"def select_device({signature}):\n"
              "    try:\n        if torch.cuda.is_available():\n" + body
              + "            return 'cuda'\n    except Exception:\n        pass\n"
              "    return 'cpu'\n" + suffix + "class CandidateAdapter: pass\n")
    result = run_static_checks(_manifest(tmp_path, source))
    diagnostic = next(d for d in result.diagnostics if d.operation == "torch.cuda.is_available")
    assert diagnostic.classification.value == "inconclusive"
    assert diagnostic.evidence["availability_scope"] == "computation"


@pytest.mark.parametrize("body", [
    "torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "def release():\n    torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "if __name__ == '__main__':\n"
    "    torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "if device != 'cpu' and torch.cuda.is_available():\n    torch.cuda.empty_cache()",
    "model = factory().to(device).eval()\n"
    "if device != 'cpu' and torch.cuda.is_available():\n    torch.cuda.empty_cache()",
    "model = factory().eval()\n"
    "torch.cuda.empty_cache() if torch.cuda.is_available() else None",
])
def test_ternary_cuda_allocator_cleanup_is_informational(tmp_path, body):
    source = "import torch\n" + body + "\nclass CandidateAdapter: pass\n"
    result = run_static_checks(_manifest(tmp_path, source))
    diagnostics = [d for d in result.diagnostics if d.code == "GPU003"]
    assert len(diagnostics) == 1
    assert diagnostics[0].classification.value == "informational"
    assert diagnostics[0].evidence == {"availability_scope": "allocator_cleanup"}
    assert "CUDA execution remains untested" in diagnostics[0].message


@pytest.mark.parametrize("body", [
    "torch.cuda.empty_cache() if torch.cuda.is_available() else update()",
    "torch.cuda.empty_cache() if torch.cuda.is_available() else False",
    "(torch.cuda.empty_cache(), update()) if torch.cuda.is_available() else None",
    "torch.cuda.empty_cache(update()) if torch.cuda.is_available() else None",
    "torch.cuda.empty_cache(device=0) if torch.cuda.is_available() else None",
    "torch.cuda.empty_cache() if torch.cuda.is_available(update()) else None",
    "torch.cuda.empty_cache() if torch.cuda.is_available() and enabled else None",
    "result = torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "def release():\n    return torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "torch = backend\ntorch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "def release(torch):\n    torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "async def torch(): pass\n"
    "torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "try: pass\nexcept Exception as torch:\n"
    "    torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "match value:\n    case torch:\n"
    "        torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "match value:\n    case {'x': value, **torch}:\n"
    "        torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "del torch\ntorch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "torch.cuda = backend\ntorch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "torch.cuda.empty_cache = update\n"
    "torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "torch.cuda.is_available = probe\n"
    "torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "alias = torch.cuda\ntorch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "patch(torch.cuda.empty_cache)\n"
    "torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "import torch.cuda as cuda\n"
    "torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "from torch import cuda\n"
    "torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "from other import *\n"
    "torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "torch.cuda.__dict__['empty_cache'] = update\n"
    "torch.cuda.empty_cache() if torch.cuda.is_available() else None",
    "exec(code)\ntorch.cuda.empty_cache() if torch.cuda.is_available() else None",
])
def test_ternary_cuda_cleanup_rejects_effects_and_namespace_changes(tmp_path, body):
    source = "import torch\n" + body + "\nclass CandidateAdapter: pass\n"
    result = run_static_checks(_manifest(tmp_path, source))
    diagnostic = next(d for d in result.diagnostics if d.code == "GPU003")
    assert diagnostic.classification.value == "inconclusive"
    assert diagnostic.evidence["availability_scope"] == "computation"


@pytest.mark.parametrize("prefix", [
    "eval(code)", "exec(code)", "globals()", "locals()", "vars()",
    "factory().exec(code)", "factory().globals()", "factory().locals()", "factory().vars()",
    "factory().eval(code)", "factory().eval(source=code)",
    "factory().eval(*args)", "factory().eval(**kwargs)",
])
def test_cleanup_preserves_dynamic_namespace_guards(tmp_path, prefix):
    source = ("import torch\nmodel = factory().eval()\n" + prefix + "\n"
              "if device != 'cpu' and torch.cuda.is_available():\n"
              "    torch.cuda.empty_cache()\nclass CandidateAdapter: pass\n")
    result = run_static_checks(_manifest(tmp_path, source))
    diagnostic = next(d for d in result.diagnostics if d.code == "GPU003")
    assert diagnostic.classification.value == "inconclusive"


@pytest.mark.parametrize("condition,body", [
    ("torch.cuda.is_available() and device != 'cpu'", "torch.cuda.empty_cache()"),
    ("device != 'cpu' or torch.cuda.is_available()", "torch.cuda.empty_cache()"),
    ("device != 'cpu' and torch.cuda.is_available()", "torch.cuda.empty_cache(update())"),
    ("device != 'cpu' and torch.cuda.is_available()", "torch.cuda.empty_cache()\n    update()"),
    ("device != 'cpu' and torch.cuda.is_available()", "torch.cuda.get_rng_state_all()"),
    ("device != 'cpu' and torch.cuda.is_available()", "torch.cuda.set_rng_state_all(state)"),
    ("device != 'cpu' and torch.cuda.is_available()", "torch.cuda.amp.GradScaler()"),
    ("device != 'cpu' and torch.cuda.is_available()", "torch.zeros(1, device='cuda')"),
    ("device != 'cpu' and torch.cuda.is_available()",
     "torch.cuda.empty_cache()\nelse:\n    update()"),
])
def test_compound_cleanup_rejects_extra_effects(tmp_path, condition, body):
    source = ("import torch\n" + f"if {condition}:\n    {body}\n"
              "class CandidateAdapter: pass\n")
    result = run_static_checks(_manifest(tmp_path, source))
    diagnostic = next(d for d in result.diagnostics if d.code == "GPU003")
    assert diagnostic.classification.value == "inconclusive"


def test_ternary_cleanup_does_not_resolve_rng_or_amp_branches(tmp_path):
    source = """import torch
torch.cuda.empty_cache() if torch.cuda.is_available() else None
if torch.cuda.is_available():
    state['cuda_rng'] = torch.cuda.get_rng_state_all()
if 'cuda_rng' in state and torch.cuda.is_available():
    torch.cuda.set_rng_state_all(state['cuda_rng'])
autocast = torch.autocast('cuda') if torch.cuda.is_available() else disabled
class CandidateAdapter: pass
"""
    result = run_static_checks(_manifest(tmp_path, source))
    diagnostics = [d for d in result.diagnostics if d.code == "GPU003"]
    assert [d.classification.value for d in diagnostics] == [
        "informational", "inconclusive", "inconclusive", "inconclusive",
    ]


@pytest.mark.parametrize('shadow_torch', [False, True])
def test_precision_selector_requires_runtime_coverage_and_unshadowed_torch(tmp_path, shadow_torch):
    source = '''import torch
def select_precision(requested):
    precision = requested if requested in {'fp16', 'bf16', 'fp32'} else 'fp32'
    if precision != 'fp32' and not torch.cuda.is_available():
        precision = 'fp32'
    return {'precision': precision}
class CandidateAdapter: pass
'''
    if shadow_torch:
        source += 'torch = custom_backend\n'
    result = run_static_checks(_manifest(tmp_path, source))
    diagnostic = next(d for d in result.diagnostics if d.code == 'GPU003')
    assert diagnostic.classification.value == 'inconclusive'
    assert diagnostic.evidence['availability_scope'] == (
        'computation' if shadow_torch else 'precision_selection')


@pytest.mark.parametrize("body", [
    "DataLoader(data, num_workers=4 if torch.cuda.is_available() else 0)",
    "nw = 4 if torch.cuda.is_available() else 0\n"
    "train = DataLoader(data, batch_size=8, num_workers=nw)\n"
    "valid = DataLoader(data, shuffle=False, num_workers=nw)",
    "def main():\n    nw = 2 if torch.cuda.is_available() else 0\n"
    "    return DataLoader(data, num_workers=nw)",
    "if __name__ == '__main__':\n    nw = 4 if torch.cuda.is_available() else 2\n"
    "    loader = DataLoader(data, num_workers=nw)",
    "from torch.utils.data import DataLoader as Loader\n"
    "nw = 4 if torch.cuda.is_available() else 0\nLoader(data, num_workers=nw)",
    "nw = 4 if torch.cuda.is_available() else 0\n"
    "torch.utils.data.DataLoader(data, num_workers=nw)",
])
def test_cuda_worker_count_selection_retains_unchecked_behavior(tmp_path, body):
    source = "import torch\nfrom torch.utils.data import DataLoader\n" + body
    result = run_static_checks(_manifest(tmp_path, source + "\nclass CandidateAdapter: pass\n"))
    diagnostics = [item for item in result.diagnostics if item.code == "GPU003"]
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.classification.value == "informational"
    assert diagnostic.evidence == {
        "availability_scope": "data_loader_workers",
        "multiprocessing": "NOT_RUN", "worker_rng": "NOT_RUN", "data_order": "NOT_RUN",
    }
    assert "multiprocessing behavior" in diagnostic.message
    assert "remain untested" in diagnostic.message


@pytest.mark.parametrize("body", [
    "nw = 4 if torch.cuda.is_available() else 0\n"
    "model = torch.nn.Linear(nw, 8)\nDataLoader(data, num_workers=nw)",
    "nw = 4 if torch.cuda.is_available() else 0\n"
    "DataLoader(data, num_workers=nw, persistent_workers=nw > 0)",
    "nw = 4 if torch.cuda.is_available() else 0\nnw = 8\nDataLoader(data, num_workers=nw)",
    "nw = 4 if torch.cuda.is_available() else 0\nDataLoader(data, num_workers=nw)\ndel nw",
    "nw = 4 if torch.cuda.is_available() else 0\nalias = nw\nDataLoader(data, num_workers=nw)",
    "nw = 4 if torch.cuda.is_available() else 0\n"
    "def load():\n    return DataLoader(data, num_workers=nw)",
    "nw = 4 if torch.cuda.is_available() else 0\n"
    "load = lambda: DataLoader(data, num_workers=nw)",
    "nw = 4 if torch.cuda.is_available() else 0\n"
    "loaders = [DataLoader(data, num_workers=nw) for data in datasets]",
    "def load(nw):\n    return DataLoader(data, num_workers=nw)\n"
    "nw = 4 if torch.cuda.is_available() else 0\nDataLoader(data, num_workers=nw)",
    "if flag:\n    nw = 4 if torch.cuda.is_available() else 0\nDataLoader(data, num_workers=nw)",
    "if flag:\n    nw = 4 if torch.cuda.is_available() else 0\n"
    "else:\n    DataLoader(data, num_workers=nw)",
    "DataLoader(data, num_workers=nw)\nnw = 4 if torch.cuda.is_available() else 0",
    "for x in xs:\n    nw = 4 if torch.cuda.is_available() else 0\n"
    "    DataLoader(data, num_workers=nw)",
    "nw: int = 4 if torch.cuda.is_available() else 0\nDataLoader(data, num_workers=nw)",
    "nw = other = 4 if torch.cuda.is_available() else 0\nDataLoader(data, num_workers=nw)",
    "from torch.utils.data import DataLoader as nw\n"
    "nw = 4 if torch.cuda.is_available() else 0\nDataLoader(data, num_workers=nw)",
    "DataLoader = custom\nDataLoader(data, num_workers=4 if torch.cuda.is_available() else 0)",
    "from custom import DataLoader\n"
    "DataLoader(data, num_workers=4 if torch.cuda.is_available() else 0)",
    "from custom import *\nDataLoader(data, num_workers=4 if torch.cuda.is_available() else 0)",
    "def load(DataLoader):\n"
    "    return DataLoader(data, num_workers=4 if torch.cuda.is_available() else 0)",
    "async def DataLoader(*args, **kwargs): pass\n"
    "DataLoader(data, num_workers=4 if torch.cuda.is_available() else 0)",
    "torch = custom\nDataLoader(data, num_workers=4 if torch.cuda.is_available() else 0)",
    "from custom import torch\nDataLoader(data, num_workers=4 if torch.cuda.is_available() else 0)",
    "torch.cuda.is_available = custom\n"
    "DataLoader(data, num_workers=4 if torch.cuda.is_available() else 0)",
    "torch.utils.data = custom\n"
    "DataLoader(data, num_workers=4 if torch.cuda.is_available() else 0)",
    "alias = torch.cuda\nalias.is_available = custom\n"
    "DataLoader(data, num_workers=4 if torch.cuda.is_available() else 0)",
    "import torch.cuda as cuda_api\ncuda_api.is_available = custom\n"
    "DataLoader(data, num_workers=4 if torch.cuda.is_available() else 0)",
    "from torch import cuda as cuda_api\ncuda_api.is_available = custom\n"
    "DataLoader(data, num_workers=4 if torch.cuda.is_available() else 0)",
    "torch.cuda.__dict__['is_available'] = custom\n"
    "DataLoader(data, num_workers=4 if torch.cuda.is_available() else 0)",
    "alias = DataLoader\nDataLoader(data, num_workers=4 if torch.cuda.is_available() else 0)",
    "globals()['DataLoader'] = custom\n"
    "DataLoader(data, num_workers=4 if torch.cuda.is_available() else 0)",
    "DataLoader(data, num_workers=4 if torch.cuda.is_available(1) else 0)",
    "DataLoader(data, num_workers=4 if torch.cuda.is_available() else -1)",
    "DataLoader(data, num_workers=True if torch.cuda.is_available() else False)",
    "DataLoader(data, num_workers=compute() if torch.cuda.is_available() else 0)",
    "DataLoader(data, num_workers=4 if torch.cuda.is_available() else 0, collate_fn=collate)",
    "DataLoader(data, num_workers=4 if torch.cuda.is_available() else 0, worker_init_fn=seed)",
    "DataLoader(data, num_workers=4 if torch.cuda.is_available() else 0, **options)",
    "DataLoader(*args, num_workers=4 if torch.cuda.is_available() else 0)",
    "DataLoader(data, 8, num_workers=4 if torch.cuda.is_available() else 0)",
])
def test_cuda_worker_count_selection_rejects_ambiguous_uses(tmp_path, body):
    source = "import torch\nfrom torch.utils.data import DataLoader\n" + body
    result = run_static_checks(_manifest(tmp_path, source + "\nclass CandidateAdapter: pass\n"))
    diagnostics = [item for item in result.diagnostics if item.code == "GPU003"]
    assert diagnostics
    assert all(item.classification.value == "inconclusive" for item in diagnostics)
    assert all(item.evidence["availability_scope"] == "computation" for item in diagnostics)


@pytest.mark.parametrize("signature", [
    "", "self", "self, context, extra", "self, *, context",
    "self, context, *, required", "self, *args, required", "self, **kwargs",
    "self, context", "self, context=None", "self, context, extra=None",
    "self, context, /", "self, /, context", "self, *args", "*args",
    "self, context, *args, optional=None, **kwargs",
])
def test_adapter_build_model_signature_matches_python_binding(tmp_path, signature):
    import inspect

    source = f"class CandidateAdapter:\n    def build_model({signature}): pass\n"
    namespace = {}
    exec(source, namespace)
    function = namespace["CandidateAdapter"].build_model
    try:
        inspect.signature(function).bind(object(), {})
    except TypeError:
        rejected = True
    else:
        rejected = False
    result = run_static_checks(_manifest(tmp_path, source))
    diagnostics = [item for item in result.diagnostics if item.code == "SRC_ADAPTER_SIGNATURE001"]
    assert bool(diagnostics) == rejected
    if rejected:
        assert result.status.value == "FAIL"
        assert diagnostics[0].classification.value == "confirmed_candidate_failure"
        assert diagnostics[0].operation == "build_model"
        assert diagnostics[0].evidence["candidate_imported"] is False
        assert diagnostics[0].evidence["call"] == "adapter.build_model(context)"


@pytest.mark.parametrize("source", [
    "@decorate\nclass CandidateAdapter:\n    def build_model(self): pass\n",
    "class CandidateAdapter(Base):\n    def build_model(self): pass\n",
    "class CandidateAdapter(metaclass=Meta):\n    def build_model(self): pass\n",
    "class CandidateAdapter:\n    @staticmethod\n    def build_model(): pass\n",
    "class CandidateAdapter:\n    @decorate\n    def build_model(self): pass\n",
    "class CandidateAdapter:\n    def build_model(self): pass\n"
    "    def __getattribute__(self, name): return replacement\n",
    "class CandidateAdapter:\n    def build_model(self): pass\n"
    "    def __new__(cls): return replacement\n",
    "class CandidateAdapter:\n    def build_model(self): pass\n"
    "    def __init__(self): self.build_model = replacement\n",
    "class CandidateAdapter:\n    def build_model(self): pass\n"
    "    def __init__(self): setattr(self, 'build_model', replacement)\n",
    "class CandidateAdapter:\n    def build_model(self): pass\n"
    "    def __init__(self): configure(self)\n",
    "class CandidateAdapter:\n    def build_model(self): pass\n"
    "    def __init__(self): self.__dict__['build_model'] = replacement\n",
    "class CandidateAdapter:\n    def build_model(self): pass\n"
    "    def __init__(self): self.value = configure()\n",
    "class CandidateAdapter:\n    def build_model(self): pass\n"
    "    def build_model(self, context): pass\n",
    "class CandidateAdapter:\n    def build_model(self): pass\n"
    "    build_model = replacement\n",
    "class CandidateAdapter:\n    def build_model(self): pass\n"
    "    import torch as build_model\n",
    "class CandidateAdapter:\n    def build_model(self): pass\n"
    "CandidateAdapter.build_model = replacement\n",
    "class CandidateAdapter:\n    def build_model(self): pass\n"
    "alias = CandidateAdapter\nalias.build_model = replacement\n",
    "class CandidateAdapter:\n    def build_model(self): pass\n"
    "setattr(CandidateAdapter, 'build_model', replacement)\n",
    "class CandidateAdapter:\n    def build_model(self): pass\nCandidateAdapter = replacement\n",
    "class CandidateAdapter:\n    def build_model(self): pass\nimport torch as CandidateAdapter\n",
    "class CandidateAdapter:\n    def build_model(self): pass\n"
    "def change(value=configure()): pass\n",
    "class CandidateAdapter:\n    def build_model(self): pass\n"
    "def change(*args: configure()): pass\n",
    "class CandidateAdapter:\n    def build_model(self): pass\n"
    "__name__ = '__main__'\nif __name__ == '__main__':\n    CandidateAdapter = replacement\n",
    "import torch\nclass CandidateAdapter:\n    def build_model(self): pass\n"
    "    def __init__(torch): torch.device = torch.device('cpu')\n",
    "import torch\ntorch.device = replacement\nclass CandidateAdapter:\n"
    "    def build_model(self): pass\n    def __init__(self): self.device = torch.device('cpu')\n",
    "if condition:\n    class CandidateAdapter:\n        def build_model(self): pass\n",
])
def test_adapter_signature_does_not_certify_dynamic_bindings(tmp_path, source):
    result = run_static_checks(_manifest(tmp_path, source))
    assert not any(item.code == "SRC_ADAPTER_SIGNATURE001" for item in result.diagnostics)


@pytest.mark.parametrize("initializer", [
    "self.model = None", "self.batch_size = 8\n        self.device = torch.device('cpu')",
    "self.batch_size = 4\n        self.loss_fn = nn.MSELoss()",
])
def test_adapter_signature_supports_plain_fixture_constructor(tmp_path, initializer):
    source = ("import torch\nimport torch.nn as nn\nclass CandidateAdapter:\n"
              f"    def __init__(self):\n        {initializer}\n"
              "    def build_model(self): pass\n"
              "if __name__ == '__main__':\n    CandidateAdapter().build_model()\n")
    result = run_static_checks(_manifest(tmp_path, source))
    assert any(item.code == "SRC_ADAPTER_SIGNATURE001" for item in result.diagnostics)
