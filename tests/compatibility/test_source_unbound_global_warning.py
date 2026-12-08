"""Surface likely missing configuration names without rejecting uncertain code."""

from Preflight_checker.plugin import check_request


def _check(source: str) -> dict:
    return check_request({"version": 1, "source": source, "shared_memory_bytes": 0})


def test_conditional_unbound_configuration_name_produces_nonblocking_warning():
    report = _check(
        "def train(resumed):\n"
        "    return HEAD_RESUME_LR if resumed else 0.001\n"
    )

    assert report["admitted"] is True
    assert report["issues"] == []
    assert any(
        item["code"] == "possible_unbound_config"
        and item["name"] == "HEAD_RESUME_LR"
        and item["line"] == 2
        for item in report.get("warnings", [])
    )


def test_defined_or_injected_configuration_name_is_not_warned():
    sources = [
        "HEAD_RESUME_LR = 0.001\ndef train():\n    return HEAD_RESUME_LR\n",
        "from settings import HEAD_RESUME_LR\ndef train():\n    return HEAD_RESUME_LR\n",
        "def train(HEAD_RESUME_LR):\n    return HEAD_RESUME_LR\n",
        "globals()['HEAD_RESUME_LR'] = 0.001\ndef train():\n    return HEAD_RESUME_LR\n",
    ]
    for source in sources:
        assert not _check(source).get("warnings", [])


def test_missing_submission_writer_warns_before_expensive_training():
    source = (
        "def main():\n"
        "    train_model()\n"
        "    return write_submission(model, images, out_path=path)\n"
    )
    report = _check(source)
    assert report["admitted"] is True
    assert any(warning["code"] == "possible_missing_submission_writer"
               and warning["name"] == "write_submission" and warning["line"] == 3
               for warning in report.get("warnings", []))


def test_defined_or_dynamically_injected_submission_writer_is_not_warned():
    for source in (
        "def write_submission(*args, **kwargs): return None\ndef main(): return write_submission()\n",
        "from helpers import write_submission\ndef main(): return write_submission()\n",
        "def main(write_submission): return write_submission()\n",
        "globals()['write_submission'] = helper\ndef main(): return write_submission()\n",
        "from helpers import *\ndef main(): return write_submission()\n",
        "exec(source)\ndef main(): return write_submission()\n",
    ):
        report = _check(source)
        assert not any(warning["code"] == "possible_missing_submission_writer"
                       for warning in report.get("warnings", []))


def test_dynamic_global_injection_suppresses_unreliable_warning():
    source = "globals()[config_name] = 0.001\ndef train():\n    return HEAD_RESUME_LR\n"
    assert not _check(source).get("warnings", [])


def test_import_star_and_exec_suppress_unreliable_warning():
    for prefix in ("from settings import *\n", "exec(config_source)\n"):
        assert not _check(prefix + "def train():\n    return HEAD_RESUME_LR\n").get("warnings", [])


def test_module_underscore_name_mismatch_warns_before_late_assignment():
    for initialized, loaded in (("_train_only_img_tasks", "train_only_img_tasks"),
                                ("train_only_img_tasks", "_train_only_img_tasks")):
        source = (
            f"{initialized} = []\n"
            f"if len({loaded}) == 0:\n"
            f"    {loaded} = []\n"
        )
        report = _check(source)
        assert report["admitted"] is True
        assert any(
            warning["code"] == "possible_unbound_name_typo"
            and warning["name"] == loaded and warning["line"] == 2
            for warning in report.get("warnings", [])
        )


def test_module_name_mismatch_warning_ignores_prior_binding_and_function_scope():
    for source in (
        "train_only_img_tasks = []\n_train_only_img_tasks = []\n"
        "if len(train_only_img_tasks) == 0:\n    train_only_img_tasks = []\n",
        "train_only_img_tasks = []\ndef f(_train_only_img_tasks):\n"
        "    if len(_train_only_img_tasks) == 0:\n        _train_only_img_tasks = []\n",
    ):
        assert not any(
            warning["code"] == "possible_unbound_name_typo"
            for warning in _check(source).get("warnings", [])
        )


def test_module_name_warning_suppressed_for_dynamic_global_injection():
    for prefix in ("from settings import *\n", "globals()[name] = []\n", "exec(source)\n"):
        source = prefix + "_tasks = []\nif len(tasks) == 0:\n    tasks = []\n"
        assert not any(
            warning["code"] == "possible_unbound_name_typo"
            for warning in _check(source).get("warnings", [])
        )


def test_direct_call_with_too_many_positional_arguments_warns_without_rejection():
    source = "def prep_one(args):\n    index, path = args\n    return path\nresult = prep_one(0, path)\n"
    report = _check(source)
    assert report["admitted"] is True
    assert any(
        warning["code"] == "possible_call_arity_mismatch"
        and warning["name"] == "prep_one" and warning["line"] == 4
        for warning in report.get("warnings", [])
    )


def test_direct_call_missing_required_argument_warns_without_rejection():
    source = "def fit_model(model, optimizer, images, metadata, targets, indices, epochs, device):\n    pass\nfit_model(model, optimizer, images, metadata, indices, epochs, device)\n"
    report = _check(source)
    assert report["admitted"] is True
    assert any(w["code"] == "possible_call_arity_mismatch" and w["name"] == "fit_model"
               and w["line"] == 3 for w in report.get("warnings", []))


def test_missing_argument_warning_respects_keywords_defaults_and_expansion():
    for source in (
        "def fit(a, b, c=1): pass\nfit(1, b=2)\n",
        "def fit(a, b): pass\nfit(1, **options)\n",
        "def fit(a, b): pass\nfit(*args)\n",
        "def fit(a, /, b): pass\nfit(1, b=2)\n",
    ):
        assert not any(w["code"] == "possible_call_arity_mismatch"
                       for w in _check(source).get("warnings", []))


def test_split_indices_applied_to_other_fold_warns_without_rejection():
    source = '''
for fold, (train_idx, valid_idx) in enumerate(folds.split(frame, labels)):
    train_frame = frame.iloc[train_idx].reset_index(drop=True)
    valid_frame = frame.iloc[valid_idx].reset_index(drop=True)
    score = train_frame.iloc[valid_idx]["target"]
'''
    report = _check(source)
    assert report["admitted"] is True
    assert any(w["code"] == "possible_cross_fold_index" and w["line"] == 5
               for w in report.get("warnings", []))


def test_split_indices_correct_parent_or_fold_does_not_warn():
    source = '''
for train_idx, valid_idx in folds.split(frame, labels):
    train_frame = frame.iloc[train_idx].reset_index(drop=True)
    valid_frame = frame.iloc[valid_idx].reset_index(drop=True)
    a = frame.iloc[valid_idx]
    b = valid_frame["target"]
'''
    assert not any(w["code"] == "possible_cross_fold_index"
                   for w in _check(source).get("warnings", []))


def test_call_arity_warning_excludes_dynamic_or_valid_calls():
    for source in (
        "def prep_one(args):\n    return args\nresult = prep_one((0, path))\n",
        "def prep_one(*args):\n    return args\nresult = prep_one(0, path)\n",
        "@decorator\ndef prep_one(args):\n    return args\nresult = prep_one(0, path)\n",
        "def prep_one(args):\n    return args\nprep_one = replacement\nresult = prep_one(0, path)\n",
        "def prep_one(args):\n    return args\ndef caller(prep_one):\n    return prep_one(0, path)\n",
        "def prep_one(args):\n    return args\ndef caller():\n"
        "    def prep_one(a, b): return a, b\n    return prep_one(0, path)\n",
        "def prep_one(args):\n    return args\nglobals()['prep_one'] = replacement\nresult = prep_one(0, path)\n",
    ):
        assert not any(
            warning["code"] == "possible_call_arity_mismatch"
            for warning in _check(source).get("warnings", [])
        )


def test_read_only_globals_lookup_does_not_hide_direct_arity_warning():
    source = (
        "def prep_one(args):\n    return args\n"
        "result = prep_one(0, path)\n"
        "exists = 'train_slices' in globals()\n"
    )
    assert any(
        warning["code"] == "possible_call_arity_mismatch"
        and warning["name"] == "prep_one" and warning["line"] == 3
        for warning in _check(source).get("warnings", [])
    )


def test_filename_float_regex_may_capture_extension_dot():
    source = (
        "import os, re\n"
        "def parse_spacing(fp):\n"
        "    m = re.search(r'slice_\\d+_\\d+_\\d+_([\\d.]+)_([\\d.]+)', os.path.basename(fp))\n"
        "    if m: return float(m.group(1)), float(m.group(2))\n"
    )
    report = _check(source)
    assert report["admitted"] is True
    assert any(w["code"] == "possible_filename_float_suffix" and w["line"] == 3
               for w in report.get("warnings", []))


def test_filename_float_warning_excludes_stripped_or_delimited_extension():
    for pattern, subject in (
        (r"slice_\d+_([\d.]+)", "os.path.splitext(os.path.basename(fp))[0]"),
        (r"slice_\d+_([\d.]+)\.png$", "os.path.basename(fp)"),
        (r"slice_\d+_(\d+\.\d+)", "os.path.basename(fp)"),
    ):
        source = ("import os, re\ndef parse(fp):\n"
                  f"    m = re.search({pattern!r}, {subject})\n"
                  "    if m: return float(m.group(1))\n")
        assert not any(w["code"] == "possible_filename_float_suffix"
                       for w in _check(source).get("warnings", []))
