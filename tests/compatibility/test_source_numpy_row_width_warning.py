"""Warn when a fixed-size feature vector cannot fit its destination row."""

from Preflight_checker.preflight import check_source


SOURCE = '''
import numpy as np
N_STATS = 13

def image_stats(arr):
    out = []
    for c in range(3):
        out.append(arr[c])
        out.append(arr[c] * 2)
    out.extend([1, 2, 3, 4, 5, 6])
    return np.asarray(out, dtype=np.float32)

def load_dataset(n):
    stats = np.zeros((n, N_STATS), dtype=np.float32)
    for i in range(n):
        stats[i] = image_stats([1, 2, 3])
    return stats
'''


def test_warns_for_twelve_elements_assigned_to_thirteen_element_row():
    result = check_source(SOURCE)
    assert result["admitted"]
    assert any(item["code"] == "possible_numpy_row_width_mismatch"
               for item in result.get("warnings", []))


def test_matching_feature_width_does_not_warn():
    result = check_source(SOURCE.replace("N_STATS = 13", "N_STATS = 12"))
    assert not any(item["code"] == "possible_numpy_row_width_mismatch"
                   for item in result.get("warnings", []))


def test_conditional_append_is_not_assumed_to_have_fixed_width():
    source = SOURCE.replace("out.extend([1, 2, 3, 4, 5, 6])", "if arr[0]:\n        out.extend([1, 2, 3, 4, 5, 6])")
    result = check_source(source)
    assert not any(item["code"] == "possible_numpy_row_width_mismatch"
                   for item in result.get("warnings", []))


def test_loop_with_break_is_not_assumed_to_run_to_completion():
    source = SOURCE.replace("out.append(arr[c] * 2)", "out.append(arr[c] * 2)\n        if c: break")
    result = check_source(source)
    assert not any(item["code"] == "possible_numpy_row_width_mismatch"
                   for item in result.get("warnings", []))


def test_scalar_or_slice_assignment_is_not_treated_as_row_assignment():
    for target in ("stats[i, 0]", "stats[i, :12]", "stats[:]"):
        result = check_source(SOURCE.replace("stats[i] =", f"{target} ="))
        assert not any(item["code"] == "possible_numpy_row_width_mismatch"
                       for item in result.get("warnings", []))
