"""Warn about large data-dependent arrays without inventing cardinality."""

from Preflight_checker.plugin import check_request


def test_unbounded_dataset_allocation_reports_cost_without_rejecting():
    report = check_request(
        {
            "version": 1,
            "source": ("import numpy as np\ndef cache(ids):\n"
                       "    return np.empty((len(ids), 12, 91, 128), dtype=np.float32)\n"),
            "candidate_memory_limit_bytes": 3 * 1024**3,
        }
    )
    assert report["admitted"] is True
    warning = next(
        item for item in report["warnings"] if item["code"] == "possible_unbounded_dense_cache"
    )
    assert warning["bytes_per_example"] == 559104
    assert warning["examples_exceeding_limit"] == 5762


def test_warning_remains_informative_when_limit_is_unknown():
    report = check_request(
        {
            "version": 1,
            "source": ("import numpy as np\ndef cache(ids):\n"
                       "    return np.zeros((len(ids), 12, 91, 128), dtype=np.float32)\n"),
        }
    )
    warning = next(
        item for item in report["warnings"] if item["code"] == "possible_unbounded_dense_cache"
    )
    assert warning["bytes_per_example"] == 559104
    assert warning["examples_exceeding_limit"] is None


def test_uint8_image_cache_reports_exact_per_image_cost():
    report = check_request({"version": 1, "source":
        "import numpy as np\ndef cache(paths):\n return np.empty((len(paths), 224, 224, 3), dtype=np.uint8)\n",
        "candidate_memory_limit_bytes": 3 * 1024**3})
    warning = next(w for w in report["warnings"] if w["code"] == "possible_unbounded_dense_cache")
    assert report["admitted"] is True
    assert warning["bytes_per_example"] == 150528
    assert warning["examples_exceeding_limit"] == 21400


def test_static_small_or_unknown_shapes_do_not_get_claimed_as_estimates():
    for expression in (
        "np.empty((10, 12, 91, 128), dtype=np.float32)",
        "np.empty((len(ids), 12, width, 128), dtype=np.float32)",
        "np.empty((len(ids), 4), dtype=np.float32)",
        "np.empty((len(ids), 12, 91, 128), dtype=dynamic_dtype)",
    ):
        report = check_request(
            {"version": 1, "source": f"import numpy as np\ndef f(ids):\n    return {expression}\n"}
        )
        assert not any(
            w["code"] == "possible_unbounded_dense_cache" for w in report.get("warnings", [])
        )
