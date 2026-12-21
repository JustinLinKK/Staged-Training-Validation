import pytest

from model_preflight.core.diagnostics import Diagnostic
from model_preflight.core.enums import Classification, Severity
from model_preflight.engine.startup_policy import resolve_startup_findings


@pytest.mark.parametrize("completed,compared,reference,pipeline_complete,resolved", [
    (True, True, "candidate:helper", True, True),
    (False, True, "candidate:helper", True, False),
    (True, False, "candidate:helper", True, False),
    (True, True, "candidate:other", True, False),
    (True, True, "candidate:helper", False, False),
])
def test_static_gap_requires_same_completed_device_helper(
    completed, compared, reference, pipeline_complete, resolved,
):
    finding = Diagnostic("TRITON101", Severity.WARNING, "static_source",
                         Classification.INCONCLUSIVE, "unresolved device helper",
                         evidence={"kernel": reference})
    receipt = {
        "contract_sha256": "digest", "pipeline_complete": pipeline_complete,
        "operators": [{
            "name": "scale", "implementation": "candidate:implementation",
            "execution": "TRITON_CPU_INTERPRETER",
            "output_comparison": "MATCH" if compared else "MISMATCH",
            "kernel_launches": [{"kernel": "candidate:entry", "completed": True}],
            "device_function_calls": [{"kernel": "candidate:helper", "completed": completed}],
        }],
    }
    remaining, resolutions = resolve_startup_findings([finding], receipt, {}, "digest")
    assert bool(resolutions) is resolved
    assert bool(remaining) is not resolved
