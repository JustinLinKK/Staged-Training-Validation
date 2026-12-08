"""Warn on the observed Cassava short-probe epoch-planning failure."""

from Preflight_checker.preflight import check_source


SOURCE = '''
import time
def plan(steps_per_epoch, remaining):
    probe_steps = 8
    t_probe = time.time()
    probe_done = probe_steps
    per_step = (time.time() - t_probe) / max(probe_done, 1)
    epoch_est = per_step * steps_per_epoch + 3.0
    n_epochs = int(remaining / max(epoch_est, 1e-3))
    return max(1, n_epochs)
'''


def test_short_startup_probe_warns_without_rejection():
    report = check_source(SOURCE)
    assert report["admitted"]
    assert any(w["code"] == "possible_short_probe_epoch_budget" and w["line"] == 9
               for w in report.get("warnings", []))


def test_long_probe_and_no_epoch_extrapolation_do_not_warn():
    for source in (
        SOURCE.replace("probe_steps = 8", "probe_steps = 64"),
        SOURCE.replace("per_step * steps_per_epoch", "steps_per_epoch"),
    ):
        assert not any(w["code"] == "possible_short_probe_epoch_budget"
                       for w in check_source(source).get("warnings", []))
