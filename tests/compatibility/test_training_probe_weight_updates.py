"""Flag training probes that update weights outside the reported step budget."""

from pathlib import Path

from Preflight_checker.preflight import check_source


def _warnings(source: str) -> list[dict]:
    return [warning for warning in check_source(source).get("warnings", [])
            if warning["code"] == "possible_uncounted_probe_training"]


def test_exact_archived_cassava_candidate_is_flagged():
    path = Path(__file__).resolve().parents[3] / ".cache/bug_replays/cassava_a2_step29/runfile.py"
    warnings = _warnings(path.read_text(encoding="utf-8"))
    assert len(warnings) == 1
    assert warnings[0]["line"] == 492


def test_probe_updates_then_resets_step_counter():
    source = """
def train(model, train_loader, optimizer):
    probe_steps = 20
    for _ in range(probe_steps):
        loss = model(next(iter(train_loader)))
        loss.backward()
        optimizer.step()
    step = 0
    while step < total_steps:
        optimizer.step()
        step += 1
"""
    assert len(_warnings(source)) == 1


def test_forward_only_probe_is_not_flagged():
    source = """
def train(model, train_loader, optimizer):
    probe_steps = 20
    for _ in range(probe_steps):
        model(next(iter(train_loader)))
    step = 0
    while step < total_steps:
        optimizer.step()
        step += 1
"""
    assert not _warnings(source)


def test_probe_steps_counted_in_main_budget_are_not_flagged():
    source = """
def train(model, train_loader, optimizer):
    probe_steps = 20
    for _ in range(probe_steps):
        optimizer.step()
    step = probe_steps
    while step < total_steps:
        optimizer.step()
        step += 1
"""
    assert not _warnings(source)


def test_restored_model_and_optimizer_are_not_flagged():
    source = """
def train(model, train_loader, optimizer, model_state, optimizer_state):
    probe_steps = 20
    for _ in range(probe_steps):
        optimizer.step()
    model.load_state_dict(model_state)
    optimizer.load_state_dict(optimizer_state)
    step = 0
    while step < total_steps:
        optimizer.step()
        step += 1
"""
    assert not _warnings(source)
