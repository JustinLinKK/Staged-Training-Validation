"""Flag a learning-rate warmup consumed before the first matching optimizer step."""

from Preflight_checker.preflight import check_source


def _codes(source: str) -> set[str]:
    return {item["code"] for item in check_source(source).get("warnings", [])}


def test_detects_lambda_scheduler_prestep_after_probe_optimizer_updates():
    source = """
import torch
def train(model, train_loader, optimizer):
    probe_steps = 20
    for _ in range(probe_steps):
        loss = forward_loss(model, next(iter(train_loader)))
        loss.backward()
        optimizer.step()
    warmup_steps = 20
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: step / warmup_steps)
    for _ in range(warmup_steps):
        scheduler.step()
    for batch in train_loader:
        loss = forward_loss(model, batch)
        loss.backward()
        optimizer.step()
        scheduler.step()
"""
    assert "possible_scheduler_prestep_warmup" in _codes(source)


def test_normal_optimizer_then_scheduler_steps_do_not_warn():
    source = """
import torch
def train(model, train_loader, optimizer):
    warmup_steps = 20
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: step / warmup_steps)
    for batch in train_loader:
        loss = forward_loss(model, batch)
        loss.backward()
        optimizer.step()
        scheduler.step()
"""
    assert "possible_scheduler_prestep_warmup" not in _codes(source)


def test_detects_warmup_prestep_inside_main_guard():
    source = """
import torch
if __name__ == '__main__':
    optimizer = build_optimizer(model)
    warmup_steps = 20
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    for _ in range(warmup_steps):
        scheduler.step()
    for batch in train_loader:
        optimizer.step()
        scheduler.step()
"""
    assert "possible_scheduler_prestep_warmup" in _codes(source)


def test_other_scheduler_advance_without_lambda_warmup_does_not_warn():
    source = """
def run(optimizer):
    scheduler = get_scheduler(optimizer)
    scheduler.step()
    optimizer.step()
"""
    assert "possible_scheduler_prestep_warmup" not in _codes(source)
