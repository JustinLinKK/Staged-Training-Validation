"""Warn on the observed Cassava weighted-loss mixed-precision failure."""

from Preflight_checker.preflight import check_source


SOURCE = '''
import torch
from torch import nn
def make_loss(weights):
    w = torch.as_tensor(weights, dtype=torch.float32)
    return nn.CrossEntropyLoss(weight=w)
criterion = make_loss([1, 2])
amp_dtype = torch.bfloat16
with torch.cuda.amp.autocast(dtype=amp_dtype):
    logits = model(images)
    loss = criterion(logits, labels)
'''


def test_weighted_cross_entropy_in_bfloat16_autocast_warns_without_rejection():
    report = check_source(SOURCE)
    assert report["admitted"]
    assert any(w["code"] == "possible_weighted_ce_bfloat16_mismatch" and w["line"] == 11
               for w in report.get("warnings", []))


def test_float_logits_or_unweighted_loss_do_not_warn():
    for source in (SOURCE.replace("criterion(logits, labels)", "criterion(logits.float(), labels)"),
                   SOURCE.replace("weight=w", "weight=None")):
        assert not any(w["code"] == "possible_weighted_ce_bfloat16_mismatch"
                       for w in check_source(source).get("warnings", []))
