"""The static checker should warn about an actually reachable channel mismatch."""

from Preflight_checker.preflight import check_source

SOURCE = """
import torch
from torch import nn

class AttentionGate(nn.Module):
    def __init__(self, skip, gate, mid):
        super().__init__()
        self.norm = nn.GroupNorm(8, mid)

class UpBlock(nn.Module):
    def __init__(self, deep, skip, out):
        super().__init__()
        self.attention = AttentionGate(skip, out, max(out // 2, 8))

class Net(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        c0, c1 = base, base * 2
        self.last = UpBlock(c1, c0, c0)

def build_model(base=32):
    return Net(base=base)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"
if use_amp:
    BASE = 24
else:
    BASE = 8
model = build_model(base=BASE).to(device)
"""


def test_warns_when_one_resolved_branch_reaches_invalid_groupnorm():
    result = check_source(SOURCE)
    assert result["admitted"]
    assert any(w["code"] == "possible_groupnorm_divisibility" for w in result.get("warnings", []))


def test_no_warning_when_both_resolved_branches_are_divisible():
    result = check_source(SOURCE.replace("BASE = 24", "BASE = 32"))
    assert not any(
        w["code"] == "possible_groupnorm_divisibility" for w in result.get("warnings", [])
    )


def test_unconstructed_model_does_not_warn():
    result = check_source(
        SOURCE.replace("model = build_model(base=BASE).to(device)", "model = None")
    )
    assert not any(
        w["code"] == "possible_groupnorm_divisibility" for w in result.get("warnings", [])
    )


def test_unknown_channel_count_does_not_claim_a_mismatch():
    result = check_source(SOURCE.replace("BASE = 24", "BASE = int(input())"))
    assert not any(
        w["code"] == "possible_groupnorm_divisibility" for w in result.get("warnings", [])
    )


def test_warns_when_groupnorm_is_nested_in_sequential():
    source = SOURCE.replace(
        "self.norm = nn.GroupNorm(8, mid)",
        "self.norm = nn.Sequential(nn.Identity(), nn.GroupNorm(8, mid))",
    )
    result = check_source(source)
    assert any(w["code"] == "possible_groupnorm_divisibility" for w in result.get("warnings", []))


def test_rebound_groupnorm_is_not_treated_as_torch_constructor():
    source = SOURCE.replace(
        "class AttentionGate(nn.Module):",
        "nn.GroupNorm = lambda *args: nn.Identity()\n\nclass AttentionGate(nn.Module):",
    )
    result = check_source(source)
    assert not any(
        w["code"] == "possible_groupnorm_divisibility" for w in result.get("warnings", [])
    )


def test_constructor_with_default_self_is_not_crash():
    source = "from torch import nn\nclass Net:\n def __init__(self=None): pass\nmodel = Net()\n"
    result = check_source(source)
    assert result["admitted"]


def test_shadowed_max_is_not_assumed_to_be_builtin():
    source = SOURCE.replace("class AttentionGate(nn.Module):", "def max(a, b): return 8\n\nclass AttentionGate(nn.Module):")
    result = check_source(source)
    assert not any(
        w["code"] == "possible_groupnorm_divisibility" for w in result.get("warnings", [])
    )


def test_single_scalar_argument_to_max_is_not_evaluated_as_variadic_max():
    source = SOURCE.replace("max(out // 2, 8)", "max(out // 2)")
    result = check_source(source)
    assert not any(
        w["code"] == "possible_groupnorm_divisibility" for w in result.get("warnings", [])
    )
