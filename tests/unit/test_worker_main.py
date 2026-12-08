import uuid
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from model_preflight.execution import worker_main
from model_preflight.execution.worker_main import (
    CandidateRaised,
    _find_inputs_and_target,
    _run,
    _unsupported_abstract,
    _validate_batch,
)
from model_preflight.execution.worker_protocol import WorkerRequest


def test_cpu_validation_avoids_onednn_primitives_under_address_space_limit() -> None:
    fake_torch = SimpleNamespace(
        set_num_threads=Mock(),
        set_num_interop_threads=Mock(),
        backends=SimpleNamespace(mkldnn=SimpleNamespace(enabled=True)),
    )
    worker_main._configure_cpu_backend(fake_torch, 1)
    fake_torch.set_num_threads.assert_called_once_with(1)
    fake_torch.set_num_interop_threads.assert_called_once_with(1)
    assert fake_torch.backends.mkldnn.enabled is False


def test_pytorch_parameter_swap_is_abstract_backend_limitation() -> None:
    raised = CandidateRaised(
        "construction", RuntimeError("_apply(): Couldn't swap Linear.weight"), ""
    )
    assert _unsupported_abstract(raised)
    assert not _unsupported_abstract(
        CandidateRaised("construction", RuntimeError("invalid model width"), "")
    )


def test_meta_autocast_is_abstract_backend_limitation() -> None:
    assert _unsupported_abstract(
        CandidateRaised(
            "fixture",
            RuntimeError("User specified an unsupported autocast device_type 'meta'"),
            "",
        )
    )


def test_missing_adapter_context_is_inconclusive_not_confirmed_model_failure(tmp_path) -> None:
    name = f"candidate_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(
        "import torch\n"
        "class CandidateAdapter:\n"
        "    def build_model(self, context):\n"
        "        return torch.nn.Linear(context['input_dim'], 1)\n"
        "    def build_optimizer(self, model, context):\n"
        "        return torch.optim.SGD(model.parameters(), lr=0.01)\n"
        "    def build_train_batch(self, scenario, device):\n"
        "        return torch.ones(1, 1, device=device)\n"
        "    def training_step(self, model, batch, context):\n"
        "        return model(batch).sum()\n"
    )
    request = WorkerRequest(stage="construction", manifest={
        "candidate": {"root": str(tmp_path), "adapter": f"{name}:CandidateAdapter"},
        "task": {"fixture_root": str(tmp_path)},
        "execution": {"shape_reduction": {"mode": "off"}},
    }).to_dict()
    result = _run(request)
    assert result.status == "INCONCLUSIVE"
    assert any(d["classification"] == "inconclusive" and "input_dim" in d["message"] for d in result.diagnostics)


def test_unrelated_key_error_is_still_a_confirmed_candidate_failure(tmp_path) -> None:
    name = f"candidate_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(
        "class CandidateAdapter:\n"
        "    def build_model(self, context):\n"
        "        return {}['missing']\n"
        "    def build_optimizer(self, model, context): pass\n"
        "    def build_train_batch(self, scenario, device): pass\n"
        "    def training_step(self, model, batch, context): pass\n"
    )
    request = WorkerRequest(stage="construction", manifest={
        "candidate": {"root": str(tmp_path), "adapter": f"{name}:CandidateAdapter"},
        "task": {"fixture_root": str(tmp_path)},
        "execution": {"shape_reduction": {"mode": "off"}},
    }).to_dict()
    result = _run(request)
    assert result.status == "FAIL"
    assert any(d["classification"] == "confirmed_candidate_failure" for d in result.diagnostics)


def test_finds_feature_tensor_named_feats_in_mapping_batch() -> None:
    """Feature-extractor adapters commonly expose ``feats`` plus side inputs."""
    batch = {
        "feats": torch.randn(3, 1152),
        "metas": torch.randn(3, 12),
        "targets": torch.randn(3),
    }

    inputs, target = _find_inputs_and_target(batch)

    assert inputs is batch["feats"]
    assert target is batch["targets"]


def test_finds_transformer_pixel_values_in_mapping_batch() -> None:
    """Vision Transformer adapters conventionally name the image tensor pixel_values."""
    batch = {
        "pixel_values": torch.randn(3, 1152),
        "tabular": torch.randn(3, 12),
        "y": torch.randn(3),
    }

    inputs, target = _find_inputs_and_target(batch)

    assert inputs is batch["pixel_values"]
    assert target is batch["y"]


def test_finds_petfinder_img_tensor_with_metadata_in_mapping_batch() -> None:
    """The live Petfinder adapter uses ``img`` with separate ``meta`` and target."""
    batch = {
        "img": torch.randn(2, 3, 128, 128),
        "meta": torch.randn(2, 12),
        "target": torch.randn(2),
    }

    inputs, target = _find_inputs_and_target(batch)

    assert inputs is batch["img"]
    assert target is batch["target"]


def test_validates_float32_regression_target_named_reg() -> None:
    """A real Petfinder batch uses `reg` for the training label, not an output."""
    batch = {
        "image": torch.randn(2, 3, 32, 32),
        "meta": torch.randn(2, 12),
        "reg": torch.tensor([0.2, 0.8], dtype=torch.float32),
        "bin": torch.tensor([2, 8], dtype=torch.int64),
    }

    result = _validate_batch(batch, {"task": {"target_dtype": "float32"}})

    assert result["batch"]["type"] == "dict"


def _timm_fallback_request(tmp_path):
    name = f"candidate_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(
        "import timm\n"
        "import torch\n"
        "class CandidateAdapter:\n"
        "    def build_model(self, context):\n"
        "        try:\n"
        "            return timm.create_model('example', pretrained=True)\n"
        "        except Exception:\n"
        "            return timm.create_model('example', pretrained=False)\n"
        "    def build_optimizer(self, model, context):\n"
        "        return torch.optim.SGD(model.parameters(), lr=0.01)\n"
        "    def build_train_batch(self, scenario, device):\n"
        "        return torch.ones(1, 2)\n"
        "    def training_step(self, model, batch, context):\n"
        "        return model(batch).sum()\n"
    )
    return WorkerRequest(
        stage="construction",
        manifest={
            "candidate": {"root": str(tmp_path), "adapter": f"{name}:CandidateAdapter"},
            "task": {"fixture_root": str(tmp_path)},
            "execution": {"shape_reduction": {"mode": "off"}},
        },
    ).to_dict()


def test_caught_pretrained_load_failure_is_environment_inconclusive(tmp_path, monkeypatch) -> None:
    import timm

    def unavailable(_name, *, pretrained=False):
        if pretrained:
            raise FileNotFoundError("pretrained weights absent")
        return torch.nn.Linear(2, 2)

    monkeypatch.setattr(timm, "create_model", unavailable)
    result = _run(_timm_fallback_request(tmp_path))
    assert result.status == "INCONCLUSIVE"
    assert any(item["code"] == "ENV002" for item in result.diagnostics)


def test_successful_pretrained_load_remains_pass(tmp_path, monkeypatch) -> None:
    import timm

    monkeypatch.setattr(timm, "create_model", lambda *_args, **_kwargs: torch.nn.Linear(2, 2))
    result = _run(_timm_fallback_request(tmp_path))
    assert result.status == "PASS"
