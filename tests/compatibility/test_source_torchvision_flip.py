"""Reject the observed torchvision.transforms.flip call without matching torch.flip."""

from Preflight_checker.preflight import check_source


def _issues(source: str) -> list[str]:
    return check_source(
        source,
        shared_memory_bytes=1 << 40,
        available_modules={"torch", "torchvision"},
    )["issues"]


def test_torchvision_transforms_alias_has_no_flip() -> None:
    source = "import torchvision.transforms as T\npred = T.flip(image, dims=[3])\n"

    assert "torchvision_transforms_missing_flip" in _issues(source)


def test_from_torchvision_transforms_alias_has_no_flip() -> None:
    source = "from torchvision import transforms as T\npred = T.flip(image, dims=[3])\n"

    assert "torchvision_transforms_missing_flip" in _issues(source)


def test_torch_flip_is_not_rejected() -> None:
    source = "import torch as T\npred = T.flip(image, dims=[3])\n"

    assert "torchvision_transforms_missing_flip" not in _issues(source)


def test_rebound_torchvision_alias_is_not_rejected() -> None:
    source = (
        "import torchvision.transforms as T\n"
        "class Flipper:\n"
        "    def flip(self, image, dims):\n"
        "        return image\n"
        "T = Flipper()\n"
        "pred = T.flip(image, dims=[3])\n"
    )

    assert "torchvision_transforms_missing_flip" not in _issues(source)
