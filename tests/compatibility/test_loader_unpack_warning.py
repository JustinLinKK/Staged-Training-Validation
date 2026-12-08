"""Warn on a concrete cross-function loader unpacking mismatch."""

from Preflight_checker.plugin import check_request


def _report(unpack: str, targets: str = "y_validation") -> dict:
    source = f'''\
class PetImageDataset(Dataset):
    def __init__(self, paths, features, targets=None):
        self.targets = None if targets is None else np.asarray(targets)
    def __getitem__(self, index):
        if self.targets is None:
            return image, metadata
        return image, metadata, self.targets[index]
def main():
    validation_dataset = PetImageDataset(paths, features, {targets})
    validation_loader = DataLoader(validation_dataset, batch_size=32)
    def predict_loader(loader):
        for {unpack} in loader:
            pass
    predict_loader(validation_loader)
'''
    return check_request({"version": 1, "source": source, "shared_memory_bytes": 0})


def test_warns_without_blocking_when_validation_loader_may_yield_three_items():
    report = _report("images, metadata")
    assert report["admitted"] is True
    assert any(w["code"] == "possible_loader_unpack_mismatch" for w in report.get("warnings", []))


def test_does_not_warn_for_matching_or_starred_unpack():
    for target in ("images, metadata, targets", "images, metadata, *rest"):
        assert not any(w["code"] == "possible_loader_unpack_mismatch" for w in _report(target).get("warnings", []))


def test_none_targets_do_not_imply_a_three_item_batch():
    report = _report("images, metadata", "None")
    assert not any(w["code"] == "possible_loader_unpack_mismatch" for w in report.get("warnings", []))
