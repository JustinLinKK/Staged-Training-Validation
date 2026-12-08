"""Flag the batch-axis duplication observed in a Cassava candidate crop."""

from Preflight_checker.preflight import check_source


SOURCE = '''
import torch
def crop(images, idx_t, b, size):
    x = images[idx_t]
    ih = torch.arange(size).view(1, size, 1).expand(b, size, 1)
    iw = torch.arange(size).view(1, 1, size).expand(b, 1, size)
    x = x[:, :, ih.view(b, size, 1), iw.view(b, 1, size)]
    return x
'''


def test_batched_spatial_advanced_indices_warn_without_rejection():
    report = check_source(SOURCE)
    assert report["admitted"]
    assert any(w["code"] == "possible_batched_crop_advanced_index" and w["line"] == 7
               for w in report.get("warnings", []))


def test_safe_spatial_slice_and_channel_last_gather_do_not_warn():
    for source in (
        SOURCE.replace("x[:, :, ih.view(b, size, 1), iw.view(b, 1, size)]",
                       "x[:, :, :size, :size]"),
        SOURCE.replace("x[:, :, ih.view(b, size, 1), iw.view(b, 1, size)]",
                       "x.permute(0, 2, 3, 1)[torch.arange(b)[:, None, None], ih, iw, :].permute(0, 3, 1, 2)"),
    ):
        assert not any(w["code"] == "possible_batched_crop_advanced_index"
                       for w in check_source(source).get("warnings", []))


NONADJACENT_SOURCE = '''
import torch
def prepare_batch(x, mean_t, std_t, size):
    batch = x.shape[0]
    ys = torch.arange(size)[None, :, None].expand(batch, size, 1)
    xs = torch.arange(size)[None, None, :].expand(batch, 1, size)
    bidx = torch.arange(batch)[:, None, None]
    x = x[bidx, :, ys[:, :, None], xs[:, None, :]]
    return (x - mean_t) / std_t
'''


def test_nonadjacent_batch_and_spatial_indices_warn_on_channel_layout():
    report = check_source(NONADJACENT_SOURCE)
    assert report["admitted"]
    assert any(w["code"] == "possible_nonadjacent_advanced_index_layout" and w["line"] == 8
               for w in report.get("warnings", []))


def test_scalar_batch_or_spatial_slices_do_not_warn_on_nonadjacent_layout():
    for source in (
        NONADJACENT_SOURCE.replace("x[bidx, :, ys[:, :, None], xs[:, None, :]]",
                                   "x[0, :, ys[:, :, None], xs[:, None, :]]"),
        NONADJACENT_SOURCE.replace("x[bidx, :, ys[:, :, None], xs[:, None, :]]",
                                   "x[bidx, :, :size, :size]"),
    ):
        assert not any(w["code"] == "possible_nonadjacent_advanced_index_layout"
                       for w in check_source(source).get("warnings", []))
