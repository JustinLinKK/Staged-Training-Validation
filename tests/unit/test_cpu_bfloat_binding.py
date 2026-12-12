import pytest
import torch

from model_preflight.execution.pinned_workflow import capture_native_batch, verify_native_batch


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('fortran', [False, True])
def test_cpu_half_precision_binding_preserves_native_bits_layout_and_autograd(dtype, fortran):
    features = torch.arange(12, dtype=dtype).reshape(4, 3)
    if fortran:
        features = features.t().contiguous().t()
    features.requires_grad_()
    target = torch.arange(4, dtype=dtype)
    model, ids = object(), (0, 1, 2, 3)
    batch = {'features': {'x': features}, 'target': target}
    before = (features.data_ptr(), features.stride(), features._version,
              features.requires_grad, features.detach().view(torch.uint16).clone())
    expected = capture_native_batch('fit', batch, model, ids)
    copied = {'features': {'x': features.clone()}, 'target': target.clone()}
    assert verify_native_batch(expected, copied, model, ids)['rows'] == 4
    assert expected.features[0][1].tensor_dtype == str(dtype)
    assert before[:4] == (features.data_ptr(), features.stride(), features._version,
                          features.requires_grad)
    assert torch.equal(before[4], features.detach().view(torch.uint16))
    assert features.grad is None
    with torch.no_grad():
        copied['features']['x'][0, 0] = 7
    with pytest.raises(ValueError, match='content, dtype or layout'):
        verify_native_batch(expected, copied, model, ids)


def test_bfloat_bits_cannot_be_replaced_with_uint16_or_float32_values():
    features = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3)
    target = torch.arange(4, dtype=torch.bfloat16)
    model, ids = object(), (0, 1, 2, 3)
    expected = capture_native_batch('fit', {'features': {'x': features}, 'target': target},
                                    model, ids)
    for replacement in (features.view(torch.uint16), features.float(),
                        features.view(torch.uint16).numpy()):
        with pytest.raises(ValueError, match='content, dtype or layout'):
            verify_native_batch(expected, {'features': {'x': replacement}, 'target': target},
                                model, ids)


@pytest.mark.parametrize('bits', [(0x0000, 0x8000), (0x7FC1, 0x7FC2)])
def test_bfloat_hash_preserves_signed_zero_and_nan_payload_bits(bits):
    features = torch.tensor([[bits[0]], [0x3F80]], dtype=torch.uint16).view(torch.bfloat16)
    target = torch.zeros(2, dtype=torch.bfloat16)
    model, ids = object(), (0, 1)
    expected = capture_native_batch('fit', {'features': {'x': features}, 'target': target},
                                    model, ids)
    replacement = features.clone()
    replacement.view(torch.uint16)[0, 0] = bits[1]
    with pytest.raises(ValueError, match='content, dtype or layout'):
        verify_native_batch(expected, {'features': {'x': replacement}, 'target': target},
                            model, ids)
