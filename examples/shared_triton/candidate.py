"""The same explicit kernel used standalone and inside a PyTorch training step."""

import torch
import triton
import triton.language as tl


@triton.jit
def scale_kernel(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + offsets, offsets < N, other=0)
    tl.store(Y + offsets, values * 2, offsets < N)


class Scale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        output = torch.empty_like(x)
        scale_kernel[(triton.cdiv(x.numel(), 32),)](x, output, x.numel(), BLOCK=32)
        return output

    @staticmethod
    def backward(ctx, grad):
        return grad * 2


def implementation(x):
    return Scale.apply(x)


def reference(x):
    return x * 2


def inputs(context):
    return {"scale": (torch.arange(17, device=context["device"], dtype=torch.float32)
                      .requires_grad_(),)}


def kernel_entrypoint(state, context):
    return {"scale": context["operators"]["scale"](*state.batch["scale"])}


def dataset(context):
    return [torch.arange(17, dtype=torch.float32)] * context["batch_size"]


def transform(sample, context):
    return sample.to(context["device"])


def collate(samples, context):
    x = torch.stack(samples)
    return {"features": {"x": x}, "target": x * 4}


class MixedModel(torch.nn.Module):
    def __init__(self, operator):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.operator = operator

    def forward(self, x):
        return self.operator((x * self.weight).reshape(-1)).reshape_as(x)


def model(context):
    return MixedModel(context["operators"]["scale"]).to(context["device"])


def optimizer(model, context):
    return torch.optim.SGD(model.parameters(), lr=0.01)


def forward(model, batch, context):
    return model(batch["features"]["x"])


def loss(prediction, batch, context):
    return torch.nn.functional.mse_loss(prediction, batch["target"])


def train(state, context):
    state.optimizer.zero_grad()
    value = loss(forward(state.model, state.batch, context), state.batch, context)
    value.backward()
    state.optimizer.step()
    return value.detach()
