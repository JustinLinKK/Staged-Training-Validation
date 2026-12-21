"""Deterministic mathematical fixtures for the explicit Triton CPU corpus."""

from __future__ import annotations

from textwrap import dedent, indent

FAMILIES = (
    "elementwise_fusion", "broadcasts_masked_tails", "strides_offsets_aliases",
    "reductions", "softmax", "normalization", "matmul", "jit_helpers",
    "multikernel_composition", "heuristics_pinned_autotune",
)


def _block(body: str, level: int = 4) -> str:
    return indent(dedent(body).strip(), " " * level)


def template(family: str, variant: int, kind: str, control: str = "valid") -> tuple[str, dict]:
    """Return one self-contained candidate and its mathematical contract metadata."""
    mode, fixture = divmod(variant, 4)
    rows, cols = ((2, 7), (3, 16), (4, 19), (1, 33))[fixture]
    n = (17, 32, 65, 7)[fixture]
    dtype = "float16" if fixture == 1 else "float32"
    integer = (kind == "triton" and fixture == 3 and family in {
        "elementwise_fusion", "broadcasts_masked_tails", "strides_offsets_aliases",
        "reductions", "jit_helpers", "multikernel_composition", "heuristics_pinned_autotune",
    } and mode in ({0} if family == "reductions" else {0, 1}))
    if integer:
        dtype = "int32"
    if control == "unsupported" and family not in {
        "reductions", "jit_helpers", "multikernel_composition", "heuristics_pinned_autotune",
    }:
        dtype = "bfloat16"
    kernels = ["kernel"]
    configs = {}
    shapes = [[n]]
    raw_shape = [n]
    out_shape = [n]
    arguments = "x"
    make_args = "return (raw,)"
    derivative = "gx = g"
    extra_derivative = ""
    expression = "v"
    reference = "x"
    description = ""
    prelude = ""
    launch = ""
    source = ""

    if family in {"elementwise_fusion", "jit_helpers", "heuristics_pinned_autotune"}:
        expressions = ("v * 2 + 1", "v * v + 2 * v", "1 / (1 + tl.exp(-v))",
                       "tl.maximum(v, 0)", "tl.exp(v * 0.5)")
        references = ("x * 2 + 1", "x.square() + 2 * x", "torch.sigmoid(x)",
                      "torch.relu(x)", "torch.exp(x * 0.5)")
        derivatives = ("g * 2", "g * (2 * xf + 2)", "g * yf * (1 - yf)",
                       "g * (xf > 0)", "g * yf * 0.5")
        expression, reference = expressions[mode], references[mode]
        derivative = "gx = " + derivatives[mode]
        description = ("affine", "quadratic", "sigmoid", "relu", "scaled_exp")[mode]
        decorators = "@triton.jit"
        params = "BLOCK=32"
        grid = "(triton.cdiv(x.numel(), 32),)"
        if family == "jit_helpers":
            kernels.append("device_transform")
            helper_expression = expression
            if mode == 1:
                kernels.append("device_square")
                prelude += "@triton.jit\ndef device_square(v):\n    return v * v\n\n"
                helper_expression = "device_square(v) + 2 * v"
            prelude += f"@triton.jit\ndef device_transform(v):\n    return {helper_expression}\n\n"
            expression = "device_transform(v)"
            description = "device_helper_" + description
        if family == "heuristics_pinned_autotune":
            block = 1 << (n - 1).bit_length()
            if mode in {0, 2}:
                decorators = ('@triton.heuristics({"BLOCK": lambda args: '
                              'triton.next_power_of_2(args["N"])})\n@triton.jit')
                params, grid = "", "(1,)"
                configs = {"kernel": {"BLOCK": block}}
                description += "_heuristic_block"
            elif mode in {1, 3, 4}:
                decorators = ('@triton.autotune(configs=[triton.Config({"BLOCK": 32}, '
                              'num_warps=4), triton.Config({"BLOCK": 64}, num_warps=8)], '
                              'key=["N"])\n@triton.jit')
                chosen = 32 if fixture % 2 == 0 else 64
                params, grid = "", f"(triton.cdiv(x.numel(), {chosen}),)"
                configs = {"kernel": {"BLOCK": chosen, "num_warps": 4 if chosen == 32 else 8}}
                description += "_pinned_autotune"
            if control == "unsupported":
                decorators = ('@triton.autotune(configs=[triton.Config({"BLOCK": 32}, '
                              'num_warps=4), triton.Config({"BLOCK": 64}, num_warps=8)], '
                              'key=["N"])\n@triton.jit')
                params, grid, configs = "", "(1,)", {}
        conversion = "" if integer else ".to(tl.float32)"
        source = prelude + f'''{decorators}
def kernel(X, O, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(X + offsets, offsets < N, other=0){conversion}
    value = {expression}
    tl.store(O + offsets, value, offsets < N)
'''
        launch = ("output = torch.empty_like(x)\n"
                  f"kernel[{grid}](x, output, x.numel(){', ' + params if params else ''})")

    elif family == "broadcasts_masked_tails":
        raw_shape = [rows, cols]
        out_shape = list(raw_shape)
        yshape = ([1, 1], [1, cols], [rows, 1], [rows, cols], [1, cols])[mode]
        shapes, arguments = [raw_shape, yshape], "x, y"
        make_args = (f"y = fixture_tensor({yshape}, raw.dtype, raw.device)\n"
                     "y = y.requires_grad_(raw.requires_grad)\nreturn raw, y")
        expression = ("a + b", "a + b", "a - b", "a * 2 + b", "a * b")[mode]
        reference = ("x + y", "x + y", "x - y", "x * 2 + y", "x * y")[mode]
        derivative = "gx = " + ("g", "g", "g", "g * 2", "g * y.float()")[mode]
        extra_derivative = "gy = " + (
            "g.sum_to_size(y.shape)", "g.sum_to_size(y.shape)", "-g.sum_to_size(y.shape)",
            "g.sum_to_size(y.shape)", "(g * xf).sum_to_size(y.shape)",
        )[mode]
        description = ("scalar_add", "column_add", "row_subtract", "matrix_affine",
                       "column_product")[mode]
        source = f'''@triton.jit
def kernel(X, Y, O, R: tl.constexpr, C: tl.constexpr, YR: tl.constexpr,
           YC: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    r, c = t // C, t % C
    a = tl.load(X + t, t < R * C, other=0)
    b = tl.load(Y + (r % YR) * YC + c % YC, t < R * C, other=0)
    value = {expression}
    tl.store(O + t, value, t < R * C)
'''
        launch = ("output = torch.empty_like(x)\n"
                  "kernel[(triton.cdiv(x.numel(), 32),)](x, y, output, *x.shape, "
                  "*y.shape, BLOCK=32)")

    elif family == "strides_offsets_aliases":
        raw_shape = [rows * cols * 4 + 17]
        shapes, out_shape, arguments = [[rows, cols], [rows, cols]], [rows, cols], "x, y"
        strides = ((cols * 2, 2), (1, rows), (cols * 3, 2), (0, 1), (cols, 1))[mode]
        ystrides = strides if mode != 4 else (cols, 1)
        yoffset = 3 if mode == 4 else 1
        make_args = (f"x = raw.as_strided(({rows}, {cols}), {strides}, 1)\n"
                     f"y = raw.as_strided(({rows}, {cols}), {ystrides}, {yoffset})\n"
                     "return x, y")
        expression = "a * b" if mode == 4 else "a + 2 * b"
        reference = "x * y" if mode == 4 else "x + 2 * y"
        derivative = "gx = g * y.float()" if mode == 4 else "gx = g"
        extra_derivative = "gy = g * xf" if mode == 4 else "gy = g * 2"
        description = ("stepped_offset", "transpose", "row_column_slice", "zero_stride_expand",
                       "overlap_alias_product")[mode]
        source = f'''@triton.jit
def kernel(X, Y, O, R: tl.constexpr, C: tl.constexpr, XS0: tl.constexpr,
           XS1: tl.constexpr, YS0: tl.constexpr, YS1: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    r, c = t // C, t % C
    a = tl.load(X + r * XS0 + c * XS1, t < R * C, other=0)
    b = tl.load(Y + r * YS0 + c * YS1, t < R * C, other=0)
    value = {expression}
    tl.store(O + t, value, t < R * C)
'''
        launch = ("output = torch.empty(x.shape, dtype=x.dtype, device=x.device)\n"
                  "kernel[(triton.cdiv(x.numel(), 32),)](x, y, output, *x.shape, "
                  "*x.stride(), *y.stride(), BLOCK=32)")

    elif family == "reductions":
        raw_shape = [rows, cols]
        shapes, out_shape = [raw_shape], [rows]
        bodies = (
            "value = tl.sum(v, 0)", "value = tl.sum(v, 0) / C",
            "value = tl.sum(v * v, 0)", "value = tl.max(tl.where(c < C, v, -float('inf')), 0)",
            "maximum = tl.max(tl.where(c < C, v, -float('inf')), 0)\n"
            "value = maximum + tl.log(tl.sum(tl.where(c < C, tl.exp(v - maximum), 0), 0))",
        )
        reference = ("x.sum(-1)", "x.mean(-1)", "x.square().sum(-1)",
                     "x.max(-1).values", "torch.logsumexp(x, -1)")[mode]
        derivative = "gx = " + (
            "g[:, None].expand_as(xf)", "g[:, None].expand_as(xf) / x.shape[-1]",
            "g[:, None] * 2 * xf", "g[:, None] * (xf == xf.max(-1, keepdim=True).values)",
            "g[:, None] * torch.softmax(xf, -1)",
        )[mode]
        description = ("row_sum", "row_mean", "row_sum_squares", "row_max", "row_logsumexp")[mode]
        conversion = "" if integer else ".to(tl.float32)"
        store = "tl.store(O + r, value)"
        if control == "unsupported":
            store = "tl.atomic_add(O + r, value)"
        source = f'''@triton.jit
def kernel(X, O, C: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    v = tl.load(X + r * C + c, c < C, other=0){conversion}
{_block(bodies[mode])}
    {store}
'''
        launch = ("output = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)\n"
                  "kernel[(x.shape[0],)](x, output, x.shape[1], "
                  "BLOCK=triton.next_power_of_2(x.shape[1]))")

    elif family == "softmax":
        raw_shape = [rows, cols]
        shapes, out_shape = [raw_shape], list(raw_shape)
        temperature = (0.5, 1.0, 2.0, 1.0, 1.0)[mode]
        mask = "(c < C) & (c <= r)" if mode == 3 else "c < C"
        finish = ("value = v - maximum - tl.log(denominator)" if mode == 4 else
                  "value = numerator / denominator")
        reference = ("torch.log_softmax(x.float(), -1)" if mode == 4 else
                     "torch.softmax(x.float().masked_fill(torch.arange(x.shape[1], "
                     "device=x.device)[None, :] > torch.arange(x.shape[0], "
                     "device=x.device)[:, None], -float('inf')), -1)"
                     if mode == 3 else f"torch.softmax(x.float() / {temperature}, -1)")
        derivative = ("gx = g - yf.exp() * g.sum(-1, keepdim=True)" if mode == 4 else
                      f"gx = yf * (g - (g * yf).sum(-1, keepdim=True)) / {temperature}")
        description = ("temperature_half", "stable_softmax", "temperature_double",
                       "causal_softmax", "log_softmax")[mode]
        source = f'''@triton.jit
def kernel(X, O, C: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    v = tl.load(X + r * C + c, c < C, other=0).to(tl.float32) / {temperature}
    v = tl.where({mask}, v, -float('inf'))
    maximum = tl.max(v, 0)
    numerator = tl.exp(v - maximum)
    denominator = tl.sum(numerator, 0)
    {finish}
    tl.store(O + r * C + c, value, c < C)
'''
        launch = ("output = torch.empty_like(x)\n"
                  "kernel[(x.shape[0],)](x, output, x.shape[1], "
                  "BLOCK=triton.next_power_of_2(x.shape[1]))")

    elif family == "normalization":
        raw_shape = [rows, cols]
        shapes, out_shape = [raw_shape], list(raw_shape)
        eps = 0.001
        bodies = (
            "mean = tl.sum(v, 0) / C\ncentered = tl.where(c < C, v - mean, 0)\n"
            f"inv = tl.rsqrt(tl.sum(centered * centered, 0) / C + {eps})\nvalue = centered * inv",
            f"inv = tl.rsqrt(tl.sum(v * v, 0) / C + {eps})\nvalue = v * inv",
            "mean = tl.sum(v, 0) / C\nvalue = (v - mean) * 1.5 + 0.25",
            f"inv = tl.rsqrt(tl.sum(v * v, 0) + {eps})\nvalue = v * inv",
            "mean = tl.sum(v, 0) / C\nvalue = v - mean",
        )
        reference = (
            "torch.nn.functional.layer_norm(x.float(), (x.shape[-1],), eps=0.001)",
            "x.float() / (x.float().square().mean(-1, keepdim=True) + 0.001).sqrt()",
            "(x.float() - x.float().mean(-1, keepdim=True)) * 1.5 + 0.25",
            "x.float() / (x.float().square().sum(-1, keepdim=True) + 0.001).sqrt()",
            "x.float() - x.float().mean(-1, keepdim=True)",
        )[mode]
        derivative = (
            "centered = xf - xf.mean(-1, keepdim=True)\n"
            "inv = (centered.square().mean(-1, keepdim=True) + 0.001).rsqrt()\n"
            "gx = inv * (g - g.mean(-1, keepdim=True) - centered * inv.square() * "
            "(g * centered).mean(-1, keepdim=True))",
            "inv = (xf.square().mean(-1, keepdim=True) + 0.001).rsqrt()\n"
            "gx = inv * (g - xf * inv.square() * (g * xf).mean(-1, keepdim=True))",
            "gx = (g - g.mean(-1, keepdim=True)) * 1.5",
            "inv = (xf.square().sum(-1, keepdim=True) + 0.001).rsqrt()\n"
            "gx = inv * (g - xf * inv.square() * (g * xf).sum(-1, keepdim=True))",
            "gx = g - g.mean(-1, keepdim=True)",
        )[mode]
        description = ("layer_norm", "rms_norm", "centered_affine", "l2_norm", "mean_center")[mode]
        source = f'''@triton.jit
def kernel(X, O, C: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    v = tl.load(X + r * C + c, c < C, other=0).to(tl.float32)
{_block(bodies[mode])}
    tl.store(O + r * C + c, value, c < C)
'''
        launch = ("output = torch.empty_like(x)\n"
                  "kernel[(x.shape[0],)](x, output, x.shape[1], "
                  "BLOCK=triton.next_power_of_2(x.shape[1]))")

    elif family == "matmul":
        m, k, width = ((3, 7, 5), (4, 16, 8), (5, 19, 9), (2, 33, 3))[fixture]
        raw_shape = [m * k * 2 + 5]
        shapes, out_shape, arguments = [[m, k], [k, width]], [m, width], "x, y"
        xs = (1, m) if mode == 2 else (k * 2, 2) if mode == 3 else (k, 1)
        yprep = (f"fixture_tensor(({width}, {k}), raw.dtype, raw.device).t()" if mode == 1 else
                 f"fixture_tensor(({k}, {width}), raw.dtype, raw.device)")
        make_args = (f"x = raw.as_strided(({m}, {k}), {xs}, 1)\n"
                     f"y = {yprep}\ny = y.requires_grad_(raw.requires_grad)\nreturn x, y")
        reference = ("torch.relu(x.float() @ y.float() + 0.25)" if mode == 4 else
                     "x.float() @ y.float()")
        derivative = ("g = g * ((xf @ y.float() + 0.25) > 0)\n" if mode == 4 else "")
        derivative += "gx = g @ y.float().t()"
        extra_derivative = "gy = xf.t() @ g"
        description = ("masked_tiled_dot", "transposed_rhs", "transposed_lhs", "strided_lhs",
                       "relu_epilogue")[mode]
        epilogue = "acc = tl.maximum(acc + 0.25, 0)" if mode == 4 else ""
        source = f'''@triton.jit
def kernel(X, Y, O, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
           XS0: tl.constexpr, XS1: tl.constexpr, YS0: tl.constexpr, YS1: tl.constexpr,
           BLOCK: tl.constexpr):
    rm = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rn = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    rk = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK, BLOCK), 0, tl.float32)
    for start in range(tl.cdiv(K, BLOCK)):
        kk = start * BLOCK + rk
        a = tl.load(X + rm[:, None] * XS0 + kk[None, :] * XS1,
                    (rm[:, None] < M) & (kk[None, :] < K), other=0)
        b = tl.load(Y + kk[:, None] * YS0 + rn[None, :] * YS1,
                    (kk[:, None] < K) & (rn[None, :] < N), other=0)
        acc += tl.dot(a, b, input_precision="ieee")
    {epilogue}
    tl.store(O + rm[:, None] * N + rn[None, :], acc,
             (rm[:, None] < M) & (rn[None, :] < N))
'''
        launch = ("output = torch.empty((x.shape[0], y.shape[1]), dtype=x.dtype, device=x.device)\n"
                  "kernel[(triton.cdiv(x.shape[0], 16), triton.cdiv(y.shape[1], 16))]"
                  "(x, y, output, x.shape[0], y.shape[1], x.shape[1], *x.stride(), "
                  "*y.stride(), BLOCK=16)")

    elif family == "multikernel_composition":
        kernels = ["first_kernel", "second_kernel"]
        first = ("v * 2 + 1", "v * v", "1 / (1 + tl.exp(-v))", "tl.maximum(v, 0)",
                 "tl.exp(v * 0.5)")[mode]
        second = ("v * v", "v * 2 + 1", "v * 3 - 1", "v * 4", "v + 0.75")[mode]
        reference = ("(x * 2 + 1).square()", "x.square() * 2 + 1", "torch.sigmoid(x) * 3 - 1",
                     "torch.relu(x) * 4", "torch.exp(x * 0.5) + 0.75")[mode]
        derivative = "gx = " + ("g * 4 * (2 * xf + 1)", "g * 4 * xf",
                                 "g * 3 * torch.sigmoid(xf) * (1 - torch.sigmoid(xf))",
                                 "g * 4 * (xf > 0)", "g * 0.5 * torch.exp(xf * 0.5)")[mode]
        description = ("affine_then_square", "square_then_affine", "sigmoid_then_affine",
                       "relu_then_scale", "exp_then_bias")[mode]
        source = ""
        conversion = "" if integer else ".to(tl.float32)"
        for name, value in zip(kernels, (first, second), strict=True):
            source += f'''@triton.jit
def {name}(X, O, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(X + offsets, offsets < N, other=0){conversion}
    value = {value}
    tl.store(O + offsets, value, offsets < N)

'''
        launch = ("temporary = torch.empty_like(x)\noutput = torch.empty_like(x)\n"
                  "first_kernel[(triton.cdiv(x.numel(), 32),)](x, temporary, x.numel(), BLOCK=32)\n"
                  "second_kernel[(triton.cdiv(x.numel(), 16),)]"
                  "(temporary, output, x.numel(), BLOCK=16)")
    else:
        raise ValueError(family)

    if control == "unsupported" and family in {"jit_helpers", "multikernel_composition"}:
        source += "\n@triton.jit\ndef declared_unexercised_helper(v):\n    return v + 1\n"
        kernels.append("declared_unexercised_helper")
    if control == "wrong_output":
        launch += "\noutput = output + 0.75"
    if control == "wrong_gradient":
        derivative += "\ngx = gx + 0.5 * g.mean().abs() + 0.25"
    forward_only = kind == "triton" and (fixture >= 2 or dtype.startswith("int"))
    gradients = [] if forward_only else list(range(len(shapes)))
    names = arguments.split(", ")
    save_names = ", ".join(names)
    unpack = "\n".join(f"{name} = saved[{i}]" for i, name in enumerate(names))
    return_grads = "gx.to(x.dtype)" + (", gy.to(y.dtype)" if len(names) == 2 else ",")
    specification = {
        "raw_shape": raw_shape, "input_shapes": shapes, "output_shape": out_shape,
        "dtype": dtype, "gradient_inputs": gradients, "kernels": kernels,
        "configurations": configs, "description": description,
        "mode": mode, "fixture": fixture,
    }
    prefix = f'''"""{family}: {description}; fixed generated CPU-interpreter fixture."""

import torch
import triton
import triton.language as tl

DTYPE = torch.{dtype}
RAW_SHAPE = {raw_shape!r}
OUT_SHAPE = {out_shape!r}


def fixture_tensor(shape, dtype, device):
    count = 1
    for dim in shape:
        count *= dim
    values = torch.arange(count, dtype=torch.float32, device=device)
    values = (values % 23 - 11) * 0.037 + values * 0.0013
    if not dtype.is_floating_point:
        values = torch.arange(count, device=device) % 13 - 6
    return values.to(dtype).reshape(shape)


def make_args(raw):
{_block(make_args)}


{source}

def run_kernel({arguments}):
{_block(launch)}
    return output


class ActualAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, {arguments}):
        output = run_kernel({arguments})
        ctx.save_for_backward({save_names}, output)
        return output

    @staticmethod
    def backward(ctx, grad):
        saved = ctx.saved_tensors
{_block(unpack, 8)}
        xf, yf, g = x.float(), saved[-1].float(), grad.float()
{_block(derivative, 8)}
{_block(extra_derivative, 8) if extra_derivative else ''}
        return {return_grads}


def implementation({arguments}):
    return {'run_kernel' if forward_only else 'ActualAutograd.apply'}({arguments})


def reference({arguments}):
    return ({reference}).to(x.dtype)


def inputs(context):
    raw = fixture_tensor(RAW_SHAPE, DTYPE, context["device"])
    if raw.is_floating_point():
        raw.requires_grad_()
    return {{"operation": make_args(raw)}}


def kernel_entrypoint(state, context):
    return {{"operation": context["operators"]["operation"](*state.batch["operation"])}}
'''
    if kind == "pytorch":
        prefix += '''

def dataset(context):
    return [fixture_tensor(RAW_SHAPE, DTYPE, "cpu") for _ in range(context["batch_size"])]


def transform(sample, context):
    return sample.to(context["device"])


def collate(samples, context):
    x = torch.stack(samples)
    target = torch.full((len(samples), *OUT_SHAPE), 0.15, device=x.device)
    return {"features": {"x": x}, "target": target}


class MixedModel(torch.nn.Module):
    def __init__(self, operation):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.9))
        self.output_weight = torch.nn.Parameter(torch.tensor(1.1))
        self.operation = operation

    def forward(self, x):
        raw = (x[0] * self.weight).to(DTYPE)
        result = self.operation(*make_args(raw))
        return (result.float().sin() * self.output_weight).unsqueeze(0)


def model(context):
    return MixedModel(context["operators"]["operation"]).to(context["device"])


def optimizer(model, context):
    return torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.2)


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
'''
    return prefix, specification
