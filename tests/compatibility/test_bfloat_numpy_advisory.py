from preflight import check_source


def test_autocast_output_collected_then_converted_to_numpy_warns():
    source = '''
import torch
def predict(model, batches):
    outs = []
    for batch in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch)
        outs.append(out.detach().cpu())
    return torch.cat(outs).numpy()
'''
    report = check_source(source)
    assert report["admitted"] is True
    assert any(w["code"] == "possible_bfloat16_numpy" for w in report.get("warnings", []))


def test_explicit_float_conversion_and_unrelated_list_do_not_warn():
    for source in (
        '''import torch
def predict(model, batches):
    outs = []
    for batch in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch)
        outs.append(out.float().detach().cpu())
    return torch.cat(outs).numpy()
''',
        '''import torch
def predict(model, batches):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(batches)
    return torch.cat(labels).numpy()
''',
    ):
        assert not any(w["code"] == "possible_bfloat16_numpy" for w in check_source(source).get("warnings", []))
