from preflight import check_source


def test_shallow_best_checkpoint_warns_without_blocking():
    source = '''
def train(model):
    best_model_state = model.state_dict().copy()
    optimizer.step()
    model.load_state_dict(best_model_state)
'''
    report = check_source(source)
    assert report["admitted"] is True
    assert any(w["code"] == "possible_shallow_state_checkpoint" for w in report.get("warnings", []))


def test_deep_copy_and_unrestored_copy_do_not_warn():
    for source in (
        'import copy\ndef train(model):\n    best = copy.deepcopy(model.state_dict())\n    model.load_state_dict(best)',
        'def train(model):\n    metrics = model.state_dict().copy()\n    print(metrics)',
    ):
        assert not any(w["code"] == "possible_shallow_state_checkpoint" for w in check_source(source).get("warnings", []))
