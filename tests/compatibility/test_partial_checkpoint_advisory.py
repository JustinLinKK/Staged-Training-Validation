from preflight import check_source


def test_shape_filtered_checkpoint_copy_is_advisory():
    source = '''
def load(clean, model):
    state = model.state_dict()
    for k, v in clean.items():
        if k in state and v.shape == state[k].shape:
            state[k].copy_(v)
    model.load_state_dict(state)
'''
    report = check_source(source)
    assert report['admitted']
    assert any(w['code'] == 'possible_silent_checkpoint_shape_skip' for w in report['warnings'])


def test_unconditional_copy_is_not_flagged():
    report = check_source('''\ndef load(clean, state):\n    for k, v in clean.items():\n        state[k].copy_(v)\n''')
    assert not any(w['code'] == 'possible_silent_checkpoint_shape_skip' for w in report.get('warnings', []))


def test_compound_shape_guard():
    source = '''
for k, v in clean.items():
    if k in model_sd and v.shape == model_sd[k].shape:
        model_sd[k].copy_(v)
        loaded += 1
'''
    report = check_source(source)
    assert any(w['code'] == 'possible_silent_checkpoint_shape_skip' for w in report.get('warnings', []))
