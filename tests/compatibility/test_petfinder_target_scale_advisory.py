from preflight import check_source


def test_normalized_labels_and_original_range_clip_warn_before_execution():
    source = '''
import numpy as np
y_mean = float(train["Pawpularity"].mean() / 100.0)
y_std = float(train["Pawpularity"].std() / 100.0)
def evaluate(pred, target, y_mean, y_std):
    p = pred * y_std + y_mean
    t = target * y_std + y_mean
    p = np.clip(p, 1.0, 100.0)
    return np.sqrt(np.mean((p - t) ** 2))
'''
    report = check_source(source)
    assert report["admitted"] is True
    assert any(w["code"] == "possible_petfinder_target_scale_mismatch" for w in report.get("warnings", []))


def test_restored_scale_and_unscaled_labels_do_not_warn():
    variants = (
        '''import numpy as np
y_mean = float(train["Pawpularity"].mean() / 100.0)
y_std = float(train["Pawpularity"].std() / 100.0)
def evaluate(pred, y_mean, y_std):
    p = (pred * y_std + y_mean) * 100.0
    return np.clip(p, 1.0, 100.0)
''',
        '''import numpy as np
y_mean = float(train["Pawpularity"].mean())
y_std = float(train["Pawpularity"].std())
def evaluate(pred, y_mean, y_std):
    p = pred * y_std + y_mean
    return np.clip(p, 1.0, 100.0)
''',
    )
    for source in variants:
        report = check_source(source)
        assert not any(w["code"] == "possible_petfinder_target_scale_mismatch" for w in report.get("warnings", []))
