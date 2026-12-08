"""Warn when the CPU adapter omits preprocessing used by real training."""

from Preflight_checker.preflight import check_source


SOURCE = '''
def prepare_batch(x, mean, std):
    return (x - mean) / std

class CandidateAdapter:
    def build_train_batch(self):
        return {"x": load_fixture()}

    def training_step(self, model, batch):
        return model(batch["x"])

def main():
    x = load_train_batch()
    x = prepare_batch(x, mean, std)
    train_step(x)
'''


def test_cpu_adapter_skipping_real_train_preprocess_warns_without_rejection():
    report = check_source(SOURCE)
    assert report["admitted"]
    assert any(w["code"] == "possible_cpu_adapter_skips_training_preprocess"
               and w["line"] == 9 for w in report.get("warnings", []))


def test_cpu_adapter_using_same_preprocess_does_not_warn():
    source = SOURCE.replace('return model(batch["x"])',
                            'return model(prepare_batch(batch["x"], mean, std))')
    assert not any(w["code"] == "possible_cpu_adapter_skips_training_preprocess"
                   for w in check_source(source).get("warnings", []))


def test_preprocess_unused_by_real_training_does_not_warn():
    source = SOURCE.replace('x = prepare_batch(x, mean, std)', 'x = x')
    assert not any(w["code"] == "possible_cpu_adapter_skips_training_preprocess"
                   for w in check_source(source).get("warnings", []))
