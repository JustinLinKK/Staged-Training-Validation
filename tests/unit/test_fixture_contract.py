from dataclasses import replace
from pathlib import Path

import pytest

from model_preflight.checks.source.fixtures import FixtureMetadata, FixtureUnavailable
from model_preflight.engine.runner import PreflightRunner
from model_preflight.manifest import load_manifest

SOURCE = '''
import os
import pandas as pd
import torch
from pathlib import Path
class CandidateAdapter:
    def build_model(self, context):
        root = os.environ.get("MLEVOLVE_INPUT_DIR", "./input")
        table = pd.read_csv(os.path.join(root, "sample.csv"))
        self.targets = table.columns[1:].tolist()
        return torch.nn.Linear(4, len(self.targets))
    def build_train_batch(self, scenario, device):
        return torch.zeros(scenario["batch_size"], 4)
    def training_step(self, model, batch, context):
        return model(batch)
'''


def analyze_fixture(source, root):
    import ast

    from model_preflight.checks.source.shapes import analyze_shapes

    return analyze_shapes(ast.parse(source), 'CandidateAdapter', {'batch_size': 2},
                          {'task': {'fixture_root': str(root)} if root is not None else {}})


@pytest.mark.parametrize('source', [
    SOURCE,
    SOURCE.replace('os.environ.get("MLEVOLVE_INPUT_DIR", "./input")',
                   'os.environ["MLEVOLVE_INPUT_DIR"]'),
    SOURCE.replace('os.path.join(root, "sample.csv")', 'Path(root) / "sample.csv"'),
])
def test_declared_csv_columns_resolve_forward_shapes_without_importing_pandas(tmp_path, source):
    (tmp_path / 'sample.csv').write_text('id,a,b\n1,0,1\n')
    assert analyze_fixture(source, tmp_path)['output_shape'] == [2, 2]
    assert analyze_fixture(source, None)['status'] == 'UNKNOWN'
    broken = source.replace('torch.nn.Linear(4, len(self.targets))',
                            'torch.nn.Linear(len(self.targets), 1)')
    assert analyze_fixture(broken, tmp_path)['status'] == 'FAIL'


@pytest.mark.parametrize('source', [
    SOURCE.replace('torch.nn.Linear(4, len(self.targets))', 'torch.nn.Linear(table.shape[0], 1)'),
    SOURCE.replace('pd.read_csv(os.path.join(root, "sample.csv"))',
                   'pd.read_csv(os.path.join(root, "sample.csv"), sep=";")'),
    SOURCE.replace('class CandidateAdapter:',
                   'os.environ["MLEVOLVE_INPUT_DIR"] = "/different"\nclass CandidateAdapter:'),
    SOURCE.replace('len(self.targets)', 'table["a"].max()'),
])
def test_csv_values_options_and_environment_mutations_remain_unknown(tmp_path, source):
    (tmp_path / 'sample.csv').write_text('id,a,b\n1,0,1\n')
    assert analyze_fixture(source, tmp_path)['status'] == 'UNKNOWN'


def test_csv_metadata_reads_declared_header_without_values(tmp_path):
    (tmp_path / 'train.csv').write_text('id,"target,one",target_two\n1,2,3\n')
    metadata = FixtureMetadata(str(tmp_path))
    filename = str(tmp_path / 'train.csv')
    assert metadata.read_csv([filename], {}).columns.names == ('id', 'target,one', 'target_two')
    assert metadata.read_csv([filename], {'usecols': ['target_two', 'id']}).columns.names == (
        'id', 'target_two')


@pytest.mark.parametrize('header', ['a,a\n', ',a\n', '"unfinished\n', 'x' * 65537])
def test_ambiguous_csv_headers_remain_unknown(tmp_path, header):
    (tmp_path / 'train.csv').write_text(header)
    with pytest.raises(FixtureUnavailable):
        FixtureMetadata(str(tmp_path)).read_csv([str(tmp_path / 'train.csv')], {})


def test_metadata_cannot_read_host_or_symlink_paths(tmp_path):
    root = tmp_path / 'fixtures'
    root.mkdir()
    (tmp_path / 'outside.csv').write_text('x,y\n')
    (root / 'link.csv').symlink_to(tmp_path / 'outside.csv')
    for path in ['../outside.csv', str(tmp_path / 'outside.csv'), str(root / 'link.csv')]:
        with pytest.raises(FixtureUnavailable):
            FixtureMetadata(str(root)).read_csv([path], {})
    with pytest.raises(FixtureUnavailable):
        FixtureMetadata(None).read_csv([str(tmp_path / 'outside.csv')], {})


def test_fixture_cache_tracks_contents_and_rejects_unhashed_symlinks(tmp_path):
    manifest = load_manifest(Path(__file__).parents[1] / 'fixtures/valid.yaml')
    fixture = tmp_path / 'fixtures'
    fixture.mkdir()
    manifest = replace(manifest, task=replace(manifest.task, fixture_root=fixture))
    (fixture / 'train.csv').write_text('x,y\n1,2\n')
    first = PreflightRunner(manifest, only={"static_source"}, use_cache=True).fixture_hash
    (fixture / 'train.csv').write_text('x,y,z\n1,2,3\n')
    assert PreflightRunner(manifest, only={"static_source"}, use_cache=True).fixture_hash != first
    assert PreflightRunner(manifest, only={"static_source"}, use_cache=False).fixture_hash is None
    (fixture / 'linked.csv').symlink_to(fixture / 'train.csv')
    assert PreflightRunner(manifest, only={"static_source"}, use_cache=True).use_cache is False


def test_worker_binds_declared_fixture_without_host_environment_or_cuda(tmp_path, monkeypatch):
    from model_preflight.execution.subprocess_runner import SubprocessRunner
    from model_preflight.execution.worker_protocol import WorkerRequest

    manifest = load_manifest(Path(__file__).parents[1] / 'fixtures/valid.yaml')
    code = (manifest.candidate.root / 'preflight_adapter.py').read_text()
    code = code.replace('return nn.Linear(4, 2)', '''import os
        assert os.environ['MLEVOLVE_INPUT_DIR'] == context['fixture_root']
        assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
        assert not torch.cuda.is_initialized()
        return nn.Linear(4, 2)''')
    (tmp_path / 'preflight_adapter.py').write_text(code)
    manifest = replace(manifest,
                       candidate=replace(manifest.candidate, root=tmp_path),
                       task=replace(manifest.task, fixture_root=tmp_path))
    monkeypatch.setenv('MLEVOLVE_INPUT_DIR', '/unrelated/input')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    result = SubprocessRunner(manifest.execution).run(
        WorkerRequest('construction', manifest.to_dict(), manifest.scenarios.cpu_scenarios()[0]),
        30,
    )
    assert result.status.value == 'PASS', result.to_dict()
    import os
    assert os.environ['MLEVOLVE_INPUT_DIR'] == '/unrelated/input'
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '0'


@pytest.mark.parametrize('expression', [
    'table.columns + ["c"]', 'table.columns.append("c")', 'bool(table.columns)',
    'table[("id", "a")]',
])
def test_csv_index_semantics_are_not_python_list_semantics(tmp_path, expression):
    (tmp_path / 'sample.csv').write_text('id,a,b\n1,0,1\n')
    source = SOURCE.replace('self.targets = table.columns[1:].tolist()',
                            f'self.targets = {expression}')
    assert analyze_fixture(source, tmp_path)['status'] == 'UNKNOWN'


def test_relative_reads_and_mutated_filesystem_observations_remain_unknown(tmp_path):
    (tmp_path / 'sample.csv').write_text('id,a,b\n1,0,1\n')
    relative = SOURCE.replace('os.path.join(root, "sample.csv")', '"sample.csv"')
    assert analyze_fixture(relative, tmp_path)['status'] == 'UNKNOWN'
    changed = SOURCE.replace('table = pd.read_csv', '''os.makedirs(root, exist_ok=True)
        exists = os.path.isdir(root)
        table = pd.read_csv''')
    assert analyze_fixture(changed, tmp_path)['status'] == 'UNKNOWN'


@pytest.mark.parametrize('setup', [
    'os.environ["PYTHONHASHSEED"] = "2026"',
    'os.environ.setdefault("OMP_NUM_THREADS", "4")',
    'os.environ.pop("UNRELATED_SETTING", None)',
    'os.environ.setdefault("MLEVOLVE_INPUT_DIR", "./input")',
])
def test_unrelated_environment_changes_preserve_declared_input_root(tmp_path, setup):
    (tmp_path / 'sample.csv').write_text('id,a,b\n1,0,1\n')
    source = SOURCE.replace('class CandidateAdapter:', setup + '\nclass CandidateAdapter:')
    assert analyze_fixture(source, tmp_path)['output_shape'] == [2, 2]
    broken = source.replace('torch.nn.Linear(4, len(self.targets))',
                            'torch.nn.Linear(len(self.targets), 1)')
    assert analyze_fixture(broken, tmp_path)['status'] == 'FAIL'


@pytest.mark.parametrize('setup', [
    'os.environ["MLEVOLVE_INPUT_DIR"] = "/different"',
    'os.environ.pop("MLEVOLVE_INPUT_DIR", None)',
    'os.environ.pop("MLEVOLVE_INPUT_DIR", None)\n'
    'os.environ.setdefault("MLEVOLVE_INPUT_DIR", "./input")',
    'os.environ["UNRELATED_SETTING"] = 123',
    'os.environ["INVALID=KEY"] = "value"',
    'os.environ.setdefault("UNRELATED_SETTING", 123)',
    'os.environ.setdefault("UNRELATED_SETTING")',
    'os.environ.pop("UNRELATED_SETTING")',
])
def test_environment_mutation_uncertainties_remain_unknown(tmp_path, setup):
    (tmp_path / 'sample.csv').write_text('id,a,b\n1,0,1\n')
    source = SOURCE.replace('class CandidateAdapter:', setup + '\nclass CandidateAdapter:')
    assert analyze_fixture(source, tmp_path)['status'] == 'UNKNOWN'
