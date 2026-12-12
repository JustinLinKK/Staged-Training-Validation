import json
import os

import pandas as pd
import pytest
from sklearn import model_selection

from model_preflight.execution.bounded_preparation import bounded_preparation
from model_preflight.execution.startup_pipeline import StartupFailure, pipeline_context
from model_preflight.execution.startup_reductions import (
    _reduced,
    model_dimensions,
    startup_reductions,
)


def context(**declaration):
    return {'bounded_startup': True, 'parameters': {'bounded_startup': declaration}}


def test_csv_sampling_happens_at_reader_boundary_and_is_reused(tmp_path, monkeypatch):
    source = tmp_path / 'train.csv'
    source.write_text('x,y\n1,2\n3,4\n5,6\n7,8\n')
    calls = []
    original = pd.read_csv

    def read(*args, **kwargs):
        calls.append(kwargs.copy())
        return original(*args, **kwargs)

    monkeypatch.setattr(pd, 'read_csv', read)
    evidence = {}
    with bounded_preparation(context(training_records=1, validation_records=1), evidence):
        selected = pd.read_csv(source)
        selected.iloc[0, 0] = -1
        reused = pd.read_csv(source)
    assert len(calls) == 1
    assert calls[0]['chunksize'] == 1
    assert reused['x'].tolist() == [1, 3]
    assert evidence['sample']['reads'][0]['row_indices'] == [0, 1]
    assert evidence['sample']['reads'][0]['selection_before_transform'] is True
    assert evidence['sample']['reads'][1]['reused_preparation'] is True


def test_smallest_binary_sample_keeps_both_classes_in_each_split(tmp_path):
    source = tmp_path / 'train_labels.csv'
    source.write_text('id,target\na,0\nb,0\nc,0\nd,1\ne,1\nf,1\n')
    evidence = {}
    declaration = context(training_records=2, validation_records=2,
                          class_column='target', records_per_class=2,
                          minimum_reasons=['Binary fit and ROC-AUC each require two classes.'])
    with bounded_preparation(declaration, evidence):
        selected = pd.read_csv(source)
        train, validation = model_selection.train_test_split(selected, random_state=42)
    assert selected['id'].tolist() == ['a', 'b', 'd', 'e']
    assert train['target'].nunique() == validation['target'].nunique() == 2
    assert evidence['sample']['reads'][0]['metadata_rows_scanned'] == 5
    assert evidence['sample']['reads'][0]['row_indices'] == [0, 1, 3, 4]


@pytest.mark.parametrize('quantiles,minimum', [(3, 2), (2, 5)])
def test_quantile_metadata_expands_before_transform_to_first_valid_prefix(
        tmp_path, quantiles, minimum):
    source = tmp_path / 'train.csv'
    source.write_text('Pawpularity\n' + '\n'.join(map(str, range(30))) + '\n')
    evidence = {}
    declaration = context(training_records=1, validation_records=1,
                          quantile_stratification={'column': 'Pawpularity', 'q': quantiles,
                                                   'minimum_per_bin': minimum})
    with bounded_preparation(declaration, evidence):
        selected = pd.read_csv(source)
        bins = pd.qcut(selected['Pawpularity'], q=quantiles, labels=False)
        train, validation = model_selection.train_test_split(
            selected, stratify=bins, random_state=4)
    assert len(selected) == quantiles * minimum
    assert len(train) == len(validation) == quantiles
    assert evidence['sample']['reads'][0]['metadata_rows_scanned'] == quantiles * minimum
    counts = evidence['sample']['quantile_stratification']['observed_bin_counts']
    assert min(counts.values()) >= minimum


def test_grouped_document_sample_satisfies_both_sides_of_first_fold(tmp_path):
    source = tmp_path / 'train.csv'
    source.write_text('question_title,question_body\na,a\na,a\nb,b\nc,c\nd,d\ne,e\nf,f\ng,g\n')
    evidence = {}
    declaration = context(training_records=3, validation_records=2,
                          group_columns=['question_title', 'question_body'])
    with bounded_preparation(declaration, evidence):
        selected = pd.read_csv(source)
        groups = selected['question_title'] + '\n' + selected['question_body']
        splits = list(model_selection.GroupKFold(n_splits=5).split(selected, groups=groups))
    assert len(selected) == 6
    assert len(splits) == 1
    assert len(splits[0][0]) == len(splits[0][1]) == 3
    assert evidence['sample']['reads'][0]['row_indices'] == [0, 2, 3, 4, 5, 6]


def test_stratified_shuffle_split_couples_holdout_to_observed_quantile_minimum(tmp_path):
    source = tmp_path / 'train.csv'
    source.write_text('Pawpularity\n' + '\n'.join(map(str, range(100))) + '\n')
    evidence = {}
    declaration = context(training_records=1, validation_records=1,
                          quantile_stratification={'column': 'Pawpularity', 'q': 20,
                                                   'minimum_per_bin': 2})
    with bounded_preparation(declaration, evidence):
        selected = pd.read_csv(source)
        bins = pd.qcut(selected['Pawpularity'], q=20, labels=False)
        splitter = model_selection.StratifiedShuffleSplit(
            n_splits=5, test_size=0.15, random_state=4)
        splits = list(splitter.split(selected, bins))
    assert len(selected) == 40
    assert len(splits) == 1
    train, validation = splits[0]
    assert len(train) == len(validation) == 20
    assert bins.iloc[train].nunique() == bins.iloc[validation].nunique() == 20
    assert splitter.test_size == 0.15
    controls = evidence['sample']['split_controls'][0]
    assert controls['original_test_size'] == 0.15
    assert controls['tested_test_size'] == 20


@pytest.mark.parametrize('settings', [
    {'test_size': 0}, {'test_size': -1}, {'test_size': 1.0}, {'test_size': 'bad'},
    {'test_size': 0.7, 'train_size': 0.7},
])
def test_stratified_shuffle_split_preserves_invalid_original_controls(tmp_path, settings):
    source = tmp_path / 'train.csv'
    source.write_text('Pawpularity\n1\n2\n3\n4\n5\n6\n')
    declaration = context(training_records=1, validation_records=1,
                          quantile_stratification={'column': 'Pawpularity', 'q': 3,
                                                   'minimum_per_bin': 2})
    with bounded_preparation(declaration, {}):
        selected = pd.read_csv(source)
        bins = pd.qcut(selected['Pawpularity'], q=3, labels=False)
        with pytest.raises(ValueError):
            next(model_selection.StratifiedShuffleSplit(**settings).split(selected, bins))


def test_loader_batch_reduction_keeps_drop_last_scheduler_length_positive():
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    submission = {'kind': 'pytorch', 'dependencies': [], 'settings': {'parameters': {}}}
    current = {'bounded_startup': True, 'batch_size': 2, 'settings': submission['settings']}
    evidence = {}
    with startup_reductions(submission, current, evidence):
        loader = DataLoader(TensorDataset(torch.ones(2, 1)), batch_size=64, drop_last=True)
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=4 * len(loader))
        optimizer.step()
        scheduler.step()
    assert loader.batch_size == 2 and loader.drop_last is True
    assert len(loader) == 1 and scheduler.T_max == 4
    controls = evidence['configuration']['constructor_reductions'][0]
    assert controls['original']['batch_size'] == 64
    assert controls['tested']['batch_size'] == 2


@pytest.mark.parametrize('batch_size', [0, -1, 1.5, 'bad', True])
def test_loader_reduction_preserves_invalid_batch_sizes(batch_size):
    from torch.utils.data import DataLoader

    submission = {'kind': 'pytorch', 'dependencies': [], 'settings': {'parameters': {}}}
    current = {'bounded_startup': True, 'batch_size': 1, 'settings': submission['settings']}
    with startup_reductions(submission, current, {}), pytest.raises(ValueError):
        DataLoader([1, 2], batch_size=batch_size)


def test_loader_reduction_preserves_custom_batch_sampler_and_invalid_scheduler():
    import torch
    from torch.utils.data import DataLoader

    submission = {'kind': 'pytorch', 'dependencies': [], 'settings': {'parameters': {}}}
    current = {'bounded_startup': True, 'batch_size': 2, 'settings': submission['settings']}
    with startup_reductions(submission, current, {}):
        loader = DataLoader([1, 2], batch_sampler=[[0, 1]])
        assert loader.batch_sampler == [[0, 1]]
        with pytest.raises(ValueError, match='mutually exclusive'):
            DataLoader([1, 2], batch_size=64, batch_sampler=[[0, 1]])
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.1)
        with pytest.raises(ValueError, match='total_steps'):
            torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.1, total_steps=0)


def test_unmet_sampling_minimum_at_record_limit_is_explicitly_inconclusive(tmp_path):
    source = tmp_path / 'train.csv'
    source.write_text('Pawpularity\n1\n2\n3\n4\n5\n')
    evidence = {}
    declaration = context(training_records=1, validation_records=1, maximum_metadata_records=3,
                          quantile_stratification={'column': 'Pawpularity', 'q': 3,
                                                   'minimum_per_bin': 2})
    with (pytest.raises(StartupFailure, match='record limit') as error,
          bounded_preparation(declaration, evidence)):
        pd.read_csv(source)
    assert error.value.status == 'INCONCLUSIVE'
    assert evidence['sample']['incomplete_read']['validity'] == 'MINIMUM_NOT_REACHED'


def test_unexposed_model_selection_does_not_run_preparation():
    declaration = context(unsupported_reason='cross-validation is not exposed')
    with (pytest.raises(StartupFailure, match='cross-validation') as error,
          bounded_preparation(declaration, {})):
        pytest.fail('unsupported preparation was entered')
    assert error.value.status == 'INCONCLUSIVE'


def test_startup_context_defaults_to_one_record_and_one_update():
    submission = {'settings': {'parameters': {}, 'seed': 42, 'device': 'cuda',
                               'train_batch_size': 64, 'cpu_batch_size': 32,
                               'train_accumulation_steps': 4, 'cpu_accumulation_steps': 3,
                               'precision': 'bf16'}, 'resources': [], 'paths': {}}
    result = pipeline_context(submission, cpu_startup=True)
    assert result['batch_size'] == result['accumulation_steps'] == 1
    assert result['device'] == 'cpu'
    assert result['bounded_startup'] is True
    assert result['reduced_workload'] is True
    unreduced = pipeline_context(submission, cpu_startup=True, reduced_workload=False)
    assert unreduced['batch_size'] == 32
    assert unreduced['accumulation_steps'] == 1
    assert unreduced['bounded_startup'] is True
    assert unreduced['reduced_workload'] is False
    training = pipeline_context(submission, cpu_startup=False)
    assert training['batch_size'] == 64
    assert training['accumulation_steps'] == 4


def test_reduction_switch_preserves_original_sampler_and_constructor_controls(tmp_path):
    from sklearn.ensemble import RandomForestRegressor

    path = tmp_path / 'data.csv'
    path.write_text('x\n1\n2\n3\n')
    current = context(training_records=1, validation_records=1)
    current['reduced_workload'] = False
    submission = {'kind': 'cpu', 'dependencies': [],
                  'settings': {'parameters': {'n_estimators': 7}}}
    current['settings'] = submission['settings']
    evidence = {}
    with startup_reductions(submission, current, evidence), bounded_preparation(current, evidence):
        model = RandomForestRegressor(n_estimators=7)
        frame = pd.read_csv(path)
    assert model.n_estimators == 7
    assert len(frame) == 3
    assert not evidence


def test_estimator_reduction_uses_original_constructor_before_allocation():
    from sklearn.ensemble import RandomForestRegressor

    submission = {'kind': 'cpu', 'dependencies': [], 'settings': {'parameters': {}}}
    current = {'bounded_startup': True, 'settings': submission['settings']}
    evidence = {}
    with startup_reductions(submission, current, evidence):
        model = RandomForestRegressor(n_estimators=1000, max_depth=20, n_jobs=-1)
        invalid = RandomForestRegressor(n_jobs=0)
    assert type(model) is RandomForestRegressor
    assert model.n_estimators == 1
    assert model.max_depth == 2
    assert model.n_jobs == 1
    assert invalid.n_jobs == 0
    assert RandomForestRegressor(n_estimators=1000).n_estimators == 1000
    changes = evidence['configuration']['constructor_reductions'][0]
    assert changes['original']['n_estimators'] == 1000
    assert changes['tested']['n_estimators'] == 1


@pytest.mark.parametrize('name,value', [
    ('n_jobs', 0), ('n_jobs', 'bad'), ('n_jobs', True), ('max_depth', 2.5),
    ('n_estimators', '3'), ('n_estimators', False), ('max_iter', -1), ('n_neighbors', 0),
])
def test_reduction_preserves_invalid_or_constructor_specific_controls(name, value):
    assert _reduced(name, value) is value


def test_optional_pretraining_is_reduced_before_original_hub_constructor(monkeypatch):
    import torch.hub

    calls = []

    def load(repo, model, **kwargs):
        calls.append((repo, model, kwargs))
        return 'original architecture'

    monkeypatch.setattr(torch.hub, 'load', load)
    submission = {'kind': 'pytorch', 'dependencies': [], 'settings': {'parameters': {}}}
    current = {'bounded_startup': True, 'settings': submission['settings']}
    evidence = {}
    with startup_reductions(submission, current, evidence):
        assert torch.hub.load('original/repo', 'original_model', pretrained=True) == (
            'original architecture')
    assert calls == [('original/repo', 'original_model', {'pretrained': False})]
    assert torch.hub.load is load
    changes = evidence['configuration']['constructor_reductions'][0]
    assert changes['original'] == {'pretrained': True}
    assert changes['tested'] == {'pretrained': False}


@pytest.mark.parametrize('selection', ['valid', 'wrong_enum', 'invalid_string'])
def test_weight_reduction_keeps_original_constructor_validation(monkeypatch, selection):
    import sys
    from enum import Enum
    from types import ModuleType

    class Weights(Enum):
        DEFAULT = 1

    class OtherWeights(Enum):
        DEFAULT = 1

    def builder(*, weights=None):
        if weights is not None and not isinstance(weights, Weights):
            raise TypeError('invalid weights for original architecture')
        return weights

    module = ModuleType('torchvision.models')
    module.builder = builder
    module.get_model_weights = lambda function: Weights
    monkeypatch.setitem(sys.modules, module.__name__, module)
    supplied = {'valid': Weights.DEFAULT, 'wrong_enum': OtherWeights.DEFAULT,
                'invalid_string': 'bad'}[selection]
    submission = {'kind': 'pytorch', 'dependencies': [{'name': 'torchvision'}],
                  'settings': {'parameters': {}}}
    current = {'bounded_startup': True, 'settings': submission['settings']}
    with startup_reductions(submission, current, {}):
        if selection == 'valid':
            assert module.builder(weights=supplied) is None
        else:
            with pytest.raises(TypeError, match='invalid weights'):
                module.builder(weights=supplied)


@pytest.mark.parametrize('declared,configured', [(None, None), (4, 4.0), (1, True)])
def test_feature_width_coupling_does_not_repair_invalid_configuration(declared, configured):
    from types import SimpleNamespace

    import torch

    state = SimpleNamespace(
        batch={'features': {'question_features': torch.ones(1, 2)}}, evidence={},
        submission={'code_files': [],
                    'inputs': {'features': {'question_features': {'shape': ['batch', declared]}}}})
    current = {'bounded_startup': True, 'parameters': {'q_dim': configured}, 'settings': {}}
    with model_dimensions(state, current):
        assert current['parameters']['q_dim'] is configured


@pytest.mark.parametrize('original_width,tested_width', [(4, 2), (3, 3), (4.0, None)])
def test_sampled_dimensions_preserve_original_constructor_mismatches(
        tmp_path, monkeypatch, original_width, tested_width):
    import importlib.util
    import sys
    from types import SimpleNamespace

    import torch

    source = tmp_path / 'dimension_candidate.py'
    source.write_text('import torch\n'
                      'class Regressor(torch.nn.Module):\n'
                      '    def __init__(self, q_dim=4):\n'
                      '        super().__init__()\n'
                      '        self.layer = torch.nn.Linear(q_dim, 1)\n'
                      '    def forward(self, value):\n'
                      '        return self.layer(value)\n'
                      'def model(width):\n'
                      '    return Regressor(q_dim=width)\n')
    spec = importlib.util.spec_from_file_location('dimension_candidate', source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    features = torch.ones(1, 2)
    state = SimpleNamespace(
        batch={'features': {'question_features': features}}, evidence={},
        submission={'code_files': [{'path': str(source)}],
                    'inputs': {'features': {'question_features': {'shape': ['batch', 4]}}}})
    current = {'bounded_startup': True, 'parameters': {}, 'settings': {}}
    with model_dimensions(state, current):
        if tested_width is None:
            with pytest.raises(TypeError):
                module.model(original_width)
            return
        model = module.model(original_width)
    assert model.layer.in_features == tested_width
    if original_width == 4:
        assert model(features).shape == (1, 1)
    else:
        with pytest.raises(RuntimeError, match='shapes cannot be multiplied'):
            model(features)


def test_successor_corpus_preserves_the_selected_250_and_bounds_preparation():
    from pathlib import Path

    if os.environ.get('MODEL_PREFLIGHT_LOCAL_ARCHIVE_TESTS') != '1':
        pytest.skip('private archived corpus requires MODEL_PREFLIGHT_LOCAL_ARCHIVE_TESTS=1')
    records = Path('/home/justin/MLEvolve/records')
    original = (records / '2026-12-11_preflight_bounded_startup'
                / 'selected250_original_contracts_v1.json')
    successor = records / '2026-12-11_preflight_bounded_startup/selected250_bounded_v2.json'
    if not original.exists() or not successor.exists():
        pytest.skip('local archived corpus is unavailable')
    previous = json.loads(original.read_text())
    current = json.loads(successor.read_text())
    assert [item['node'] for item in current] == [item['node'] for item in previous]
    assert len(current) == len({item['node'] for item in current}) == 250
    for item in current:
        pipeline = Path(item['manifest']).with_name('pipeline.py').read_text()
        assert "'_prepared_' + context.get('mode'" not in pipeline
        assert "'_prepared_'+context.get('mode'" not in pipeline
        assert item['sample_requirements']['initial_records'] == 1
