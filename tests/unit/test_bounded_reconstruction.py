import importlib.util
import os
from pathlib import Path

import pytest


def generator():
    if os.environ.get('MODEL_PREFLIGHT_LOCAL_ARCHIVE_TESTS') != '1':
        pytest.skip('private archive generator requires MODEL_PREFLIGHT_LOCAL_ARCHIVE_TESTS=1')
    path = (Path(__file__).parents[3] / 'records/2026-12-11_preflight_bounded_startup'
            / 'prepare_selected111.py')
    if not path.is_file():
        pytest.skip(f'private archived reconstruction generator is unavailable: {path}')
    spec = importlib.util.spec_from_file_location('bounded_reconstruction', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_literal_vectorizer_kwargs_and_group_split_have_minimal_document_contract():
    source = """
word_params = dict(min_df=2, max_df=0.995)
char_params = dict(min_df=3)
word = TfidfVectorizer(**word_params)
char = TfidfVectorizer(**char_params)
groups = train['question_title'] + '\\n' + train['question_body']
splitter = GroupKFold(n_splits=5)
"""
    declaration = generator().sample_requirements({'preparation.py': source},
                                                  'google-quest-challenge')
    assert declaration['training_records'] == 3
    assert declaration['group_columns'] == ['question_title', 'question_body']


def test_bounded_search_uses_first_original_setting_without_inner_fit():
    source = """
def _prepare(context):
    inputs = [1, 2, 3]
    inner_tr, inner_va = train_test_split(inputs)
    candidates = [0.5, 2.0, 8.0]
    best_alpha = candidates[0]
    for alpha in candidates:
        model = Ridge(alpha=alpha)
        model.fit(inner_tr)
        score = model.predict(inner_va)
        best_alpha = alpha
    prepared = {'inputs': inputs, 'best_alpha': best_alpha, 'model': model, 'score': score}
    return prepared

def model(context):
    return Ridge(alpha=_prepare(context)['best_alpha'])
"""
    transformed, controls = generator().bounded_search_source('pipeline.py', source)
    constructed = []

    def ridge(**parameters):
        constructed.append(parameters)
        return parameters

    def forbidden(*args):
        raise AssertionError('inner split must not execute')

    namespace = {'Ridge': ridge, 'train_test_split': forbidden}
    exec(transformed, namespace)
    assert namespace['_prepare']({})['best_alpha'] == 0.5
    assert not constructed
    assert namespace['model']({}) == {'alpha': 0.5}
    assert controls[0]['original_candidates'] == [0.5, 2.0, 8.0]
    assert controls[0]['search_execution'] == 'NOT_RUN'
    assert 'model.fit(inner_tr)' in source


def test_only_reconstruction_assertion_tree_is_omitted():
    source = """
def _prepare(context):
    for name, value in context['parameters'].items():
        if name == 'ordinal_levels':
            assert context[name] == value
        else:
            assert context[name] == value, name
    return context
"""
    transformed, changes = generator().bounded_source('pipeline.py', source)
    assert "for name, value in context['parameters'].items()" not in transformed
    assert any('equality assertions' in change for change in changes)
    invalid = source.replace('assert context[name] == value, name',
                             "raise ValueError('candidate validation')")
    preserved, _ = generator().bounded_source('pipeline.py', invalid)
    assert "raise ValueError('candidate validation')" in preserved


def test_sampled_resource_roots_preserve_availability_and_actual_directory_reads(tmp_path):
    root = tmp_path / 'train'
    root.mkdir()
    fixed = root / 'record.npy'
    fixed.write_bytes(b'record')
    resources = [
        {'name': 'arrays', 'path': str(root), 'kind': 'dataset', 'required': True,
         'startup_read': True},
        {'name': 'arbitrary_historical_record', 'path': str(fixed), 'kind': 'dataset',
         'required': True, 'startup_read': True},
        {'name': 'labels', 'path': str(tmp_path / 'train.csv'), 'kind': 'dataset',
         'required': True, 'startup_read': True},
    ]
    changes = generator().sampled_resource_reads(resources, ['arrays'])
    assert len(changes) == 1
    assert resources[1]['startup_read'] is False
    assert resources[1]['required'] is True and resources[1]['path'] == str(fixed)
    assert resources[0]['startup_read'] is resources[2]['startup_read'] is True
    assert changes[0]['sampled_roots'] == ['arrays']
    assert generator().sampled_resource_reads(resources, []) == []


@pytest.mark.parametrize('override', [
    {'required': False}, {'startup_read': False}, {'kind': 'metadata'},
])
def test_sampled_resource_root_must_be_required_and_observed(tmp_path, override):
    resource = {'name': 'arrays', 'path': str(tmp_path), 'kind': 'dataset',
                'required': True, 'startup_read': True, **override}
    with pytest.raises(ValueError, match='required observed directory'):
        generator().sampled_resource_reads([resource], ['arrays'])


@pytest.mark.parametrize('entrypoint', ['def main():', 'if __name__ == "__main__":'])
def test_reconstructed_scheduler_divisor_requires_original_loader_proof(entrypoint):
    original = '''
def main():
    BS = 64
    train_loader = DataLoader(train_ds, batch_size=BS, drop_last=True)
    steps_per_epoch = len(train_loader)
    scheduler = OneCycleLR(optimizer, total_steps=3 * steps_per_epoch)
'''
    original = original.replace('def main():', entrypoint)
    pipeline = '''
def optimizer(model, context):
    steps_per_epoch = len(_prepare(context).train_ids) // 64
    return steps_per_epoch
'''
    helper = generator()
    tested, controls = helper.bounded_scheduler_source('pipeline.py', pipeline, original)
    assert 'context["batch_size"]' in tested
    assert 'else len(_prepare(context).train_ids) // 64' in tested
    assert controls[0]['original_batch_size'] == 64
    assert helper.bounded_scheduler_source('candidate.py', pipeline, original) == (pipeline, [])
    for invalid in (original.replace('BS = 64', 'BS = 0'),
                    original.replace('len(train_loader)', 'len(train_ds) // 64')):
        assert helper.bounded_scheduler_source('pipeline.py', pipeline, invalid) == (pipeline, [])
    invalid_pipeline = pipeline.replace('// 64', '// 0')
    assert helper.bounded_scheduler_source(
        'pipeline.py', invalid_pipeline, original) == (invalid_pipeline, [])
