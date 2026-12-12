import os

import numpy as np
import pandas as pd
import pytest
from sklearn import model_selection
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer

from model_preflight.execution.bounded_preparation import bounded_preparation
from model_preflight.execution.startup_pipeline import StartupFailure


def context(**declaration):
    return {'bounded_startup': True, 'parameters': {'bounded_startup': declaration}}


@pytest.mark.parametrize('rule,rank', [
    ({'kind': 'records_per_bin', 'divisor': 100, 'minimum': 2, 'maximum': 10}, True),
    ({'kind': 'unique_values', 'minimum': 2, 'maximum': 3}, False),
])
def test_dynamic_quantile_prefix_retains_native_rule(tmp_path, rule, rank):
    source = tmp_path / 'train.csv'
    source.write_text('Pawpularity\n' + '\n'.join(map(str, range(30))) + '\n')
    quantiles = {'column': 'Pawpularity', 'q_rule': rule, 'minimum_per_bin': 2}
    if rank:
        quantiles['rank_method'] = 'first'
    evidence = {}
    with bounded_preparation(context(training_records=1, validation_records=1,
                                     quantile_stratification=quantiles), evidence):
        selected = pd.read_csv(source)
        values = selected['Pawpularity']
        if rank:
            values = values.rank(method='first')
            q = min(10, max(2, len(selected) // 100))
        else:
            q = min(3, max(2, len(np.unique(values))))
        bins = pd.qcut(values, q=q, labels=False)
        train, validation = model_selection.train_test_split(selected, stratify=bins,
                                                             random_state=2)
    assert len(selected) == 2 * q
    assert len(train) == len(validation) == q
    assert evidence['sample']['quantile_stratification']['evaluated_q'] == q


def test_dynamic_quantile_record_cap_remains_inconclusive(tmp_path):
    source = tmp_path / 'train.csv'
    source.write_text('Pawpularity\n1\n2\n3\n4\n')
    rule = {'kind': 'unique_values', 'minimum': 2, 'maximum': 10}
    current = context(training_records=1, validation_records=1, maximum_metadata_records=3,
                      quantile_stratification={'column': 'Pawpularity', 'q_rule': rule})
    with bounded_preparation(current, {}), pytest.raises(StartupFailure) as error:
        pd.read_csv(source)
    assert error.value.status == 'INCONCLUSIVE'


@pytest.mark.parametrize('rule', [
    {'kind': 'records_per_bin', 'divisor': 0, 'minimum': 2, 'maximum': 10},
    {'kind': 'arbitrary_expression', 'minimum': 2, 'maximum': 10},
    {'kind': 'unique_values', 'minimum': True, 'maximum': 10},
])
def test_invalid_dynamic_quantile_declaration_cannot_certify_sample(tmp_path, rule):
    source = tmp_path / 'train.csv'
    source.write_text('Pawpularity\n1\n2\n3\n4\n')
    current = context(quantile_stratification={'column': 'Pawpularity', 'q_rule': rule})
    with bounded_preparation(current, {}), pytest.raises(StartupFailure) as error:
        pd.read_csv(source)
    assert error.value.status == 'INCONCLUSIVE'


def test_original_hgb_regression_holdout_executes_with_two_real_fit_rows(tmp_path):
    source = tmp_path / 'train.csv'
    source.write_text('x,y\n1,2\n2,3\n3,4\n4,5\n')
    with bounded_preparation(context(training_records=2, validation_records=1), {}):
        sample = pd.read_csv(source)
        train, validation = model_selection.train_test_split(sample, random_state=1)
        estimator = HistGradientBoostingRegressor(max_iter=1, early_stopping=True,
                                                 validation_fraction=0.1, random_state=1)
        estimator.fit(train[['x']], train['y'])
        assert estimator.predict(validation[['x']]).shape == (1,)
    assert estimator.early_stopping is True and estimator.validation_fraction == 0.1


def test_original_classifier_internal_holdout_keeps_both_real_classes(tmp_path):
    source = tmp_path / 'train_labels.csv'
    source.write_text('x,target\n' + '\n'.join(f'{i},{i % 2}' for i in range(20)) + '\n')
    current = context(training_records=12, validation_records=2, class_column='target',
                      records_per_class=7)
    with bounded_preparation(current, {}):
        sample = pd.read_csv(source)
        train, validation = model_selection.train_test_split(sample, random_state=1)
        assert train['target'].value_counts().tolist() == [6, 6]
        estimator = HistGradientBoostingClassifier(max_iter=1, early_stopping=True,
                                                  validation_fraction=0.1, random_state=1)
        estimator.fit(train[['x']], train['target'])
        assert estimator.predict(validation[['x']]).shape == (2,)
    assert estimator.early_stopping is True and estimator.validation_fraction == 0.1


def test_actual_second_split_arm_preserves_original_vectorizer_thresholds(tmp_path):
    source = tmp_path / 'train.csv'
    source.write_text('text\n' + '\n'.join(f'common token{i}' for i in range(8)) + '\n')
    with bounded_preparation(context(training_records=3, validation_records=3), {}):
        sample = pd.read_csv(source)
        unused, fit = model_selection.train_test_split(sample, random_state=1)
        vectorizer = TfidfVectorizer(min_df=3, max_df=1.0)
        result = vectorizer.fit_transform(fit['text'])
    assert len(unused) == result.shape[0] == 3
    assert vectorizer.min_df == 3 and vectorizer.max_df == 1.0


def test_larger_sample_does_not_waive_actual_empty_vocabulary(tmp_path):
    source = tmp_path / 'train.csv'
    source.write_text('text\n' + '\n'.join(f'unique{i}' for i in range(40)) + '\n')
    with bounded_preparation(context(training_records=16, validation_records=16), {}):
        sample = pd.read_csv(source)
        train, _ = model_selection.train_test_split(sample, random_state=1)
        vectorizer = TfidfVectorizer(min_df=2)
        with pytest.raises(ValueError, match='no terms remain'):
            vectorizer.fit_transform(train['text'])
    assert vectorizer.min_df == 2


def directory_context(tmp_path):
    labels = tmp_path / 'train_labels.csv'
    labels.write_text('id,target\na,0\nb,0\nc,1\nd,1\nunselected,0\n')
    directory = tmp_path / 'train'
    directory.mkdir()
    for name in ('a', 'b', 'c', 'd', 'unselected', 'unlabelled'):
        (directory / f'{name}.npy').write_bytes(b'not loaded')
    current = context(training_records=2, validation_records=2, class_column='target',
                      records_per_class=2,
                      directory_sampling={'directory_resource': 'arrays', 'csv_resource': 'labels',
                                          'id_column': 'id', 'suffix': '.npy'})
    current['resources'] = {'arrays': str(directory), 'labels': str(labels)}
    return current, labels, directory


@pytest.mark.parametrize('labels_first', [False, True])
def test_directory_and_label_sampling_share_real_ids_in_both_orders(tmp_path, labels_first):
    current, labels, directory = directory_context(tmp_path)
    evidence = {}
    with bounded_preparation(current, evidence):
        if labels_first:
            pd.read_csv(labels)
        index = {name[:-4] for _, _, names in os.walk(directory) for name in names}
        selected = pd.read_csv(labels)
        label_map = dict(zip(selected['id'], selected['target'], strict=True))
        negatives = [name for name in index if label_map.get(name, 0) == 0]
        lineage = current['_bounded_cached_csv_reads']()
    assert index == set(selected['id']) == {'a', 'b', 'c', 'd'}
    assert set(negatives) == {'a', 'b'}
    assert lineage == (str(labels.resolve()),) * (2 if labels_first else 1)
    assert evidence['sample']['directory_views'][0]['observed_ids'] == ['a', 'b', 'c', 'd']
    assert {name for _, _, names in os.walk(directory) for name in names} == {
        'a.npy', 'b.npy', 'c.npy', 'd.npy', 'unselected.npy', 'unlabelled.npy'}


def test_directory_sampling_preserves_other_directories_and_rejects_missing_ids(tmp_path):
    current, _, directory = directory_context(tmp_path)
    other = tmp_path / 'other'
    other.mkdir()
    (other / 'untouched.npy').write_bytes(b'not loaded')
    (directory / 'd.npy').unlink()
    with bounded_preparation(current, {}):
        assert next(os.walk(other))[2] == ['untouched.npy']
        with pytest.raises(StartupFailure, match='matching directory IDs') as error:
            list(os.walk(directory))
    assert error.value.status == 'INCONCLUSIVE'


def test_cache_lineage_accessor_records_only_actual_reuse(tmp_path):
    source = tmp_path / 'train.csv'
    source.write_text('x\n1\n2\n3\n')
    current = context(training_records=1, validation_records=1)
    with bounded_preparation(current, {}):
        accessor = current['_bounded_cached_csv_reads']
        assert accessor() == ()
        pd.read_csv(source)
        assert accessor() == ()
        current['_bounded_cached_csv_reads'] = lambda: ('fabricated',)
        pd.read_csv(source)
        assert accessor() == (str(source.resolve()),)


def test_unsupported_nested_subsample_remains_inconclusive(tmp_path):
    source = tmp_path / 'train.csv'
    source.write_text('x\n1\n2\n3\n4\n5\n')
    with bounded_preparation(context(training_records=2, validation_records=2), {}):
        train, _ = model_selection.train_test_split(pd.read_csv(source), random_state=1)
        with pytest.raises(StartupFailure, match='additional split') as error:
            model_selection.train_test_split(train, train_size=len(train), random_state=1)
    assert error.value.status == 'INCONCLUSIVE'
