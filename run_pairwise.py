"""Run the UltraFeedback pairwise experiment using its original prompt split."""

import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import subprocess

from catboost import CatBoostClassifier, CatBoostRegressor
from catboost.utils import get_gpu_device_count
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
HELD_OUT = 'wizardlm-70b'
ASPECTS = ('instruction_following', 'truthfulness', 'honesty', 'helpfulness')
SEED = 42


def default_data_dir():
    local = ROOT / 'tmp' / 'ultrafeedback'
    sibling = ROOT.parent / 'tmp' / 'ultrafeedback'
    if not all((local / f'{i}.parquet').is_file() for i in range(2)):
        if all((sibling / f'{i}.parquet').is_file() for i in range(2)):
            return sibling
    return local


def load_extractor(source):
    global extract_features
    scope = {'np': np}
    exec(compile(source, 'ML_final.ipynb cells 4–6', 'exec'), scope)
    extract_features = scope['all_features']


def extract_batch(texts):
    return [extract_features(text) for text in texts]


def prepare_answers(data_dir, workers):
    notebook = json.loads((ROOT / 'ML_final.ipynb').read_text(encoding='utf-8'))
    source = '\n\n'.join(''.join(notebook['cells'][i]['source']) for i in (4, 5, 6))
    source_data = [data_dir / f'{i}.parquet' for i in range(2)]
    digest = hashlib.sha256(source.encode())
    for path in source_data:
        with path.open('rb') as stream:
            digest.update(hashlib.file_digest(stream, 'sha256').digest())

    cache_dir = ROOT / 'tmp' / 'pairwise'
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f'features-{digest.hexdigest()[:20]}.parquet'
    saved = pd.read_csv(ROOT / 'results' / 'responses.csv.gz', index_col='answer_id')
    if not cache.is_file():
        rows = []
        for path in source_data:
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=256, columns=['instruction', 'source', 'completions']
            ):
                for record in batch.to_pylist():
                    for answer in record['completions'] or []:
                        annotations = answer['annotations'] or {}
                        rows.append((record['instruction'], record['source'], answer['model'],
                                     answer['overall_score'], answer['response'], *[
                                         (annotations.get(aspect) or {}).get('Rating')
                                         for aspect in ASPECTS
                                     ]))
        raw = pd.DataFrame(rows, columns=['instruction', 'source', 'model', 'overall_score',
                                          'response', *ASPECTS])
        raw['prompt_id'] = pd.factorize(raw.instruction.str.strip())[0]
        raw = raw.loc[saved.index].copy()
        raw['overall_score'] = pd.to_numeric(raw.overall_score, errors='coerce')
        for col in ('prompt_id', 'source', 'model', 'overall_score'):
            np.testing.assert_array_equal(raw[col], saved[col])
        assert raw.response.str.strip().ne('').all()
        ratings = raw[list(ASPECTS)].apply(pd.to_numeric, errors='coerce')
        aspect_mean = ratings.where(ratings.isin([1, 2, 3, 4, 5])).mean(axis=1, skipna=False)
        texts = raw.response.tolist()
        del raw, rows
        load_extractor(source)
        assert len(extract_batch(texts[:1])[0]) == 84
        print(f'Extracting {len(texts):,} answers with {workers} workers', flush=True)
        batches = (texts[i:i + 256] for i in range(0, len(texts), 256))
        features = []
        with Pool(workers, initializer=load_extractor, initargs=(source,)) as pool:
            for batch in pool.imap(extract_batch, batches):
                features.extend(batch)
                if len(features) % 16384 == 0:
                    print(f'Extracted {len(features):,}/{len(texts):,} answers', flush=True)
        frame = pd.DataFrame.from_records(features, index=saved.index)
        assert frame.shape[1] == 84 and np.isfinite(frame).all().all()
        frame['aspect_mean'] = aspect_mean
        partial = cache.with_suffix('.partial')
        frame.to_parquet(partial)
        partial.replace(cache)
    frame = pd.read_parquet(cache)
    assert frame.index.equals(saved.index)
    assert saved.groupby('prompt_id').split.nunique().max() == 1
    return saved.join(frame), frame.columns.drop('aspect_mean').tolist()


def make_pairs(answers):
    keys = answers[['prompt_id']].reset_index()
    keys['position'] = np.arange(len(keys))
    pairs = keys.merge(keys, on='prompt_id', suffixes=('_a', '_b'))
    pairs = pairs.loc[pairs.answer_id_a < pairs.answer_id_b].reset_index(drop=True)
    left, right = pairs.position_a.to_numpy().copy(), pairs.position_b.to_numpy().copy()
    swap = np.random.default_rng(SEED).integers(2, size=len(pairs), dtype=bool)
    pairs[['position_a', 'position_b']] = np.column_stack((np.where(swap, right, left),
                                                          np.where(swap, left, right)))
    a, b = pairs.position_a.to_numpy(), pairs.position_b.to_numpy()
    pairs['answer_id_a'] = answers.index.to_numpy()[a]
    pairs['answer_id_b'] = answers.index.to_numpy()[b]
    pairs['split'] = answers.split.to_numpy()[a]
    assert (pairs.split == answers.split.to_numpy()[b]).all()
    pairs['held_out'] = (answers.model.to_numpy()[a] == HELD_OUT) | (answers.model.to_numpy()[b] == HELD_OUT)
    for target in ('overall_score', 'aspect_mean'):
        scores = answers[target].to_numpy()
        pairs[target] = scores[a] - scores[b]
    return pairs


def differences(values, pairs):
    return values[pairs.position_a.to_numpy()] - values[pairs.position_b.to_numpy()]


def fit_pair_models(answers, features, pairs, target, gpu_params):
    print(f'Fitting {target}', flush=True)
    known = pairs.loc[~pairs.held_out & pairs[target].notna() & pairs[target].ne(0)]
    train, val = known.loc[known.split == 'train'], known.loc[known.split == 'val']
    dev = known.loc[known.split != 'test']
    test = pairs.loc[pairs.split == 'test'].copy()
    feature_values = answers[features].to_numpy(dtype=np.float32)
    log_length = np.log1p(answers[['n_tokens']].to_numpy(dtype=np.float32))
    x_dev, x_test = differences(feature_values, dev), differences(feature_values, test)
    y_dev = dev[target].gt(0).to_numpy(dtype=int)

    length = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(fit_intercept=False))
    length.fit(differences(log_length, dev), y_dev)
    logit = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(fit_intercept=False))
    logit.fit(x_dev, y_dev)

    x_train = differences(feature_values, train)
    y_train = train[target].gt(0).to_numpy(dtype=int)
    x_val = differences(feature_values, val)
    y_val = val[target].gt(0).to_numpy(dtype=int)
    tuned = CatBoostClassifier(**gpu_params, iterations=848, eval_metric='Logloss')
    tuned.fit(np.concatenate([x_train, -x_train]), np.r_[y_train, 1 - y_train],
              eval_set=(np.concatenate([x_val, -x_val]), np.r_[y_val, 1 - y_val]),
              early_stopping_rounds=60)
    iterations = tuned.tree_count_
    del x_train, x_val, tuned
    print(f'{target}: fitting pairwise CatBoost with {iterations} trees on development', flush=True)
    pair_boost = CatBoostClassifier(**gpu_params, iterations=iterations)
    pair_boost.fit(np.concatenate([x_dev, -x_dev]), np.r_[y_dev, 1 - y_dev])

    if target == 'overall_score':
        point_scores = answers.CatBoost.to_numpy()
    else:
        dev_answers = (answers.split != 'test') & answers.model.ne(HELD_OUT) & answers[target].notna()
        test_answers = answers.split == 'test'
        point_model = CatBoostRegressor(**gpu_params, iterations=848, loss_function='MAE')
        point_model.fit(feature_values[dev_answers], answers.loc[dev_answers, target])
        point_scores = np.full(len(answers), np.nan)
        point_scores[test_answers] = point_model.predict(feature_values[test_answers]).clip(1, 5)

    test['length_logit'] = length.decision_function(differences(log_length, test))
    test['pointwise_catboost'] = differences(point_scores, test)
    test['pairwise_logit'] = logit.decision_function(x_test)
    ab = pair_boost.predict(x_test, prediction_type='RawFormulaVal')
    ba = pair_boost.predict(-x_test, prediction_type='RawFormulaVal')
    test['pairwise_catboost'] = (ab - ba) / 2
    coef = pd.Series(logit[-1].coef_[0], index=features, name='standardized_logit_coefficient')
    coef = coef.sort_values(key=abs, ascending=False)
    return test, coef, iterations, (len(train), len(val))


MODELS = ('length_logit', 'pointwise_catboost', 'pairwise_logit', 'pairwise_catboost')


def evaluate(test, target):
    metrics, intervals = [], []
    for group, rows in [('known', test.loc[~test.held_out]), ('held_out', test.loc[test.held_out])]:
        rated = rows.loc[rows[target].notna()]
        decisive = rated.loc[rated[target].ne(0)]
        for subset, part in [('all_decisive', decisive), ('near_ties', decisive.loc[
            decisive[target].abs().le(1 if target == 'overall_score' else 0.25)
        ]), ('both_decisive', decisive.loc[
            decisive[['overall_score', 'aspect_mean']].notna().all(axis=1)
            & decisive[['overall_score', 'aspect_mean']].ne(0).all(axis=1)
        ])]:
            truth = part[target].to_numpy()
            signed = part[list(MODELS)].to_numpy() * np.sign(truth[:, None])
            hits = (signed > 0) + 0.5 * (signed == 0)
            for i, model in enumerate(MODELS):
                metrics.append((target, group, subset, model, len(part), part.prompt_id.nunique(),
                                len(rows), len(rated), int(rated[target].eq(0).sum()), hits[:, i].mean(),
                                roc_auc_score(truth > 0, part[model])))
            if subset != 'all_decisive':
                continue
            comparisons = [(baseline, model) for baseline in MODELS[:2] for model in MODELS[2:]]
            gains = [hits[:, MODELS.index(model)] - hits[:, MODELS.index(baseline)]
                     for baseline, model in comparisons]
            effects = pd.DataFrame(np.column_stack(gains), index=part.prompt_id)
            sums = effects.groupby(level=0).sum().to_numpy()
            counts = effects.groupby(level=0).size().to_numpy()
            rng = np.random.default_rng(SEED)
            bootstrap = []
            for _ in range(2000):
                idx = rng.integers(len(counts), size=len(counts))
                bootstrap.append(sums[idx].sum(axis=0) / counts[idx].sum())
            limits = np.quantile(bootstrap, [.025, .975], axis=0)
            for i, (baseline, model) in enumerate(comparisons):
                lo, hi = limits[:, i]
                intervals.append((target, group, model, baseline, effects.iloc[:, i].mean(), lo, hi))
    return metrics, intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if get_gpu_device_count() < 1:
        raise RuntimeError('CatBoost cannot access a CUDA GPU')
    gpu = subprocess.check_output(
        ['nvidia-smi', '-i', '0', '--query-gpu=name,driver_version', '--format=csv,noheader'], text=True
    ).strip()
    print(gpu, flush=True)
    answers, features = prepare_answers(args.data_dir, args.workers)
    pairs = make_pairs(answers)
    print(f'Loaded {len(answers):,} answers, {len(pairs):,} candidate pairs', flush=True)
    out = ROOT / 'results' / 'pairwise'
    out.mkdir(parents=True, exist_ok=True)
    params = dict(task_type='GPU', devices='0', depth=8, learning_rate=.07, random_seed=SEED,
                  thread_count=8, allow_writing_files=False, verbose=100)
    metrics, intervals, coefficients, predictions, runs = [], [], [], [], []
    with threadpool_limits(limits=4):
        for target in ('overall_score', 'aspect_mean'):
            test, coef, iterations, counts = fit_pair_models(answers, features, pairs, target, params)
            results, gains = evaluate(test, target)
            metrics.extend(results)
            intervals.extend(gains)
            coefficients.append(coef.rename_axis('feature').reset_index().assign(target=target))
            predictions.append(test[['prompt_id', 'answer_id_a', 'answer_id_b', 'held_out',
                                     'overall_score', 'aspect_mean', *MODELS]].assign(target=target))
            runs.append(dict(target=target, trees=iterations, train_pairs=counts[0], val_pairs=counts[1]))

    pd.DataFrame(metrics, columns=['target', 'group', 'subset', 'model', 'pairs', 'prompts',
                                   'candidate_pairs', 'rated_pairs', 'tied_pairs', 'accuracy', 'roc_auc'
                                   ]).to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame(intervals, columns=['target', 'group', 'model', 'baseline', 'gain', 'lower_95', 'upper_95'
                                     ]).to_csv(out / 'intervals.csv', index=False)
    pd.concat(coefficients).to_csv(out / 'logit_coefficients.csv', index=False)
    pd.concat(predictions).to_csv(out / 'test_predictions.csv.gz', index=False)
    (out / 'run.json').write_text(json.dumps(dict(gpu=gpu, params=params, runs=runs), indent=2) + '\n')
    print(f'Results written to {out}', flush=True)


if __name__ == '__main__':
    main()
