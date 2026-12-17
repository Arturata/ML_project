"""Compare feature sets with a fixed CUDA CatBoost pairwise classifier."""

import argparse
import json
from pathlib import Path
import subprocess

from catboost import CatBoostClassifier
from catboost.utils import get_gpu_device_count
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.run_pairwise import ROOT, SEED, default_data_dir, differences, make_pairs, prepare_answers


LENGTH_FEATURES = (
    'n_chars', 'n_words', 'n_tokens', 'n_sentences', 'n_paragraphs',
    'n_nonblank_lines', 'avg_word_length', 'avg_sentence_length', 'avg_paragraph_length',
    'std_sentence_length', 'paragraph_length_std', 'chars_per_token', 'max_line_length',
)
RAW_COUNTS = (
    'n_headers', 'n_bold', 'n_italic', 'n_bullet_items', 'n_numbered_items', 'n_code_blocks',
    'numbered_citations', 'repeated_headings', 'longest_list_run', 'max_char_run',
)
FEATURE_VARIANTS = ('length', 'format', 'full')
CONTRASTS = (('full', 'length'), ('full', 'format'), ('format', 'length'),
             ('full', 'pointwise_catboost'))
LENGTH_RATIO_LIMIT = 1.10
BOOTSTRAP_REPEATS = 2000


def fit_variants(answers, pairs, target, feature_sets, params):
    development = pairs.loc[
        pairs.split.ne('test') & ~pairs.held_out & pairs[target].notna() & pairs[target].ne(0)
    ]
    y = development[target].gt(0).to_numpy(dtype=np.int8)
    test = pairs.loc[pairs.split.eq('test')].copy()
    for name, features in feature_sets.items():
        print(f'{target} / {name}: {len(features)} features, {len(development):,} training pairs', flush=True)
        values = answers[list(features)].to_numpy(dtype=np.float32)
        x = differences(values, development)
        model = CatBoostClassifier(**params)
        model.fit(np.concatenate([x, -x]), np.r_[y, 1 - y])
        x_test = differences(values, test)
        ab = model.predict(x_test, prediction_type='RawFormulaVal')
        ba = model.predict(-x_test, prediction_type='RawFormulaVal')
        test[name] = (ab - ba) / 2
    return test, len(development)


def evaluate(test, target):
    metrics, intervals = [], []
    for group, rows in [('known', test.loc[~test.held_out]), ('held_out', test.loc[test.held_out])]:
        decisive = rows.loc[rows[target].notna() & rows[target].ne(0)]
        close_length = decisive.length_ratio.le(LENGTH_RATIO_LIMIT)
        close_score = decisive[target].abs().le(1 if target == 'overall_score' else 0.25)
        subsets = {'all_decisive': decisive, 'similar_length': decisive.loc[close_length],
                   'minimal_score_gap': decisive.loc[close_score],
                   'similar_length_and_minimal_gap': decisive.loc[close_length & close_score]}
        for subset, part in subsets.items():
            truth = part[target].to_numpy()
            hits = {}
            for model in (*FEATURE_VARIANTS, 'pointwise_catboost'):
                scores = part[model].to_numpy()
                signed = np.sign(truth) * scores
                hits[model] = (signed > 0) + 0.5 * (signed == 0)
                metrics.append((target, group, subset, model, len(part), part.prompt_id.nunique(),
                                hits[model].mean(), roc_auc_score(truth > 0, scores)))

            changes = np.column_stack([hits[model] - hits[baseline] for model, baseline in CONTRASTS])
            blocks = pd.DataFrame(changes, index=part.prompt_id).groupby(level=0)
            sums, counts = blocks.sum().to_numpy(), blocks.size().to_numpy()
            rng = np.random.default_rng(SEED)
            samples = np.empty((BOOTSTRAP_REPEATS, len(CONTRASTS)))
            for i in range(BOOTSTRAP_REPEATS):
                sample = rng.integers(len(counts), size=len(counts))
                samples[i] = sums[sample].sum(axis=0) / counts[sample].sum()
            limits = np.quantile(samples, [.025, .975], axis=0)
            for i, (model, baseline) in enumerate(CONTRASTS):
                intervals.append((target, group, subset, model, baseline, changes[:, i].mean(),
                                  limits[0, i], limits[1, i]))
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
    previous_dir = ROOT / 'results' / 'pairwise'
    previous = json.loads((previous_dir / 'run.json').read_text())
    previous_predictions = pd.read_csv(previous_dir / 'test_predictions.csv.gz')
    answers, features = prepare_answers(args.data_dir, args.workers)
    assert set(LENGTH_FEATURES + RAW_COUNTS).issubset(features)
    feature_sets = {
        'length': LENGTH_FEATURES,
        'format': [f for f in features if f not in LENGTH_FEATURES + RAW_COUNTS],
        'full': features,
    }
    pairs = make_pairs(answers)
    tokens = answers.n_tokens.to_numpy()
    a, b = tokens[pairs.position_a], tokens[pairs.position_b]
    assert (a > 0).all() and (b > 0).all()
    pairs['length_ratio'] = np.maximum(a, b) / np.minimum(a, b)

    metrics, intervals, predictions, runs = [], [], [], []
    params = dict(previous['params'], iterations=848)
    assert params['task_type'] == 'GPU' and params['devices'] == '0'
    for target in ('overall_score', 'aspect_mean'):
        test, count = fit_variants(answers, pairs, target, feature_sets, params)
        reference = previous_predictions.loc[previous_predictions.target.eq(target)]
        keys = ['prompt_id', 'answer_id_a', 'answer_id_b', 'held_out']
        np.testing.assert_array_equal(test[keys], reference[keys])
        test['pointwise_catboost'] = reference.pointwise_catboost.to_numpy()
        rows, gains = evaluate(test, target)
        metrics.extend(rows)
        intervals.extend(gains)
        predictions.append(test[keys + ['length_ratio', 'overall_score', 'aspect_mean',
                                       *FEATURE_VARIANTS, 'pointwise_catboost']].assign(target=target))
        runs.append(dict(target=target, development_pairs=count))
        for row in rows:
            if row[2] == 'all_decisive':
                print(f'{row[0]} / {row[1]} / {row[3]}: {row[6]:.3%} ({row[4]:,} pairs)', flush=True)

    out = previous_dir / 'ablation'
    out.mkdir(exist_ok=True)
    pd.DataFrame(metrics, columns=['target', 'group', 'subset', 'model', 'pairs', 'prompts',
                                   'accuracy', 'roc_auc']).to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame(intervals, columns=['target', 'group', 'subset', 'model', 'baseline', 'gain',
                                     'lower_95', 'upper_95']).to_csv(out / 'intervals.csv', index=False)
    pd.concat(predictions).to_csv(out / 'test_predictions.csv.gz', index=False)
    run = dict(gpu=gpu, params=params, feature_sets=feature_sets, format_excluded_raw_counts=RAW_COUNTS,
               length_ratio_limit=LENGTH_RATIO_LIMIT, bootstrap_repeats=BOOTSTRAP_REPEATS, runs=runs)
    (out / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    print(f'Results written to {out}', flush=True)


if __name__ == '__main__':
    main()
