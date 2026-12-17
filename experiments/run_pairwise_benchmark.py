"""Freeze the pairwise baseline, then benchmark alternatives on the original split."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import subprocess

from catboost import CatBoostClassifier, __version__ as catboost_version
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score

from experiments.run_pairwise import ROOT, SEED, default_data_dir, differences, make_pairs, prepare_answers


ABLATION = ROOT / 'results' / 'pairwise' / 'ablation'
BASELINE = ROOT / 'results' / 'pairwise' / 'baseline_v1'
BENCHMARK = ROOT / 'results' / 'pairwise' / 'benchmark_v1'
KEYS = ['prompt_id', 'answer_id_a', 'answer_id_b', 'held_out']
TARGET = 'overall_score'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_data(data_dir, workers):
    config = json.loads((ABLATION / 'run.json').read_text())
    answers, features = prepare_answers(data_dir, workers)
    assert features == config['feature_sets']['full']
    pairs = make_pairs(answers)
    pairs = pairs.loc[pairs[TARGET].ne(0)].copy()
    train, val = [pairs.loc[pairs.split.eq(split) & ~pairs.held_out] for split in ('train', 'val')]
    test = pairs.loc[pairs.split.eq('test')].copy()
    features = answers[features].to_numpy(dtype=np.float32)
    return features, train, val, test, config


def pair_labels(pairs):
    return pairs[TARGET].gt(0).to_numpy(dtype=np.int8)


def augmented(values, pairs):
    dx, y = differences(values, pairs), pair_labels(pairs)
    return np.concatenate([dx, -dx]), np.concatenate([y, 1 - y])


def antisymmetric_margin(predict, values, pairs):
    dx = differences(values, pairs)
    return (predict(dx) - predict(-dx)) / 2


def accuracy(labels, scores):
    signed = np.where(labels, scores, -scores)
    return (signed > 0) + .5 * (signed == 0)


def freeze_baseline(values, train, val, test, config):
    manifest = BASELINE / 'manifest.json'
    if manifest.exists():
        print(f'Using frozen baseline at {BASELINE}', flush=True)
        return
    BASELINE.mkdir(parents=True, exist_ok=True)
    params = config['params']
    gpu = subprocess.check_output(
        ['nvidia-smi', '-i', '0', '--query-gpu=name,driver_version', '--format=csv,noheader'], text=True
    ).strip()
    print(f'Freezing baseline on {gpu}', flush=True)
    development = pd.concat([train, val]).sort_index()
    model = CatBoostClassifier(**params).fit(*augmented(values, development))
    margin = antisymmetric_margin(lambda x: model.predict(x, prediction_type='RawFormulaVal'), values, test)
    original = pd.read_csv(ABLATION / 'test_predictions.csv.gz')
    original = original.loc[original.target.eq(TARGET) & original[TARGET].ne(0)]
    np.testing.assert_array_equal(original[KEYS + [TARGET]], test[KEYS + [TARGET]])
    original_margin = original.full.to_numpy()
    model_path, prediction_path = BASELINE / 'catboost.cbm', BASELINE / 'test_predictions.csv.gz'
    model.save_model(str(model_path))
    reloaded = CatBoostClassifier().load_model(str(model_path))
    roundtrip = antisymmetric_margin(lambda x: reloaded.predict(x, prediction_type='RawFormulaVal'), values, test)
    np.testing.assert_array_equal(margin, roundtrip)
    test[KEYS + [TARGET]].assign(margin=margin, ablation_margin=original_margin).to_csv(prediction_path, index=False)
    summary = []
    for label, group in [('known', ~test.held_out), ('held_out', test.held_out)]:
        y = pair_labels(test.loc[group])
        summary.append(dict(group=label, pairs=int(group.sum()), accuracy=accuracy(y, margin[group]).mean(),
                            ablation_accuracy=accuracy(y, original_margin[group]).mean()))
    pd.DataFrame(summary).to_csv(BASELINE / 'metrics.csv', index=False)
    metadata = dict(gpu=gpu, catboost=catboost_version, params=params, features=config['feature_sets']['full'],
                    target=TARGET, training_pairs=len(development), baseline_model_sha256=digest(model_path),
                    test_predictions_sha256=digest(prediction_path),
                    ablation_predictions_sha256=digest(ABLATION / 'test_predictions.csv.gz'),
                    maximum_ablation_margin_difference=float(np.max(abs(margin - original_margin))))
    manifest.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(f'Frozen baseline: {summary}', flush=True)


def fit_catboost(values, fit, params):
    model = CatBoostClassifier(**params).fit(*augmented(values, fit))
    return model, lambda rows: antisymmetric_margin(
        lambda x: model.predict(x, prediction_type='RawFormulaVal'), values, rows
    )


def fit_lightgbm(values, fit, *, validation=None, iterations=1200, context=False):
    from lightgbm import LGBMClassifier, early_stopping, log_evaluation

    def inputs(rows):
        dx = differences(values, rows)
        if not context:
            return dx, -dx
        mean = (values[rows.position_a] + values[rows.position_b]) / 2
        return np.concatenate([dx, mean], axis=1), np.concatenate([-dx, mean], axis=1)

    def training_data(rows):
        forward, reverse = inputs(rows)
        y = pair_labels(rows)
        return np.concatenate([forward, reverse]), np.r_[y, 1 - y]

    model = LGBMClassifier(n_estimators=iterations, learning_rate=.035, num_leaves=63,
                           min_child_samples=80, reg_lambda=2.0, subsample=.85, subsample_freq=1,
                           colsample_bytree=.9, random_state=SEED, n_jobs=8, verbosity=-1,
                           deterministic=True, force_col_wise=True, device_type='cpu')
    fit_args = {}
    if validation is not None:
        fit_args = dict(eval_set=[training_data(validation)], eval_metric='binary_logloss',
                        callbacks=[early_stopping(70, verbose=False), log_evaluation(200)])
    model.fit(*training_data(fit), **fit_args)

    def margin(rows):
        forward, reverse = inputs(rows)
        a = model.booster_.predict(forward, raw_score=True, num_threads=8)
        b = model.booster_.predict(reverse, raw_score=True, num_threads=8)
        return (a - b) / 2

    return model, margin


def fit_neural(values, fit, architecture, *, validation=None, epochs=35, dropout=.10):
    import torch
    from torch import nn
    from torch.nn import functional as F

    if not torch.cuda.is_available():
        raise RuntimeError('Neural candidates require the local CUDA device')
    torch.manual_seed(SEED)
    device = torch.device('cuda:0')
    fit_ids = np.union1d(fit.position_a, fit.position_b)
    mean = values[fit_ids].mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = values[fit_ids].std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale == 0] = 1
    x = torch.from_numpy(np.clip((values - mean) / scale, -8, 8)).to(device)
    raw_features = torch.from_numpy(values).to(device) if architecture == 'relative_pair' else None
    input_size = x.shape[1] * (2 if architecture in ('context_mlp', 'relative_pair') else 1)
    net = nn.Sequential(nn.Linear(input_size, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout),
                        nn.Linear(128, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(dropout),
                        nn.Linear(64, 1)).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)

    def positions(rows):
        return (torch.from_numpy(rows.position_a.to_numpy()).to(device),
                torch.from_numpy(rows.position_b.to_numpy()).to(device))

    def forward(a, b):
        if architecture == 'relative_pair':
            ra, rb = raw_features[a], raw_features[b]
            relative = (ra - rb) / (ra.abs() + rb.abs()).clamp_min(1e-6)
            left, right = net(torch.cat([torch.cat([x[a], relative], 1),
                                         torch.cat([x[b], -relative], 1)])).flatten().chunk(2)
            return left - right
        if architecture == 'shared_mlp':
            left, right = net(torch.cat([x[a], x[b]])).flatten().chunk(2)
            return left - right
        dx = x[a] - x[b]
        if architecture == 'context_mlp':
            mean = (x[a] + x[b]) / 2
            forward = torch.cat([dx, mean], dim=1)
            reverse = torch.cat([-dx, mean], dim=1)
            left, right = net(torch.cat([forward, reverse])).flatten().chunk(2)
            return (left - right) / 2
        left, right = net(torch.cat([dx, -dx])).flatten().chunk(2)
        return (left - right) / 2

    @torch.inference_mode()
    def margin(rows):
        net.eval()
        a, b = positions(rows)
        return torch.cat([forward(left, right) for left, right in zip(a.split(8192), b.split(8192))]).cpu().numpy()

    a, b = positions(fit)
    labels = torch.from_numpy(pair_labels(fit).astype(np.float32)).to(device)
    best_state, best_epoch, best_loss = None, epochs, float('inf')
    for epoch in range(1, epochs + 1):
        net.train()
        for batch in torch.randperm(len(a), device=device).split(2048):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(forward(a[batch], b[batch]), labels[batch])
            loss.backward()
            optimizer.step()
        if validation is None:
            continue
        loss = log_loss(pair_labels(validation), expit(margin(validation).astype(np.float64)))
        if loss < best_loss:
            best_epoch, best_loss = epoch, loss
            best_state = {key: value.detach().clone() for key, value in net.state_dict().items()}
        if epoch % 5 == 0:
            print(f'{architecture} epoch {epoch}: validation Logloss {loss:.5f}', flush=True)
        if epoch - best_epoch >= 6:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    stored = dict(state_dict={key: value.cpu() for key, value in net.state_dict().items()},
                  architecture=architecture, mean=torch.from_numpy(mean), scale=torch.from_numpy(scale),
                  epochs=best_epoch)
    return stored, margin, best_epoch


def choose_candidates(y, probabilities):
    def score(p):
        return accuracy(y, p - .5).mean(), log_loss(y, p)

    rows = []
    for name, values in probabilities.items():
        rows.append((name, 'single', *score(values)))
    blends = {}
    for a, b in combinations(probabilities, 2):
        for weight in (.25, .50, .75):
            name = f'{a}:{weight:.2f}+{b}:{1-weight:.2f}'
            blends[name] = {a: weight, b: 1 - weight}
            rows.append((name, 'ensemble', *score(weight * probabilities[a] + (1 - weight) * probabilities[b])))
    table = pd.DataFrame(rows, columns=['model', 'type', 'accuracy', 'log_loss']).sort_values(
        ['accuracy', 'log_loss', 'model'], ascending=[False, True, True]
    )
    best_single = table.loc[table.type.eq('single') & table.model.ne('catboost'), 'model'].iloc[0]
    best_blend = table.loc[table.type.eq('ensemble'), 'model'].iloc[0]
    return table, best_single, best_blend, blends[best_blend]


def evaluate_benchmark(test, probabilities, *, baseline='catboost'):
    metrics, intervals = [], []
    for group, rows in [('known', test.loc[~test.held_out]), ('held_out', test.loc[test.held_out])]:
        difficult = rows.loc[rows.length_ratio.le(1.10) & rows[TARGET].abs().le(1)]
        for subset, part in [('all_decisive', rows), ('similar_length_and_minimal_gap', difficult)]:
            y = pair_labels(part)
            hits = {}
            for name in probabilities:
                p = part[name].to_numpy()
                hits[name] = accuracy(y, p - .5)
                metrics.append((group, subset, name, len(part), part.prompt_id.nunique(), hits[name].mean(),
                                roc_auc_score(y, p), log_loss(y, p)))
            for name in (model for model in probabilities if model != baseline):
                delta = hits[name] - hits[baseline]
                blocks = pd.DataFrame({'gain': delta, 'prompt': part.prompt_id}).groupby('prompt').gain
                totals, counts = blocks.sum().to_numpy(), blocks.size().to_numpy()
                rng = np.random.default_rng(SEED)
                samples = np.empty(2000)
                for i in range(len(samples)):
                    idx = rng.integers(len(totals), size=len(totals))
                    samples[i] = totals[idx].sum() / counts[idx].sum()
                lo, hi = np.quantile(samples, [.025, .975])
                intervals.append((group, subset, name, delta.mean(), lo, hi))
    return metrics, intervals


def write_test_report(test, model_names):
    metrics, intervals = evaluate_benchmark(test, model_names)
    results = pd.DataFrame(metrics, columns=['group', 'subset', 'model', 'pairs', 'prompts',
                                             'accuracy', 'roc_auc', 'log_loss'])
    results.to_csv(BENCHMARK / 'test_metrics.csv', index=False)
    pd.DataFrame(intervals, columns=['group', 'subset', 'model', 'gain', 'lower_95', 'upper_95']).to_csv(
        BENCHMARK / 'test_intervals.csv', index=False
    )
    print(results.to_string(index=False), flush=True)


def run_benchmark(values, train, val, test, config):
    import torch
    import lightgbm

    BENCHMARK.mkdir(parents=True, exist_ok=True)
    baseline_manifest = json.loads((BASELINE / 'manifest.json').read_text())
    assert digest(BASELINE / 'catboost.cbm') == baseline_manifest['baseline_model_sha256']
    assert digest(BASELINE / 'test_predictions.csv.gz') == baseline_manifest['test_predictions_sha256']
    params = config['params']
    print('Training CatBoost on train for validation', flush=True)
    cat, cat_margin = fit_catboost(values, train, params)
    val_prob = {'catboost': expit(cat_margin(val))}
    del cat, cat_margin
    print('Training LightGBM on train for validation', flush=True)
    lgbm, lgbm_margin = fit_lightgbm(values, train, validation=val)
    val_prob['lightgbm'] = expit(lgbm_margin(val))
    iterations = {'lightgbm': lgbm.best_iteration_}
    del lgbm, lgbm_margin
    for name in ('difference_mlp', 'shared_mlp'):
        print(f'Training {name} on {torch.cuda.get_device_name(0)}', flush=True)
        state, margin, iterations[name] = fit_neural(values, train, name, validation=val)
        val_prob[name] = expit(margin(val).astype(np.float64))
        del state, margin

    table, best_single, best_blend, weights = choose_candidates(pair_labels(val), val_prob)
    table.to_csv(BENCHMARK / 'validation.csv', index=False)
    val[KEYS + [TARGET]].assign(**val_prob).to_csv(BENCHMARK / 'validation_predictions.csv.gz', index=False)
    selection = dict(best_single=best_single, best_blend=best_blend, weights=weights, iterations=iterations,
                     train_pairs=len(train), validation_pairs=len(val),
                     torch=torch.__version__, lightgbm=lightgbm.__version__,
                     baseline_model_sha256=baseline_manifest['baseline_model_sha256'])
    (BENCHMARK / 'selection.json').write_text(json.dumps(selection, indent=2) + '\n', encoding='utf-8')
    print(table.head(8).to_string(index=False), flush=True)

    frozen = pd.read_csv(BASELINE / 'test_predictions.csv.gz')
    np.testing.assert_array_equal(test[KEYS + [TARGET]], frozen[KEYS + [TARGET]])
    test_prob = {'catboost': expit(frozen.margin.to_numpy())}
    development = pd.concat([train, val]).sort_index()
    required = dict.fromkeys([best_single, *weights])
    for name in required:
        if name == 'catboost':
            continue
        print(f'Refitting {name} on train + validation: {iterations[name]} iterations or epochs', flush=True)
        if name == 'lightgbm':
            model, margin = fit_lightgbm(values, development, iterations=iterations[name])
            model.booster_.save_model(str(BENCHMARK / 'lightgbm.txt'))
        else:
            model, margin, _ = fit_neural(values, development, name, epochs=iterations[name])
            torch.save(model, BENCHMARK / f'{name}.pt')
        test_prob[name] = expit(margin(test).astype(np.float64))
        del model, margin
    test_prob['ensemble'] = sum(test_prob[name] * weight for name, weight in weights.items())
    test = test.assign(**test_prob)
    n_tokens = values[:, config['feature_sets']['full'].index('n_tokens')]
    a, b = n_tokens[test.position_a], n_tokens[test.position_b]
    test['length_ratio'] = np.maximum(a, b).astype(np.float64) / np.minimum(a, b)
    test[KEYS + [TARGET, 'length_ratio', *test_prob]].to_csv(BENCHMARK / 'test_predictions.csv.gz', index=False)
    write_test_report(test, test_prob)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--baseline-only', action='store_true')
    args = parser.parse_args()
    data = load_data(args.data_dir, args.workers)
    freeze_baseline(*data)
    if not args.baseline_only:
        run_benchmark(*data)


if __name__ == '__main__':
    main()
