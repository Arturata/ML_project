"""Compare pair-context models while keeping features and data splits fixed."""

import argparse
from hashlib import blake2b
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score

from experiments.run_pairwise import HELD_OUT, ROOT, SEED, default_data_dir
from experiments.run_pairwise_benchmark import (
    BENCHMARK, KEYS, TARGET, accuracy, evaluate_benchmark, fit_lightgbm, fit_neural, load_data, pair_labels,
)


OUT = ROOT / 'results' / 'pairwise' / 'benchmark_v2'
LEXICAL_TEMPLATES = {
    'opening_acknowledgement', 'opening_roadmap', 'opening_hedge', 'opening_question',
    'closing_summary', 'closing_followup', 'closing_question', 'transitions_per_1k_chars',
    'you_per_1k_chars', 'your_per_1k_chars', 'you_can_per_1k_chars', 'you_might_want_per_1k_chars',
    'hedges_in_body_per_1k_chars', 'certainty_in_body_per_1k_chars', 'has_reference_section',
}
CANDIDATES = ('context_lightgbm', 'nonlexical_lightgbm', 'context_mlp')
INCUMBENT = 'ensemble_v1'


def previous_probabilities(rows, split):
    previous = pd.read_csv(BENCHMARK / f'{split}_predictions.csv.gz')
    np.testing.assert_array_equal(rows[KEYS + [TARGET]], previous[KEYS + [TARGET]])
    weights = json.loads((BENCHMARK / 'selection.json').read_text())['weights']
    return sum(previous[name].to_numpy() * weight for name, weight in weights.items())


def fit_candidate(name, values, train, *, val=None, steps=None):
    if name == 'context_mlp':
        return fit_neural(values, train, name, validation=val, epochs=steps or 35)
    model, predict = fit_lightgbm(values, train, validation=val, iterations=steps or 1200, context=True)
    return model, predict, steps if steps is not None else model.best_iteration_


def probability(predict, rows):
    return expit(predict(rows).astype(np.float64))


def validation_table(y, probabilities):
    configurations = [(name, 'single', p) for name, p in probabilities.items()]
    blends = {}
    for name in CANDIDATES:
        for weight in (.25, .50, .75):
            label = f'{name}:{weight:.2f}+{INCUMBENT}:{1-weight:.2f}'
            blends[label] = {name: weight, INCUMBENT: 1 - weight}
            p = weight * probabilities[name] + (1 - weight) * probabilities[INCUMBENT]
            configurations.append((label, 'blend', p))
    rows = [(name, kind, accuracy(y, p - .5).mean(), log_loss(y, p), roc_auc_score(y, p))
            for name, kind, p in configurations]
    table = pd.DataFrame(rows, columns=['model', 'type', 'accuracy', 'log_loss', 'roc_auc']).sort_values(
        ['accuracy', 'log_loss', 'model'], ascending=[False, True, True]
    )
    best_single = table.loc[table.type.eq('single') & table.model.ne(INCUMBENT), 'model'].iloc[0]
    best_blend = table.loc[table.type.eq('blend'), 'model'].iloc[0]
    return table, best_single, best_blend, blends[best_blend]


def write_duplicate_audit(data_dir, test):
    """Evaluate pairs whose two normalized response texts are absent from development."""
    answers = pd.read_csv(ROOT / 'results' / 'responses.csv.gz', usecols=['answer_id', 'model', 'split'])
    development = set(answers.loc[answers.split.ne('test') & answers.model.ne(HELD_OUT), 'answer_id'])
    test_ids = set(test.answer_id_a) | set(test.answer_id_b)
    seen, held = set(), {}
    answer_id = 0
    for i in range(2):
        parquet = pq.ParquetFile(data_dir / f'{i}.parquet')
        for batch in parquet.iter_batches(batch_size=256, columns=['completions']):
            for row in batch.to_pylist():
                for answer in row['completions'] or []:
                    if answer_id in development or answer_id in test_ids:
                        text = ' '.join(answer['response'].split()).casefold()
                        fingerprint = blake2b(text.encode('utf-8'), digest_size=16).digest()
                        if answer_id in test_ids:
                            held[answer_id] = fingerprint
                        else:
                            seen.add(fingerprint)
                    answer_id += 1
    assert held.keys() == test_ids
    repeated_ids = {answer_id for answer_id, fingerprint in held.items() if fingerprint in seen}
    overlap = test.answer_id_a.isin(repeated_ids) | test.answer_id_b.isin(repeated_ids)
    coverage = test.assign(repeated_response=overlap).groupby('held_out').repeated_response.agg(['size', 'sum'])
    coverage.rename(columns={'size': 'test_pairs', 'sum': 'repeated_response_pairs'}).to_csv(OUT / 'duplicate_counts.csv')
    model_names = test.columns.drop([*KEYS, TARGET, 'length_ratio'])
    metrics, intervals = evaluate_benchmark(test.loc[~overlap], model_names, baseline=INCUMBENT)
    pd.DataFrame(metrics, columns=['group', 'subset', 'model', 'pairs', 'prompts',
                                   'accuracy', 'roc_auc', 'log_loss']).to_csv(OUT / 'novel_text_metrics.csv', index=False)
    pd.DataFrame(intervals, columns=['group', 'subset', 'model', 'gain', 'lower_95', 'upper_95']).to_csv(
        OUT / 'novel_text_intervals.csv', index=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=default_data_dir())
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    values, train, val, test, config = load_data(args.data_dir, args.workers)
    features = config['feature_sets']['full']
    assert LEXICAL_TEMPLATES.issubset(features)
    assert not train.held_out.any() and not val.held_out.any()
    assert set(train.prompt_id).isdisjoint(val.prompt_id)
    assert set(pd.concat([train, val]).prompt_id).isdisjoint(test.prompt_id)
    strict_cols = [i for i, feature in enumerate(features) if feature not in LEXICAL_TEMPLATES]
    candidate_values = dict.fromkeys(CANDIDATES, values)
    candidate_values['nonlexical_lightgbm'] = values[:, strict_cols]
    OUT.mkdir(parents=True, exist_ok=True)

    val_prob = {INCUMBENT: previous_probabilities(val, 'validation')}
    train_sample = train.sample(n=min(len(train), len(val)), random_state=SEED)
    diagnostics, steps = [], {}
    for name in CANDIDATES:
        print(f'Validation training: {name}', flush=True)
        model, predict, steps[name] = fit_candidate(name, candidate_values[name], train, val=val)
        val_prob[name] = probability(predict, val)
        train_accuracy = accuracy(pair_labels(train_sample), probability(predict, train_sample) - .5).mean()
        val_accuracy = accuracy(pair_labels(val), val_prob[name] - .5).mean()
        diagnostics.append((name, steps[name], train_accuracy, val_accuracy, train_accuracy - val_accuracy))
        del model, predict

    table, single, blend, weights = validation_table(pair_labels(val), val_prob)
    table.to_csv(OUT / 'validation.csv', index=False)
    val[KEYS + [TARGET]].assign(**val_prob).to_csv(OUT / 'validation_predictions.csv.gz', index=False)
    pd.DataFrame(diagnostics, columns=['model', 'steps', 'train_sample_accuracy', 'validation_accuracy',
                                       'train_minus_validation']).to_csv(OUT / 'train_validation_gap.csv', index=False)
    selection = dict(best_candidate=single, best_new_blend=blend, weights=weights,
                     validation_winner=table.iloc[0].model, steps=steps,
                     features=features, nonlexical_features=[features[i] for i in strict_cols],
                     seed=SEED, train_pairs=len(train), validation_pairs=len(val))
    (OUT / 'selection.json').write_text(json.dumps(selection, indent=2) + '\n', encoding='utf-8')
    print(table.to_string(index=False), flush=True)

    test_prob = {INCUMBENT: previous_probabilities(test, 'test')}
    development = pd.concat([train, val]).sort_index()
    for name in dict.fromkeys([single, 'nonlexical_lightgbm', *weights]):
        if name == INCUMBENT:
            continue
        print(f'Refit on train + validation: {name}, {steps[name]} steps', flush=True)
        model, predict, _ = fit_candidate(name, candidate_values[name], development, steps=steps[name])
        test_prob[name] = probability(predict, test)
        if name == 'context_mlp':
            import torch
            torch.save(model, OUT / f'{name}.pt')
        else:
            model.booster_.save_model(str(OUT / f'{name}.txt'))
        del model, predict
    test_prob['ensemble_v2'] = sum(weight * test_prob[name] for name, weight in weights.items())
    tokens = values[:, features.index('n_tokens')].astype(np.float64)
    a, b = tokens[test.position_a], tokens[test.position_b]
    test = test.assign(length_ratio=np.maximum(a, b) / np.minimum(a, b), **test_prob)
    test = test[KEYS + [TARGET, 'length_ratio', *test_prob]]
    test.to_csv(OUT / 'test_predictions.csv.gz', index=False)
    metrics, ci = evaluate_benchmark(test, test_prob, baseline=INCUMBENT)
    scores = pd.DataFrame(metrics, columns=['group', 'subset', 'model', 'pairs', 'prompts',
                                          'accuracy', 'roc_auc', 'log_loss'])
    scores.to_csv(OUT / 'test_metrics.csv', index=False)
    pd.DataFrame(ci, columns=['group', 'subset', 'model', 'gain', 'lower_95', 'upper_95']).to_csv(
        OUT / 'test_intervals.csv', index=False
    )
    print(scores.to_string(index=False), flush=True)
    write_duplicate_audit(args.data_dir, test)


if __name__ == '__main__':
    main()
