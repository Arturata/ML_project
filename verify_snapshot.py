"""Check the archived benchmark using just the Python standard library."""

from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path


PAIRWISE = Path(__file__).resolve().parent / 'results' / 'pairwise'
BASELINE = PAIRWISE / 'baseline_v1'
BENCHMARK = PAIRWISE / 'benchmark_v1'
TARGET = 'overall_score'
PUBLISHED_SHA256 = {
    "lightgbm.txt": "9a45ca85c31cfdf170b13f326412d8ff03a79f466ad7864125788eaebcbda745",
    "shared_mlp.pt": "8e89fac7b145044484dc49cdf130eee9ec6a419520e46fd631f5c10e27c4a4ac",
    "test_predictions.csv.gz": "8a3932492f5c94b3d7a2fd473762a2ddd641481e3a46f898e53afc6247e036fb"
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pair_key(row):
    a, b = sorted((int(row['answer_id_a']), int(row['answer_id_b'])))
    return a, b


def hit(positive, score):
    signed = score if positive else -score
    return (signed > 0) + .5 * (signed == 0)


def verify():
    manifest = json.loads((BASELINE / 'manifest.json').read_text(encoding='utf-8'))
    selection = json.loads((BENCHMARK / 'selection.json').read_text(encoding='utf-8'))
    for path, field in [
        (BASELINE / 'catboost.cbm', 'baseline_model_sha256'),
        (BASELINE / 'test_predictions.csv.gz', 'test_predictions_sha256'),
        (PAIRWISE / 'ablation' / 'test_predictions.csv.gz', 'ablation_predictions_sha256'),
    ]:
        require(sha256(path) == manifest[field], f'SHA-256 mismatch: {path.name}')
    require(selection['baseline_model_sha256'] == manifest['baseline_model_sha256'], 'Baseline identity mismatch')
    models = {'lightgbm': 'lightgbm.txt', 'shared_mlp': 'shared_mlp.pt', 'difference_mlp': 'difference_mlp.pt'}
    for name, expected in PUBLISHED_SHA256.items():
        require(sha256(BENCHMARK / name) == expected, f'SHA-256 mismatch: {name}')
    weights = selection['weights']
    require(math.isclose(sum(weights.values()), 1.0), 'Ensemble weights must sum to one')
    components = weights.keys() | {selection['best_single']}
    for name in components:
        if name != 'catboost':
            require((BENCHMARK / models[name]).stat().st_size > 0, f'Missing checkpoint for {name}')
    model_names = sorted(components | {'catboost', 'ensemble'})

    with gzip.open(BASELINE / 'test_predictions.csv.gz', 'rt', newline='', encoding='utf-8') as stream:
        stored = list(csv.DictReader(stream))
    reference = {pair_key(row): row for row in stored}
    require(len(reference) == len(stored), 'Duplicate baseline pairs')

    counts, prompts, hits = defaultdict(int), defaultdict(set), defaultdict(float)
    with gzip.open(BENCHMARK / 'test_predictions.csv.gz', 'rt', newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            old = reference.pop(pair_key(row))
            require(all(row[k] == old[k] for k in ['prompt_id', 'answer_id_a', 'answer_id_b', 'held_out', TARGET]),
                    f'Pair or label mismatch: {pair_key(row)}')
            probability = 1 / (1 + math.exp(-float(old['margin'])))
            require(math.isclose(probability, float(row['catboost']), abs_tol=1e-12), 'Baseline prediction changed')
            ensemble = sum(weight * float(row[name]) for name, weight in weights.items())
            require(math.isclose(ensemble, float(row['ensemble']), abs_tol=1e-12), 'Ensemble prediction mismatch')
            group = 'held_out' if row['held_out'] == 'True' else 'known'
            gap = float(row[TARGET])
            require(gap != 0, 'Tied pair in the decisive test set')
            subsets = ['all_decisive']
            if float(row['length_ratio']) <= 1.10 and abs(gap) <= 1:
                subsets.append('similar_length_and_minimal_gap')
            for subset in subsets:
                key = group, subset
                counts[key] += 1
                prompts[key].add(row['prompt_id'])
                for model in model_names:
                    hits[(*key, model)] += hit(gap > 0, float(row[model]) - .5)
    require(not reference, 'Benchmark omits baseline pairs')

    with (BENCHMARK / 'test_metrics.csv').open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            key = row['group'], row['subset']
            require(int(row['pairs']) == counts[key] and int(row['prompts']) == len(prompts[key]),
                    f'Count mismatch: {key}')
            require(math.isclose(float(row['accuracy']), hits[(*key, row['model'])] / counts[key], abs_tol=1e-12),
                    f'Accuracy mismatch: {key}, {row["model"]}')
    print(f'Snapshot verified: {len(stored):,} test pairs, model SHA-256, blend weights and test accuracy.')


if __name__ == '__main__':
    verify()
