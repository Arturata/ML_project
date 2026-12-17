"""Read-only diagnostics for the published test pairs. No model training."""
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
WIZARD = "wizardlm-70b"


def hit(margin, gap):
    return 0.5 + 0.5 * np.sign(margin * gap)


def compare(group, baseline, name):
    """Paired bootstrap over prompts. Each sampled prompt contributes all its pairs."""
    delta = group.hit - baseline
    totals = delta.groupby(group.prompt_id).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(17)
    samples = []
    for _ in range(30):
        idx = rng.integers(len(totals), size=(100, len(totals)))
        wins, counts = totals[idx].sum(axis=1).T
        samples.extend(wins / counts)
    low, high = np.quantile(samples, [0.025, 0.975]) * 100
    print(f"  {name}: {baseline.mean():.2%}, ensemble delta {delta.mean()*100:+.2f} pp "
          f"(95% CI {low:+.2f} to {high:+.2f})")


def main():
    answers = pd.read_csv(RESULTS / "responses.csv.gz", index_col="answer_id")
    if answers.groupby("prompt_id").split.nunique().max() != 1:
        raise ValueError("A prompt spans multiple splits")
    train = answers.loc[answers.split.eq("train") & answers.model.ne(WIZARD)]
    means = train.groupby("model").overall_score.mean()
    test = answers.loc[answers.split.eq("test")]
    pairs = pd.read_csv(RESULTS / "pairwise/benchmark_v1/test_predictions.csv.gz")
    a, b = [test.loc[pairs[col]].reset_index(drop=True) for col in ("answer_id_a", "answer_id_b")]
    gap = pairs.overall_score
    wizard_a = a.model.eq(WIZARD)
    wizard_b = b.model.eq(WIZARD)
    if not (a.prompt_id.eq(pairs.prompt_id) & b.prompt_id.eq(pairs.prompt_id)
            & (a.overall_score - b.overall_score).eq(gap) & gap.ne(0)
            & (wizard_a ^ wizard_b).eq(pairs.held_out)).all():
        raise ValueError("Pair metadata disagrees with responses.csv.gz")

    pairs["hit"] = hit(pairs.ensemble - 0.5, gap)
    pairs["mlp"] = hit(pairs.shared_mlp - 0.5, gap)
    pairs["wizard_win"] = wizard_a.eq(gap.gt(0))
    pairs["generator"] = hit(a.model.map(means) - b.model.map(means), gap)
    for held_out, group in pairs.groupby("held_out"):
        print(f"held_out={held_out}, n={len(group)}, ensemble={group.hit.mean():.2%}")
        compare(group, group.mlp, "Shared MLP")
        if held_out:
            compare(group, group.wizard_win, "Always WizardLM")
            recalls = group.groupby("wizard_win").hit.mean()
            print(f"  WizardLM wins: {recalls[True]:.2%}, opponent wins: {recalls[False]:.2%}")
            print(f"  Balanced accuracy: {recalls.mean():.2%}")
        else:
            if group.generator.isna().any():
                raise ValueError("Missing training mean for a known model")
            compare(group, group.generator, "Generator training mean")


if __name__ == "__main__":
    main()
