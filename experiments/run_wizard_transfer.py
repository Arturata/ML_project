"""Select a style comparator by macro accuracy on three proxy unseen generators."""

import json

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import log_loss

from experiments.run_pairwise import ROOT, default_data_dir
from experiments.run_pairwise_benchmark import KEYS, TARGET, accuracy, evaluate_benchmark, fit_neural, load_data, pair_labels
from experiments.run_pairwise_stage2 import INCUMBENT, previous_probabilities


PROXIES = ('falcon-40b-instruct', 'gpt-3.5-turbo', 'wizardlm-13b')
CONFIGS = [('shared_mlp', .1, 14), ('relative_pair', .1, 10),
           ('relative_pair', .25, 10), ('relative_pair', .25, 18)]
OUT = ROOT / 'results' / 'pairwise' / 'wizard_transfer_v1'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    x, train, val, test, config = load_data(default_data_dir(), 8)
    models = pd.read_csv(ROOT / 'results/responses.csv.gz', usecols=['answer_id', 'model']).set_index('answer_id').model
    assert not train.held_out.any() and not val.held_out.any()
    assert set(train.prompt_id).isdisjoint(val.prompt_id)
    assert set(pd.concat([train, val]).prompt_id).isdisjoint(test.prompt_id)
    trials = []
    for proxy in PROXIES:
        def involves(rows):
            return rows.answer_id_a.map(models).eq(proxy) | rows.answer_id_b.map(models).eq(proxy)
        fit, hold = train.loc[~involves(train)], val.loc[involves(val)]
        assert len(hold) and len(fit) < len(train)
        for arch, drop, epochs in CONFIGS:
            state, score, _ = fit_neural(x, fit, arch, epochs=epochs, dropout=drop)
            logits = score(hold).astype(float)
            y = pair_labels(hold)
            acc = accuracy(y, logits).mean()
            trials.append((proxy, arch, drop, epochs, len(fit), len(hold), acc, log_loss(y, expit(logits))))
            print(proxy, arch, drop, epochs, round(acc, 5), flush=True)
            del state, score
    table = pd.DataFrame(trials, columns=['proxy','arch','dropout','epochs','fit_pairs','val_pairs','accuracy','loss'])
    table.to_csv(OUT / 'proxy_trials.csv', index=False)
    ranked = table.groupby(['arch','dropout','epochs'])[['accuracy','loss']].mean().reset_index().sort_values(
        ['accuracy','loss'], ascending=[False,True])
    best = ranked.iloc[0]
    selection = dict(architecture=best.arch, dropout=float(best.dropout), epochs=int(best.epochs),
                     proxies=PROXIES, macro_accuracy=float(best.accuracy), features=config['feature_sets']['full'],
                     prior_ensemble_weight=.5)
    (OUT/'selection.json').write_text(json.dumps(selection,indent=2))
    state, score, _ = fit_neural(x, pd.concat([train,val]).sort_index(), best.arch,
                                 epochs=int(best.epochs), dropout=float(best.dropout))
    torch.save(state, OUT/'candidate.pt')
    candidate = expit(score(test).astype(float))
    incumbent = previous_probabilities(test,'test')
    tokens = x[:,selection['features'].index('n_tokens')].astype(float)
    a, b = tokens[test.position_a], tokens[test.position_b]
    test = test.assign(length_ratio=np.maximum(a,b)/np.minimum(a,b), ensemble_v1=incumbent,
                       candidate=candidate, blend=(incumbent+candidate)/2)
    names = [INCUMBENT,'candidate','blend']
    test[KEYS+[TARGET,'length_ratio',*names]].to_csv(OUT/'test_predictions.csv.gz',index=False)
    metrics, ci = evaluate_benchmark(test,names,baseline=INCUMBENT)
    scores = pd.DataFrame(metrics,columns=['group','subset','model','pairs','prompts','accuracy','auc','log_loss'])
    scores.to_csv(OUT/'metrics.csv',index=False)
    intervals = pd.DataFrame(ci,columns=['group','subset','model','gain','lo','hi'])
    intervals.to_csv(OUT/'intervals.csv',index=False)
    print(ranked.to_string(index=False),scores.to_string(index=False),intervals.to_string(index=False),sep='\n')


if __name__ == '__main__':
    main()
