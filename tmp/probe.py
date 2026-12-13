import sys,json,pathlib
sys.path.insert(0,'.')
n=json.loads(pathlib.Path('Pairwise_final.ipynb').read_text(encoding='utf8'))
s=lambda i: ''.join(n['cells'][i]['source'])
exec(s(1))
from catboost import CatBoostClassifier
from lightgbm import Booster
from types import SimpleNamespace
cat=CatBoostClassifier().load_model(str(out/'catboost_1.cbm'))
light=SimpleNamespace(booster_=Booster(model_file=str(BENCHMARK/'lightgbm.txt')))
state=torch.load(BENCHMARK/'shared_mlp.pt',map_location='cpu',weights_only=True)
weights=json.loads((BENCHMARK/'selection.json').read_text())['weights']
exec(s(9).split('from run_pairwise_ablation')[0])
import pyarrow.parquet as pq
exec('def extract'+s(18).split('def extract')[1].split('texts=')[0])
test['ensemble']=pd.read_csv(out/'test_pairs.csv.gz').ensemble.values
decisive=test[test[TARGET].ne(0)]
import re
import run_pairwise as rp
src=json.loads((ROOT/'ML_final.ipynb').read_text(encoding='utf8'))
rp.load_extractor('\n\n'.join(''.join(src['cells'][i]['source']) for i in (4,5,6)))
def vector(t):
    d=rp.extract_features(t)
    return np.array([d[f] for f in features],dtype=np.float32)

oriented=pd.concat([pd.DataFrame(dict(A=decisive['answer_id_'+i],B=decisive['answer_id_'+j],
                                     before=decisive.ensemble if i=='a' else 1-decisive.ensemble))
                    for i,j in [('a','b'),('b','a')]],ignore_index=True)
pool=oriented[oriented.A.map(answers.n_tokens).between(40,180)]
raw_text=extract(set(pool.A))
def transform(t):
    if any(s in t for s in ['~~~',chr(96),'$$','http','***']): return
    if len(re.findall(r'(?m)^[-•] +\w',t))>=3:
        yield 'Убрать маркеры',re.sub(r'(?m)^[-•] +(?=\w)','',t)
    if re.search(r'\n[ \t]*\n',t):
        yield 'Объединить абзацы',re.sub(r'\s*\n\s*',' ',t)
    if re.search(r'\*\*[^*\n]+\*\*',t):
        yield 'Снять выделение',re.sub(r'\*\*([^*\n]+)\*\*',r'\1',t)
changes=[]
for aid in sorted(raw_text):
    t=raw_text[aid][1]
    for label,u in transform(t):
        assert re.findall(r'\w+',t)==re.findall(r'\w+',u)
        changes.append((aid,label,u))
variants=pd.DataFrame(changes,columns=['A','edit','after_text'])
edited_x=np.stack([vector(t) for t in variants.after_text])
trials=pool.merge(variants.reset_index(),on='A')
other=x[answers.index.get_indexer(trials.B)]
trials['after']=predict_pair(edited_x[trials['index']],other)[:,1]
trials['flip']=(trials.before-.5)*(trials.after-.5)<0
trials['delta']=100*(trials.after-trials.before)
flips=trials[trials.flip].copy()
flips['margin']=np.minimum(abs(flips.before-.5),abs(flips.after-.5))
print(trials.groupby('edit').flip.agg(['size','sum']))
for k,g in flips.groupby('edit'):
 for r in g.nlargest(4,'margin').itertuples():print(k,r.A,r.B,round(r.before,3),round(r.after,3),raw_text[r.A][0][:90],repr(raw_text[r.A][1][:105]))

