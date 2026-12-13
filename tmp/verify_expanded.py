import json, pathlib,io,base64
from PIL import Image
import pandas as pd,numpy as np
import matplotlib.pyplot as plt
P=pathlib.Path
p=P('tmp/expanded.ipynb')
doc=json.loads(p.read_text(encoding='utf8'))
c=doc['cells']
out=P('results/pairwise/reranking')
assert c[38]['execution_count'] and len(c[38]['outputs'])==3
for item in c[38]['outputs']:
    html=item['data']['text/html']
    print(html[:125],html.split('<h4>')[1].split('</h4>')[0])
    print(html.split('Исходные баллы')[1].split('</p>')[0])
for i in [16,34]:
    print(c[i]['outputs'][-1]['data']['text/plain'])
trials=pd.read_csv(out/'style_edits.csv.gz')
flips=trials[trials.flip].copy()
flips['margin']=np.minimum(abs(flips.before-.5),abs(flips.after-.5))
exec(''.join(c[4]['source']).split('assert answers')[0])
study="""examples=flips.sort_values('margin',ascending=False).drop_duplicates('edit').sort_values('edit')
fig,ax=plt.subplots(figsize=(10,3.8))
horizontal(ax)
ax.axvline(50,ls='--',lw=1,color=grey)
for i,r in enumerate(examples.itertuples()):
    v,w=r.before*100,r.after*100
    ax.annotate('',xy=(w,i),xytext=(v,i),arrowprops=dict(arrowstyle='-|>',lw=2,color=ink,shrinkA=6,shrinkB=6,mutation_scale=15))
    for val,color in [(v,grey),(w,teal)]:
        ax.scatter(val,i,s=72,color=color,zorder=3)
        ax.text(val+(1 if val>50 else -1),i,f'{val:.1f}%',ha='left' if val>50 else 'right',va='center',color=color,weight='bold')
ax.set(yticks=range(len(examples)),yticklabels=[f'{r.edit} · #{r.A}' for r in examples.itertuples()],xlim=(29,71),ylim=(2.55,-.55),xlabel='Вероятность победы A, %')
ax.set_title('Слева выигрывает B, справа A',pad=14)
ax.legend([plt.Line2D([],[],marker='o',ls='',color=k) for k in [grey,teal]],['До','После'],ncol=2,frameon=False,loc='upper right',bbox_to_anchor=(1.03,1.18))
finish(fig,'edit_examples')"""
def show():
    b=io.BytesIO()
    plt.gcf().savefig(b,format='png',dpi=105,bbox_inches='tight')
    c[38]['outputs'].insert(0,dict(output_type='display_data',metadata={},data={'image/png':base64.b64encode(b.getvalue()).decode()}))
plt.show=show
exec(study)
c[38]['source']=study.splitlines(True)+['\n']+c[38]['source'][1:]
def append(i,t):
    c[i]['source']+=['\n\n',t]
append(6-1,'В первой строке bard длиннее соперника на 116 токенов, но проигрывает полбалла. В третьей строке при разнице 127 токенов баллы равны. Из шести строк в оценку точности входят пять, а в пересчёт рейтинга входят все шесть.')
append(8,'На validation лучшая одиночная сеть набрала 65,70%, смесь с равными весами — 66,15%. Второе место у смеси 75/25 с 66,14%. Разрыв всего около 0,01 п. п., поэтому равные веса — практический выбор для этого прогона. Уникальность оптимума мы не установили.')
append(11,'Accuracy отвечает на вопрос, как часто модель угадывает победителя при пороге 50%. ROC AUC показывает, насколько хорошо прогноз разделяет пары с победами A и B при разных порогах. Logloss штрафует уверенные ошибки, и меньшее значение лучше. Вероятность 65% для конкретной пары и точность 65% по всей выборке имеют разный смысл.')
append(27,'Например, у ответа одна победа, одна ничья и одно поражение. Фактическая доля равна (1 + 0,5 + 0) / 3 = 50%. Если ансамбль дал 80%, 70% и 45%, среднее ожидание равно 65%, а остаток равен −15 п. п. Внутри запроса сортируем по остатку. При сравнении генераторов сначала усредняем их ответы внутри запроса, затем даём каждому запросу одинаковый вес.')
c[21]['source'].insert(0,'**Что показывает карта.** У размеров текста и группы повторов медиана |ρ| равна 0,40. Например, доля уникальных слов зависит от того, сколько текста успел написать автор. Группы не независимы, поэтому часть общей информации может распределиться между ними при расчёте SHAP.\n\n')
c[37]['source'].insert(0,'**Как читать сдвиг.** После объединения строк медиана изменения вероятности составила −4,46 п. п. В 15,9% сравнений лидерство перешло от A к B и лишь в 1,5% в обратную сторону. Для снятия выделения медиана близка к нулю (−0,30 п. п.), а доступно всего 42 редактируемых ответа. Здесь особенно легко переоценить отдельный удачный пример.\n\n')
nc=ni=0
for item in c:
    if item['cell_type']=='code':
        nc+=1
        assert item['execution_count']==nc
        compile(''.join(item['source']),'notebook','exec')
        for o in item['outputs']:
            assert o['output_type']!='error'
            if 'image/png' in o.get('data',{}):
                Image.open(io.BytesIO(base64.b64decode(o['data']['image/png']))).verify()
                ni+=1
print(nc,ni)
import nbformat
nbformat.validate(nbformat.from_dict(doc))
P('tmp/ready.ipynb').write_text(json.dumps(doc,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
