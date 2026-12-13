import json,pathlib
P=pathlib.Path
doc=json.loads(P('Pairwise_final.ipynb').read_text(encoding='utf8'))
c=doc['cells']
result=[]
def push(i):result.append(c[i])
def cell(s,kind='markdown'):
    item=dict(cell_type=kind,metadata={},id=f'study-{len(result)}',source=s.strip().splitlines(True))
    if kind=='code':item.update(outputs=[],execution_count=None)
    result.append(item)
def code(s):cell(s,'code')
def source(i):return ''.join(c[i]['source'])
push(0)
cell(r"""## От баллов к выбору между ответами

В первой постановке мы пытались восстановить абсолютный балл каждого ответа. Ошибка на один балл могла означать как верное, так и неверное ранжирование. Например, для оценок 9 и 8 прогнозы 8 и 7 сохраняют победителя, а 8 и 9 меняют его. Средняя абсолютная ошибка в обоих случаях равна 1. Поэтому теперь измеряем долю правильно упорядоченных пар.

**Единица сравнения — два ответа на одну инструкцию.** GPT-4 уже выставил каждому ответу балл overall_score. Мы восстанавливаем предпочтение по разности баллов. Прямого голосования GPT-4 между двумя текстами в этом эксперименте нет. Общий запрос фиксирует задачу, но ответы всё ещё могут различаться по полноте, фактической точности и соблюдению инструкции.

1. Сначала разделяем запросы и строим пары внутри каждого раздела.
2. Подбираем модель на знакомых генераторах и проверяем перенос на WizardLM-70B.
3. Разбираем прогноз по группам признаков и проверяем, какие связи сохраняются при близкой длине.
4. Сравниваем два разных эксперимента. В первом меняем способ подсчёта рейтинга исходных ответов. Во втором редактируем оформление текста и повторяем прогноз с тем же соперником.

**Что доступно модели.** Из каждого ответа извлекаем 84 числа. Идентификаторы, названия генераторов, источник, текст запроса и баллы не входят в признаки. Некоторые признаки зависят от конкретных выражений, поэтому они могут косвенно выдавать тему или автора. Отложенные запросы и генератор помогают оценить масштаб этой проблемы, но не исключают её полностью.""")
push(1)
cell(r"""### Как получились выборки

Из 255 864 исходных ответов после исключения 252 пустых осталось 255 612. У одинаковых инструкций после удаления крайних пробелов один prompt_id. Воспроизводим сохранённое разбиение по запросам примерно 70 / 15 / 15. Близкие перефразировки при такой группировке могут попасть в разные части.

Для $n$ ответов получаем $n(n-1)/2$ пар. Обычно это четыре ответа и шесть сравнений. Если инструкция встретилась дважды и сохранились восемь ответов, будет уже 28 сравнений. Каждый такой запрос сильнее влияет на общую точность. Чтобы учесть зависимость пар при расчёте интервалов, пересэмплируем целые запросы.

**Две проверки переноса.** В первой оба ответа принадлежат знакомым генераторам. Во второй хотя бы один ответ дал WizardLM-70B. Пары с ним исключены из подбора и финального обучения. В одном тестовом запросе могут встретиться оба типа пар, поэтому число запросов по типам складывать нельзя. В таблице последние три столбца вместе дают все пары.""")
style,plot=source(7).split('fig, ax = plt.subplots',1)
code(style+"""
assert answers.groupby('prompt_id').split.nunique().max()==1
assert answers.index.is_unique
summary=answers.groupby('split').agg(Запросы=('prompt_id','nunique'),Ответы=('model','size')).loc[['train','val','test']]
summary['Все пары']=pairs.groupby('split').size()
tie=pairs[TARGET].eq(0)
assert pairs[TARGET].notna().all()
for label,mask in [('Ничьи',tie),('Знакомые',~tie & ~pairs.held_out),('С Wizard',~tie & pairs.held_out)]:
    summary[label]=pairs[mask].groupby('split').size()
assert (summary.iloc[:,-3:].sum(axis=1)==summary['Все пары']).all()
display(summary)
fig,ax=plt.subplots(figsize=(10,2.65))
offset=np.zeros(3)
for label,color in [('Знакомые',teal),('С Wizard',ink),('Ничьи',grey)]:
    width=100*summary[label].values/summary['Все пары'].values
    ax.barh(summary.index,width,left=offset,color=color,label=label,height=.63)
    for j,w in enumerate(width):
        ax.text(offset[j]+w/2,j,f'{w:.1f}%',ha='center',va='center',color='white',weight='bold')
    offset+=width
ax.set(xlim=(0,100),xticks=[])
ax.invert_yaxis()
ax.legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,0))
ax.set_title('Из каких сравнений состоит каждый раздел',pad=12)
finish(fig,'split_composition')""")
cell(r"""### Один реальный запрос в числах

Для каждой пары случайно назначаем стороны A и B с фиксированным seed. Обозначим разницу баллов через $\Delta=s_A-s_B$. Если $\Delta>0$, метка равна 1. Если $\Delta<0$, метка равна 0. Ничьи сохраняем для анализа рейтинга. Ниже показаны все шесть сравнений первого подходящего тестового запроса с четырьмя ответами, ничьёй и участием WizardLM-70B. Буквы каждый раз относятся к позициям в конкретной строке.""")
code("""demo_id=test.groupby('prompt_id').filter(lambda g: len(g)==6 and g.held_out.any() and g[TARGET].eq(0).any()).prompt_id.iloc[0]
demo=test[test.prompt_id.eq(demo_id)].copy()
print('Запрос',demo_id)
for side in ['a','b']:
    ids=demo['answer_id_'+side]
    demo[side.upper()]=ids.map(answers.model)+' · '+ids.map(answers.overall_score).astype(str)
    demo['Токены '+side.upper()]=ids.map(answers.n_tokens)
demo['Δ токенов']=demo['Токены A']-demo['Токены B']
demo['Δ баллов']=demo[TARGET]
demo['Выше']=np.select([demo[TARGET]>0,demo[TARGET]<0],['A','B'],'ничья')
display(demo[['A','B','Δ токенов','Δ баллов','Выше']].reset_index(drop=True))""")
push(2)
cell(r"""### Как выбирали архитектуру

В предыдущем поиске обучили четыре модели на 194 497 парах train. На 41 551 паре validation проверили одиночные модели и смеси двух моделей с весами 25/75, 50/50 и 75/25. Сортировали по точности, при совпадении предпочитали меньший Logloss. Ниже используем сохранённые результаты поиска. Тогда CatBoost был полноразмерным. Для текущего сравнения на тесте мы отдельно обучаем один CatBoost с одним деревом.

**Почему эти две модели можно сочетать.** LightGBM видит разности $d=x_A-x_B$. Для его сырого выхода $f$ вычисляем $\sigma((f(d)-f(-d))/2)$. Та же симметризация применяется к CatBoost. Общая нейросеть вычисляет по одному числу $h(x)$ для каждого ответа, затем берём $\sigma(h(x_A)-h(x_B))$. Здесь $\sigma$ переводит число в вероятность. Среднее двух вероятностей даёт прогноз ансамбля. Перестановка ответов меняет $p$ на $1-p$, поэтому выбор не зависит от обозначений A и B.""")
code("""search=pd.read_csv(BENCHMARK/'validation.csv')
best=search.iloc[0]
fig,ax=plt.subplots(figsize=(10,3))
for j,kind in enumerate(['single','ensemble']):
    part=search[search.type.eq(kind)].sort_values('accuracy')
    ax.scatter(part.accuracy*100,j+np.linspace(-.18,.18,len(part)),color=[grey,teal][j],s=62)
ax.scatter(best.accuracy*100,1.18,s=190,marker='*',color=orange,zorder=3)
ax.set(yticks=[0,1],yticklabels=['Одиночные модели','Смеси двух моделей'],ylim=(-.45,1.48),xlabel='Точность на validation, %')
horizontal(ax)
ax.set_title('Поиск на validation   •   одна точка на конфигурацию')
finish(fig,'validation_search')
display(search.groupby('type',sort=False).head(3).assign(accuracy=lambda t:100*t.accuracy).rename(columns={'accuracy':'Accuracy, %'}).round(4))""")
push(3)
push(4)
push(5)
push(6)
code('fig, ax = plt.subplots'+plot)

cell(r"""### Что означает «трудный WizardLM-70B»

Это подвыборка сравнений с участием конкретного генератора. Сложность запроса мы не оценивали. Сначала оставляем пары с разными баллами. Затем проверяем два условия.

* **Близкая длина.** Отношение большего числа токенов к меньшему не превышает 1,10. Для 100 и 110 токенов условие выполнено, для 100 и 111 уже нет.
* **Небольшой разрыв.** Абсолютная разница оценок не превышает одного балла. Оценки 8 и 9 подходят, 7 и 9 не подходят.

На графике две средние строки применяют по одному фильтру к полной группе. Нижняя строка требует выполнения обоих условий. Разрыв баллов известен только после оценивания, поэтому этот фильтр годится для анализа ошибок. Использовать его для прогноза на новом запросе нельзя.""")
code("""slices=[]
for held,label in [(False,'Знакомые генераторы'),(True,'С WizardLM-70B')]:
    part=decisive[decisive.held_out.eq(held)]
    close=part.length_ratio.le(1.10)
    small=part[TARGET].abs().le(1)
    for title,mask in [('Все решающие',close|~close),('Близкая длина',close),('Разрыв ≤ 1',small),('Оба условия',close & small)]:
        sub=part[mask]
        def hit(m):
            signed=(sub[m]-.5)*sub[TARGET]
            return 100*((signed>0).mean()+.5*(signed==0).mean())
        slices.append([label,title,len(sub),sub.prompt_id.nunique(),hit('catboost'),hit('ensemble')])
difficulty=pd.DataFrame(slices,columns=['Группа','Условие','Пар','Запросов','CatBoost','Ансамбль'])
fig,axes=plt.subplots(1,2,figsize=(12,3.8),sharex=True)
for ax,(label,d) in zip(axes,difficulty.groupby('Группа',sort=False)):
    horizontal(ax)
    for j,col in enumerate(['CatBoost','Ансамбль']):
        for k,v in enumerate(d[col]):
            y=k+.22*(j-.5)
            color=[grey,teal][j]
            ax.plot([50,v],[y,y],lw=4,color=color,solid_capstyle='round')
            ax.text(v+.55,y,f'{v:.1f}',va='center',color=color,fontsize=9)
    ax.set(yticks=range(4),yticklabels=[f'{t}  ·  {n:,}' for t,n in zip(d.Условие,d.Пар)],xlim=(49,70),ylim=(3.5,-.55),xlabel='Точность, %')
    ax.set_title(label)
fig.legend([plt.Line2D([],[],color=k,lw=4) for k in [grey,teal]],['CatBoost','Ансамбль'],loc='upper center',ncol=2,frameon=False)
fig.subplots_adjust(top=.74)
fig.tight_layout(rect=(0,0,1,.89))
fig.savefig(out/'difficulty.png',dpi=155,bbox_inches='tight')
plt.show()
plt.close(fig)
display(difficulty.round(2))""")
cell("""В группе WizardLM-70B после пересечения фильтров остаётся **447 пар из 400 запросов**. Обе модели набрали 55,15%. Интервал разницы от −4,28 до +4,47 п. п. допускает выигрыш любой модели. Равенство средних также не означает совпадения прогнозов на каждой паре.""")
push(8)
first,second=source(9).split('sample = decisive.sample',1)
cell("""### Как сформированы шесть групп признаков

Здесь под «кластерами» понимаем смысловые группы. Их задают правила в функции family. Автоматической кластеризации по корреляции и подбора групп по тестовым баллам не было. Правила проверяются сверху вниз до первого совпадения.

1. В первую группу попадают признаки из готового списка размеров текста и его частей.
2. Второй список объединяет речевые шаблоны и обращения.
3. Для остальных имён ищем признаки списков, заголовков, строк, абзацев и таблиц.
4. Затем проверяем повторы, серии и разнообразие.
5. Следом выделяем разметку, ссылки и цитаты.
6. Оставшиеся признаки образуют смешанную группу. Её вклад нельзя целиком приписывать пунктуации.

Например, длина абзаца может относиться и к размеру, и к структуре. Приоритет первого правила исключает двойной учёт. Ниже приведён полный состав групп. Для проверки их сходства берём до 20 000 ответов знакомых генераторов только из train. В каждой ячейке карты показана медиана модулей ранговых корреляций между отдельными признаками. На диагонали сравниваем разные признаки одной группы. Константы пропускаем. Низкая медиана допускает отдельные сильные связи.""")
code(first+"""
assert len(families)==families.index.nunique()==84 and len(groups)==6
families.rename_axis('feature').rename('group').to_csv(out/'feature_groups.csv',encoding='utf-8-sig')
train_x=answers.loc[answers.split.eq('train') & answers.model.ne(HELD_OUT),features]
corr=train_x.sample(min(20000,len(train_x)),random_state=SEED).corr(method='spearman').abs().to_numpy()
np.fill_diagonal(corr,np.nan)
matrix=np.array([[np.nanmedian(corr[np.ix_(i,j)]) for j in groups.values()] for i in groups.values()])
fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.3),gridspec_kw={'width_ratios':[1.2,1]})
counts=families.value_counts().reindex(groups)
labels=[f'{i+1}. {g}' for i,g in enumerate(groups)]
horizontal(ax)
ax.barh(labels,counts,color=teal,height=.57)
ax.bar_label(ax.containers[0],padding=5)
ax.set_xlim(0,counts.max()+4)
ax.invert_yaxis()
ax.set_title('Состав 84 признаков')
bx.imshow(matrix,cmap='Blues',vmin=0,vmax=matrix.max())
bx.set(xticks=range(6),yticks=range(6),xticklabels=range(1,7),yticklabels=range(1,7))
bx.set_title('Медиана |ρ| между признаками')
for (i,j),v in np.ndenumerate(matrix):
    bx.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if v>.56*matrix.max() else ink)
finish(fig,'feature_groups')
for name,idx in groups.items():
    display(HTML(f'<p><b>{name} · {len(idx)}</b><br>'+ ', '.join(f'<code>{escape(features[i])}</code>' for i in idx)+'</p>'))""")
cell("""### Как читать SHAP

Начинаем с пары из обучающей части и в случайном порядке переносим в неё группы признаков объясняемой пары. После каждого шага измеряем изменение вероятности. Например, переход с 52% до 58% даёт группе +6 п. п. на этой траектории. Усреднение по порядкам распределяет взаимодействия между группами. Средний модуль показывает масштаб влияния, а знак конкретного вклада показывает, какой стороне он помог. Смешанная комбинация признаков может не соответствовать реальному тексту. Поэтому далее отдельно проверяем правки на самих ответах.""")
code('sample = decisive.sample'+second)
for i in range(10,20):push(i)
cell("""## 6. Меняется ли выбор после правки оформления?

В предыдущем разделе все тексты оставались исходными. Теперь фиксируем запрос и ответ B, редактируем только A и заново вычисляем все 84 признака. Оценки GPT-4 есть **только для исходных текстов**. После правки наблюдаем выбор ансамбля. Это проверка чувствительности модели, которая не устанавливает, как проголосовал бы GPT-4.

Берём решающие тестовые пары. Каждый ответ по очереди может стать A, если в нём от 40 до 180 токенов. Пропускаем тексты с обратными кавычками, тильдами в тройках, двойным знаком доллара, http или тройными звёздочками. Каждую применимую операцию выполняем отдельно с исходной версии.

* Убираем ведущие дефисы и маркеры • перед словами при наличии хотя бы трёх таких строк.
* Если есть пустая строка, заменяем все переносы с окружающими пробелами одним пробелом.
* Снимаем парные двойные звёздочки вокруг фрагментов в пределах строки.

Проверяем посимвольное совпадение последовательности слов и чисел. Формат может быть частью инструкции, а переносы могут задавать границы пунктов. Эта проверка сама по себе не гарантирует сохранения качества. Смена победителя засчитывается только при строгом переходе через 50%.""")
code(P('tmp/probe.py').read_text(encoding='utf8').split('decisive=test[test[TARGET].ne(0)]\n')[1].split("print(trials.groupby")[0]+"""
trials['prompt_id']=trials.A.map(answers.prompt_id)
trials.drop(columns=['after_text','index']).to_csv(out/'style_edits.csv.gz',index=False)
effects=trials.groupby('edit').agg(Запросов=('prompt_id','nunique'),Ответов=('A','nunique'),Сравнений=('flip','size'),Смен=('flip','sum'),Доля=('flip','mean'),Сдвиг=('delta','median'))
effects.Доля*=100
display(effects.rename(columns={'Доля':'Смены, %','Сдвиг':'Медиана Δ, п. п.'}).round(2))""")

cell("""### В какую сторону меняется выбор

Каждая строка эксперимента соответствует одной правке A против одного B. Один A может участвовать несколько раз с разными соперниками. Проценты считаем от всех применимых сравнений данного типа. Частоты относятся к разным наборам ответов, поэтому по ним нельзя выбирать универсальный способ редактирования.""")
code("""fig,(ax,bx)=plt.subplots(1,2,figsize=(12,3.5))
for i,(name,g) in enumerate(trials.groupby('edit')):
    low,mid,high=g.delta.quantile([.1,.5,.9])
    ax.plot([low,high],[i,i],lw=5,color='#b4dcd9',solid_capstyle='round')
    ax.scatter(mid,i,s=65,color=teal,zorder=3)
    for sign,color,shift in [(-1,orange,-.16),(1,teal,.16)]:
        rate=100*(g.flip & (sign*g.delta>0)).mean()
        bx.barh(i+shift,rate,height=.27,color=color)
        bx.text(rate+.2,i+shift,f'{rate:.1f}%',va='center',fontsize=10)
for a in [ax,bx]:
    horizontal(a)
    a.set_ylim(2.6,-.65)
ax.axvline(0,color=grey,ls='--')
ax.set(yticks=range(3),yticklabels=effects.index,xlabel='Изменение P(A), п. п.')
ax.set_title('Медиана и диапазон от 10-го до 90-го перцентиля',fontsize=11)
bx.set(yticks=[],xlim=(0,19),xlabel='Доля сравнений, %')
bx.set_title('Смена победителя   •   A → B  /  B → A',fontsize=11)
bx.legend([plt.Rectangle((0,0),1,1,color=k) for k in [orange,teal]],['A → B','B → A'],frameon=False,loc='lower right')
finish(fig,'edit_effects')""")
cell("""### Три примера из UltraFeedback

В каждой категории берём смену, у которой меньшая из двух дистанций до порога 50% максимальна. Так исключаем примеры, где выбор изменился из-за округления. Это намеренно яркие случаи. В карточках сохранена исходная разметка, чтобы были видны пробелы, маркеры и звёздочки. Под текстами приведены несколько изменившихся признаков. Их одновременное изменение не позволяет выделить вклад каждого по отдельности.""")
code("""examples=flips.sort_values('margin',ascending=False).drop_duplicates('edit').sort_values('edit')
opponents=extract(set(examples.B))
def box(title,t):
    return f'<div style="flex:1;min-width:240px;background:#eff5f7;color:#182c46;padding:14px;border-radius:8px"><b>{title}</b><div style="white-space:pre-wrap;overflow-wrap:anywhere;margin-top:8px">{escape(t)}</div></div>'
for _,r in examples.iterrows():
    a_id,b_id=int(r.A),int(r.B)
    prompt,t=raw_text[a_id]
    u=r.after_text
    b_text=opponents[b_id][1]
    original=vector(t)
    np.testing.assert_allclose(original,x[answers.index.get_loc(a_id)],atol=1e-6)
    changed=edited_x[int(r['index'])]
    check=predict_pair(np.stack([original,changed]),np.repeat(x[[answers.index.get_loc(b_id)]],2,axis=0))[:,1]
    np.testing.assert_allclose(check,[r.before,r.after],atol=2e-6)
    winner=lambda p:'A' if p>.5 else 'B'
    info=' · '.join(f'{side} #{idx} ({answers.at[idx,"model"]}) — {answers.at[idx,"overall_score"]:g}/10' for side,idx in [('A',a_id),('B',b_id)])
    title=f'{r.edit} · запрос {answers.at[a_id,"prompt_id"]}'
    verdict=f'Ансамбль выбрал {winner(r.before)} → {winner(r.after)}. Вероятность победы A изменилась на {r.delta:+.1f} п. п.'
    diff=[f'{f} {v:g} → {w:g}' for f,v,w in zip(features,original,changed) if v!=w]
    display(HTML(f'<h3>{title}</h3><p><b>Запрос</b> {escape(prompt)}</p><p>Исходные баллы GPT-4 · {escape(info)}</p><h4>{verdict}</h4>'
                 +'<div style="display:flex;gap:10px;flex-wrap:wrap">'+box(f'A до · {r.before:.1%}',t)+box(f'A после · {r.after:.1%}',u)+'</div>'
                 +f'<p>Изменилось {len(diff)} из 84 признаков. Первые по порядку в матрице</p><p><code>{escape(" · ".join(diff[:6]))}</code></p>'
                 +'<details><summary>Показать неизменный ответ B</summary>'+box('B',b_text)+'</details>'))""")
cell("""**Что видно в примерах.** В вопросе для интервью объединение абзацев ослабило позицию A. В задании с логическим выводом похожий сдвиг возник после удаления маркеров списка. В примере про климат снятие выделения, наоборот, помогло A. Пользователь прямо просил разметку Markdown, поэтому рост вероятности здесь особенно важно отличать от улучшения ответа. Модель не читает инструкцию и не проверяет, соблюдён ли запрошенный формат.""")
push(20)
result[-1]['source'].append('\n\nВ эксперименте с оформлением выбор ансамбля изменился в 1 972 из 11 360 сравнений после объединения строк (17,4%), в 70 из 461 после удаления маркеров (15,2%) и в 10 из 108 после снятия выделения (9,3%). Чтобы оценить реакцию GPT-4, нужна новая слепая оценка исходной и изменённой версий при неизменном сопернике и случайном порядке показа.')
push(21)
doc['cells']=result
P('tmp/expanded.ipynb').write_text(json.dumps(doc,ensure_ascii=False,indent=1),encoding='utf8')
exec(P('tmp/one_runner.py').read_text().replace('tmp/one.ipynb','tmp/expanded.ipynb'))

