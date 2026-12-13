import contextlib, io, json
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import IPython.display
p=Path('tmp/ten.ipynb')
d=json.loads(p.read_text(encoding='utf8'))
env={'__name__':'__main__'}
n=0
for i,c in enumerate(d['cells']):
    if c['cell_type']!='code': continue
    n+=1
    print('Running cell',i,flush=True)
    outputs=[]; buf=io.StringIO()
    def flush():
        if buf.tell():
            outputs.append(dict(output_type='stream',name='stdout',text=buf.getvalue()))
            buf.seek(0);buf.truncate()
    def show(*items):
        flush()
        for item in items:
            data={'text/plain':repr(item)}
            if hasattr(item,'_repr_html_'): data['text/html']=item._repr_html_()
            outputs.append(dict(output_type='display_data',metadata={},data=data))
    import matplotlib.pyplot as plt, base64
    def image():
        flush()
        b=io.BytesIO()
        plt.gcf().savefig(b,format='png',dpi=105,bbox_inches='tight')
        outputs.append(dict(output_type='display_data',metadata={},data={'image/png':base64.b64encode(b.getvalue()).decode()}))
    plt.show=image
    IPython.display.display=show
    with contextlib.redirect_stdout(buf): exec(compile(''.join(c['source']),f'cell-{i}','exec'),env)
    flush();c['execution_count']=n;c['outputs']=outputs
    p.write_text(json.dumps(d,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
print('Notebook complete')
