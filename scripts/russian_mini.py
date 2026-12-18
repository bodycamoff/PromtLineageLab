"""Build tiny train-derived fixtures for the converter. Run python -m scripts.russian_mini."""
import csv
import hashlib
import random
from pathlib import Path
from app.conversion import Plan, read_table, convert, summary
REPOS={
'rsg':('RussianNLP/russian_super_glue','53cb9d7f38b34c308a2eea3f4797f9edc7947d8b'),
'mera':('ai-forever/MERA','e9628afed9c1da102066e80e9e844621613fa3cf'),
'reviews':('ai-forever/ru-reviews-classification','0f67d914f396ce22917dc6463ec619799b3b08d2'),
}
import httpx, io, zipfile, json
def download(name,path,limit):
    repo,rev=REPOS[name]
    url=f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}'
    with httpx.stream('GET',url,headers={'Range':f'bytes=0-{limit-1}','Accept-Encoding':'identity'},follow_redirects=True,timeout=24) as r:
        if r.status_code not in (200,206): raise ValueError(r.status_code)
        buf=bytearray()
        for b in r.iter_raw(4096):
            buf.extend(b[:limit-len(buf)])
            if len(buf)>=limit: break
    if path.endswith('.zip'):
        z=zipfile.ZipFile(io.BytesIO(buf))
        filename=next(k for k in z.namelist() if k.endswith('train.jsonl'))
        with z.open(filename) as f: return f.read(128*1024)
    return bytes(buf)

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/russian-mini'
CATALOG=[]
def rows(repo,path):
    data=download(repo,path,1048576 if repo=="rsg" else 131072)
    for b in data.split(b'\n')[:-1]:
        if b.strip():
            yield json.loads(b)

def save(name,desc,items,source,labels=(),metric='accuracy'):
    seen=set()
    bins={k:[] for k in labels or ['qa']}
    n=24//len(bins)
    for row in items:
        key=tuple(v for k,v in row.items() if k not in ('label','id','answer'))
        bucket=bins[row.get('label','qa')]
        if key in seen or len(bucket)>=n or any(not str(v).strip() for v in row.values()): continue
        seen.add(key)
        if labels:
            row['split']='train' if len(bucket)<n//2 else 'dev' if len(bucket)<n- max(1,n//4) else 'test'
        bucket.append(row)
        if all(len(b)==n for b in bins.values()): break
    data=sum(bins.values(),[])
    if len(data)!=24:
        raise ValueError((name,{k:len(v) for k,v in bins.items()}))
    random.Random(42).shuffle(data)
    roles={'id':'id','split':'split','label':'reference','answer':'reference'}
    cfg=Plan(name=name,description=desc,kind='classification' if labels else 'extractive_qa',
             primary=metric,labels=list(labels),columns=[dict(source=k,name=k,role=roles.get(k,'input')) for k in data[0]])
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(data[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
    blob=buf.getvalue().encode('utf-8-sig')
    file=OUT/(name+'.csv')
    doc=convert(*read_table(file.name,blob),cfg)
    sizes=summary(doc)['sizes']
    (OUT/'settings').mkdir(parents=True,exist_ok=True)
    file.write_bytes(blob)
    (OUT/'settings'/(name+'.json')).write_text(cfg.model_dump_json(indent=2),encoding='utf-8')
    CATALOG.append(dict(file=file.name,source=source,sizes=sizes,sha256=hashlib.sha256(blob).hexdigest()))
    print(name,sizes,len(blob),flush=True)

def build():
    local='data/studies/rucos-v2-01/development.json'
    if (ROOT/local).exists():
        src=json.loads((ROOT/local).read_text(encoding='utf-8'))
        def rucos():
            for split in ('train','dev'):
                part=[r for r in src['examples'] if r['split']==split and len(r['references'])==1]
                for r in part[:12]:
                    yield dict(id=r['id'],**r['inputs'],answer=r['references'][0],split=split)
        save('RuCoS','Замени @placeholder именем или названием из текста. Верни только пропущенный фрагмент.',
             rucos(),local,metric='token_f1')
    path='train.jsonl'
    save('RuReviews','Определи тональность отзыва. Верни positive, neutral или negative.',
         (dict(id=str(r['id']),text=r['text'],label=r['label_text']) for r in rows('reviews',path)),
         'reviews/'+path,['positive','neutral','negative'],'macro_f1')
    for name,desc,labs in [
        ('TERRa','Следует ли гипотеза из посылки? Верни entailment или not_entailment.',['entailment','not_entailment']),
        ('RCB','Определи отношение гипотезы к тексту. Верни entailment, contradiction или neutral.',['entailment','contradiction','neutral']),
        ('PARus','Выбери подходящую причину или следствие. Верни A или B.',['A','B'])]:
        path='data/'+name+'.zip'
        def examples():
            for r in rows('rsg',path):
                if name=='PARus':
                    q={'cause':'Какая причина?','effect':'Какое следствие?'}[r['question']]
                    yield dict(id=str(r['idx']),premise=r['premise'],question=q,A=r['choice1'],B=r['choice2'],label='AB'[int(r['label'])])
                else:
                    yield dict(id=str(r['idx']),premise=r['premise'],hypothesis=r['hypothesis'],label=r['label'])
        save(name,desc,examples(),'rsg/'+path,labs)
    for name in ['ruOpenBookQA','MathLogicQA','ruMMLU']:
        path='data/'+name.lower()+'/train.jsonl'
        def choices():
            for r in rows('mera',path):
                x=r['inputs']
                yield dict(id=str(r['meta']['id']),question=x.get('question') or x['text'],
                           **{k:x['option_'+k.lower()] for k in 'ABCD'},label=r['outputs'])
        save(name,'Ответь на вопрос. Верни только букву правильного варианта A, B, C или D.',
             choices(),'mera/'+path,'ABCD')
    (OUT/'settings/manifest.json').write_text(json.dumps(dict(revisions=REPOS,files=CATALOG),indent=2),encoding='utf-8')

if __name__=='__main__':
    build()
