"""Read-only validation of paired RCB predictions. Reproducible grouped scores and uncertainty."""
import hashlib
import json
import random
from collections import Counter
from math import comb
from app.metrics import macro_f1
from scripts.series_path import series_path


def summary(rows, labels, arm):
    gold=[r[0] for r in rows]
    pred=[r[arm] for r in rows]
    counts=Counter(zip(gold,pred))
    return dict(accuracy=sum(x==y for x,y in zip(gold,pred))/len(gold),
                macro_f1=macro_f1(gold,pred,labels),
                matrix=[[counts[(x,y)] for y in labels+["unknown"]] for x in labels],
                distribution=[pred.count(y) for y in labels+["unknown"]])


def analyze(rows, labels, reps=10000):
    arm0,arm1=[summary(rows,labels,i) for i in (1,2)]
    wins=sum(a!=g and b==g for g,a,b in rows)
    losses=sum(a==g and b!=g for g,a,b in rows)
    n=wins+losses
    p=min(1,2*sum(comb(n,i) for i in range(min(wins,losses)+1))/(2**n))
    rng=random.Random(42)
    samples={"accuracy":[],"macro_f1":[]}
    for _ in range(reps):
        subset=rng.choices(rows,k=len(rows))
        a,b=[summary(subset,labels,i) for i in (1,2)]
        for k in samples:
            samples[k].append(b[k]-a[k])
    effects={}
    for k,v in samples.items():
        v.sort()
        effects[k]=[arm1[k]-arm0[k],v[int(.025*reps)],v[int(.975*reps)-1]]
    return dict(labels=labels,baseline=arm0,rules=arm1,n=len(rows),wins=wins,losses=losses,
                same_predictions=sum(x==y for g,x,y in rows),effects=effects,accuracy_mcnemar_p=p)


def main():
    folder=series_path()/"independent"
    meta=json.loads((folder/"protocol.json").read_text(encoding="utf-8"))
    raw=(folder/"evaluation.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=meta["hash"]:
        raise ValueError("Evaluation set changed")
    gold={r["id"]:r["references"][0] for r in json.loads(raw)["examples"]}
    data=[json.loads(line) for line in (folder/"responses.jsonl").read_text(encoding="utf-8").splitlines()]
    seen=set()
    pairs={}
    for r in data:
        k=(r["row_id"],r["arm"])
        if (k in seen or r["inference_error"] or r["gold"]!=gold[k[0]] or r["parsed_pred"] not in meta["labels"]+["unknown"]
            or (r["parsed_pred"]==r["gold"])!=r["correct"]):
            raise ValueError(k)
        seen.add(k)
        pairs[k]=r["parsed_pred"]
    expected=[(k,arm) for k,first in zip(meta["ids"],meta["first_arm"]) for arm in [first,1-first]]
    if list(pairs)!=expected or len(pairs)!=2*len(gold):
        raise ValueError("Missing or unordered responses")
    rows=[(g,pairs[k,0],pairs[k,1]) for k,g in gold.items()]
    result=analyze(rows,meta["labels"])
    (folder/"scores.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result)


if __name__=="__main__":
    main()
