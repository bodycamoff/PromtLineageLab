"""Paired estimate of the gain from examples, selection and replay, at fixed demo count."""
import csv
import json
from statistics import mean
from scripts.series_path import series_path
from scripts.analyze_local import interval
from scripts.compare import predictions
from app.datasets import load_v2, runtime_rows
from app.models import PromptVersionNode
from app.storage import store

OUT=series_path()


def checked(path):
    logs=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if logs[0]["event"]!="start" or logs[-1]["event"]!="succeeded" or logs[-1]["lm_errors"]:
        raise ValueError(f"Incomplete run {path}")
    return logs[0],logs[-1]


def paired(base, boot, controls, repeat):
    if len(controls)!=3 or not base or any(set(r)!=set(base) for r in [boot,repeat,*controls]):
        raise ValueError("Required three matched controls and a baseline replay")
    rows=[]
    for k in sorted(base):
        scores=[col[k] for col in controls]
        random_score=mean(scores)
        rows.append(dict(id=k,baseline=base[k],bootstrap=boot[k],random42=scores[0],
                         random43=scores[1],random44=scores[2],repeat=repeat[k],
                         example_gain=random_score-base[k],selection_gain=boot[k]-random_score,
                         total_gain=boot[k]-base[k],replay_gain=repeat[k]-base[k]))
    return rows


def evaluate(task):
    info=store.get_dataset_info(task["dataset_id"])
    if info.content_hash!=task["content_hash"]:
        raise ValueError("Dataset changed")
    dataset=runtime_rows(load_v2(info))
    train={r.rendered_input:r for r in dataset if r.split=="train"}
    expected={r.example_id:r.answer for r in dataset if r.split=="dev"}
    if set(expected)!=set(task["dev"]) or set(task["train"])!={r.example_id for r in train.values()}:
        raise ValueError("Unexpected split")
    runs=[]
    for log in OUT.glob("exp-*.jsonl"):
        a,z=checked(log)
        if a["dataset"]==info.dataset_id:
            runs.append((a,z))
    if len(runs)!=1:
        raise ValueError("Need a single bootstrap run per dataset")
    a,z=runs[0]
    eid=a["id"]
    run=store.get_experiment(eid)
    cfg=run.config
    if (run.status!="succeeded" or cfg.optimizer!="dspy_bootstrap" or cfg.provider!="ollama"
            or cfg.primary_metric!="accuracy" or cfg.test_size or cfg.temperature!=0
            or cfg.max_tokens!=96 or run.split_hash!=z["split_hash"]):
        raise ValueError("Invalid experiment settings")
    root=run.lineage_tree[0]
    boot=next(x for x in run.lineage_tree if x.node_id==run.results.optimizer_node_id)
    nodes=[root,boot]
    calls=z["calls"]
    seconds=z["seconds"]
    for seed in [42,43,44,0]:
        log=OUT/f"control-{eid}-{seed}.jsonl"
        b,y=checked(log)
        node=PromptVersionNode.model_validate_json(log.with_suffix(".json").read_bytes())
        if (b["digest"]!=a["digest"] or b["split_hash"]!=run.split_hash or b["seed"]!=seed
                or b["baseline"]!=eid or node.parent_id!=root.node_id
                or b["train_ids"]!=[train[e["input"]].example_id for e in node.components.few_shot_examples]):
            raise ValueError("Unmatched control")
        calls+=y["calls"]
        seconds+=y["seconds"]
        nodes.append(node)
    data=[]
    for node,n in zip(nodes,[0,4,4,4,4,0]):
        ex=node.components.few_shot_examples
        if len(ex)!=n or len(set(d["input"] for d in ex))!=n:
            raise ValueError("Unexpected demo count")
        if any(train[d["input"]].answer.casefold()!=d["output"].strip().casefold() for d in ex):
            raise ValueError("Demo label disagrees with train")
        if any(root.evaluation_summary[k]!=node.evaluation_summary[k] for k in ("signature_instructions","answer_prefix","adapter")):
            raise ValueError("Different program")
        col=predictions(node,"dev",cfg)
        if {k:v.gold for k,v in col.items()}!=expected:
            raise ValueError("Mismatched references")
        data.append(col)
    scores=[{k:r.score for k,r in col.items()} for col in data]
    rows=paired(scores[0],scores[1],scores[2:5],scores[5])
    for r in rows:
        r["task"]=task["name"]
        r["gold"]=expected[r["id"]]
        r["bootstrap_changed"]=int(data[1][r["id"]].parsed_pred!=data[0][r["id"]].parsed_pred)
        r["replay_changed"]=int(data[5][r["id"]].parsed_pred!=data[0][r["id"]].parsed_pred)
    report=dict(task=task["name"],experiment=eid,split_hash=run.split_hash,n=len(rows),
                correct=[int(sum(col.values())) for col in scores],calls=calls,seconds=round(seconds,2),
                invalid=[sum(v.parsed_pred=="unknown" for v in col.values()) for col in data],
                demos=[[train[d["input"]].example_id for d in node.components.few_shot_examples] for node in nodes],
                better=sum(r["total_gain"]>0 for r in rows),worse=sum(r["total_gain"]<0 for r in rows),
                changed=sum(r["bootstrap_changed"] for r in rows),replayed=sum(r["replay_changed"] for r in rows))
    for key in ("example_gain","selection_gain","total_gain","replay_gain"):
        diffs=[r[key] for r in rows]
        report[key]=[round(x*100,4) for x in [mean(diffs),*interval(diffs)]]
    report["by_class"]={lab:[sum(int(c[k].correct) for k,answer in expected.items() if answer==lab) for c in data] for lab in cfg.labels}
    return report,rows


def main():
    protocol=json.loads((OUT/"protocol.json").read_text(encoding="utf-8"))
    reports,rows=[],[]
    for task in protocol["tasks"]:
        report,pairs=evaluate(task)
        print(report["task"],report["correct"],report["total_gain"],report["selection_gain"],report["better"],report["worse"],report["replayed"],report["invalid"])
        reports.append(report)
        rows.extend(pairs)
    (OUT/"effects.json").write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding="utf-8")
    with (OUT/"effects.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
