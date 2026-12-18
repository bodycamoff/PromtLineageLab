"""Audit paired dev results and export compact, reproducible tables. Never calls a model."""
import csv
import json
import random
from statistics import mean
from collections import defaultdict

from scripts.series_path import series_path
from app.datasets import load_dataset_rows
from app.models import PromptVersionNode
from app.storage import store
from scripts.compare import predictions

OUT = series_path()


def interval(diffs, repeats=10000):
    # Percentile interval conditional on these fitted programs. No method selection adjustment.
    rng = random.Random(42)
    n = len(diffs)
    if len(set(diffs))==1:
        return diffs[0],diffs[0]
    stats = sorted(sum(rng.choices(diffs,k=n))/n for _ in range(repeats))
    return stats[int(.025*repeats)],stats[int(.975*repeats)-1]


def dump(name, rows):
    if rows:
        with (OUT/name).open("w",newline="",encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def main():
    if (OUT/"protocol.json").exists():
        raise SystemExit("For the extended study use python -m scripts.paired_effects")
    summaries, pairs = [], []
    baselines = {}
    all_controls = defaultdict(dict)
    groups = {}
    for log in sorted(OUT.glob("*.jsonl"),key=lambda p:p.stat().st_ctime):
        logs = [json.loads(s) for s in log.read_text(encoding="utf-8").splitlines()]
        start,last = logs[0],logs[-1]
        if last["event"] != "succeeded":
            print("Not complete",log.stem)
            continue
        ctrl = log.stem.startswith("control-")
        run = store.get_experiment(start["baseline" if ctrl else "id"])
        cfg = run.config
        if run.status!="succeeded" or cfg.provider!="ollama" or last["lm_errors"] or not last["calls"]:
            raise ValueError(log.stem)
        if ctrl:
            candidate = PromptVersionNode.model_validate_json(log.with_suffix(".json").read_bytes())
            if start["split_hash"]!=run.split_hash:
                raise ValueError("Mismatched control")
        else:
            candidate = next(n for n in run.lineage_tree if n.node_id==run.results.optimizer_node_id)
            if candidate.mutation_operator != cfg.optimizer or last["split_hash"]!=run.split_hash:
                raise ValueError("Mismatched candidate")
        root = run.lineage_tree[0]
        before,after = (predictions(n,"dev",cfg) for n in [root,candidate])
        rows = load_dataset_rows(cfg.dataset_id)
        train = {x.rendered_input:x for x in rows if x.split=="train"}
        expected = {x.example_id:x for x in rows if x.split=="dev"}
        if not (len(before)==cfg.dev_size and before.keys()==after.keys()==expected.keys()):
            raise ValueError("Missing rows")
        ids = sorted(before)
        if any(before[k].gold!=after[k].gold or after[k].gold!=expected[k].answer for k in ids):
            raise ValueError("Mismatched gold answers")
        demos = candidate.components.few_shot_examples
        source_ids = [train[d["input"]].example_id for d in demos]
        if ctrl and source_ids != start["train_ids"]:
            raise ValueError("Wrong random demo IDs")
        dataset = run.dataset.name
        protocol = (run.split_hash,start["digest"],cfg.temperature,cfg.max_tokens,cfg.primary_metric,
                    root.evaluation_summary["signature_instructions"],root.evaluation_summary["adapter"])
        if groups.setdefault(dataset,protocol) != protocol:
            raise ValueError("Mismatched protocol")
        anchor = baselines.setdefault(dataset,before)
        delta = [after[k].score-before[k].score for k in ids]
        lo,hi = interval(delta)
        win,loss = sum(d>0 for d in delta),sum(d<0 for d in delta)
        a,b = root.metrics["score_dev"],candidate.metrics["score_dev"]
        if abs(mean(delta)-(b-a))>1e-7:
            raise ValueError("Wrong primary metric")
        if cfg.optimizer=="dspy_bootstrap":
            all_controls[dataset][log.stem]=[after[k].score for k in ids]
        timings = [sum(x.latency_ms for x in col.values())/1000 for col in (before,after)]
        summary = dict(dataset=dataset,method=candidate.mutation_operator,seed=start["seed"],
            id=log.stem,reference_run=run.experiment_id,split_hash=run.split_hash,metric=cfg.primary_metric,
            n=len(ids),before=a,after=b,delta=b-a,lo=lo,hi=hi,better=win,worse=loss,same=len(ids)-win-loss,
            correct_before=sum(r.correct for r in before.values()),correct_after=sum(r.correct for r in after.values()),
            changed_answers=sum(before[k].parsed_pred!=after[k].parsed_pred for k in ids),
            baseline_drift=sum(anchor[k].parsed_pred!=before[k].parsed_pred for k in ids),
            invalid_before=sum(r.parsed_pred=="unknown" for r in before.values()),
            invalid_after=sum(r.parsed_pred=="unknown" for r in after.values()),
            instruction_changed=root.evaluation_summary["signature_instructions"]!=candidate.evaluation_summary["signature_instructions"],
            prefix_changed=root.evaluation_summary.get("answer_prefix")!=candidate.evaluation_summary.get("answer_prefix"),
            train_demo_ids=" ".join(source_ids),
            demos_matching_gold=sum(d["output"] in train[d["input"]].candidate_answers for d in demos),
            chosen_by_dev="control" if ctrl else "candidate" if candidate.node_id==run.results.best_node_id else "root",
            calls=last["calls"],seconds=last["seconds"],root_eval_s=0 if ctrl else round(timings[0],2),
            candidate_eval_s=round(timings[1],2),other_s=round(last["seconds"]-sum(timings),2) if not ctrl else "",
            mean_ms_after=round(candidate.metrics["latency_ms_mean_dev"],2))
        summaries.append(summary)
        print(log.stem,dataset,summary["method"],round(a,4),round(b,4),f"delta {b-a:+.4f} [{lo:.4f},{hi:.4f}]",
              win,loss,summary["same"],"drift",summary["baseline_drift"],"correct",summary["correct_after"],
              "instruction",summary["instruction_changed"],"demos",len(demos),summary["demos_matching_gold"])
        for k,d in zip(ids,delta):
            pairs.append(dict(dataset=dataset,id=log.stem,row_id=k,before=before[k].score,after=after[k].score,
                              delta=d,exact_before=int(before[k].correct),exact_after=int(after[k].correct),
                              changed=int(before[k].parsed_pred!=after[k].parsed_pred)))
    controls = []
    for dataset,methods in all_controls.items():
        for ident,values in methods.items():
            if ident.startswith("control-"):
                root_id=ident[8:].rsplit("-",1)[0]
                if root_id not in methods:
                    continue
                diff=[x-y for x,y in zip(methods[root_id],values)]
                lo,hi=interval(diff)
                controls.append(dict(dataset=dataset,bootstrap_id=root_id,control_id=ident,
                                     bootstrap_minus_control=mean(diff),lo=lo,hi=hi))
                print("Bootstrap vs",ident,round(mean(diff),4),round(lo,4),round(hi,4))
    dump("summary.csv",summaries)
    dump("paired.csv",pairs)
    dump("controls.csv",controls)


if __name__=="__main__":
    main()
