"""Sequential, instrumented runs on a prepared development dataset, local Ollama only."""
import argparse
import json
import os
import random
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from threading import Lock

import httpx

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["DSPY_CACHEDIR"] = str(Path("data/.dspy-cache").resolve())
import dspy
from dspy.utils.callback import BaseCallback

from app.config import settings
from scripts.series_path import series_path
from app.experiment_runner import run_experiment
from app.models import ExperimentConfig, ExperimentRecord, PromptComponents
from app.storage import store
from app.utils import short_id


class Counter(BaseCallback):
    def __init__(self, path):
        self.path = path
        self.start = time.perf_counter()
        self.calls = self.errors = 0
        self.lock = Lock()

    def on_lm_end(self, call_id, outputs, exception=None, **kwargs):
        with self.lock:
            self.calls += 1
            self.errors += int(exception is not None)
            if self.calls == 1 or self.calls % 10 == 0 or exception:
                self.log("progress")

    def log(self, event, **fields):
        row = dict(event=event, calls=self.calls, lm_errors=self.errors,
                   seconds=round(time.perf_counter()-self.start, 3), **fields)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
        print(row, flush=True)


class SearchCounter(Counter):
    def __init__(self, path):
        super().__init__(path)
        self.trace = path.with_suffix(".trace")
        self.last = None
        self.evals = {}

    def trace_event(self, name, **values):
        with self.trace.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(dict(event=name, completed=self.calls, **values), ensure_ascii=False)+"\n")

    def on_module_start(self, call_id, instance, inputs):
        if type(instance).__name__ != "GenericProgram":
            return
        sig = instance.predict.signature
        pair = (sig.instructions, sig.fields["answer"].json_schema_extra.get("prefix"))
        with self.lock:
            if pair != self.last:
                self.trace_event("program", instruction=pair[0], prefix=pair[1])
                self.last = pair

    def on_evaluate_start(self, call_id, instance, inputs):
        obj = inputs.get("program")
        if hasattr(obj, "predict"):
            sig = obj.predict.signature
            self.evals[call_id] = (sig.instructions, sig.fields["answer"].json_schema_extra.get("prefix"))

    def on_evaluate_end(self, call_id, outputs, exception=None):
        if call_id in self.evals:
            instr, prefix = self.evals.pop(call_id)
            self.trace_event("evaluation", instruction=instr, prefix=prefix, score=getattr(outputs,"score",None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("methods", nargs="+", choices=["dspy_bootstrap","dspy_copro","dspy_gepa"])
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--budget", type=int, default=144)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    base = settings.ollama_base_url.rstrip("/")
    if settings.promptlab_mock_ollama or base not in ("http://127.0.0.1:11434","http://localhost:11434"):
        raise ValueError("Expected a real local Ollama server")
    with httpx.Client(base_url=base, trust_env=False) as http:
        tags = http.get("/api/tags").raise_for_status().json()["models"]
        model = next(m for m in tags if m["name"] == settings.ollama_model)
        ollama = http.get("/api/version").raise_for_status().json()["version"]
    ds = store.get_dataset_info(args.dataset)
    if not ds.task or ds.split_sizes["test"] or not ds.split_sizes["train"]:
        raise ValueError("Expected a development-only DatasetV2")
    out = series_path()
    out.mkdir(parents=True, exist_ok=True)
    packages = {n:version(n) for n in ("dspy","gepa","litellm")}
    for method in args.methods:
        random.seed(args.seed)
        cfg = ExperimentConfig(dataset_id=args.dataset, provider="ollama", model=model["name"],
            task_type=ds.task.type, optimizer=method, sync_neo4j=False, random_seed=args.seed,
            max_metric_calls=args.budget, copro_depth=args.depth, temperature=0, max_tokens=96,
            train_size=ds.split_sizes["train"], dev_size=ds.split_sizes["dev"], test_size=0,
            prompt=PromptComponents(instruction=ds.task.description, output_format="Верни только ответ."))
        eid = short_id("exp")
        record = ExperimentRecord(experiment_id=eid, run_id=short_id("run"), config=cfg)
        counter = SearchCounter(out/f"{eid}.jsonl")
        counter.log("start",id=eid, method=method, dataset=args.dataset, seed=args.seed,
                    budget=args.budget, depth=args.depth, packages=packages, model=cfg.model, digest=model["digest"],
                    ollama=ollama, utc=datetime.now(timezone.utc).isoformat())
        store.save_experiment(record)
        with dspy.context(callbacks=[counter]):
            run_experiment(eid)
        result = store.get_experiment(eid)
        counter.log(result.status, id=eid, split_hash=result.split_hash,
                    metrics=result.results.model_dump(mode="json"))
        if result.status != "succeeded":
            raise RuntimeError(result.error)
        if counter.errors or any(x.inference_error for node in result.lineage_tree
                                 for x in node.correct_predictions + node.error_samples):
            raise RuntimeError("Check model errors before the next run")


if __name__ == "__main__":
    main()
