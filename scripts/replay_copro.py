"""Replay the top non-original COPRO text on dev, never update the saved winner."""
import argparse
import json

import httpx

from app.config import settings
from app.datasets import load_dataset_rows, split_dataset
from app.dspy_runner import _configure_lm, _evaluate_node, _make_program
from app.experiment_runner import _split_hash
from app.models import PromptVersionNode
from app.storage import store
from scripts.local_series import Counter, dspy
from scripts.series_path import series_path


def alternative(run):
    root, final = run.lineage_tree[:2]
    search = final.evaluation_summary["search"]
    original = root.evaluation_summary["signature_instructions"]
    choices = [c for c in search["candidates"] if c["instruction"] != original]
    if search["split"] != "train" or not choices:
        raise ValueError("Expected new COPRO instructions scored on train")
    return min(choices, key=lambda x: (-x["score"], x["depth"]))


def replay(eid):
    run = store.get_experiment(eid)
    c = run.config
    out = series_path()
    log = (out / f"{eid}.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(log[0])
    if (settings.promptlab_mock_ollama or settings.ollama_base_url != "http://127.0.0.1:11434"
            or c.provider != "ollama" or c.optimizer != "dspy_copro" or run.status != "succeeded"
            or c.test_size or c.prompt.few_shot_examples or first["id"] != eid
            or json.loads(log[-1])["split_hash"] != run.split_hash):
        raise ValueError("Expected a successful local development-only COPRO run")
    tags = httpx.get(settings.ollama_base_url+"/api/tags", trust_env=False).raise_for_status().json()["models"]
    if not any(m["name"] == c.model and m["digest"] == first["digest"] for m in tags):
        raise ValueError("Model mismatch")
    train, dev, test = split_dataset(load_dataset_rows(c.dataset_id), train_size=c.train_size,
                                    dev_size=c.dev_size, test_size=0, seed=c.random_seed)
    if test or _split_hash(c.task_type, train, dev, test) != run.split_hash:
        raise ValueError("Split mismatch")
    choice = alternative(run)
    dest = out / "diagnostic"
    dest.mkdir(exist_ok=True)
    path = dest / f"{eid}.json"
    if path.exists() or path.with_suffix(".jsonl").exists():
        raise FileExistsError("A diagnostic already exists for this run")
    lm, _ = _configure_lm(dspy, c)
    program = _make_program(dspy, choice["instruction"])
    program.predict.signature = program.predict.signature.with_updated_fields("answer", prefix=choice["prefix"])
    if program.predict.signature.instructions != choice["instruction"]:
        raise ValueError("Signature mismatch")
    node = PromptVersionNode(node_id=f"alt-{eid}", parent_id=run.lineage_tree[0].node_id, generation=1,
        mutation_operator="diagnostic", mutation_reason="Best changed train instruction, earliest round on tie",
        prompt_text=choice["instruction"], components=c.prompt.model_copy(update={"instruction": choice["instruction"]}))
    counter = Counter(path.with_suffix(".jsonl"))
    counter.log("start", baseline=eid, split_hash=run.split_hash, digest=first["digest"], choice=choice)
    with dspy.context(callbacks=[counter], lm=lm, adapter=dspy.ChatAdapter()):
        _evaluate_node(node, program, c, c.labels, dev, [])
    if counter.errors or any(x.inference_error for x in node.correct_predictions + node.error_samples):
        raise RuntimeError("Inference error")
    node.evaluation_summary.update(signature_instructions=choice["instruction"], answer_prefix=choice["prefix"])
    with path.open("x", encoding="utf-8") as f:
        f.write(node.model_dump_json())
    counter.log("succeeded", score=node.metrics["score_dev"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    for experiment_id in parser.parse_args().ids:
        replay(experiment_id)
