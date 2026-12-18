"""Additional study controls. Seed 0 means repeat without demos."""
import argparse
import json
import random
from scripts.series_path import series_path

import httpx
from scripts.local_series import Counter, dspy
from app.config import settings
from app.datasets import load_dataset_rows
from app.dspy_runner import _configure_lm, _program_for_components, _evaluate_node
from app.models import PromptVersionNode
from app.storage import store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bootstrap_id")
    args = parser.parse_args()
    run = store.get_experiment(args.bootstrap_id)
    c = run.config
    out = series_path()
    first = json.loads((out / f"{args.bootstrap_id}.jsonl").read_text().splitlines()[0])
    if (settings.promptlab_mock_ollama or settings.ollama_base_url != "http://127.0.0.1:11434"
            or c.provider != "ollama" or c.optimizer != "dspy_bootstrap" or run.status != "succeeded"
            or c.test_size != 0 or c.prompt.few_shot_examples):
        raise ValueError("Expected a successful local development run")
    tags = httpx.get(settings.ollama_base_url+"/api/tags", trust_env=False).raise_for_status().json()["models"]
    if not any(m["name"] == c.model and m["digest"] == first["digest"] for m in tags):
        raise ValueError("The model changed")
    rows = load_dataset_rows(c.dataset_id)
    train = [x for x in rows if x.split == "train"]
    dev = [x for x in rows if x.split == "dev"]
    if {x.example_id for x in train} & {x.example_id for x in dev}:
        raise ValueError("Split overlap")
    lm, _ = _configure_lm(dspy,c)
    for seed in (42,43,44,0):
        key = f"control-{args.bootstrap_id}-{seed}"
        path = out / (key+".json")
        if path.exists():
            continue
        picked = random.Random(seed).sample(train,4) if seed else []
        prompt = c.prompt.model_copy(deep=True)
        prompt.few_shot_examples = [{"input":x.rendered_input,"output":x.answer} for x in picked]
        program = _program_for_components(dspy,c,prompt,c.labels)
        node = PromptVersionNode(node_id=key, parent_id=run.lineage_tree[0].node_id, generation=1,
            mutation_operator="random_four" if seed else "repeat_zero", mutation_reason=f"four random gold train labels, seed {seed}" if seed else "unchanged baseline replay",
            prompt_text=program.predict.signature.instructions, components=prompt)
        if node.prompt_text != run.lineage_tree[0].evaluation_summary["signature_instructions"]:
            raise ValueError("Different instruction")
        counter = Counter(out / (key+".jsonl"))
        counter.log("start", baseline=args.bootstrap_id, seed=seed, train_ids=[x.example_id for x in picked],
                    split_hash=run.split_hash, digest=first["digest"])
        with dspy.context(callbacks=[counter],lm=lm,adapter=dspy.ChatAdapter()):
            _evaluate_node(node,program,c,c.labels,dev,[])
        if counter.errors or any(x.inference_error for x in node.correct_predictions+node.error_samples):
            raise RuntimeError("Inference error")
        with path.open("x",encoding="utf-8") as f:
            f.write(node.model_dump_json())
        counter.log("succeeded",score=node.metrics["score_dev"])


if __name__=="__main__":
    main()
