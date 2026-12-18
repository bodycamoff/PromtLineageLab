from __future__ import annotations

import difflib
import time
from pathlib import Path
from typing import Any

from jsonschema import Draft7Validator

from app.config import settings
from app.datasets import load_dataset_rows, split_dataset, use_dataset_config
from app.evaluation import evaluate_components
from app.cloud import OpenRouter
from app.ollama_client import ollama_client
from app.metrics import default_labels_for_task
from app.models import ExperimentRecord, ExperimentResults, PromptComponents, PromptVersionNode
from app.prompting import materialize_versions, prompt_text_for_storage, components_to_prompt
from app.contract import render_inputs
from app.models import ContractRow
from app.storage import store
from app.utils import short_id, stable_hash


SCHEMA_PATH = Path(__file__).parent / "schemas" / "experiment.schema.json"


def _update(record: ExperimentRecord, *, status: str | None = None, message: str | None = None, error: str | None = None) -> None:
    if status:
        record.status = status  # type: ignore[assignment]
    if message:
        record.progress_message = message
    if error:
        record.error = error
    store.save_experiment(record)


def _metric_dict(prefix: str, metrics: Any) -> dict[str, float]:
    return {
        f"score_{prefix}": metrics.primary_score,
        f"accuracy_{prefix}": metrics.accuracy,
        f"macro_f1_{prefix}": metrics.macro_f1,
        f"exact_match_{prefix}": metrics.exact_match,
        f"token_f1_{prefix}": metrics.token_f1,
        f"latency_ms_mean_{prefix}": metrics.latency_ms_mean,
        f"latency_ms_p95_{prefix}": metrics.latency_ms_p95,
    }


def _summary_dict(metrics: Any) -> dict[str, Any]:
    return metrics.model_dump() if hasattr(metrics, "model_dump") else dict(metrics)


def validate_experiment(record: ExperimentRecord) -> None:
    if not SCHEMA_PATH.exists():
        return
    import json
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft7Validator(schema)
    errors = sorted(validator.iter_errors(record.model_dump()), key=lambda e: e.path)
    if errors:
        first = errors[0]
        raise ValueError(f"JSON Schema validation failed at {list(first.path)}: {first.message}")


def _evaluate_manual_nodes(record: ExperimentRecord, nodes: list[PromptVersionNode], dev, test, split_hash: str) -> None:
    labels = default_labels_for_task(record.config.task_type, record.config.labels)
    client = OpenRouter(record.config.cloud_max_requests) if record.config.provider == "openrouter" else ollama_client
    for idx, node in enumerate(nodes, start=1):
        _update(record, message=f"Evaluating prompt version {idx}/{len(nodes)}: {node.mutation_operator}")
        dev_metrics, dev_correct, dev_errors = evaluate_components(
            components=node.components,
            rows=dev, primary_metric=record.config.primary_metric,
            model=record.config.model, client=client,
            temperature=record.config.temperature,
            max_tokens=record.config.max_tokens,
            task_type=record.config.task_type,
            labels=labels,
        )
        node.metrics.update(_metric_dict("dev", dev_metrics))
        node.evaluation_summary = _summary_dict(dev_metrics)
        node.correct_predictions = dev_correct
        node.error_samples = dev_errors

        if test:
            test_metrics, test_correct, test_errors = evaluate_components(
                components=node.components,
                rows=test, split="test", primary_metric=record.config.primary_metric,
                model=record.config.model, client=client,
                temperature=record.config.temperature,
                max_tokens=record.config.max_tokens,
                task_type=record.config.task_type,
                labels=labels,
            )
            node.metrics.update(_metric_dict("test", test_metrics))
            node.evaluation_summary["test"] = _summary_dict(test_metrics)
            node.correct_predictions = (dev_correct + test_correct)
            node.error_samples = (dev_errors + test_errors)

        node.execution_feedback = f"Evaluated by alpha optimizer '{record.config.optimizer}'. split_hash={split_hash}"


def _store_task_template(record, node):
    task = record.dataset.task
    if task:
        template = render_inputs({key: "{" + key + "}" for key in task.inputs}, task.inputs)
        dummy = ContractRow(example_id="template", rendered_input=template, split="dev",
                            passage="", question="", answer="")
        node.prompt_text = components_to_prompt(node.components, dummy, task_type=task.type,
                                                labels=task.output.labels)
        if task.type == "structured":
            for split in ("dev", "test"):
                if f"score_{split}" in node.metrics:
                    node.metrics[f"json_exact_{split}"] = node.metrics[f"score_{split}"]


def run_experiment(experiment_id: str) -> None:
    record = store.get_experiment(experiment_id)
    started = time.perf_counter()
    try:
        _update(record, status="running", message="Loading dataset")
        dataset_info = store.get_dataset_info(record.config.dataset_id)
        rows = load_dataset_rows(record.config.dataset_id)
        use_dataset_config(record.config, dataset_info)
        record.dataset = dataset_info
        _update(record, message="Splitting dataset")
        train, dev, test = split_dataset(
            rows,
            train_size=record.config.train_size,
            dev_size=record.config.dev_size,
            test_size=record.config.test_size,
            seed=record.config.random_seed,
        )
        split_hash = _split_hash(record.config.task_type, train, dev, test)
        record.split_hash = split_hash

        if record.config.optimizer.startswith("dspy_"):
            _update(record, message=f"Running real DSPy optimizer: {record.config.optimizer}")
            from app.dspy_runner import run_dspy_optimizer
            nodes = run_dspy_optimizer(record.config, train, dev, test, split_hash)
        else:
            _update(record, message="Building manual prompt lineage candidates")
            labels = default_labels_for_task(record.config.task_type, record.config.labels)
            nodes = materialize_versions(record.config.prompt, train, record.config.optimizer, task_type=record.config.task_type, labels=labels)
            _evaluate_manual_nodes(record, nodes, dev, test, split_hash)

        for node in nodes:
            _store_task_template(record, node)
        record.lineage_tree = nodes
        record.results.optimization_time_sec = time.perf_counter() - started
        _recompute_results_after_lineage_change(record)
        if nodes[-1].mutation_operator.endswith("_failed_fallback_to_root"):
            raise RuntimeError(nodes[-1].execution_feedback)
        record.progress_message = "Validating JSON artifact"
        validate_experiment(record)

        _update(record, status="succeeded", message="Experiment finished")

        if record.config.sync_neo4j and settings.promptlab_sync_neo4j:
            try:
                from app.neo4j_store import sync_experiment_to_neo4j
                sync_experiment_to_neo4j(record)
                record.progress_message = "Experiment finished and synced to Neo4j"
                store.save_experiment(record)
            except Exception as exc:
                record.progress_message = f"Experiment finished, Neo4j sync failed: {exc}"
                store.save_experiment(record)

    except Exception as exc:
        record.status = "failed"
        record.error = str(exc)
        record.progress_message = "Experiment failed"
        record.results.optimization_time_sec = time.perf_counter() - started
        store.save_experiment(record)



def _split_hash(task_type, train, dev, test):
    return stable_hash({
        "task_type": task_type,
        "splits": [[row.model_dump() for row in rows] for rows in (train, dev, test)],
    })


def _prompt_diff(parent_text: str, child_text: str) -> str:
    return "\n".join(
        difflib.unified_diff(
            parent_text.splitlines(),
            child_text.splitlines(),
            fromfile="parent_prompt",
            tofile="child_prompt",
            lineterm="",
        )
    )


def _recompute_results_after_lineage_change(record: ExperimentRecord) -> None:
    if not record.lineage_tree:
        return

    root = record.lineage_tree[0]
    best = max(
        record.lineage_tree,
        key=lambda n: (
            n.metrics.get("score_dev", n.metrics.get("accuracy_dev", -1.0)),
            n.metrics.get("token_f1_dev", n.metrics.get("macro_f1_dev", -1.0)),
        ),
    )

    root_dev = root.metrics.get("score_dev", root.metrics.get("accuracy_dev"))
    root_test = root.metrics.get("score_test", root.metrics.get("accuracy_test"))
    best_dev = best.metrics.get("score_dev", best.metrics.get("accuracy_dev"))
    best_test = best.metrics.get("score_test", best.metrics.get("accuracy_test"))

    record.raw_samples = {
        "correct_predictions": best.correct_predictions,
        "error_samples": best.error_samples,
    }
    candidate = next((n for n in record.lineage_tree if n.mutation_operator == record.config.optimizer), None)
    record.results = ExperimentResults(
        base_score_test=root_test,
        optimizer_node_id=candidate.node_id if candidate else None,
        optimizer_score_dev=candidate.metrics.get("score_dev") if candidate else None,
        optimizer_score_test=candidate.metrics.get("score_test") if candidate else None,
        base_score_dev=root_dev,
        optimized_score_dev=best_dev,
        optimized_score_test=best_test,
        improvement_dev=(best_dev or 0.0) - (root_dev or 0.0),
        improvement_test=best_test - root_test if best_test is not None and root_test is not None else None,
        best_node_id=best.node_id,
        optimization_time_sec=record.results.optimization_time_sec,
        base_accuracy_dev=root.metrics.get("accuracy_dev"),
        optimized_accuracy_dev=best.metrics.get("accuracy_dev"),
        optimized_accuracy_test=best.metrics.get("accuracy_test"),
    )


def add_manual_child_to_experiment(
    *,
    experiment_id: str,
    parent_node_id: str,
    prompt: PromptComponents,
    mutation_reason: str,
    sync_neo4j: bool | None = None,
) -> ExperimentRecord:
    record = store.get_experiment(experiment_id)

    if not record.lineage_tree:
        raise ValueError("Experiment has empty lineage_tree; run an experiment first.")

    if record.status not in {"succeeded", "failed"}:
        raise ValueError(f"Cannot add manual child while experiment status is {record.status!r}")

    parent = next((node for node in record.lineage_tree if node.node_id == parent_node_id), None)
    if parent is None:
        raise ValueError(f"Parent node not found: {parent_node_id}")

    dataset_info = store.get_dataset_info(record.config.dataset_id)
    rows = load_dataset_rows(record.config.dataset_id)
    record.dataset = dataset_info

    train, dev, test = split_dataset(
        rows,
        train_size=record.config.train_size,
        dev_size=record.config.dev_size,
        test_size=record.config.test_size,
        seed=record.config.random_seed,
    )
    split_hash = _split_hash(record.config.task_type, train, dev, test)
    if record.split_hash and split_hash != record.split_hash:
        raise ValueError("Данные изменились после запуска, сравнение версий невозможно")

    labels = default_labels_for_task(record.config.task_type, record.config.labels)
    child = PromptVersionNode(
        node_id=short_id("pv"),
        parent_id=parent.node_id,
        generation=parent.generation + 1,
        mutation_operator="manual_refinement",
        mutation_reason=mutation_reason or "Ручная экспертная правка промпта.",
        prompt_text=prompt_text_for_storage(prompt, task_type=record.config.task_type, labels=labels),
        components=prompt,
    )

    _update(record, status="running", message=f"Evaluating manual child from {parent.node_id}")
    try:
        if parent.evaluation_summary.get("adapter") == "dspy.ChatAdapter":
            from app.dspy_runner import evaluate_dspy_child
            evaluate_dspy_child(child, record.config, dev, test)
        else:
            _evaluate_manual_nodes(record, [child], dev, test, split_hash)
    except Exception as exc:
        _update(record, status="failed", message="Manual evaluation failed", error=str(exc))
        raise

    _store_task_template(record, child)
    child.execution_feedback = f"Manual child evaluated from parent={parent.node_id}. split_hash={split_hash}"
    child.evaluation_summary["prompt_diff"] = _prompt_diff(parent.prompt_text, child.prompt_text)

    record.lineage_tree.append(child)
    record.status = "succeeded"
    record.error = None
    record.progress_message = f"Manual child added: {child.node_id}"

    _recompute_results_after_lineage_change(record)
    validate_experiment(record)
    store.save_experiment(record)

    should_sync = record.config.sync_neo4j if sync_neo4j is None else sync_neo4j
    if should_sync and settings.promptlab_sync_neo4j:
        try:
            from app.neo4j_store import sync_experiment_to_neo4j
            sync_experiment_to_neo4j(record)
            record.progress_message = f"Manual child added and synced to Neo4j: {child.node_id}"
            store.save_experiment(record)
        except Exception as exc:
            record.progress_message = f"Manual child added, Neo4j sync failed: {exc}"
            store.save_experiment(record)

    return record
