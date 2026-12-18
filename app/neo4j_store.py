from __future__ import annotations

import json
from typing import Any

from neo4j import GraphDatabase

from app.config import settings
from app.models import ExperimentRecord


def _safe_props(props: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in props.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            result[key] = value
        else:
            result[key] = json.dumps(value, ensure_ascii=False)
    return result


def neo4j_health() -> dict[str, Any]:
    if not settings.neo4j_password:
        return {"ok": False, "uri": settings.neo4j_uri, "error": "Neo4j отключён"}
    try:
        driver = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
        with driver.session(database=settings.neo4j_database) as session:
            value = session.run("RETURN 1 AS ok").single()["ok"]
        driver.close()
        return {"ok": value == 1, "uri": settings.neo4j_uri}
    except Exception as exc:
        return {"ok": False, "uri": settings.neo4j_uri, "error": str(exc)}


def sync_experiment_to_neo4j(record: ExperimentRecord) -> None:
    driver = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
    try:
        with driver.session(database=settings.neo4j_database) as session:
            session.execute_write(_create_constraints)
            session.execute_write(_write_record, record.model_dump())
    finally:
        driver.close()


def _create_constraints(tx) -> None:
    tx.run("CREATE CONSTRAINT experiment_id_unique IF NOT EXISTS FOR (e:Experiment) REQUIRE e.experiment_id IS UNIQUE")
    tx.run("CREATE CONSTRAINT run_id_unique IF NOT EXISTS FOR (r:Run) REQUIRE r.run_id IS UNIQUE")
    tx.run("CREATE CONSTRAINT prompt_node_unique IF NOT EXISTS FOR (p:PromptVersion) REQUIRE p.node_id IS UNIQUE")
    tx.run("CREATE CONSTRAINT dataset_id_unique IF NOT EXISTS FOR (d:Dataset) REQUIRE d.dataset_id IS UNIQUE")
    tx.run("CREATE CONSTRAINT model_id_unique IF NOT EXISTS FOR (m:Model) REQUIRE m.model_id IS UNIQUE")
    tx.run("CREATE CONSTRAINT optimizer_name_unique IF NOT EXISTS FOR (o:Optimizer) REQUIRE o.name IS UNIQUE")


def _write_record(tx, record: dict[str, Any]) -> None:
    config = record["config"]
    dataset = record.get("dataset") or {"dataset_id": config["dataset_id"], "name": config["dataset_id"]}
    results = record.get("results") or {}

    tx.run(
        """
        MERGE (e:Experiment {experiment_id: $experiment_id})
        SET e += $props
        MERGE (r:Run {run_id: $run_id})
        SET r += $run_props
        MERGE (e)-[:HAS_RUN]->(r)
        MERGE (d:Dataset {dataset_id: $dataset_id})
        SET d += $dataset_props
        MERGE (r)-[:EVALUATED_ON]->(d)
        MERGE (m:Model {model_id: $model_id})
        SET m.backend = 'ollama'
        MERGE (r)-[:USES_MODEL]->(m)
        MERGE (o:Optimizer {name: $optimizer})
        MERGE (r)-[:USES_OPTIMIZER]->(o)
        """,
        experiment_id=record["experiment_id"],
        run_id=record["run_id"],
        dataset_id=dataset["dataset_id"],
        model_id=("openrouter/" if config.get("provider") == "openrouter" else "") + config["model"],
        optimizer=config["optimizer"],
        props=_safe_props({
            "experiment_id": record["experiment_id"],
            "schema_version": record["schema_version"],
            "timestamp": record["timestamp"],
            "status": record["status"],
            "best_node_id": results.get("best_node_id"),
            "base_score_dev": results.get("base_score_dev"),
            "optimized_score_dev": results.get("optimized_score_dev"),
            "optimized_score_test": results.get("optimized_score_test"),
            "base_accuracy_dev": results.get("base_accuracy_dev"),
            "optimized_accuracy_dev": results.get("optimized_accuracy_dev"),
            "optimized_accuracy_test": results.get("optimized_accuracy_test"),
            "improvement_dev": results.get("improvement_dev"),
            "improvement_test": results.get("improvement_test"),
            "optimization_time_sec": results.get("optimization_time_sec"),
        }),
        run_props=_safe_props({
            "run_id": record["run_id"],
            "train_size": config["train_size"],
            "dev_size": config["dev_size"],
            "test_size": config["test_size"],
            "temperature": config["temperature"],
            "max_tokens": config["max_tokens"],
            "random_seed": config["random_seed"],
        }),
        dataset_props=_safe_props(dataset),
    )

    for node in record.get("lineage_tree", []):
        metrics = node.get("metrics") or {}
        tx.run(
            """
            MATCH (e:Experiment {experiment_id: $experiment_id})
            MERGE (p:PromptVersion {node_id: $node_id})
            SET p += $props
            MERGE (e)-[:HAS_PROMPT_VERSION]->(p)
            """,
            experiment_id=record["experiment_id"],
            node_id=node["node_id"],
            props=_safe_props({
                "node_id": node["node_id"],
                "parent_id": node.get("parent_id"),
                "generation": node.get("generation"),
                "mutation_operator": node.get("mutation_operator"),
                "mutation_reason": node.get("mutation_reason"),
                "prompt_text": node.get("prompt_text"),
                "execution_feedback": node.get("execution_feedback"),
                "score_dev": metrics.get("score_dev"),
                "score_test": metrics.get("score_test"),
                "accuracy_dev": metrics.get("accuracy_dev"),
                "accuracy_test": metrics.get("accuracy_test"),
                "macro_f1_dev": metrics.get("macro_f1_dev"),
                "macro_f1_test": metrics.get("macro_f1_test"),
                "exact_match_dev": metrics.get("exact_match_dev"),
                "exact_match_test": metrics.get("exact_match_test"),
                "token_f1_dev": metrics.get("token_f1_dev"),
                "token_f1_test": metrics.get("token_f1_test"),
                "metrics_json": metrics,
                "evaluation_summary_json": node.get("evaluation_summary"),
            }),
        )

        if node.get("parent_id"):
            tx.run(
                """
                MATCH (child:PromptVersion {node_id: $child_id})
                MATCH (parent:PromptVersion {node_id: $parent_id})
                MERGE (child)-[:CHILD_OF]->(parent)
                """,
                child_id=node["node_id"],
                parent_id=node["parent_id"],
            )

        for name, value in metrics.items():
            if not isinstance(value, (int, float)):
                continue
            split = "dev" if name.endswith("_dev") else "test" if name.endswith("_test") else "unknown"
            metric_name = name.replace("_dev", "").replace("_test", "")
            metric_id = f"{node['node_id']}::{name}"
            tx.run(
                """
                MATCH (p:PromptVersion {node_id: $node_id})
                MERGE (mv:MetricValue {metric_id: $metric_id})
                SET mv.name = $name, mv.split = $split, mv.value = $value
                MERGE (p)-[:HAS_METRIC_VALUE]->(mv)
                """,
                node_id=node["node_id"],
                metric_id=metric_id,
                name=metric_name,
                split=split,
                value=float(value),
            )

        components = node.get("components") or {}
        for ctype in ["role", "instruction", "context", "constraints", "output_format"]:
            text = components.get(ctype) or ""
            component_id = f"{node['node_id']}::{ctype}"
            tx.run(
                """
                MATCH (p:PromptVersion {node_id: $node_id})
                MERGE (c:PromptComponent {component_id: $component_id})
                SET c.type = $type, c.text = $text
                MERGE (p)-[:HAS_COMPONENT]->(c)
                """,
                node_id=node["node_id"],
                component_id=component_id,
                type=ctype,
                text=text,
            )

        samples = (node.get("error_samples") or [])[:20] + (node.get("correct_predictions") or [])[:10]
        for idx, sample in enumerate(samples):
            sample_id = f"{node['node_id']}::sample::{idx}"
            tx.run(
                """
                MATCH (p:PromptVersion {node_id: $node_id})
                MERGE (s:PredictionSample {sample_id: $sample_id})
                SET s += $props
                MERGE (p)-[:PRODUCED_SAMPLE]->(s)
                """,
                node_id=node["node_id"],
                sample_id=sample_id,
                props=_safe_props(sample),
            )
