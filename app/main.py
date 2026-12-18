from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import Request, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import settings
from app.cloud_keys import authorize, router as cloud_router
from app.contract import DatasetV2
from app.converter_api import router as converter_router
from app.datasets import use_dataset_config, load_v2, save_v2
from app.datasets import load_dataset_rows, save_uploaded_dataset
from app.experiment_runner import add_manual_child_to_experiment, run_experiment
from app.models import ColumnMapping, DatasetDocument, LegacyTask, ExperimentConfig, ExperimentRecord, GraphEdge, GraphNode, GraphResponse, PromptComponents
from app.neo4j_store import neo4j_health
from app.ollama_client import ollama_client
from app.storage import store
from app.utils import short_id

APP_DIR = Path(__file__).parent
STATIC_DIR = APP_DIR / "static"

app = FastAPI(
    title="Prompt Lineage Lab MVP",
    description="Alpha monolith for prompt optimization experiments, JSON artifacts and Neo4j lineage graphs.",
    version="0.5.0",
)
app.include_router(converter_router)
app.include_router(cloud_router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
executor = ThreadPoolExecutor(max_workers=2)


class ManualChildRequest(BaseModel):
    parent_node_id: str = Field(..., description="PromptVersion node_id to use as parent.")
    mutation_reason: str = "Ручная экспертная правка промпта."
    prompt: PromptComponents
    sync_neo4j: bool | None = None



@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "app": {"ok": True, "data_dir": str(settings.promptlab_data_dir)},
        "ollama": ollama_client.health(),
        "neo4j": neo4j_health(),
        "defaults": {
            "model": settings.ollama_model,
            "ollama_base_url": settings.ollama_base_url,
            "sync_neo4j": settings.promptlab_sync_neo4j,
            "copro_depth": ExperimentConfig.model_fields["copro_depth"].default,
        },
    }


@app.post("/api/datasets")
async def upload_dataset(
    file: UploadFile = File(...), mapping: str | None = Form(None), task_type: LegacyTask | None = Form(None),
):
    try:
        content = await file.read()
        if Path(file.filename or "").suffix.lower() == ".json":
            from app.contract import load_json
            obj = load_json(content.decode("utf-8-sig"))
            if isinstance(obj, dict) and obj.get("schema_version") == "2.0.0":
                if mapping or task_type:
                    raise ValueError("Файл 2.0 уже содержит схему и тип задачи")
                return save_v2(DatasetV2.model_validate(obj), file.filename)
        columns = ColumnMapping.model_validate_json(mapping) if mapping else None
        info = save_uploaded_dataset(file.filename or "dataset.csv", content, mapping=columns, task_type=task_type)
        return info
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/datasets/{dataset_id}/export", response_model=DatasetDocument | DatasetV2)
def export_dataset(dataset_id: str):
    try:
        info = store.get_dataset_info(dataset_id)
        if info.schema_version == "2.0.0":
            return load_v2(info)
        return DatasetDocument(task_type=info.detected_task_type, rows=load_dataset_rows(dataset_id))
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/datasets")
def list_datasets():
    return store.list_datasets()


@app.post("/api/experiments")
def create_experiment(config: ExperimentConfig, request: Request):
    try:
        dataset = store.get_dataset_info(config.dataset_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    use_dataset_config(config, dataset)
    authorize(request, config)
    if config.train_size + config.dev_size + config.test_size > dataset.row_count:
        raise HTTPException(422, f"В наборе только {dataset.row_count} строк. Уменьшите размеры выборок.")
    if config.optimizer.startswith("dspy_") and not config.train_size:
        raise HTTPException(422, "Для оптимизации DSPy нужна обучающая выборка")
    if dataset.detected_task_type and dataset.detected_task_type != config.task_type:
        raise HTTPException(422, f"Набор данных предназначен для задачи {dataset.detected_task_type}")

    experiment_id = short_id("exp")
    record = ExperimentRecord(
        experiment_id=experiment_id,
        run_id=short_id("run"),
        status="queued",
        progress_message="Queued",
        config=config,
    )
    store.save_experiment(record)
    executor.submit(run_experiment, experiment_id)
    return {"experiment_id": experiment_id, "status": "queued"}


@app.get("/api/experiments")
def list_experiments():
    records = store.list_experiments()
    return [
        {
            "experiment_id": r.experiment_id,
            "run_id": r.run_id,
            "timestamp": r.timestamp,
            "status": r.status,
            "progress_message": r.progress_message,
            "optimizer": r.config.optimizer,
            "dataset_id": r.config.dataset_id,
            "model": r.config.model,
            "provider": r.config.provider,
            "best_node_id": r.results.best_node_id,
            "base_score_dev": r.results.base_score_dev,
            "optimized_score_dev": r.results.optimized_score_dev,
            "optimized_score_test": r.results.optimized_score_test,
            "base_accuracy_dev": r.results.base_accuracy_dev,
            "optimized_accuracy_dev": r.results.optimized_accuracy_dev,
            "optimized_accuracy_test": r.results.optimized_accuracy_test,
            "error": r.error,
        }
        for r in records
    ]


@app.get("/api/experiments/{experiment_id}")
def get_experiment(experiment_id: str):
    try:
        return store.get_experiment(experiment_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/experiments/{experiment_id}/graph", response_model=GraphResponse)
def get_experiment_graph(experiment_id: str):
    try:
        record = store.get_experiment(experiment_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []
    for node in record.lineage_tree:
        nodes.append(GraphNode(
            id=node.node_id,
            label=f"gen{node.generation}: {node.mutation_operator}",
            generation=node.generation,
            mutation_operator=node.mutation_operator,
            score_dev=node.metrics.get("score_dev"),
            score_test=node.metrics.get("score_test"),
            accuracy_dev=node.metrics.get("accuracy_dev"),
            accuracy_test=node.metrics.get("accuracy_test"),
            macro_f1_dev=node.metrics.get("macro_f1_dev"),
            macro_f1_test=node.metrics.get("macro_f1_test"),
            exact_match_dev=node.metrics.get("exact_match_dev"),
            exact_match_test=node.metrics.get("exact_match_test"),
            token_f1_dev=node.metrics.get("token_f1_dev"),
            token_f1_test=node.metrics.get("token_f1_test"),
            prompt_text=node.prompt_text,
            details={
                "parent_id": node.parent_id,
                "mutation_reason": node.mutation_reason,
                "execution_feedback": node.execution_feedback,
                "metrics": node.metrics,
                "evaluation_summary": node.evaluation_summary,
                "components": node.components.model_dump(),
                "errors": [s.model_dump() for s in node.error_samples],
            },
        ))
        if node.parent_id:
            edges.append(GraphEdge(source=node.node_id, target=node.parent_id))
    return GraphResponse(nodes=nodes, edges=edges)



@app.post("/api/experiments/{experiment_id}/manual-child")
def create_manual_child(experiment_id: str, request: ManualChildRequest, http: Request):
    authorize(http, get_experiment(experiment_id).config, child=True)
    try:
        record = add_manual_child_to_experiment(
            experiment_id=experiment_id,
            parent_node_id=request.parent_node_id,
            prompt=request.prompt,
            mutation_reason=request.mutation_reason,
            sync_neo4j=request.sync_neo4j,
        )
        return record
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@app.post("/api/experiments/{experiment_id}/sync-neo4j")
def sync_experiment(experiment_id: str):
    try:
        from app.neo4j_store import sync_experiment_to_neo4j
        record = store.get_experiment(experiment_id)
        sync_experiment_to_neo4j(record)
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/prompt-templates")
def prompt_templates() -> dict[str, Any]:
    from app.prompting import expert_prompt, weak_prompt
    return {
        "weak": weak_prompt().model_dump(),
        "expert_argument": expert_prompt("argument_relation").model_dump(),
        "expert": expert_prompt().model_dump(),
        "expert_rucos": expert_prompt("extractive_qa").model_dump(),
        "expert_terra": expert_prompt("rte").model_dump(),
        "expert_yesno": expert_prompt("yes_no_qa").model_dump(),
    }
