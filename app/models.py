from __future__ import annotations

from app.contract import Task, Metric, Split
from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel, Field


Answer = str
ExperimentStatus = Literal["queued", "running", "succeeded", "failed"]
LegacyTask = Literal["yes_no_qa", "rte", "extractive_qa", "argument_relation"]
TaskType = Literal["yes_no_qa", "rte", "extractive_qa", "argument_relation", "classification", "text", "structured"]
OptimizerKind = Literal["none", "manual_evolution", "dspy_bootstrap", "dspy_copro", "dspy_gepa"]


class DatasetRow(BaseModel):

    passage: str
    question: str
    answer: str


    candidate_answers: list[str] = Field(default_factory=list)

    candidates: list[str] = Field(default_factory=list)

    meta: dict[str, Any] = Field(default_factory=dict)


class ContractRow(DatasetRow):
    example_id: str
    split: Split
    rendered_input: str


class ColumnMapping(BaseModel):
    passage: str
    question: str
    answer: str


class DatasetDocument(BaseModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    task_type: LegacyTask
    rows: list[DatasetRow] = Field(min_length=1)


class DatasetInfo(BaseModel):
    schema_version: str = "1.0.0"
    task: Task | None = None
    split_sizes: dict[str, int] | None = None
    split_seed: int | None = None
    conversion_plan: dict[str, Any] | None = None
    mapping: ColumnMapping | None = None
    content_hash: str | None = None
    dataset_id: str
    name: str
    filename: str
    row_count: int
    columns: list[str] = Field(default_factory=list)
    detected_task_type: TaskType | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class PromptComponents(BaseModel):
    role: str = ""
    instruction: str
    context: str = ""
    constraints: str = ""
    output_format: str = "Ответ:"
    few_shot_examples: list[dict[str, str]] = Field(default_factory=list)


class ExperimentConfig(BaseModel):
    provider: Literal["ollama", "openrouter"] = "ollama"
    cloud_max_requests: int = Field(default=60, ge=1, le=1000, strict=True)
    primary_metric: Metric | None = None
    dataset_id: str
    model: str = "t-tech/T-lite-it-2.1:q4_K_M"
    optimizer: OptimizerKind = "dspy_bootstrap"
    task_type: TaskType = "extractive_qa"
    labels: list[str] = Field(default_factory=list, description="Allowed labels for classification tasks. Empty for extractive QA.")
    train_size: int = Field(default=24, ge=0)
    dev_size: int = Field(default=40, ge=1)
    test_size: int = Field(default=80, ge=0)
    random_seed: int = 42
    temperature: float = Field(default=0.0, ge=0, le=2)
    max_tokens: int = Field(default=96, ge=1, le=512)
    max_metric_calls: int = Field(default=80, ge=1, le=10000)
    copro_depth: int = Field(default=1, ge=1, le=10, strict=True)
    sync_neo4j: bool = True
    prompt: PromptComponents


class MetricBundle(BaseModel):
    primary_score: float
    accuracy: float = 0.0
    macro_f1: float = 0.0
    exact_match: float = 0.0
    token_f1: float = 0.0
    latency_ms_mean: float = 0.0
    latency_ms_p95: float = 0.0
    error_count: int = 0
    n_eval: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class PredictionSample(BaseModel):
    split: Literal["dev", "test"] | None = None
    row_id: str | None = None
    inference_error: str | None = None
    passage: str = ""
    question: str = ""
    gold: str
    predicted: str
    parsed_pred: str
    correct: bool
    score: float = 0.0
    latency_ms: float = 0.0


class PromptVersionNode(BaseModel):
    node_id: str
    parent_id: str | None = None
    generation: int
    mutation_operator: str
    mutation_reason: str
    prompt_text: str
    components: PromptComponents
    metrics: dict[str, float] = Field(default_factory=dict)
    evaluation_summary: dict[str, Any] = Field(default_factory=dict)
    execution_feedback: str = ""
    correct_predictions: list[PredictionSample] = Field(default_factory=list)
    error_samples: list[PredictionSample] = Field(default_factory=list)


class ExperimentResults(BaseModel):
    base_score_test: float | None = None
    optimizer_node_id: str | None = None
    optimizer_score_dev: float | None = None
    optimizer_score_test: float | None = None
    base_score_dev: float | None = None
    optimized_score_dev: float | None = None
    optimized_score_test: float | None = None
    improvement_dev: float | None = None
    improvement_test: float | None = None
    best_node_id: str | None = None
    optimization_time_sec: float | None = None

    # Backward-compatible aliases used by old UI/Neo4j queries.
    base_accuracy_dev: float | None = None
    optimized_accuracy_dev: float | None = None
    optimized_accuracy_test: float | None = None


class ExperimentRecord(BaseModel):
    schema_version: str = "0.5.0"
    split_hash: str | None = None
    experiment_id: str
    run_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    status: ExperimentStatus = "queued"
    progress_message: str = "Queued"
    error: str | None = None
    config: ExperimentConfig
    dataset: DatasetInfo | None = None
    results: ExperimentResults = Field(default_factory=ExperimentResults)
    lineage_tree: list[PromptVersionNode] = Field(default_factory=list)
    raw_samples: dict[str, list[PredictionSample]] = Field(default_factory=lambda: {
        "correct_predictions": [],
        "error_samples": [],
    })
    significance_tests: dict[str, Any] = Field(default_factory=dict)


class GraphNode(BaseModel):
    id: str
    label: str
    generation: int
    mutation_operator: str
    score_dev: float | None = None
    score_test: float | None = None
    accuracy_dev: float | None = None
    accuracy_test: float | None = None
    macro_f1_dev: float | None = None
    macro_f1_test: float | None = None
    exact_match_dev: float | None = None
    exact_match_test: float | None = None
    token_f1_dev: float | None = None
    token_f1_test: float | None = None
    prompt_text: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    source: str
    target: str
    type: str = "CHILD_OF"


class GraphResponse(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]
