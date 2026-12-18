"""Public dataset format. Independent of storage, model adapters and the import UI."""
from __future__ import annotations

import json
from typing import Annotated, Literal
from math import isfinite

from pydantic import BeforeValidator, BaseModel, ConfigDict, Field, JsonValue, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Kind = Literal["classification", "extractive_qa", "text", "structured"]
Metric = Literal["accuracy", "macro_f1", "exact_match", "token_f1", "json_exact"]
Split = Literal["train", "dev", "test"]
SPLITS = ("train", "dev", "test")
METRICS = {
    "classification": ("accuracy", "macro_f1"),
    "extractive_qa": ("token_f1", "exact_match"),
    "text": ("exact_match", "token_f1"),
    "structured": ("json_exact",),
}
OUTPUT = {"classification": "categorical", "extractive_qa": "string", "text": "string", "structured": "json"}


def load_json(text: str):
    """Reject non-finite numbers and ambiguous field names before any keys get lost."""
    def unique(items):
        data = {}
        for key, value in items:
            if key in data:
                raise ValueError(f"Повторяющийся ключ JSON «{key}»")
            data[key] = value
        return data

    def finite(raw):
        value = float(raw)
        if not isfinite(value):
            raise ValueError("Число JSON должно быть конечным")
        return value

    return json.loads(text, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class InputField(StrictModel):
    type: Literal["string", "number", "boolean", "json"] = "string"
    description: str = ""


class Output(StrictModel):
    type: Literal["categorical", "string", "json"]
    labels: list[Text] = Field(default_factory=list)


class Metrics(StrictModel):
    primary: Metric
    secondary: list[Metric] = Field(default_factory=list)


def task_schema(schema: dict) -> None:
    # Express cross-field constraints for external tools that only see JSON Schema.
    variants = []
    for kind, allowed in METRICS.items():
        labels = ({"minItems": 2, "uniqueItems": True} if kind == "classification" else {"maxItems": 0})
        output = {"properties": {"type": {"const": OUTPUT[kind]}, "labels": labels}}
        if kind == "classification":
            output["required"] = ["labels"]
        variants.append({"properties": {
            "type": {"const": kind}, "output": output,
            "metrics": {"properties": {
                "primary": {"enum": list(allowed)},
                "secondary": {"items": {"enum": list(allowed)}, "uniqueItems": True},
            }},
        }})
    schema["oneOf"] = variants


def validate_field_names(value):
    if isinstance(value, dict) and any(isinstance(k, str) and k.strip() != k for k in value):
        raise ValueError("Удалите пробелы по краям названий входов")
    return value


class Task(StrictModel):
    model_config = ConfigDict(json_schema_extra=task_schema)
    type: Kind
    description: Text
    inputs: Annotated[dict[Text, InputField], BeforeValidator(validate_field_names)] = Field(min_length=1)
    output: Output
    metrics: Metrics

    @model_validator(mode="after")
    def check_task(self):
        if self.output.type != OUTPUT[self.type]:
            raise ValueError(f"Для {self.type} нужен выход {OUTPUT[self.type]}")
        labels = [label.casefold() for label in self.output.labels]
        if self.type == "classification":
            if len(labels) < 2 or len(labels) != len(set(labels)) or "unknown" in labels:
                raise ValueError("Укажите минимум два разных класса. Метка unknown зарезервирована.")
        elif labels:
            raise ValueError("Классы нужны только для классификации")
        metrics = [self.metrics.primary, *self.metrics.secondary]
        if len(set(metrics)) != len(metrics) or not set(metrics) <= set(METRICS[self.type]):
            raise ValueError(f"Проверьте метрики для {self.type}. Допустимы {METRICS[self.type]}")
        if len({key.casefold() for key in self.inputs}) != len(self.inputs):
            raise ValueError("Имена входов должны различаться")
        return self


class Example(StrictModel):
    id: Text
    inputs: Annotated[dict[Text, JsonValue], BeforeValidator(validate_field_names)] = Field(min_length=1)
    references: list[JsonValue] = Field(min_length=1)
    split: Split
    group: Text | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


def as_text(value: JsonValue) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def render_inputs(inputs: dict[str, JsonValue], fields: dict[str, InputField]) -> str:
    parts = []
    for key, spec in fields.items():
        title = f"{key} ({spec.description})" if spec.description else key
        parts.append(f"{title}:\n{as_text(inputs[key])}")
    return "\n\n".join(parts)


def input_key(example: Example) -> str:
    # Normalize whitespace for overlap checks only. Preserve values sent to the model.
    return as_text({k: " ".join(v.split()).casefold() if isinstance(v, str) else v
                    for k, v in example.inputs.items()})


class DatasetV2(StrictModel):
    model_config = ConfigDict(json_schema_extra={
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "allOf": [{"properties": {"examples": {"contains": {"properties": {"split": {"const": "dev"}}}}}}],
        "if": {"properties": {"task": {"properties": {"type": {"const": "structured"}}}}},
        "then": {"properties": {"examples": {"items": {"properties": {
            "references": {"items": {"type": ["object", "array"]}}
        }}}}},
        "else": {"properties": {"examples": {"items": {"properties": {
            "references": {"items": {"type": "string", "minLength": 1}}
        }}}}},
    })
    schema_version: Literal["2.0.0"]
    name: Text
    language: Text = "ru"
    task: Task
    examples: list[Example] = Field(min_length=1)
    split_seed: int | None = None

    @model_validator(mode="after")
    def check_examples(self):
        ids = set()
        groups = {}
        seen = {}
        for i, ex in enumerate(self.examples, 1):
            prefix = f"Запись {i} ({ex.id}) — "
            if ex.id in ids:
                raise ValueError(prefix + "повтор идентификатора")
            ids.add(ex.id)
            if ex.inputs.keys() != self.task.inputs.keys():
                raise ValueError(prefix + "набор входов не соответствует описанию задачи")
            for name, spec in self.task.inputs.items():
                value = ex.inputs[name]
                valid = {
                    "string": isinstance(value, str) and bool(value.strip()),
                    "number": type(value) in (int, float),
                    "boolean": type(value) is bool,
                    "json": isinstance(value, (dict, list)),
                }
                if not valid[spec.type]:
                    raise ValueError(prefix + f"поле «{name}» должно иметь тип {spec.type}")
            for ref in ex.references:
                if self.task.type == "structured":
                    if not isinstance(ref, (dict, list)):
                        raise ValueError(prefix + "нужен JSON-объект или массив")
                elif not isinstance(ref, str) or not ref.strip():
                    raise ValueError(prefix + "нужен непустой текст эталона")
            if self.task.type == "classification":
                if len(ex.references) != 1 or ex.references[0] not in self.task.output.labels:
                    raise ValueError(prefix + f"неизвестный класс или несколько эталонов {ex.references}")
            key = input_key(ex)
            if key in seen:
                raise ValueError(prefix + f"входы дублируют запись {seen[key]}. Объедините варианты ответа.")
            seen[key] = i
            if ex.group and groups.setdefault(ex.group, ex.split) != ex.split:
                raise ValueError(prefix + f"группа «{ex.group}» встречается в разных выборках")
        if not any(ex.split == "dev" for ex in self.examples):
            raise ValueError("Для сравнения промптов нужна хотя бы одна запись dev")
        return self
