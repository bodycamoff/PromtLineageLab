"""Map uploaded table columns to a validated DatasetV2. No file system writes."""
from __future__ import annotations

from collections import Counter
import random
from math import isfinite
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from app.contract import (
    METRICS, OUTPUT, SPLITS, DatasetV2, Example, InputField, Kind, Metric, Metrics,
    Output, StrictModel, Task, Text, as_text, load_json, render_inputs,
)
from app.datasets import _flatten_rucos_rows, _load_rows
from app.utils import stable_hash


class Column(StrictModel):
    source: str = Field(min_length=1)
    role: Literal["input", "reference", "metadata", "ignore", "id", "split", "group"]
    name: str = ""
    type: Literal["string", "number", "boolean", "json"] = "string"
    description: str = ""


class Plan(StrictModel):
    name: Text
    language: Text = "ru"
    kind: Kind
    description: Text
    primary: Metric
    columns: list[Column]
    labels: list[Text] = Field(default_factory=list)
    aliases: dict[Text, Text] = Field(default_factory=dict)
    percentages: tuple[int, int, int] = (60, 20, 20)
    seed: int = 42

    @model_validator(mode="after")
    def check_mapping(self):
        counts = Counter(c.role for c in self.columns)
        if not counts["input"] or not counts["reference"]:
            raise ValueError("Выберите минимум один вход модели и один эталон")
        if len(set(c.source for c in self.columns)) != len(self.columns):
            raise ValueError("Каждому столбцу можно назначить только одну роль")
        if any(counts[r] > 1 for r in ("id", "split", "group")):
            raise ValueError("Для ID, группы и выборки допускается по одному столбцу")
        if self.kind == "classification" and counts["reference"] != 1:
            raise ValueError("Для классификации нужен один столбец с классами")
        names = [c.name.strip().casefold() for c in self.columns if c.role == "input"]
        if not all(names) or len(set(names)) != len(names):
            raise ValueError("Укажите непустые уникальные названия входов")
        if not counts["split"] and (min(self.percentages) < 0 or sum(self.percentages) != 100 or not self.percentages[1]):
            raise ValueError("Сумма долей должна быть 100%, доля dev больше нуля")
        if self.aliases and self.kind != "classification":
            raise ValueError("Переименование классов доступно только для классификации")
        return self


def _legacy_answers(rows):
    for row in rows:
        variants = list(dict.fromkeys([row["answer"], *row.pop("candidate_answers")]))
        row["answer"] = variants if len(variants) > 1 else variants[0]
    return rows, list(rows[0])


def read_table(filename: str, content: bytes):
    if Path(filename).suffix.lower() == ".json":
        obj = load_json(content.decode("utf-8-sig"))
        if isinstance(obj, dict) and "schema_version" in obj:
            if obj["schema_version"] == "2.0.0":
                return DatasetV2.model_validate(obj)
            if obj["schema_version"] != "1.0.0":
                raise ValueError("Неизвестная версия схемы")
            from app.models import DatasetDocument
            old = DatasetDocument.model_validate(obj)
            rows = [r.model_dump() for r in old.rows]
            if old.task_type == "extractive_qa":
                return _legacy_answers(rows)
            for row in rows:
                row.pop("candidate_answers")
                row["label"] = row.pop("answer")
            return rows, list(rows[0])
    rows, columns = _load_rows(filename, content)
    if any(isinstance(row.get("passage"), dict) and isinstance(row.get("qas"), list) for row in rows):
        for i, row in enumerate(rows, 1):
            if not isinstance(row.get("passage"), dict) or not isinstance(row.get("qas"), list) or not row["qas"]:
                raise ValueError(f"Запись {i} — проверьте passage и qas в RuCoS")
        flat = _flatten_rucos_rows(rows)
        for row in flat:
            if row["source_idx"] is None:
                row["source_idx"] = stable_hash(row["passage"])
        return _legacy_answers(flat)
    if not columns or any(not key.strip() for key in columns):
        raise ValueError("Укажите названия всех столбцов")
    return rows, columns


def read_parts(parts):
    """Combine separate splits without dropping user columns."""
    combined, headers = [], None
    for split, filename, content in parts:
        part = read_table(filename, content)
        if isinstance(part, DatasetV2):
            raise ValueError("Загрузите готовый контракт 2.0 одним файлом")
        rows, columns = part
        if headers is None:
            headers = columns
        if set(columns) != set(headers):
            raise ValueError(f"В файле {split} другой набор столбцов")
        if any(k.strip().casefold() in {"split", "subset", "выборка"} for k in columns):
            raise ValueError("В файлах уже есть столбец выборки. Уберите его или загрузите общую таблицу.")
        combined.extend(dict(row, split=split) for row in rows)
    return combined, [*headers, "split"]


def inspect(rows, columns):
    fields = []
    for col in columns:
        values = [as_text(row.get(col)).strip() if row.get(col) is not None else "" for row in rows]
        counts = Counter(v for v in values if v)
        fields.append(dict(source=col, missing=values.count(""), distinct=len(counts),
                           values=list(counts) if len(counts) <= 50 and all(len(k) < 120 for k in counts) else []))
    return dict(count=len(rows), fields=fields, sample=rows[:10])


def _typed(value, dtype):
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError("пропущено значение")
    if dtype == "json":
        obj = load_json(value) if isinstance(value, str) else value
        if not isinstance(obj, (list, dict)):
            raise ValueError("ожидается массив или объект JSON")
        return obj
    if dtype == "string":
        return as_text(value).strip()
    if dtype == "boolean":
        key = str(value).strip().lower()
        if key not in {"true", "false", "1", "0", "да", "нет"}:
            raise ValueError("ожидается логическое значение")
        return key in {"true", "1", "да"}
    if type(value) is bool or not isinstance(value, (int, str, float)):
        raise ValueError("ожидается число")
    if type(value) is int or (isinstance(value, str) and value.strip().lstrip("+-").isdigit()):
        return int(value)
    number = float(value)
    if not isfinite(number):
        raise ValueError("ожидается конечное число")
    return int(number) if number.is_integer() else number


def _assign_splits(examples, plan):
    groups = {}
    for ex in examples:
        groups.setdefault((ex.group is not None, ex.group or ex.id), []).append(ex)
    names = [name for name, pct in zip(SPLITS, plan.percentages) if pct]
    if len(groups) < len(names):
        raise ValueError("Недостаточно независимых групп. Для маленького набора уменьшите число выборок.")
    keys = sorted(groups)
    random.Random(plan.seed).shuffle(keys)
    keys.sort(key=lambda k: -len(groups[k]))
    remaining = {name: len(examples) * pct / 100 for name, pct in zip(SPLITS, plan.percentages) if pct}
    unused = list(names)
    for i, key in enumerate(keys):
        options = unused if len(keys) - i == len(unused) else names
        split = max(options, key=remaining.get)
        if split in unused:
            unused.remove(split)
        for ex in groups[key]:
            ex.split = split
        remaining[split] -= len(groups[key])


def convert(rows, columns, plan: Plan) -> DatasetV2:
    if {c.source for c in plan.columns} != set(columns):
        raise ValueError("Столбцы файла изменились. Проверьте соответствие полей.")
    fields = {}
    for c in plan.columns:
        if c.role == "input":
            fields[c.name.strip()] = InputField(type=c.type, description=c.description.strip())
    examples = []
    for i, row in enumerate(rows, 1):
        values, refs, meta = {}, [], {}
        sample_id, split, group = str(i), "dev", None
        for col in plan.columns:
            value = row.get(col.source)
            try:
                if col.role == "input":
                    values[col.name.strip()] = _typed(value, col.type)
                elif col.role == "metadata":
                    meta[col.source] = value
                elif col.role == "reference":
                    if plan.kind == "structured":
                        refs.append(_typed(value, "json"))
                    else:
                        for v in value if isinstance(value, list) else [value]:
                            text = _typed(v, "string")
                            refs.append(plan.aliases.get(text, text))
                elif col.role == "id":
                    sample_id = _typed(value, "string")
                elif col.role == "group":
                    group = _typed(value, "string")
                elif col.role == "split":
                    label = _typed(value, "string").lower()
                    split = {"validation": "dev", "val": "dev"}.get(label, label)
                    if split not in SPLITS:
                        raise ValueError("укажите train, dev или test")
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Запись {i}, столбец «{col.source}» — {exc}") from exc
        examples.append(Example(id=sample_id, inputs=values, references=refs, metadata=meta, split=split, group=group))
    preset = any(c.role == "split" for c in plan.columns)
    if not preset:
        _assign_splits(examples, plan)
    labels = plan.labels
    if plan.kind == "classification" and not labels:
        labels = list(dict.fromkeys(ex.references[0] for ex in examples))
    task = Task(type=plan.kind, description=plan.description, inputs=fields,
                output=Output(type=OUTPUT[plan.kind], labels=labels),
                metrics=Metrics(primary=plan.primary, secondary=[m for m in METRICS[plan.kind] if m != plan.primary]))
    return DatasetV2(schema_version="2.0.0", name=plan.name, language=plan.language,
                     task=task, examples=examples, split_seed=None if preset else plan.seed)


def summary(doc: DatasetV2):
    stats = Counter(ex.split for ex in doc.examples)
    labels = doc.task.output.labels
    distribution = {key: Counter(ex.references[0] for ex in doc.examples if ex.split == key)
                    for key in SPLITS} if labels else {}
    return dict(
        count=len(doc.examples), name=doc.name, task=doc.task, seed=doc.split_seed,
        sizes={key: stats[key] for key in SPLITS}, distribution=distribution,
        sample=[{"id": ex.id, "split": ex.split, "input": render_inputs(ex.inputs, doc.task.inputs),
                 "references": ex.references, "metadata": ex.metadata} for ex in doc.examples[:10]],
    )
