from __future__ import annotations

import csv
import io
import json
import random
from pathlib import Path
from typing import Any

from app.contract import DatasetV2, SPLITS, as_text, load_json, render_inputs
from app.models import ContractRow, ExperimentConfig
from app.metrics import default_labels_for_task
from app.models import ColumnMapping, DatasetDocument, DatasetInfo, DatasetRow, TaskType
from app.storage import store
from app.utils import short_id, stable_hash


PASSAGE_CANDIDATES = ["passage", "text", "context", "article", "paragraph", "premise", "текст"]
QUESTION_CANDIDATES = ["question", "query", "hypothesis", "вопрос"]
ANSWER_CANDIDATES = ["answer", "answers", "gold", "label", "target", "ответ"]


def _norm_key(key: str) -> str:
    return key.strip().lower().replace(" ", "_")


def _pick_column(keys: list[str], candidates: list[str]) -> str | None:
    norm_to_orig = {_norm_key(k): k for k in keys}
    for candidate in candidates:
        if candidate in norm_to_orig:
            return norm_to_orig[candidate]
    return None


def _load_rows(filename: str, content: bytes) -> tuple[list[dict[str, Any]], list[str]]:
    suffix = Path(filename).suffix.lower()
    text = content.decode("utf-8-sig")

    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        if suffix == ".csv":
            try:
                delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|").delimiter
            except csv.Error:
                pass
        reader = csv.DictReader(io.StringIO(text), delimiter=delimiter, strict=True)
        rows = list(reader)
        columns = list(reader.fieldnames or [])
        if any(not k.strip() for k in columns) or len({_norm_key(k) for k in columns}) != len(columns):
            raise ValueError("Пустые или повторяющиеся заголовки таблицы")
        for index, row in enumerate(rows, 1):
            if None in row or None in row.values():
                raise ValueError(f"Запись {index} не соответствует заголовкам таблицы")
    elif suffix == ".jsonl":
        rows = []
        for line_no, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    rows.append(load_json(line))
                except ValueError as exc:
                    raise ValueError(f"Строка JSONL {line_no} — {exc}") from exc

    elif suffix == ".json":
        parsed = load_json(text)
        if isinstance(parsed, dict) and "data" in parsed:
            parsed = parsed["data"]
        if not isinstance(parsed, list):
            raise ValueError("В JSON нужен список объектов или поле data со списком.")
        rows = parsed

    else:
        raise ValueError("Поддерживаются CSV, TSV, JSONL и JSON")
    if not rows:
        raise ValueError("В файле нет записей.")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("Все записи должны быть объектами")
    if suffix in {".json", ".jsonl"}:
        columns = sorted({k for row in rows for k in row})
    return rows, columns


def normalize_label(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    text = str(value).strip()
    low = text.lower().replace("ё", "е")
    mapping = {
        "true": "yes", "1": "yes", "да": "yes", "yes": "yes", "y": "yes",
        "false": "no", "0": "no", "нет": "no", "no": "no", "n": "no",
        "entailment": "entailment", "entails": "entailment", "следует": "entailment",
        "not_entailment": "not_entailment", "not entailment": "not_entailment",
        "not-entailed": "not_entailment", "не следует": "not_entailment", "neutral": "not_entailment",
    }
    return mapping.get(low, text)


def _answer_to_text_and_candidates(answer_value: Any, fallback_candidates: list[str] | None = None) -> tuple[str, list[str]]:
    if answer_value is None:
        raise ValueError("Нет эталонного ответа")
    if fallback_candidates is not None and not isinstance(fallback_candidates, list):
        raise ValueError("candidate_answers должен быть списком")
    candidates = list(fallback_candidates or [])
    if isinstance(answer_value, list):
        texts: list[str] = []
        for item in answer_value:
            if item is None:
                raise ValueError("Пустой вариант ответа")
            if isinstance(item, dict):
                t = str(item.get("text") or item.get("answer") or "").strip()
            else:
                t = str(item).strip()
            if t:
                texts.append(t)
        if not texts:
            raise ValueError("Empty answer list")
        return texts[0], list(dict.fromkeys(texts + candidates))
    if isinstance(answer_value, dict):
        t = str(answer_value.get("text") or answer_value.get("answer") or "").strip()
        if not t:
            raise ValueError(f"Cannot read answer object: {answer_value!r}")
        return t, list(dict.fromkeys([t] + candidates))
    text = str(answer_value).strip()
    if not text:
        raise ValueError("Empty answer")
    return text, list(dict.fromkeys([text] + candidates))


def _flatten_rucos_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten RussianSuperGLUE/RuCoS-like records: passage + qas[] -> rows.

    Important:
    - candidate_answers = only gold answer variants;
    - candidates = all entity candidates from passage.entities.
    """
    flat: list[dict[str, Any]] = []

    for item in rows:
        passage_obj = item.get("passage")
        qas = item.get("qas")

        # Not RuCoS-like shape: leave rows unchanged.
        if not isinstance(passage_obj, dict) or not isinstance(qas, list):
            return rows

        if not isinstance(passage_obj.get("entities") or [], list):
            raise ValueError("В passage.entities ожидается список")
        passage_text = str(passage_obj.get("text") or "")

        # RuCoS entities usually contain only start/end.
        # Some variants may also contain explicit "text".
        entity_candidates: list[str] = []
        for entity in passage_obj.get("entities", []) or []:
            if not isinstance(entity, dict):
                continue

            explicit_text = entity.get("text")
            start = entity.get("start")
            end = entity.get("end")

            if explicit_text:
                value = str(explicit_text).strip()
            elif isinstance(start, int) and isinstance(end, int):
                value = passage_text[start:end].strip()
            else:
                value = ""

            if value:
                entity_candidates.append(value)

        entity_candidates = list(dict.fromkeys(entity_candidates))

        for qa in qas:
            if not isinstance(qa, dict):
                raise ValueError("Неверная запись qas")

            answers_raw = qa.get("answers") or []
            if not answers_raw:
                raise ValueError("В RuCoS для каждого вопроса нужен эталонный ответ")
            answer, gold_candidates = _answer_to_text_and_candidates(answers_raw, [])

            query = str(qa.get("query") or qa.get("question") or "").strip()
            if not passage_text.strip() or not query or not answer:
                raise ValueError("Пустой текст, вопрос или ответ RuCoS")

            flat.append({
                "passage": passage_text,
                "question": query,
                "answer": answer,

                # Только правильные ответы.
                "candidate_answers": gold_candidates,

                # Все сущности-кандидаты из passage.
                "candidates": entity_candidates,

                "source_idx": item.get("idx"),
                "qa_idx": qa.get("idx"),
            })

    return flat if flat else rows

def _detect_task(columns: list[str], rows: list[DatasetRow]) -> TaskType:
    keys = {_norm_key(key) for key in columns}
    labels = {row.answer.lower() for row in rows}
    if {"premise", "hypothesis", "label"} <= keys:
        return "rte"
    if labels <= {"support", "attack", "neutral"}:
        return "argument_relation"
    normalized = {normalize_label(label) for label in labels}
    if normalized <= {"yes", "no"}:
        return "yes_no_qa"
    if normalized <= {"entailment", "not_entailment"}:
        return "rte"
    return "extractive_qa"


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Ожидается непустая строка")
    return value.strip()


def _validate_rows(rows: list[DatasetRow], task: TaskType) -> None:
    labels = default_labels_for_task(task)
    for i, row in enumerate(rows, 1):
        if not row.passage.strip() or not row.question.strip() or not row.answer.strip():
            raise ValueError(f"Запись {i} содержит пустое поле")
        if labels:
            label = row.answer.lower() if task == "argument_relation" else normalize_label(row.answer)
            if label not in labels or any(x != row.answer for x in row.candidate_answers):
                raise ValueError(f"Запись {i} — нужен один класс из {labels}")
            row.answer = label
            row.candidate_answers = [label]


def parse_dataset_bytes(
    filename: str, content: bytes, *, mapping: ColumnMapping | None = None, task_type: TaskType | None = None,
) -> tuple[list[DatasetRow], list[str], TaskType]:
    if Path(filename).suffix.lower() == ".json":
        parsed = load_json(content.decode("utf-8-sig"))
        if isinstance(parsed, dict) and "schema_version" in parsed:
            doc = DatasetDocument.model_validate(parsed)
            if mapping or (task_type and task_type != doc.task_type):
                raise ValueError("Файл уже содержит схему данных и тип задачи")
            _validate_rows(doc.rows, doc.task_type)
            return doc.rows, list(DatasetRow.model_fields), doc.task_type
    rows, columns = _load_rows(filename, content)
    if not mapping:
        rows = _flatten_rucos_rows(rows)
        keys = list(rows[0])
        passage = _pick_column(keys, PASSAGE_CANDIDATES + ["argument"])
        question = _pick_column(keys, QUESTION_CANDIDATES + ["claim"])
        answer = _pick_column(keys, ANSWER_CANDIDATES + ["relation"])
        if not (passage and question and answer):
            raise ValueError(f"Укажите соответствие столбцов. Доступны {columns}")
        mapping = ColumnMapping(passage=passage, question=question, answer=answer)
    mapped = set(mapping.model_dump().values())
    if len(mapped) != 3 or not mapped.issubset(rows[0]):
        raise ValueError(f"Укажите три разных столбца. Доступны {list(rows[0])}")
    normalized = []
    for idx, row in enumerate(rows, 1):
        try:
            answer, golds = _answer_to_text_and_candidates(row[mapping.answer], row.get("candidate_answers"))
            entities = row.get("candidates", [])
            if not isinstance(entities, list):
                raise ValueError("candidates должен быть списком")
            normalized.append(DatasetRow(
                passage=_text(row[mapping.passage]), question=_text(row[mapping.question]),
                answer=answer, candidate_answers=golds, candidates=entities,
                meta={k: v for k, v in row.items() if k not in mapped | {"candidate_answers", "candidates"}},
            ))
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Запись {idx} — {exc}") from exc
    task = task_type or _detect_task(columns, normalized)
    _validate_rows(normalized, task)
    return normalized, columns, task


def save_uploaded_dataset(
    filename: str, content: bytes, display_name: str | None = None, *,
    mapping: ColumnMapping | None = None, task_type: TaskType | None = None,
) -> DatasetInfo:
    rows, columns, task_type = parse_dataset_bytes(filename, content, mapping=mapping, task_type=task_type)
    content_hash = stable_hash([task_type, [row.model_dump() for row in rows]])
    for saved in store.list_datasets():
        if saved.content_hash == content_hash and store.dataset_path(saved.dataset_id).exists():
            return saved
    dataset_id = short_id("ds")
    canonical_path = store.dataset_path(dataset_id)
    canonical_path.parent.mkdir(parents=True, exist_ok=True)
    with canonical_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(row.model_dump_json() + "\n")

    info = DatasetInfo(
        dataset_id=dataset_id,
        name=display_name or Path(filename).stem,
        filename=filename,
        row_count=len(rows),
        columns=columns, mapping=mapping, content_hash=content_hash,
        detected_task_type=task_type,
    )
    store.save_dataset_info(info)
    return info


def save_v2(doc: DatasetV2, filename: str, plan: dict | None = None) -> DatasetInfo:
    data = doc.model_dump()
    info = DatasetInfo(
        schema_version=doc.schema_version, dataset_id=short_id("ds"), name=doc.name,
        filename=filename, row_count=len(doc.examples), task=doc.task,
        columns=list(doc.task.inputs), detected_task_type=doc.task.type,
        content_hash=stable_hash([list(doc.task.inputs), data]), conversion_plan=plan,
        split_sizes={k: sum(ex.split == k for ex in doc.examples) for k in SPLITS},
        split_seed=doc.split_seed,
    )
    return store.save_document(info, data)


def load_v2(info: DatasetInfo) -> DatasetV2:
    doc = DatasetV2.model_validate_json(store.document_path(info.dataset_id).read_bytes())
    if stable_hash([list(doc.task.inputs), doc.model_dump()]) != info.content_hash:
        raise ValueError("Сохранённый набор изменился. Импортируйте его как новую версию.")
    return doc


def use_dataset_config(config: ExperimentConfig, info: DatasetInfo):
    if info.task and info.split_sizes:
        config.labels = info.task.output.labels
        config.primary_metric = info.task.metrics.primary
        config.task_type = info.task.type
        if info.split_seed is not None:
            config.random_seed = info.split_seed
        for key, size in info.split_sizes.items():
            setattr(config, f"{key}_size", size)
    else:
        config.primary_metric = None


def runtime_rows(doc: DatasetV2) -> list[ContractRow]:
    result = []
    for ex in doc.examples:
        text = render_inputs(ex.inputs, doc.task.inputs)
        refs = [as_text(ref) for ref in ex.references]
        result.append(ContractRow(
            example_id=ex.id, split=ex.split, rendered_input=text, answer=refs[0],
            candidate_answers=refs, passage=text, question=ex.id,
        ))
    return result


def load_dataset_rows(dataset_id: str) -> list[DatasetRow]:
    info = store.get_dataset_info(dataset_id)
    if info.schema_version == "2.0.0":
        return runtime_rows(load_v2(info))
    path = store.dataset_path(dataset_id)
    if not path.exists():
        raise KeyError(f"Dataset file not found: {dataset_id}")
    rows: list[DatasetRow] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(DatasetRow.model_validate_json(line))
    return rows


def split_dataset(rows: list[DatasetRow], *, train_size: int, dev_size: int, test_size: int, seed: int) -> tuple[list[DatasetRow], list[DatasetRow], list[DatasetRow]]:
    if rows and isinstance(rows[0], ContractRow):
        return tuple([row for row in rows if row.split == k] for k in SPLITS)
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    required = train_size + dev_size + test_size
    if required > len(shuffled):
        raise ValueError(
            f"Not enough rows: requested {required}, dataset has {len(shuffled)}. "
            "Reduce train/dev/test sizes or upload a bigger dataset."
        )
    train = shuffled[:train_size]
    dev = shuffled[train_size:train_size + dev_size]
    test = shuffled[train_size + dev_size:train_size + dev_size + test_size]
    return train, dev, test
