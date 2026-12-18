from __future__ import annotations

import re
from collections import Counter
from app.utils import strip_think_blocks


def normalize_text(text: str) -> str:
    text = strip_think_blocks(str(text)).lower().replace("ё", "е")
    text = re.sub(r"[`*_#>\[\]{}()]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"^[\s:;,.!?\-—]+|[\s:;,.!?\-—]+$", "", text)
    # Common prefix produced by chat models.
    text = re.sub(r"^(ответ|answer)\s*[:\-]?\s*", "", text).strip()
    return text


def parse_class_label(text: str, labels: list[str]) -> str:
    cleaned = normalize_text(text)
    tokens = re.findall(r"[a-zа-я0-9_]+", cleaned)
    label_norm = {normalize_text(x): x for x in labels}
    if "not_entailment" in labels and cleaned in {"не следует", "not entailment", "not entailed"}:
        return "not_entailment"
    if "not_entailment" in labels and tokens[:1] == ["не"]:
        return "unknown"
    # Direct beginning match is preferred.
    for lbl_norm, lbl in label_norm.items():
        if cleaned == lbl_norm or cleaned.startswith(lbl_norm + " "):
            return lbl
    aliases = {
        "yes": {"yes", "y", "true", "1", "да", "верно", "истина"},
        "no": {"no", "n", "false", "0", "нет", "неверно", "ложь"},
        "entailment": {"entailment", "entailed", "entails", "следует", "вытекает"},
        "not_entailment": {"not_entailment", "not", "neutral", "contradiction", "не", "нет", "не_следует"},
    }
    for token in tokens[:20]:
        for label, values in aliases.items():
            if label in labels and token in values:
                return label
    return "unknown"


def extract_answer_text(text: str) -> str:
    if text is None:
        return ""

    value = strip_think_blocks(str(text)).strip()

    # Убираем DSPy structured-output markers, если они попали в raw answer.
    value = re.sub(r"\[\[\s*##\s*answer\s*##\s*\]", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\[\[\s*##\s*completed\s*##\s*\]", "", value, flags=re.IGNORECASE)

    # Убираем частые префиксы.
    value = re.sub(r"^\s*(ответ|answer)\s*[:：\-]?\s*", "", value, flags=re.IGNORECASE).strip()

    # Берём первую непустую строку.
    lines = [x.strip() for x in value.splitlines() if x.strip()]
    value = lines[0] if lines else ""

    # Если модель вернула структурный мусор после ответа.
    value = value.split("[[")[0].strip()

    # Убираем кавычки и markdown.
    value = value.strip(" \t\n\r\"'`«»")

    # Частый плохой ответ для RuCoS.
    # Не заменяем на пустоту, чтобы ошибка была видна в samples.
    if value.lower() in {"@placeholder", "placeholder"}:
        return "@placeholder"

    # Если модель зачем-то вернула длинное предложение с "Ответ: X",
    # повторно пытаемся вытащить правую часть.
    match = re.search(r"(?:ответ|answer)\s*[:：]\s*(.+)$", value, flags=re.IGNORECASE)
    if match:
        value = match.group(1).strip(" \t\n\r\"'`«»")

    # Убираем финальную точку у коротких ответов.
    if 3 < len(value) <= 120 and value.endswith("."):
        value = value[:-1].strip()

    return value[:500]

def exact_match_score(gold: str, pred: str) -> float:
    return 1.0 if normalize_text(gold) == normalize_text(pred) else 0.0


def token_f1_score(gold: str, pred: str) -> float:
    g = re.findall(r"[a-zа-я0-9]+", normalize_text(gold))
    p = re.findall(r"[a-zа-я0-9]+", normalize_text(pred))
    if not g or not p:
        return 0.0
    common = Counter(g) & Counter(p)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(p)
    recall = same / len(g)
    return 2 * precision * recall / (precision + recall)


def accuracy(golds: list[str], preds: list[str]) -> float:
    if not golds:
        return 0.0
    return sum(g == p for g, p in zip(golds, preds)) / len(golds)


def macro_f1(golds: list[str], preds: list[str], labels: list[str] | None = None) -> float:
    labels = labels or sorted(set(golds) | set(preds))
    if not labels:
        return 0.0
    scores: list[float] = []
    for label in labels:
        tp = sum(1 for g, p in zip(golds, preds) if g == label and p == label)
        fp = sum(1 for g, p in zip(golds, preds) if g != label and p == label)
        fn = sum(1 for g, p in zip(golds, preds) if g == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        scores.append(f1)
    return sum(scores) / len(scores)


def default_labels_for_task(task_type: str, provided: list[str] | None = None) -> list[str]:
    if provided:
        return [x.strip() for x in provided if x.strip()]
    if task_type == "yes_no_qa":
        return ["yes", "no"]
    if task_type == "argument_relation":
        return ["support", "attack", "neutral"]
    if task_type == "rte":
        return ["entailment", "not_entailment"]
    return []
