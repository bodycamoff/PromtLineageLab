from __future__ import annotations

import json
from collections.abc import Callable
from time import perf_counter

from app.contract import load_json
from app.metrics import (
    accuracy,
    default_labels_for_task,
    exact_match_score,
    extract_answer_text,
    macro_f1,
    parse_class_label,
    token_f1_score,
)
from app.models import DatasetRow, MetricBundle, PredictionSample, PromptComponents
from app.ollama_client import GenerationResult, ollama_client
from app.cloud import CloudError
from app.prompting import components_to_prompt
from app.utils import percentile, stable_hash


def score_prediction(
    *,
    gold: str,
    predicted_text: str,
    task_type: str,
    labels: list[str],
    gold_candidates: list[str] | None = None,
) -> tuple[str, bool, float, float]:
    if task_type == "classification":
        answer = predicted_text.strip().casefold()
        parsed = next((label for label in labels if label.casefold() == answer), "unknown")
        correct = parsed == gold
        return parsed, correct, float(correct), float(correct)
    if task_type == "structured":
        try:
            parsed = json.dumps(load_json(predicted_text), ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (ValueError, RecursionError):
            return "unknown", False, 0.0, 0.0
        correct = parsed in [gold, *(gold_candidates or [])]
        return parsed, correct, float(correct), float(correct)
    if task_type in {"yes_no_qa", "rte", "argument_relation"}:
        parsed = parse_class_label(predicted_text, labels)
        correct = parsed == gold
        return parsed, correct, 1.0 if correct else 0.0, 1.0 if correct else 0.0

    parsed = predicted_text.strip() if task_type == "text" else extract_answer_text(predicted_text)

    candidates = [gold]
    if gold_candidates:
        candidates.extend(gold_candidates)

    candidates = list(dict.fromkeys(str(x).strip() for x in candidates if str(x).strip()))

    em = max((exact_match_score(candidate, parsed) for candidate in candidates), default=0.0)
    f1 = max((token_f1_score(candidate, parsed) for candidate in candidates), default=0.0)

    return parsed, bool(em), em, f1

def evaluate_components(
    *,
    components: PromptComponents,
    client=ollama_client,
    rows: list[DatasetRow],
    model: str,
    temperature: float,
    max_tokens: int,
    task_type: str,
    labels: list[str] | None = None,
    split: str = "dev", primary_metric: str | None = None,
) -> tuple[MetricBundle, list[PredictionSample], list[PredictionSample]]:
    labels = default_labels_for_task(task_type, labels)

    def predict(row: DatasetRow) -> GenerationResult:
        return client.generate(
            model=model, prompt=components_to_prompt(components, row, task_type=task_type, labels=labels),
            temperature=temperature, max_tokens=max_tokens,
        )

    return evaluate_rows(rows, predict, task_type=task_type, labels=labels, split=split, primary_metric=primary_metric)


def evaluate_rows(
    rows: list[DatasetRow], predict: Callable[[DatasetRow], GenerationResult], *,
    task_type: str, labels: list[str], split: str, primary_metric: str | None = None,
) -> tuple[MetricBundle, list[PredictionSample], list[PredictionSample]]:
    golds: list[str] = []
    preds: list[str] = []
    ems: list[float] = []
    f1s: list[float] = []
    latencies: list[float] = []
    correct_samples: list[PredictionSample] = []
    error_samples: list[PredictionSample] = []
    input_tokens = 0
    output_tokens = 0
    error_count = 0

    failures = 0
    for row in rows:
        error = None
        started = perf_counter()
        try:
            result = predict(row)
            predicted_text = result.text
            latency_ms = result.latency_ms
            input_tokens += result.input_tokens
            output_tokens += result.output_tokens
        except CloudError:
            raise
        except Exception as exc:
            failures += 1
            error = f"{type(exc).__name__}: {exc}"[:1500]
            predicted_text = ""
            latency_ms = (perf_counter() - started) * 1000

        if error:
            parsed, correct, em, f1 = "unknown", False, 0.0, 0.0
        else:
            parsed, correct, em, f1 = score_prediction(
                gold=row.answer, predicted_text=predicted_text, task_type=task_type,
                labels=labels, gold_candidates=row.candidate_answers,
            )
        if error or (task_type not in {"extractive_qa", "text"} and parsed == "unknown"):
            error_count += 1
        golds.append(row.answer)
        preds.append(parsed)
        ems.append(em)
        f1s.append(f1)
        latencies.append(latency_ms)

        sample = PredictionSample(
            split=split, row_id=getattr(row, "example_id", None) or stable_hash(row.model_dump()), inference_error=error,
            passage=row.passage[:1200],
            question=row.question,
            gold=row.answer,
            predicted=predicted_text.strip()[:1500],
            parsed_pred=parsed,
            correct=correct,
            score=f1 if task_type in {"extractive_qa", "text"} and primary_metric != "exact_match" else em,
            latency_ms=latency_ms,
        )
        (correct_samples if correct else error_samples).append(sample)

    if failures and failures == len(rows):
        raise RuntimeError(f"Все запросы {split} завершились ошибкой. {error_samples[0].inference_error}")
    if task_type in {"yes_no_qa", "rte", "argument_relation", "classification"}:
        acc = accuracy(golds, preds)
        mf1 = macro_f1(golds, preds, labels)
        primary = mf1 if primary_metric == "macro_f1" else acc
        exact = acc
        tokf1 = mf1
    else:
        exact = sum(ems) / len(ems) if ems else 0.0
        tokf1 = sum(f1s) / len(f1s) if f1s else 0.0
        acc = exact
        mf1 = tokf1
        primary = exact if primary_metric in {"exact_match", "json_exact"} else tokf1

    metrics = MetricBundle(
        primary_score=primary,
        accuracy=acc,
        macro_f1=mf1,
        exact_match=exact,
        token_f1=tokf1,
        latency_ms_mean=sum(latencies) / len(latencies) if latencies else 0.0,
        latency_ms_p95=percentile(latencies, 95),
        error_count=error_count,
        n_eval=len(rows),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
    return metrics, correct_samples, error_samples
