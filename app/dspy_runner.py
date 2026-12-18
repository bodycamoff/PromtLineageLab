from __future__ import annotations

import time
from typing import Any

from app.config import settings
from app.evaluation import evaluate_rows, score_prediction
from app.ollama_client import GenerationResult
from app.cloud import cloud_lm
from app.metrics import default_labels_for_task
from app.models import DatasetRow, ExperimentConfig, PromptVersionNode, PromptComponents
from app.prompting import components_to_instruction, format_input, prompt_text_for_storage
from app.utils import short_id


def _import_dspy():
    try:
        import litellm  # type: ignore
        litellm.drop_params = True
    except Exception:
        pass
    try:
        import dspy  # type: ignore
        return dspy
    except Exception as exc:
        raise RuntimeError(
            "DSPy is not installed. Run: python -m pip install 'dspy-ai>=3.0.0' litellm gepa"
        ) from exc


def _configure_lm(dspy: Any, config: ExperimentConfig):
    if config.provider == "openrouter":
        return cloud_lm(dspy, config), f"openrouter/{config.model}"
    model, temperature, max_tokens = config.model, config.temperature, config.max_tokens
    try:
        import litellm  # type: ignore
        litellm.drop_params = True
    except Exception:
        pass

    model_name = model if model.startswith("ollama_chat/") else f"ollama_chat/{model}"

    lm = dspy.LM(
        model_name,
        api_base=settings.ollama_base_url.rstrip("/"),
        api_key="",
        temperature=temperature,
        max_tokens=max_tokens,
        cache=False,
    )

    return lm, model_name


def _make_signature(dspy: Any, instructions: str):
    class GenericSignature(dspy.Signature):  # type: ignore
        """Generic task signature. Runtime instructions are injected with with_instructions()."""
        input_text: str = dspy.InputField(desc="Именованные входные поля задачи")
        answer: str = dspy.OutputField(desc="Итоговый ответ модели")

    return GenericSignature.with_instructions(instructions)


def _make_program(dspy: Any, instructions: str):
    sig = _make_signature(dspy, instructions)

    class GenericProgram(dspy.Module):  # type: ignore
        def __init__(self):
            super().__init__()
            self.predict = dspy.Predict(sig)

        def forward(self, input_text: str):
            return self.predict(input_text=input_text)

    return GenericProgram()


def _examples(dspy: Any, rows: list[DatasetRow], *, task_type: str) -> list[Any]:
    examples = []

    for row in rows:
        examples.append(
            dspy.Example(
                input_text=format_input(row, task_type=task_type),
                answer=row.answer,
                candidate_answers=row.candidate_answers,
            ).with_inputs("input_text")
        )

    return examples

def _extract_compiled_components(compiled: Any, fallback: PromptComponents, *, task_type: str, labels: list[str]) -> PromptComponents:
    comp = fallback.model_copy(deep=True)
    instructions = str(compiled.predict.signature.instructions)
    if instructions != components_to_instruction(fallback, task_type=task_type, labels=labels):
        comp = PromptComponents(instruction=instructions, output_format="")
    comp.few_shot_examples = [
        {"input": str(demo.input_text), "output": str(demo.answer)}
        for demo in compiled.predict.demos if hasattr(demo, "input_text") and hasattr(demo, "answer")
    ]
    return comp


def _evaluate_node(node, program, config, labels, dev, test):
    def predict(row: DatasetRow) -> GenerationResult:
        started = time.perf_counter()
        pred = program(input_text=format_input(row, task_type=config.task_type))
        return GenerationResult(text=str(pred.answer), latency_ms=(time.perf_counter() - started) * 1000)

    for split, rows in (("dev", dev), ("test", test)):
        if not rows:
            continue
        metrics, correct, errors = evaluate_rows(
            rows, predict, task_type=config.task_type, labels=labels, split=split, primary_metric=config.primary_metric,
        )
        summary = metrics.model_dump(exclude={"input_tokens", "output_tokens"})
        node.metrics[f"score_{split}"] = metrics.primary_score
        for name in ("accuracy", "macro_f1", "exact_match", "token_f1", "latency_ms_mean", "latency_ms_p95"):
            node.metrics[f"{name}_{split}"] = summary[name]
        if split == "dev":
            node.evaluation_summary.update(summary)
        else:
            node.evaluation_summary["test"] = summary
        node.correct_predictions.extend(correct)
        node.error_samples.extend(errors)
    if config.primary_metric:
        node.evaluation_summary["optimizer_example_metric"] = (
            "accuracy" if config.primary_metric == "macro_f1" else config.primary_metric
        )
    node.evaluation_summary["adapter"] = "dspy.ChatAdapter"
    node.evaluation_summary["signature_instructions"] = program.predict.signature.instructions
    node.evaluation_summary["answer_prefix"] = program.predict.signature.fields["answer"].json_schema_extra.get("prefix")


def _metric_factory(task_type: str, labels: list[str], rich_feedback: bool = False, primary_metric=None):
    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        predicted = str(getattr(pred, "answer", pred))
        gold_candidates = []
        try:
            gold_candidates = list(getattr(gold, "candidate_answers", []) or [])
        except Exception:
            gold_candidates = []

        parsed, correct, em, f1 = score_prediction(
            gold=str(gold.answer),
            predicted_text=predicted,
            task_type=task_type,
            labels=labels,
            gold_candidates=gold_candidates,
        )
        score = f1 if task_type in {"extractive_qa", "text"} and primary_metric != "exact_match" else em
        if not rich_feedback:
            return score
        if correct:
            feedback = f"Correct. Gold={gold.answer}. Pred={parsed}."
        else:
            if task_type in {"structured", "text"}:
                feedback = f"Expected {gold.answer}, got {predicted}. Improve the instruction for {task_type}."
            elif task_type == "extractive_qa":
                feedback = f"Wrong extractive QA answer. Gold span/entity: {gold.answer}. Model predicted: {predicted}. Improve instruction to answer with a short span from the text only."
            else:
                feedback = f"Wrong classification. Allowed labels={labels}. Gold={gold.answer}. Model predicted={predicted}, parsed={parsed}. Improve instruction to output exactly one allowed label."
        try:
            import dspy  # type: ignore
            return dspy.Prediction(score=score, feedback=feedback)
        except Exception:
            return {"score": score, "feedback": feedback}
    return metric


def run_dspy_optimizer(config: ExperimentConfig, train: list[DatasetRow], dev: list[DatasetRow], test: list[DatasetRow], split_hash: str) -> list[PromptVersionNode]:
    dspy = _import_dspy()
    lm, dspy_model = _configure_lm(dspy, config)
    if not train:
        raise ValueError("DSPy требует непустую обучающую выборку")
    if settings.promptlab_mock_ollama:
        raise ValueError("Для проверки без Ollama выберите оптимизатор none")
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        result = _optimize(dspy, lm, dspy_model, config, train, dev, test, split_hash)
        if config.provider == "openrouter":
            lm.transport.check()
        return result


def _search_details(program, method):
    """Preserve selection scores separately from the final dev assessment."""
    if method == "dspy_copro" and hasattr(program, "candidate_programs"):
        return {
            "split": "train", "evaluations": program.total_calls,
            "candidates": [
                dict(instruction=c["instruction"], prefix=c["prefix"],
                     score=float(c["score"])/100, depth=int(c["depth"])+1)
                for c in program.candidate_programs
            ],
        }
    stats = getattr(program, "detailed_results", None)
    if method == "dspy_gepa" and stats is not None:
        return {
            "split": "dev", "metric_calls": stats.total_metric_calls,
            "evaluations": stats.num_full_val_evals,
            "candidates": [
                dict(instruction=p.predict.signature.instructions,
                     prefix=p.predict.signature.fields["answer"].json_schema_extra.get("prefix"),
                     score=float(stats.val_aggregate_scores[i]), parents=stats.parents[i],
                     discovered_at=stats.discovery_eval_counts[i])
                for i,p in enumerate(stats.candidates)
            ],
        }
    return None


def _optimize(dspy, lm, dspy_model, config, train, dev, test, split_hash):
    labels = default_labels_for_task(config.task_type, config.labels)
    student = _program_for_components(dspy, config, config.prompt, labels)
    trainset = _examples(dspy, train, task_type=config.task_type)
    valset = _examples(dspy, dev, task_type=config.task_type)
    metric = _metric_factory(config.task_type, labels, rich_feedback=False, primary_metric=config.primary_metric)

    root_node = PromptVersionNode(
        node_id=short_id("pv-root"), parent_id=None, generation=0,
        mutation_operator="manual_user_prompt", mutation_reason="Исходная DSPy Signature/Module на основе промпта пользователя.",
        prompt_text=prompt_text_for_storage(config.prompt, task_type=config.task_type, labels=labels), components=config.prompt,
    )

    _evaluate_node(root_node, student, config, labels, dev, test)
    root_node.execution_feedback = f"DSPy baseline. LM={dspy_model}. split_hash={split_hash}"

    try:
        if config.optimizer == "dspy_bootstrap":
            teleprompter = dspy.BootstrapFewShot(metric=metric, max_bootstrapped_demos=min(4, len(trainset)), max_labeled_demos=min(4, len(trainset)))
            compiled = teleprompter.compile(student, trainset=trainset)
            operator = "dspy_bootstrap"
        elif config.optimizer == "dspy_copro":
            # COPRO генерирует инструкции, поэтому ему нужно больше output-токенов,
            # чем обычному solver-у, который возвращает короткий ответ.
            prompt_lm = lm.copy(temperature=0, max_tokens=max(768, config.max_tokens)) if config.provider == "openrouter" else dspy.LM(
                dspy_model,
                api_base=settings.ollama_base_url.rstrip("/"),
                api_key="",
                temperature=0.0,
                max_tokens=max(768, config.max_tokens),
                cache=False,
            )

            teleprompter = dspy.COPRO(
                metric=metric,
                breadth=2,
                depth=config.copro_depth,
                prompt_model=prompt_lm,
                init_temperature=0.5,
            )

            compiled = teleprompter.compile(
                student,
                trainset=trainset,
                eval_kwargs={"num_threads": 1, "display_progress": True},
            )
            operator = "dspy_copro"
        elif config.optimizer == "dspy_gepa":
            gepa_metric = _metric_factory(config.task_type, labels, rich_feedback=True, primary_metric=config.primary_metric)
            teleprompter = dspy.GEPA(metric=gepa_metric, max_metric_calls=config.max_metric_calls, num_threads=1, reflection_lm=lm.copy(max_tokens=max(768, config.max_tokens)), seed=config.random_seed, track_stats=True)
            compiled = teleprompter.compile(student, trainset=trainset, valset=valset)
            operator = "dspy_gepa"
        else:
            raise ValueError(f"Unsupported DSPy optimizer: {config.optimizer}")
        final_components = _extract_compiled_components(compiled, config.prompt, task_type=config.task_type, labels=labels)
        feedback = f"DSPy optimizer finished: {operator}. DSPy may optimize instructions and/or demos. split_hash={split_hash}"
    except Exception as exc:
        compiled = student
        operator = f"{config.optimizer}_failed_fallback_to_root"
        final_components = config.prompt
        feedback = f"DSPy optimizer failed, fallback to root. Error: {type(exc).__name__}: {exc}. split_hash={split_hash}"

    final_node = PromptVersionNode(
        node_id=short_id("pv"), parent_id=root_node.node_id, generation=1,
        mutation_operator=operator, mutation_reason=f"Результат DSPy optimizer: {operator}.",
        prompt_text=prompt_text_for_storage(final_components, task_type=config.task_type, labels=labels),
        components=final_components, execution_feedback=feedback,
    )
    if not operator.endswith("_failed_fallback_to_root"):
        _evaluate_node(final_node, compiled, config, labels, dev, test)
        try:
            details = _search_details(compiled, operator)
        except (AttributeError, TypeError, KeyError, IndexError, ValueError) as exc:
            # Optional telemetry must not discard completed evaluations on a DSPy upgrade.
            final_node.execution_feedback += f" Search history unavailable ({type(exc).__name__})."
        else:
            if details is not None:
                final_node.evaluation_summary["search"] = details
    return [root_node, final_node]


def _program_for_components(dspy, config, components, labels):
    root_instruction = components_to_instruction(components, task_type=config.task_type, labels=labels)
    student = _make_program(dspy, root_instruction)
    student.predict.demos = [
        dspy.Example(input_text=ex["input"], answer=ex["output"]).with_inputs("input_text")
        for ex in components.few_shot_examples
    ]
    return student


def evaluate_dspy_child(node: PromptVersionNode, config: ExperimentConfig, dev, test):
    dspy = _import_dspy()
    lm, _ = _configure_lm(dspy, config)
    labels = default_labels_for_task(config.task_type, config.labels)
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        program = _program_for_components(dspy, config, node.components, labels)
        _evaluate_node(node, program, config, labels, dev, test)
        if config.provider == "openrouter":
            lm.transport.check()
