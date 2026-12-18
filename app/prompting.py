from __future__ import annotations

from copy import deepcopy

from app.models import DatasetRow, PromptComponents, PromptVersionNode
from app.utils import short_id


def weak_prompt() -> PromptComponents:
    return PromptComponents(
        role="Нестрогая русскоязычная QA-инструкция.",
        instruction="Прочитай текст и вопрос. Ответь как считаешь.",
        context="Формат ответа явно не ограничен.",
        constraints="Можно использовать общие знания. Ответ можешь дать в свободной форме.",
        output_format="Свободный текстовый ответ.",
    )


def expert_prompt(task_type: str = "extractive_qa") -> PromptComponents:
    if task_type in {"structured", "classification", "text"}:
        return PromptComponents(instruction="Выполни задачу по указанным полям.",
                                output_format="Верни только ответ без пояснений.")
    if task_type == "argument_relation":
        return PromptComponents(
            role="Аналитик аргументации.",
            instruction="Определи, как высказывание относится к тезису.",
            context="support — довод в пользу тезиса, attack — довод против, neutral — довод не относится к тезису или не задаёт направления.",
            constraints="Учитывай только содержание высказывания и тезиса.",
            output_format="Верни один класс без пояснений.",
        )
    if task_type == "rte":
        return PromptComponents(
            role="Строгий классификатор textual entailment для русского языка.",
            instruction="Определи, следует ли гипотеза из предоставленного текста.",
            context="На вход подаются premise в поле 'Текст' и hypothesis в поле 'Вопрос'.",
            constraints="Используй только предоставленный текст. Не используй внешние знания. Ответ должен быть строго одним из классов: entailment или not_entailment.",
            output_format="Ответь ровно одним токеном: entailment или not_entailment.",
        )
    if task_type == "yes_no_qa":
        return PromptComponents(
            role="Экспертная инструкция для русскоязычной бинарной question answering задачи.",
            instruction="Определи, следует ли из предоставленного русского текста положительный ответ на вопрос.",
            context="На вход подаются passage и question. Решение должно следовать только из passage.",
            constraints="Используй только предоставленный текст. Внешние знания не используй. Ответ должен быть строго yes или no. Если нет основания для yes, выбери no. Не добавляй объяснений.",
            output_format="Ответь ровно одним токеном: yes или no.",
        )
    return PromptComponents(
        role="Строгая система extractive question answering для русского reading comprehension.",
        instruction="Найди в тексте ответ на вопрос и верни сам ответ максимально коротко.",
        context="На вход подаются passage и query. Ответ должен быть текстовым фрагментом или сущностью из passage.",
        constraints="Используй только предоставленный текст. Не используй внешние знания. Не добавляй пояснений. Если возможны несколько сущностей, выбери наиболее подходящую по вопросу.",
        output_format="Ответь только текстом ответа, без префиксов и комментариев.",
    )


def components_to_instruction(components: PromptComponents, *, task_type: str, labels: list[str] | None = None) -> str:
    labels = labels or []
    parts: list[str] = []
    if components.role.strip():
        parts.append(f"Роль:\n{components.role.strip()}")
    parts.append(f"Инструкция:\n{components.instruction.strip()}")
    if components.context.strip():
        parts.append(f"Контекст задачи:\n{components.context.strip()}")
    if components.constraints.strip():
        parts.append(f"Ограничения:\n{components.constraints.strip()}")
    if labels:
        parts.append("Допустимые классы ответа:\n" + ", ".join(labels))
    if components.output_format.strip():
        parts.append(f"Формат ответа:\n{components.output_format.strip()}")
    if task_type == "structured":
        parts.append("Верни только корректный JSON без разметки и комментариев.")
    elif task_type == "text":
        parts.append("Верни только запрошенный текст.")
    elif task_type == "extractive_qa":
        parts.append("Критерий качества: ответ должен совпадать с эталонным фрагментом по Exact Match / token-F1.")
    else:
        parts.append("Критерий качества: ответ должен точно совпадать с одним из допустимых классов.")
    return "\n\n".join(parts)


def format_input(row, *, task_type: str) -> str:
    if hasattr(row, "rendered_input"):
        return row.rendered_input
    if task_type == "extractive_qa":
        candidates_text = ""
        candidates = getattr(row, "candidates", []) or []

        if candidates:
            # Ограничиваем список, чтобы prompt не раздувался слишком сильно.
            candidates_text = "\n\nКандидаты ответа:\n" + "; ".join(str(x) for x in candidates[:80])

        return (
            f"Текст:\n{row.passage}"
            f"{candidates_text}"
            f"\n\nВопрос:\n{row.question}"
            f"\n\nВерни только одну сущность или короткий фрагмент из текста. "
            f"Если есть список кандидатов, выбери ответ из него. "
            f"Не возвращай всё предложение. Не возвращай @placeholder. Не объясняй."
        )

    if task_type == "argument_relation":
        return f"Высказывание:\n{row.passage}\n\nТезис:\n{row.question}"

    if task_type == "rte":
        return (
            f"Текст:\n{row.passage}"
            f"\n\nГипотеза:\n{row.question}"
            f"\n\nОтветь одним из допустимых классов."
        )

    return (
        f"Текст:\n{row.passage}"
        f"\n\nВопрос:\n{row.question}"
        f"\n\nОтветь одним из допустимых классов."
    )

def components_to_prompt(components: PromptComponents, row: DatasetRow, *, task_type: str = "yes_no_qa", labels: list[str] | None = None) -> str:
    parts = [components_to_instruction(components, task_type=task_type, labels=labels)]
    if components.few_shot_examples:
        examples = []
        for idx, ex in enumerate(components.few_shot_examples, start=1):
            examples.append(f"Пример {idx}:\nВход: {ex.get('input', '').strip()}\nВыход: {ex.get('output', '').strip()}")
        parts.append("Few-shot примеры:\n" + "\n\n".join(examples))
    parts.append(format_input(row, task_type=task_type))
    parts.append("Ответ:")
    return "\n\n".join(parts)


def prompt_text_for_storage(components: PromptComponents, *, task_type: str = "yes_no_qa", labels: list[str] | None = None) -> str:
    dummy = DatasetRow(passage="{passage}", question="{question}", answer="{answer}")
    return components_to_prompt(components, dummy, task_type=task_type, labels=labels)


def _few_shot_examples(train_rows: list[DatasetRow], *, task_type: str, limit: int = 2) -> list[dict[str, str]]:
    examples: list[dict[str, str]] = []
    for row in train_rows[:limit]:
        examples.append({
            "input": format_input(row, task_type=task_type)[:900],
            "output": row.answer,
        })
    return examples


def build_manual_evolution(root: PromptComponents, train_rows: list[DatasetRow], *, task_type: str, labels: list[str]) -> list[tuple[str | None, int, str, str, PromptComponents]]:
    root_id = "ROOT"
    versions: list[tuple[str | None, int, str, str, PromptComponents]] = [
        (None, 0, "manual_user_prompt", "Исходный промпт пользователя без автоматических изменений.", root),
    ]

    strict = deepcopy(root)
    if task_type in {"structured", "text"}:
        strict.output_format = "Только JSON." if task_type == "structured" else "Только ответ."
    elif task_type == "extractive_qa":
        strict.constraints = (strict.constraints + "\n" if strict.constraints else "") + "Ответ должен быть коротким фрагментом из текста. Не добавляй пояснений."
        strict.output_format = "Верни только ответ-спан / сущность из текста."
    else:
        allowed = ", ".join(labels)
        strict.constraints = (strict.constraints + "\n" if strict.constraints else "") + f"Ответ должен быть строго одним из классов: {allowed}. Не добавляй пояснений."
        strict.output_format = f"Ответь ровно одним классом: {allowed}."
    versions.append((root_id, 1, "add_strict_output_format", "Добавлено ограничение строгого формата ответа.", strict))

    grounded = deepcopy(strict)
    grounded.constraints += "\nИспользуй только предоставленный текст. Внешние знания не используй."
    versions.append((root_id, 1, "add_grounding_constraint", "Добавлено ограничение на использование только passage без внешних знаний.", grounded))

    fewshot = deepcopy(grounded)
    fewshot.few_shot_examples = _few_shot_examples(train_rows, task_type=task_type, limit=2)
    versions.append((root_id, 1, "add_few_shot_examples", "Добавлены few-shot примеры из train split.", fewshot))

    concise = deepcopy(grounded)
    if task_type == "extractive_qa":
        concise.role = "Строгий extractive QA reader."
        concise.instruction = "Найди ответ в тексте и верни только сам фрагмент ответа."
        concise.context = "Reading comprehension; метрики EM/F1."
    elif task_type in {"structured", "text", "classification"}:
        concise.context = ""
    elif task_type == "argument_relation":
        concise = expert_prompt(task_type)
    elif task_type == "rte":
        concise.role = "Строгий RTE-классификатор."
        concise.instruction = "Проверь, следует ли гипотеза из текста."
        concise.context = "Textual entailment; метрика accuracy/macro-F1."
    else:
        concise.role = "Строгий yes/no QA-классификатор."
        concise.instruction = "Проверь, следует ли из текста ответ yes на вопрос."
        concise.context = "Бинарная QA-классификация."
    versions.append((root_id, 1, "compress_instruction", "Инструкция сжата для уменьшения лишней генерации.", concise))
    return versions


def materialize_versions(root: PromptComponents, train_rows: list[DatasetRow], optimizer: str, *, task_type: str, labels: list[str]) -> list[PromptVersionNode]:
    if optimizer == "none":
        specs = [(None, 0, "manual_user_prompt", "Исходный промпт пользователя без оптимизации.", root)]
    else:
        specs = build_manual_evolution(root, train_rows, task_type=task_type, labels=labels)

    root_node_id = short_id("pv-root")
    nodes: list[PromptVersionNode] = []
    for idx, (parent_id, generation, operator, reason, components) in enumerate(specs):
        if idx == 0:
            node_id = root_node_id
            real_parent = None
        else:
            node_id = short_id("pv")
            real_parent = root_node_id if parent_id is not None else None
        nodes.append(PromptVersionNode(
            node_id=node_id,
            parent_id=real_parent,
            generation=generation,
            mutation_operator=operator,
            mutation_reason=reason,
            prompt_text=prompt_text_for_storage(components, task_type=task_type, labels=labels),
            components=components,
        ))
    return nodes
