import type { Dataset, Report } from '../contract'

export type Data = Dataset & {
  task?: Report['task'] & { inputs: Record<string, unknown> }
  split_sizes?: { train: number; dev: number; test: number }
  split_seed?: number | null
  filename: string
  content_hash?: string
}
export type Prompt = {
  role: string
  instruction: string
  context: string
  constraints: string
  output_format: string
  few_shot_examples: { input: string; output: string }[]
}
export type Templates = Record<string, Prompt>
export type Health = {
  defaults: { model: string; sync_neo4j: boolean; copro_depth?: number }
  ollama: { ok: boolean; mock?: boolean; models: string[] }
  neo4j: { ok: boolean }
}
export const methods = {
  none: 'Без оптимизации',
  manual_evolution: 'Ручные варианты',
  dspy_bootstrap: 'BootstrapFewShot',
  dspy_copro: 'COPRO',
  dspy_gepa: 'GEPA',
}
export type Method = keyof typeof methods
export const descriptions: Record<Method, string> = {
  none: 'Оценить одну инструкцию. Подходит для первого запуска.',
  manual_evolution: 'Сравнить несколько заранее заданных правок формата и примеров.',
  dspy_bootstrap: 'DSPy подберёт демонстрации из обучающей выборки.',
  dspy_copro: 'DSPy предложит и проверит варианты инструкции.',
  dspy_gepa: 'DSPy использует ошибки и обратную связь для изменения инструкции.',
}
export const names: Record<string, string> = {
  classification: 'Классификация',
  extractive_qa: 'Извлечение ответа',
  text: 'Текстовый ответ',
  structured: 'Ответ в JSON',
  argument_relation: 'Аргументация',
  rte: 'Логическое следование',
  yes_no_qa: 'Ответ да / нет',
}
export const metricNames: Record<string, string> = {
  macro_f1: 'Macro-F1',
  accuracy: 'Accuracy',
  exact_match: 'Exact Match',
  token_f1: 'Token-F1',
  json_exact: 'JSON Exact Match',
}
export const statuses = {
  running: 'Выполняется',
  queued: 'В очереди',
  succeeded: 'Завершён',
  failed: 'Ошибка',
}
export type Status = keyof typeof statuses
export type Summary = {
  provider?: 'openrouter' | 'ollama'
  experiment_id: string
  timestamp: string
  status: Status
  error?: string
  dataset_id: string
  model: string
  optimizer: Method
  base_score_dev: number | null
  optimized_score_dev: number | null
  base_accuracy_dev: number | null
  optimized_accuracy_dev: number | null
}
export type Config = {
  provider?: 'openrouter' | 'ollama'
  cloud_max_requests?: number
  dataset_id: string
  task_type: string
  model: string
  optimizer: Method
  primary_metric?: string | null
  train_size: number
  dev_size: number
  test_size: number
  random_seed: number
  temperature: number
  max_tokens: number
  max_metric_calls: number
  copro_depth?: number
  sync_neo4j: boolean
  prompt: Prompt
}
export type Split = 'dev' | 'test'
export type Sample = {
  split?: Split
  row_id?: string
  passage: string
  question: string
  gold: string
  predicted: string
  parsed_pred: string
  correct: boolean
  score: number
  latency_ms: number
  inference_error?: string
}
export type Version = {
  node_id: string
  parent_id: string | null
  generation: number
  mutation_operator: string
  mutation_reason: string
  prompt_text: string
  components: Prompt
  metrics: Record<string, number>
  execution_feedback: string
  correct_predictions: Sample[]
  error_samples: Sample[]
  evaluation_summary: {
    signature_instructions?: string
    prompt_diff?: string
    adapter?: string
    answer_prefix?: string
    search?: {
      split: 'train' | 'dev'
      metric_calls?: number
      candidates: { instruction: string; prefix?: string; score: number; depth?: number }[]
    }
  }
}
// Older API workers omit the config field but preserve recorded search rounds.
export function coproDepth(run: Run) {
  if (run.config.copro_depth != null) return run.config.copro_depth
  const history = run.lineage_tree?.find(v => v.evaluation_summary.search?.split === 'train')
  const options = history?.evaluation_summary.search?.candidates ?? []
  return options.reduce((max, option) => Math.max(max, option.depth ?? 1), 1)
}

export type Run = {
  experiment_id: string
  timestamp: string
  status: Status
  error?: string
  progress_message: string
  config: Config
  dataset?: Data
  split_hash?: string
  lineage_tree: Version[]
  results: { best_node_id?: string; optimizer_node_id?: string; optimization_time_sec?: number }
}
export const active = (s: Status) => s === 'queued' || s === 'running'
export const fmt = (value: number | null | undefined) =>
  value == null ? '—' : value.toFixed(3).replace('.', ',')
export const date = (ts: string) =>
  new Date(ts).toLocaleString('ru-RU', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
export const metric = (task: string, primary?: string | null) =>
  metricNames[primary || (task === 'extractive_qa' ? 'token_f1' : 'accuracy')] || primary
export function score(v: Version | undefined, part: Split) {
  return v?.metrics['score_' + part] ?? v?.metrics['accuracy_' + part] ?? null
}
export function delta(a?: number | null, b?: number | null) {
  return a == null || b == null ? null : b - a
}
export function operator(op: string) {
  const other: Record<string, string> = {
    manual_user_prompt: 'Исходный промпт',
    manual_refinement: 'Ручная правка',
    add_strict_output_format: 'Строгий формат',
    add_grounding_constraint: 'Ограничение по тексту',
    add_few_shot_examples: 'С примерами',
    compress_instruction: 'Краткая инструкция',
  }
  if (op.endsWith('_failed_fallback_to_root')) return 'Ошибка оптимизации'
  return methods[op as Method] ?? other[op] ?? op
}
export function expert(ds: Data, t: Templates, task: string): Prompt {
  if (ds.task)
    return {
      role: '',
      instruction: ds.task.description,
      context: '',
      constraints: '',
      few_shot_examples: [],
      output_format: task === 'structured' ? 'Верни JSON без пояснений.' : 'Верни только ответ.',
    }
  return (
    (
      {
        argument_relation: t.expert_argument,
        rte: t.expert_terra,
        yes_no_qa: t.expert_yesno,
      } as Templates
    )[task] ?? t.expert_rucos
  )
}
export function initial(ds: Data, t: Templates, model: string): Config {
  const task = ds.task?.type || ds.detected_task_type || 'extractive_qa'
  const n = ds.row_count
  const train = Math.min(Math.floor(n / 2), 24)
  const dev = Math.max(1, Math.min(Math.floor(n / 4), 40))
  const sizes = ds.split_sizes || { train, dev, test: Math.min(n - train - dev, 80) }
  return {
    dataset_id: ds.dataset_id,
    model,
    task_type: task,
    optimizer: 'none',
    prompt: expert(ds, t, task),
    train_size: sizes.train,
    dev_size: sizes.dev,
    test_size: sizes.test,
    random_seed: ds.split_seed ?? 42,
    temperature: 0,
    max_tokens: 96,
    max_metric_calls: 32,
    copro_depth: 1,
    sync_neo4j: false,
  }
}
export function promptProblem(p: Prompt) {
  if (!p.instruction.trim()) return 'Заполните инструкцию для модели.'
  if (p.few_shot_examples.some((d) => !d.input.trim() || !d.output.trim()))
    return 'Заполните обе части каждого примера или удалите пустой пример.'
}
export function minimumRequests(c: Config) {
  return (
    (c.dev_size + c.test_size) *
    (c.optimizer === 'none' ? 1 : c.optimizer === 'manual_evolution' ? 5 : 2)
  )
}
export function problem(cfg: Config, ds: Data, h?: Health) {
  if (cfg.provider === 'openrouter') {
    if (h?.ollama.mock) return 'В тестовом режиме облако отключено.'
    if (
      !/^[a-zA-Z0-9][a-zA-Z0-9_.-]*\/[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,140}$/.test(cfg.model) ||
      /(^|\/)sk-/i.test(cfg.model)
    )
      return 'Введите ID в формате автор/модель.'
    const limit = cfg.cloud_max_requests ?? 60
    if (!Number.isInteger(limit) || limit < 1 || limit > 1000) return 'Введите лимит от 1 до 1000.'
    if (limit < minimumRequests(cfg))
      return (
        'На оценку потребуется минимум ' +
        minimumRequests(cfg) +
        ' запросов. Увеличьте лимит или уменьшите выборку.'
      )
  }
  if (!cfg.model.trim()) return 'Выберите модель.'
  if (
    ![cfg.train_size, cfg.dev_size, cfg.test_size].every((n) => Number.isInteger(n) && n >= 0) ||
    !cfg.dev_size
  )
    return 'Размеры должны быть целыми. Выберите хотя бы одну запись dev.'
  if (cfg.train_size + cfg.dev_size + cfg.test_size > ds.row_count)
    return 'В сумме запрошено больше записей, чем есть в датасете.'
  if (cfg.optimizer.startsWith('dspy_')) {
    if (!cfg.train_size) return 'Для DSPy нужна непустая выборка train.'
    if (h?.ollama.mock) return 'В тестовом режиме DSPy недоступен.'
  }
  if (cfg.optimizer === 'dspy_copro') {
    const n = cfg.copro_depth ?? 1
    if (!Number.isInteger(n) || n < 1 || n > 10) return 'Укажите целое число шагов COPRO от 1 до 10.'
  }
  return promptProblem(cfg.prompt)
}
export function samples(v: Version, split: Split | 'legacy') {
  return [...v.error_samples, ...v.correct_predictions].filter((s) =>
    split === 'legacy' ? !s.split : s.split === split,
  )
}
// Only pair complete one-to-one observations from the same experiment and split.
export function paired(before: Sample[], after: Sample[], expected: number) {
  if (!expected || before.length !== expected || after.length !== expected) return null
  const lookup = new Map(before.map((s) => [s.row_id, s]))
  if (lookup.size !== expected || new Set(after.map((s) => s.row_id)).size !== expected) return null
  let better = 0,
    worse = 0
  for (const sample of after) {
    const parent = lookup.get(sample.row_id)
    if (!sample.row_id || !parent || parent.split !== sample.split || parent.gold !== sample.gold)
      return null
    if (sample.score > parent.score) better++
    if (sample.score < parent.score) worse++
  }
  return { lookup, better, worse, same: expected - better - worse }
}
export async function api<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
  cloud = false,
): Promise<T> {
  const response = await fetch('/api/' + path, {
    signal,
    ...(body === undefined
      ? {}
      : {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...(cloud ? { 'X-PromptLab': 'run-openrouter' } : {}),
          },
          body: JSON.stringify(body),
        }),
  })
  const json = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = json?.detail
    if (Array.isArray(detail))
      throw Error(detail.map((e) => e.loc.slice(1).join('.') + ' — ' + e.msg).join('\n'))
    throw Error(typeof detail === 'string' ? detail : 'Запрос не выполнен (' + response.status + ').')
  }
  if (json == null) throw Error('Сервер не вернул результат.')
  return json
}
