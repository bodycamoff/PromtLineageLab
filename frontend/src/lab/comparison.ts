import { coproDepth, paired, samples } from './domain.ts'
import type { Config, Data, Run, Sample, Split, Version } from './domain.ts'

export type Mode = 'candidate' | 'selected'
export const cap = 6
type ConfigWithLabels = Config & { labels?: string[] }

export function primary(c: Config) {
  return c.primary_metric || (c.task_type === 'extractive_qa' ? 'token_f1' : 'accuracy')
}
export function repeatConfig(run: Run, ds: Data): Config {
  const c = run.config
  if (
    c.dataset_id !== ds.dataset_id ||
    (run.dataset?.content_hash && run.dataset.content_hash !== ds.content_hash)
  ) {
    throw Error('Исходный набор изменился. Создайте новый эксперимент на актуальной версии.')
  }
  // Preserve the solver and original prompt. External sync requires an explicit choice.
  return {
    ...c,
    ...(c.optimizer === 'dspy_copro' ? { copro_depth: coproDepth(run) } : {}),
    prompt: structuredClone(c.prompt),
    sync_neo4j: false,
  }
}
function adapter(r: Run) {
  return (
    r.lineage_tree[0]?.evaluation_summary.adapter ||
    (r.config.optimizer.startsWith('dspy_')
      ? 'DSPy без версии адаптера'
      : r.config.provider === 'openrouter'
        ? 'OpenRouter'
        : 'Ollama')
  )
}
function protocol(r: Run) {
  const c: ConfigWithLabels = r.config
  return {
    провайдер: c.provider ?? 'ollama',
    модель: c.model,
    адаптер: adapter(r),
    задача: c.task_type,
    метрика: primary(c),
    классы: c.labels ?? [],
    'исходный промпт': c.prompt,
    температура: c.temperature,
    'лимит токенов': c.max_tokens,
    разбиение: r.split_hash,
    'размеры выборок': [c.train_size, c.dev_size, c.test_size],
  }
}
export function incompatibility(runs: Run[]) {
  if (runs.length < 2 || runs.length > cap) return 'Выберите от двух до ' + cap + ' запусков.'
  if (new Set(runs.map((r) => r.experiment_id)).size !== runs.length) return 'Один запуск выбран дважды.'
  const first = protocol(runs[0])
  for (const run of runs) {
    const id = run.experiment_id
    if (run.status !== 'succeeded' || !run.lineage_tree.length)
      return id + ' — нет завершённого результата.'
    if (!run.split_hash) return id + ' — нет хеша разбиения. Этот архивный запуск нельзя проверить.'
    const fields = protocol(run)
    const wrong = Object.keys(first).filter((k) => {
      const key = k as keyof typeof fields
      return JSON.stringify(first[key]) !== JSON.stringify(fields[key])
    })
    if (wrong.length)
      return (
        id +
        ' — отличаются условия относительно ' +
        runs[0].experiment_id +
        ' (' +
        wrong.join(', ') +
        ').'
      )
  }
}
function macroF1(rows: Sample[], labels: string[]) {
  if (!labels.length) throw Error('Для проверки Macro-F1 нужен список классов.')
  return (
    labels.reduce((sum, label) => {
      let matches = 0,
        denom = 0
      for (const r of rows) {
        if (r.gold === label) denom++
        if (r.parsed_pred === label) denom++
        if (r.gold === label && r.parsed_pred === label) matches++
      }
      return sum + (denom ? (2 * matches) / denom : 0)
    }, 0) / labels.length
  )
}
function verify(v: Version, r: Run, split: Split) {
  const cfg: ConfigWithLabels = r.config
  const rows = samples(v, split)
  const prefix = r.experiment_id + ' · ' + v.node_id + ' — '
  if (rows.some((s) => s.inference_error)) throw Error(prefix + 'есть сбои вызовов модели.')
  if (!rows.length || rows.some((s) => !Number.isFinite(s.score) || s.score < 0 || s.score > 1))
    throw Error(prefix + 'нет полных оценок ' + split + '.')
  const macro = primary(cfg) === 'macro_f1'
  if (macro && rows.some((s) => s.score !== Number(s.gold === s.parsed_pred)))
    throw Error(prefix + 'некорректная оценка класса.')
  const value = macro
    ? macroF1(rows, cfg.labels ?? [])
    : rows.reduce((sum, s) => sum + s.score, 0) / rows.length
  const saved = v.metrics['score_' + split]
  if (!Number.isFinite(saved) || Math.abs(value - saved) > 1e-8)
    throw Error(prefix + 'метрика расходится с ответами.')
  return { rows, value: saved }
}

export function compare(runs: Run[], split: Split, mode: Mode) {
  const issue = incompatibility(runs)
  if (issue) throw Error(issue)
  const c = runs[0].config
  const n = split === 'dev' ? c.dev_size : c.test_size
  if (!n) throw Error('Выборка ' + split + ' пуста.')
  let reference: Sample[] | undefined
  const reports = runs.map((r) => {
    const root = r.lineage_tree[0]
    const pick = mode === 'candidate' ? r.results.optimizer_node_id : r.results.best_node_id
    const version = r.lineage_tree.find((v) => v.node_id === pick)
    if (
      !version ||
      (mode === 'candidate' &&
        (!r.config.optimizer.startsWith('dspy_') || version.mutation_operator !== r.config.optimizer))
    )
      throw Error(r.experiment_id + ' — отсутствует нужная версия.')
    const a = verify(root, r, split)
    const b = version === root ? a : verify(version, r, split)
    const pairs = paired(a.rows, b.rows, n)
    const cross = paired(reference ?? a.rows, a.rows, n)
    if (!pairs || !cross) throw Error(r.experiment_id + ' — не совпали ID, число примеров или эталоны.')
    reference ??= a.rows
    const drift = a.rows.filter((s) => cross.lookup.get(s.row_id)?.parsed_pred !== s.parsed_pred).length
    const byID = new Map(b.rows.map((s) => [s.row_id!, s]))
    const baseline = new Map(a.rows.map((s) => [s.row_id!, s]))
    return {
      byID,
      baseline,
      summary: {
        experiment_id: r.experiment_id,
        dataset_id: r.config.dataset_id,
        method: r.config.optimizer,
        provider: c.provider ?? 'ollama',
        model: c.model,
        adapter: adapter(r),
        metric: primary(c),
        split,
        split_hash: r.split_hash!,
        n,
        mode,
        source_node: root.node_id,
        evaluated_node: version.node_id,
        selected_node: r.results.best_node_id ?? '',
        baseline: a.value,
        score: b.value,
        delta: b.value - a.value,
        better: pairs.better,
        worse: pairs.worse,
        same: pairs.same,
        baseline_differences: drift,
        seed: r.config.random_seed,
        temperature: r.config.temperature,
        max_tokens: r.config.max_tokens,
        copro_depth: r.config.optimizer === 'dspy_copro' ? coproDepth(r) : null,
        gepa_budget: r.config.optimizer === 'dspy_gepa' ? r.config.max_metric_calls : null,
        elapsed_seconds: r.results.optimization_time_sec ?? null,
      },
    }
  })
  const rows = [...reports[0].baseline].map(([id, row]) => {
    const pairs = reports.map((rep) => ({ before: rep.baseline.get(id)!, after: rep.byID.get(id)! }))
    const changed = pairs.some((p) => p.before.score !== p.after.score)
    const disagree = pairs.some((p) => p.after.parsed_pred !== pairs[0].after.parsed_pred)
    return { id, row, pairs, changed, disagree }
  })
  return { reports, rows }
}

type Summary = ReturnType<typeof compare>['reports'][number]['summary']
function csvCell(value: string | number | null) {
  if (value == null) return ''
  if (typeof value === 'number') return String(value)
  // Keep text cells inert even when an imported name begins with a spreadsheet formula.
  const safe = /^[\s\u0000-\u001f]*[=+@-]/.test(value) ? "'" + value : value
  return '"' + safe.replaceAll('"', '""') + '"'
}
export function csv(rows: Summary[]) {
  const fields = Object.keys(rows[0]) as (keyof Summary)[]
  return (
    '\ufeff' +
    [fields.join(','), ...rows.map((r) => fields.map((k) => csvCell(r[k])).join(','))].join('\r\n') +
    '\r\n'
  )
}
