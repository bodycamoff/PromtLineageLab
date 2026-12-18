import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { coproDepth, delta, fmt, initial, metric, paired, problem, samples, score } from '../src/lab/domain.ts'

const doc = JSON.parse(readFileSync(new URL('../../examples/reviews.v2.json', import.meta.url), 'utf8'))
const ds = {
  ...doc,
  dataset_id: 'demo',
  row_count: doc.examples.length,
  detected_task_type: 'classification',
  split_sizes: { train: 9, dev: 3, test: 3 },
}
const cfg = initial(ds, {}, 'local')
test('v2 task, splits and seed come from the converter', () => {
  assert.deepEqual([cfg.train_size, cfg.dev_size, cfg.test_size, cfg.random_seed], [9, 3, 3, 42])
  assert.equal(cfg.prompt.instruction, doc.task.description)
  assert.equal(metric(cfg.task_type, doc.task.metrics.primary), 'Accuracy')
  assert.equal(cfg.optimizer, 'none')
  assert.equal(problem(cfg, ds), undefined)
})
test('legacy dataset keeps a compatible task prompt and valid sizes', () => {
  const tiny = initial(
    { row_count: 1, detected_task_type: 'rte' },
    { expert_terra: { instruction: 'RTE' } },
    'm',
  )
  assert.deepEqual([tiny.train_size, tiny.dev_size, tiny.test_size], [0, 1, 0])
  assert.equal(tiny.prompt.instruction, 'RTE')
  assert.equal(metric('extractive_qa'), 'Token-F1')
})
test('unsafe experiment settings produce actionable messages', () => {
  assert.match(problem({ ...cfg, dev_size: 0 }, ds), /dev/)
  assert.match(problem({ ...cfg, test_size: 100 }, ds), /больше/)
  assert.match(problem({ ...cfg, train_size: 0, optimizer: 'dspy_gepa' }, ds), /train/)
  assert.match(problem({ ...cfg, optimizer: 'dspy_copro' }, ds, { ollama: { mock: true } }), /DSPy/)
  assert.match(problem({ ...cfg, prompt: { instruction: '   ' } }, ds), /инструкцию/)
  assert.match(
    problem({ ...cfg, prompt: { ...cfg.prompt, few_shot_examples: [{ input: 'x', output: '' }] } }, ds),
    /пример/,
  )
})
const row = (row_id, score, split = 'dev') => ({ row_id, score, split, gold: row_id })
const prev = [row('a', 1), row('b', 0), row('c', 0.5)]
const next = [row('b', 0.5), row('c', 0.5), row('a', 0)]
test('pair by ID despite reordered successes, failures and partial credit', () => {
  const { lookup, better, worse, same } = paired(prev, next, 3)
  assert.deepEqual([better, worse, same], [1, 1, 1])
  assert.equal(lookup.get('b').score, 0)
})
test('reject incomplete, ambiguous or unmatched pairs', () => {
  for (const changed of [
    row('c', 0),
    row('x', 1),
    row(null, 0),
    row('a', 0, 'test'),
    { ...row('a', 0), gold: 'changed' },
  ])
    assert.equal(paired(prev, [next[0], next[1], changed], 3), null)
  assert.equal(paired(prev, next, 4), null)
  assert.equal(paired([prev[0], prev[0]], next.slice(0, 2), 2), null)
})
test('legacy answers with no split remain separate', () => {
  const version = {
    correct_predictions: [row('a', 1), row('b', 1, 'test')],
    error_samples: [row('c', 0, null)],
  }
  for (const [part, id] of [
    ['dev', 'a'],
    ['test', 'b'],
    ['legacy', 'c'],
  ])
    assert.deepEqual(
      samples(version, part).map((s) => s.row_id),
      [id],
    )
})
test('a zero score differs from missing data and overrides legacy accuracy', () => {
  const version = { metrics: { score_dev: 0, accuracy_dev: 1 } }
  assert.equal(score(version, 'dev'), 0)
  assert.equal(score(version, 'test'), null)
  assert.equal(fmt(delta(null, 0)), '—')
  assert.equal(fmt(delta(0.566666, 0.466666)), '-0,100')
  assert.equal(metric('classification', 'macro_f1'), 'Macro-F1')
})

import { compare, csv, incompatibility, repeatConfig } from '../src/lab/comparison.ts'
function fixture(id) {
  const data = [
    { row_id: 'a', gold: 'P', parsed_pred: 'P', score: 1, split: 'dev' },
    { row_id: 'b', gold: 'N', parsed_pred: 'P', score: 0, split: 'dev' },
  ]
  const root = {
    node_id: 'root',
    metrics: { score_dev: 0.5 },
    evaluation_summary: { adapter: 'dspy.ChatAdapter' },
    correct_predictions: [data[0]],
    error_samples: [data[1]],
  }
  const opt = {
    ...root,
    mutation_operator: 'dspy_copro',
    node_id: 'opt',
    correct_predictions: [{ ...data[1], parsed_pred: 'N', score: 1 }],
    error_samples: [{ ...data[0], parsed_pred: 'N', score: 0 }],
  }
  return {
    experiment_id: id,
    config: { ...structuredClone(cfg), dev_size: 2, optimizer: 'dspy_copro', labels: ['P', 'N'] },
    split_hash: 'same',
    status: 'succeeded',
    dataset: ds,
    results: { optimizer_node_id: 'opt', best_node_id: 'root' },
    lineage_tree: [root, opt],
  }
}
test('candidate and selected version have different per-example changes despite identical means', () => {
  const runs = [fixture('a'), fixture('b')]
  const out = compare(runs, 'dev', 'candidate')
  const s = out.reports[0].summary
  assert.deepEqual([s.delta, s.better, s.worse, s.same], [0, 1, 1, 0])
  assert.equal(compare(runs, 'dev', 'selected').reports[0].summary.same, 2)
  assert.throws(() => compare(runs, 'test', 'candidate'), /полных оценок/)
})
test('reject changed protocol, missing split or different input prompt', () => {
  const a = fixture('a'),
    b = fixture('b')
  assert.match(incompatibility([a, a]), /дважды/)
  for (const [field, value] of Object.entries({
    model: 'different',
    task_type: 'text',
    labels: ['X'],
    max_tokens: 123,
    temperature: 1,
    dev_size: 12,
    primary_metric: 'macro_f1',
  })) {
    const c = fixture('b')
    c.config[field] = value
    assert.throws(() => compare([a, c], 'dev', 'candidate'), /отличаются/)
  }
  b.split_hash = null
  assert.match(incompatibility([a, b]), /хеша/)
  b.split_hash = a.split_hash
  b.config.prompt.instruction = 'other'
  assert.match(incompatibility([a, b]), /промпт/)
})
test('reject mismatched ID, inference failure, inconsistent aggregates and missing candidate', () => {
  const a = fixture('a'),
    b = fixture('b')
  const check = () => compare([a, b], 'dev', 'candidate')
  const v = b.lineage_tree[1]
  v.metrics.score_dev = 0.6
  assert.throws(check, /расходится/)
  v.metrics.score_dev = 0.5
  v.error_samples[0].inference_error = 'timeout'
  assert.throws(check, /сбои/)
  v.error_samples[0].inference_error = null
  v.error_samples[0].row_id = 'X'
  assert.throws(check, /не совпали/)
  b.results.optimizer_node_id = 'missing'
  assert.throws(check, /отсутствует/)
})
test('detect drift in parsed baseline even when it does not affect score', () => {
  const b = fixture('b')
  b.lineage_tree[0].error_samples[0].parsed_pred = 'unknown'
  assert.equal(compare([fixture('a'), b], 'dev', 'candidate').reports[1].summary.baseline_differences, 1)
})
test('macro-F1 recomputed over the full split, not the mean of individual scores', () => {
  const runs = [fixture('a'), fixture('b')]
  for (const run of runs) {
    run.config.primary_metric = 'macro_f1'
    run.lineage_tree[0].metrics.score_dev = 1 / 3
    run.lineage_tree[1].metrics.score_dev = 1 / 3
  }
  const s = compare(runs, 'dev', 'candidate').reports[0].summary
  assert.equal(s.score, 1 / 3)
  runs[1].lineage_tree[1].metrics.score_dev = 0.5
  assert.throws(() => compare(runs, 'dev', 'candidate'), /расходится/)
})
test('download does not include prompt data and protects spreadsheet formulas', () => {
  const out = compare([fixture('a'), fixture('b')], 'dev', 'candidate')
  const s = out.reports[0].summary
  const file = csv([{ ...s, model: '=1+2, "x"' }])
  assert.ok(file.includes('"\'=1+2, ""x"""'))
  assert.ok(!file.includes(cfg.prompt.instruction))
  assert.equal(file.trim().split('\n').length, 2)
})
test('repeating a run keeps the original prompt independent and does not turn on Neo4j', () => {
  const a = fixture('a')
  a.config.sync_neo4j = true
  const clone = repeatConfig(a, ds)
  clone.prompt.instruction = 'new'
  assert.notEqual(clone.prompt.instruction, a.config.prompt.instruction)
  assert.equal(clone.sync_neo4j, false)
  assert.throws(() => repeatConfig(a, { ...ds, dataset_id: 'other' }), /изменился/)
})

test('OpenRouter uses a model ID, explicit cloud limits and no local model dependency', () => {
  const cloud = { ...cfg, provider: 'openrouter', model: 'qwen/test', cloud_max_requests: 6 }
  assert.equal(problem(cloud, ds, { ollama: { ok: false, models: [] } }), undefined)
  assert.match(problem({ ...cloud, model: 'https://example.org' }, ds), /ID/)
  assert.match(problem({ ...cloud, cloud_max_requests: 5 }, ds), /6/)
  assert.match(problem({ ...cloud, optimizer: 'manual_evolution' }, ds), /30/)
  assert.match(problem({ ...cloud, optimizer: 'dspy_copro' }, ds), /12/)
  assert.match(problem(cloud, ds, { ollama: { mock: true } }), /отключено/)
})

test('COPRO depth is bounded and follows the run when repeating', () => {
  const a = fixture('a')
  a.config.optimizer = 'dspy_copro'
  assert.equal(cfg.copro_depth, 1)
  for (const n of [0, 2.5, 11]) {
    assert.match(problem({ ...cfg, optimizer: 'dspy_copro', copro_depth: n }, ds), /шагов COPRO/)
  }
  a.config.copro_depth = 4
  assert.equal(repeatConfig(a, ds).copro_depth, 4)
  assert.equal(problem({ ...cfg, optimizer: 'dspy_copro', copro_depth: 4 }, ds), undefined)
})

test('В старом API глубина COPRO определяется по сохранённым шагам', () => {
  const run = { config: {}, lineage_tree: [] }
  assert.equal(coproDepth(run), 1)
  const search = { split: 'train', candidates: [{ depth: 1 }, { depth: 4 }, { depth: 2 }] }
  run.lineage_tree.push({ evaluation_summary: { search } })
  assert.equal(coproDepth(run), 4)
  run.config.copro_depth = 5
  assert.equal(coproDepth(run), 5)
})
