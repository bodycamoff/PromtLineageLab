import { useEffect, useState, useMemo } from 'react'
import {
  CheckCircle2,
  Download,
  Eye,
  EyeOff,
  GitCompareArrows,
  ArrowRight,
  Search,
  X,
  Info,
  AlertTriangle,
} from 'lucide-react'
import { api, Run, Split, Summary, fmt, methods, metric, names } from './domain'
import { Mode, cap, compare, incompatibility, csv, primary } from './comparison'
import { Change } from './Shared'
import './comparison.css'

export function PickBar({
  rows,
  ids,
  change,
}: {
  rows: Summary[]
  ids: string[]
  change: (ids: string[]) => void
}) {
  const href = '?compare=' + ids.map(encodeURIComponent).join(',')
  return (
    <div className="pickBar">
      <div className="row">
        <b>
          <GitCompareArrows />
          Сравнение · {ids.length}/{cap}
        </b>
        {ids.map((id) => {
          const r = rows.find((r) => r.experiment_id === id)
          return (
            <button
              className="chip"
              key={id}
              title={id}
              aria-label={'Убрать ' + id}
              onClick={() => change(ids.filter((x) => x !== id))}
            >
              {r ? methods[r.optimizer] : ''} · {id.slice(-5)}
              <X />
            </button>
          )
        })}
      </div>
      <div className="row">
        <button className="text" onClick={() => change([])}>
          Сбросить
        </button>
        {ids.length < 2 ? (
          <span>Выберите ещё один запуск</span>
        ) : (
          <a className="btn solid" href={href}>
            Сравнить <ArrowRight />
          </a>
        )}
      </div>
    </div>
  )
}
function download(text: string, file: string, type: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([text], { type }))
  a.download = file
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}
export function Comparison({ ids }: { ids: string[] }) {
  const [runs, load] = useState<Run[]>()
  const [error, fail] = useState('')
  useEffect(() => {
    if (
      ids.length < 2 ||
      ids.length > cap ||
      ids.some((id) => !/^exp-[a-z0-9_-]+$/i.test(id)) ||
      new Set(ids).size !== ids.length
    ) {
      fail('Выберите от двух до шести разных запусков в журнале.')
      return
    }
    const ac = new AbortController()
    Promise.all(ids.map((id) => api<Run>('experiments/' + encodeURIComponent(id), undefined, ac.signal)))
      .then(load)
      .catch((e) => {
        if (!ac.signal.aborted) fail(e.message)
      })
    return () => ac.abort()
  }, [ids])
  const issue = error || (runs && incompatibility(runs))
  return (
    <>
      <div className="title hero">
        <div>
          <h1>Сравнение запусков</h1>
          <p>
            {runs && !issue
              ? [
                  runs[0].dataset?.name || runs[0].config.dataset_id,
                  names[runs[0].config.task_type],
                  (runs[0].config.provider === 'openrouter' ? 'OpenRouter · ' : '') +
                    runs[0].config.model,
                ].join(' · ')
              : 'Проверка условий и сопоставление ответов'}
          </p>
        </div>
        <a className="btn" href={'?pick=' + ids.map(encodeURIComponent).join(',')}>
          Изменить выбор
        </a>
      </div>
      {issue ? (
        <section className="panel">
          <div className="notice" role="alert">
            <AlertTriangle />
            {issue}
          </div>
          <h2>Сравнение остановлено</h2>
          <p>
            Выберите завершённые эксперименты с одной моделью, адаптером, метрикой, начальным промптом и
            одинаковыми выборками. Чтобы поменять только оптимизатор, откройте исходный запуск и нажмите
            «Повторить настройки».
          </p>
          {runs?.map((r) => (
            <a key={r.experiment_id} className="text add" href={'?run=' + r.experiment_id}>
              {methods[r.config.optimizer]} · {r.dataset?.name} · {r.experiment_id}
              <ArrowRight />
            </a>
          ))}
        </section>
      ) : runs ? (
        <Report runs={runs} />
      ) : (
        <p role="status">Загружаем сохранённые ответы…</p>
      )}
    </>
  )
}
function Report({ runs }: { runs: Run[] }) {
  const first = runs[0],
    cfg = first.config
  const candidates = runs.every(
    (r) => !!r.results.optimizer_node_id && r.config.optimizer.startsWith('dspy_'),
  )
  const [mode, pick] = useState<Mode>(candidates ? 'candidate' : 'selected')
  const [split, part] = useState<Split>('dev')
  const calculated = useMemo(() => {
    try {
      return { data: compare(runs, split, mode) }
    } catch (e) {
      return { error: (e as Error).message }
    }
  }, [runs, split, mode])
  const result = calculated.data
  const summaries = result?.reports.map((r) => r.summary) ?? []
  const title = metric(cfg.task_type, cfg.primary_metric)
  const filename = 'comparison-' + first.split_hash + '-' + mode + '-' + split
  const drift = summaries.some((s) => s.baseline_differences)
  const toggle = () => part(split === 'dev' ? 'test' : 'dev')
  return (
    <>
      <details className="panel runConfig">
        <summary>
          <CheckCircle2 />
          Условия совпадают <span>{first.split_hash}</span>
        </summary>
        <div className="facts">
          <span>
            Метрика<strong>{title}</strong>
          </span>
          <span>
            Train / dev / test
            <strong>
              {cfg.train_size} / {cfg.dev_size} / {cfg.test_size}
            </strong>
          </span>
          <span>
            Температура<strong>{cfg.temperature}</strong>
          </span>
          <span>
            Лимит токенов<strong>{cfg.max_tokens}</strong>
          </span>
        </div>
        <p>
          Сверены хеш выборок, размеры, модель, адаптер, тип задачи, классы, метрика, исходный промпт и
          параметры генерации. Бюджет поиска и версии ПО могут отличаться.
        </p>
        <pre>{cfg.prompt.instruction}</pre>
      </details>
      <div className="title scoresTitle">
        <div className="row segments" role="group" aria-label="Версии для сравнения">
          {candidates && (
            <button aria-pressed={mode === 'candidate'} onClick={() => pick('candidate')}>
              Кандидаты DSPy
            </button>
          )}
          <button aria-pressed={mode === 'selected'} onClick={() => pick('selected')}>
            Выбранные по dev
          </button>
        </div>
        {cfg.test_size > 0 && (
          <button className="text" onClick={toggle}>
            {split === 'dev' ? (
              <>
                <Eye />
                Показать test
              </>
            ) : (
              <>
                <EyeOff />
                Вернуться к dev
              </>
            )}
          </button>
        )}
      </div>
      {split === 'test' && (
        <p className="caution">Итоговая оценка. Не подбирайте промпт и метод по test.</p>
      )}
      {calculated.error && (
        <div className="notice" role="alert">
          {calculated.error}
        </div>
      )}
      {result && (
        <>
          <section className="panel comparison">
            <div className="title">
              <h2>
                {title} · {split} <span className="tag">n = {result.rows.length}</span>
              </h2>
              <div className="row">
                <button
                  className="text"
                  onClick={() => download(csv(summaries), filename + '.csv', 'text/csv;charset=utf-8')}
                >
                  <Download />
                  CSV
                </button>
                <button
                  className="text"
                  onClick={() =>
                    download(
                      JSON.stringify(
                        {
                          schema_version: 1,
                          results: summaries,
                          examples: result.rows.map((x) => ({
                            id: x.id,
                            changes: x.pairs.map((p) => ({
                              before: p.before.score,
                              after: p.after.score,
                              answer_changed: p.before.parsed_pred !== p.after.parsed_pred,
                            })),
                          })),
                        },
                        null,
                        2,
                      ),
                      filename + '.json',
                      'application/json',
                    )
                  }
                >
                  <Download />
                  JSON
                </button>
              </div>
            </div>
            <p>
              {mode === 'candidate'
                ? 'Сравниваем выход каждого оптимизатора с его исходной версией до отбора.'
                : 'Сравниваем выбранные версии с исходными. Если победил исходный промпт, изменение равно нулю.'}
            </p>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Метод</th>
                    <th>Исходная</th>
                    <th>{mode === 'candidate' ? 'Кандидат' : 'Выбранная'}</th>
                    <th>Изменение</th>
                    <th>Лучше / хуже / без изменений</th>
                    <th>Весь запуск</th>
                  </tr>
                </thead>
                <tbody>
                  {summaries.map((s) => (
                    <tr key={s.experiment_id}>
                      <td>
                        <a className="text" href={'?run=' + s.experiment_id}>
                          {methods[s.method]}
                          {s.copro_depth != null && ' · глубина ' + s.copro_depth}
                          {s.gepa_budget != null && ' · бюджет ' + s.gepa_budget}
                        </a>
                        <small>{s.experiment_id}</small>
                      </td>
                      <td>{fmt(s.baseline)}</td>
                      <td>
                        <strong>{fmt(s.score)}</strong>
                        {s.evaluated_node === s.selected_node && (
                          <small>
                            {s.evaluated_node === s.source_node ? 'Исходная' : 'Выбрана по dev'}
                          </small>
                        )}
                      </td>
                      <td>
                        <Change value={s.delta} />
                      </td>
                      <td>
                        <div className="counts">
                          <b>{s.better}</b> / <b>{s.worse}</b> / {s.same}
                        </div>
                        <div className="bar pairBar">
                          {[s.better, s.worse, s.same].map((n, j) => (
                            <span key={j} style={{ width: (n * 100) / s.n + '%' }} />
                          ))}
                        </div>
                      </td>
                      <td>{s.elapsed_seconds != null ? Math.round(s.elapsed_seconds) + ' с' : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {primary(cfg) === 'macro_f1' && (
              <p className="note">
                <Info />
                Изменение метрики считается по всей выборке. Для отдельных примеров сравнивается
                правильность ответа.
              </p>
            )}
            {drift && (
              <p className="caution">
                При одинаковых настройках часть исходных ответов различается. Для каждого метода
                изменение посчитано относительно его собственного запуска. Ниже выберите «Разные исходные
                ответы».
              </p>
            )}
          </section>
          <Cases key={mode + split} result={result} isV2={!!first.dataset?.task} />
        </>
      )}
    </>
  )
}
function Cases({ result, isV2 }: { result: ReturnType<typeof compare>; isV2: boolean }) {
  const [filter, choose] = useState('all')
  const [search, query] = useState('')
  const [limit, show] = useState(10)
  const list = result.rows.map((r) => ({
    ...r,
    drift: r.pairs.some((p) => p.before.parsed_pred !== r.pairs[0].before.parsed_pred),
  }))
  const choices = [
    ['all', 'Все примеры'],
    ['changed', 'Изменились баллы'],
    ['disagree', 'Разные ответы версий'],
    ['drift', 'Разные исходные ответы'],
  ] as const
  const filtered = list.filter(
    (r) =>
      (filter === 'all' || r[filter as 'changed' | 'disagree' | 'drift']) &&
      [
        r.id,
        r.row.passage,
        r.row.question,
        r.row.gold,
        ...r.pairs.flatMap((p) => [p.before.parsed_pred, p.after.parsed_pred]),
      ]
        .join(' ')
        .toLowerCase()
        .includes(search.toLowerCase().trim()),
  )
  return (
    <section className="panel comparison">
      <div className="title">
        <h2>Ответы на одних и тех же примерах</h2>
        <span className="tag">
          {filtered.length} из {list.length}
        </span>
      </div>
      <div className="controls answerControls">
        <label className="search">
          <Search />
          <input
            aria-label="Поиск по примерам"
            type="search"
            placeholder="Текст, ответ или ID"
            value={search}
            onChange={(e) => {
              query(e.target.value)
              show(10)
            }}
          />
        </label>
        <select
          aria-label="Сравнение ответов"
          value={filter}
          onChange={(e) => {
            choose(e.target.value)
            show(10)
          }}
        >
          {choices.map(([key, label]) => (
            <option key={key} value={key}>
              {label} · {key === 'all' ? list.length : list.filter((r) => r[key]).length}
            </option>
          ))}
        </select>
      </div>
      {!filtered.length && <p>Нет примеров по этому фильтру.</p>}
      {filtered.slice(0, limit).map(({ row, id, pairs, changed, drift }) => (
        <details className="case" key={id}>
          <summary>
            <span>{isV2 ? row.passage : row.question || row.passage}</span>
            {drift && <span className="tag drift">Разные исходные</span>}
            {changed && <span className="tag shift">Изменился балл</span>}
          </summary>
          <small>ID {id} · Вход из журнала</small>
          <pre>{isV2 ? row.passage : [row.passage, row.question].join('\n\n')}</pre>
          <p>
            Основной эталон · <strong>{row.gold}</strong>
          </p>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Метод</th>
                  <th>До</th>
                  <th>После</th>
                  <th>Балл</th>
                </tr>
              </thead>
              <tbody>
                {pairs.map(({ before, after }, i) => {
                  const s = result.reports[i].summary
                  return (
                    <tr key={s.experiment_id}>
                      <td>
                        {methods[s.method]}
                          {s.copro_depth != null && ' · глубина ' + s.copro_depth}
                          {s.gepa_budget != null && ' · бюджет ' + s.gepa_budget}
                        <small>{s.experiment_id}</small>
                      </td>
                      <td>{before.parsed_pred}</td>
                      <td>{after.parsed_pred}</td>
                      <td>
                        {fmt(before.score)} → {fmt(after.score)}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </details>
      ))}
      {filtered.length > limit && (
        <button className="btn add" onClick={() => show(limit + 10)}>
          Показать ещё
        </button>
      )}
    </section>
  )
}
