import { SearchHistory } from './SearchHistory'
import { Consent } from './Cloud'
import { useEffect, useState } from 'react'
import {
  ArrowRight,
  BookOpen,
  Check,
  ChevronRight,
  Clock3,
  Database,
  Download,
  Eye,
  EyeOff,
  FilePenLine,
  GitFork,
  Info,
  Plus,
  RefreshCw,
  Settings2,
  Trophy,
} from 'lucide-react'
import {
  active,
  coproDepth,
  api,
  date,
  delta,
  fmt,
  Health,
  methods,
  metric,
  names,
  operator,
  Prompt,
  promptProblem,
  Run,
  score,
  Split,
  Version,
} from './domain'
import { Change, PromptEditor, State } from './Shared'
import { Predictions } from './Predictions'

function Tree({
  nodes,
  best,
  candidate,
  selected,
  choose,
  split,
}: {
  nodes: Version[]
  best?: string
  candidate?: string
  selected: string
  choose: (id: string) => void
  split: Split
}) {
  const byId = new Map(nodes.map((n, i) => [n.node_id, i]))
  function branch(n: Version, path: string[]): React.ReactNode {
    if (path.includes(n.node_id)) return null
    const children = nodes.filter((item) => item.parent_id === n.node_id)
    const v = score(n, split)
    return (
      <li key={n.node_id}>
        <button
          className={'version ' + (selected === n.node_id ? 'current' : '')}
          aria-pressed={selected === n.node_id}
          onClick={() => choose(n.node_id)}
        >
          <span className="vnum">v{byId.get(n.node_id)}</span>
          <span className="vlabel">
            {operator(n.mutation_operator)}
            {best === n.node_id && (
              <small className="winner">
                <Trophy />
                Выбрана по dev
              </small>
            )}
            {candidate === n.node_id && <small>Кандидат DSPy</small>}
          </span>
          <span className="vscore">
            {fmt(v)}
            {v != null && (
              <i>
                <b style={{ width: v * 100 + '%' }} />
              </i>
            )}
          </span>
          <ChevronRight />
        </button>
        {!!children.length && <ul>{children.map((c) => branch(c, [...path, n.node_id]))}</ul>}
      </li>
    )
  }
  return (
    <div className="tree">
      <ul>{nodes.filter((n) => !n.parent_id || !byId.has(n.parent_id)).map((n) => branch(n, []))}</ul>
    </div>
  )
}

function Manual({
  version,
  save,
  busy,
  health,
  run,
}: {
  version: Version
  save: (p: Prompt, reason: string) => void
  busy: boolean
  health?: Health
  run: Run
}) {
  const [prompt, setPrompt] = useState(version.components)
  const [reason, setReason] = useState('')
  const issue = promptProblem(prompt)
  const changed = JSON.stringify(prompt) !== JSON.stringify(version.components)
  const cloud = run.config.provider === 'openrouter'
  const [consent, agree] = useState(false)
  const available = cloud
    ? consent
    : health?.ollama.ok && health.ollama.models.includes(run.config.model)
  return (
    <fieldset className="form" disabled={busy}>
      <p>Создайте дочернюю версию на тех же данных и модели. Исходный промпт останется в истории.</p>
      <PromptEditor value={prompt} onChange={setPrompt} />
      <label>
        Что меняем и почему
        <input
          value={reason}
          placeholder="Например, уточняем формат ответа"
          onChange={(e) => setReason(e.target.value)}
        />
      </label>
      {cloud && (
        <Consent
          key={version.node_id}
          ready={agree}
          minimum={run.config.dev_size + run.config.test_size}
          limit={run.config.cloud_max_requests ?? 60}
        />
      )}
      {!cloud && !available && (
        <p className="caution">Для оценки подключите Ollama с исходной моделью {run.config.model}.</p>
      )}
      {issue && <p className="caution">{issue}</p>}
      <button
        className="btn solid add"
        disabled={!!issue || !available || !changed || busy}
        onClick={() => save(prompt, reason)}
      >
        <Plus />
        {busy ? 'Оцениваем версию…' : 'Оценить и добавить версию'}
      </button>
    </fieldset>
  )
}
function Metrics({ v, split, task }: { v: Version; split: Split; task: string }) {
  const keys =
    task === 'structured'
      ? ['json_exact']
      : ['extractive_qa', 'text'].includes(task)
        ? ['exact_match', 'token_f1']
        : ['accuracy', 'macro_f1']
  return (
    <div className="minis">
      {keys.map((k) => (
        <span key={k}>
          {metric(task, k)} <strong>{fmt(v.metrics[k + '_' + split])}</strong>
        </span>
      ))}
      {v.metrics['latency_ms_mean_' + split] != null && (
        <span>
          Среднее время <strong>{Math.round(v.metrics['latency_ms_mean_' + split])} мс</strong>
        </span>
      )}
    </div>
  )
}
export function Details({ id, health }: { id: string; health?: Health }) {
  const [run, setRun] = useState<Run>()
  const [reload, setReload] = useState(0)
  const [selected, select] = useState('')
  const [tab, open] = useState('samples')
  const [split, setSplit] = useState<Split>('dev')
  const [busy, lock] = useState(false)
  const [error, fail] = useState('')
  const [msg, notify] = useState('')
  const path = 'experiments/' + encodeURIComponent(id)
  useEffect(() => {
    const ac = new AbortController()
    let timer: number
    async function refresh() {
      try {
        const r = await api<Run>(path, undefined, ac.signal)
        if (ac.signal.aborted) return
        setRun(r)
        fail('')
        if (active(r.status)) timer = window.setTimeout(refresh, 2500)
      } catch (e) {
        if (!ac.signal.aborted) fail((e as Error).message)
      }
    }
    refresh()
    return () => {
      ac.abort()
      clearTimeout(timer)
    }
  }, [path, reload])
  const refreshButton = (
    <button className="btn" disabled={busy} onClick={() => setReload(reload + 1)}>
      <RefreshCw />
      Обновить
    </button>
  )
  if (!run)
    return error ? (
      <div role="alert" className="notice">
        {error}
        {refreshButton}
      </div>
    ) : (
      <p role="status">Загружаем эксперимент…</p>
    )
  const { config: c, results: r, lineage_tree: nodes } = run
  const root = nodes[0]
  const candidate = nodes.find((n) => n.node_id === r.optimizer_node_id)
  const best = nodes.find((n) => n.node_id === r.best_node_id)
  const focus = nodes.find((n) => n.node_id === selected) ?? candidate ?? best ?? root
  const parent = nodes.find((n) => n.node_id === focus?.parent_id)
  const versionName = (n?: Version) => (n ? 'v' + nodes.indexOf(n) : '—')
  const title = metric(c.task_type, c.primary_metric)
  const visibleMetrics = Object.fromEntries(
    Object.entries(focus?.metrics ?? {}).filter(([key]) => key.endsWith('_' + split)),
  )
  const toggle = () => setSplit(split === 'dev' ? 'test' : 'dev')
  const working = active(run.status)
  async function add(prompt: Prompt, reason: string) {
    if (busy) return
    lock(true)
    fail('')
    notify('')
    try {
      const result = await api<Run>(
        path + '/manual-child',
        {
          parent_node_id: focus.node_id,
          prompt,
          mutation_reason: reason || 'Ручная правка промпта.',
          sync_neo4j: c.sync_neo4j,
        },
        undefined,
        c.provider === 'openrouter',
      )
      setRun(result)
      select(result.lineage_tree.at(-1)!.node_id)
      open('samples')
      setSplit('dev')
      notify('Версия добавлена. Результат отбора обновлён.')
    } catch (e) {
      fail((e as Error).message)
    } finally {
      lock(false)
    }
  }
  async function sync() {
    lock(true)
    fail('')
    notify('')
    try {
      await api(path + '/sync-neo4j', {})
      notify('Эксперимент синхронизирован с Neo4j.')
    } catch (e) {
      fail((e as Error).message)
    } finally {
      lock(false)
    }
  }
  return (
    <>
      <div className="title hero">
        <div>
          <div className="row heading">
            <h1>{run.dataset?.name || c.dataset_id}</h1>
            <State status={run.status} />
          </div>
          <p>
            {methods[c.optimizer]} · {c.provider === 'openrouter' ? 'OpenRouter · ' : ''}
            {c.model} · {date(run.timestamp)}
          </p>
        </div>
        <div className="row">
          {refreshButton}
          <a className="btn" href={'?repeat=' + encodeURIComponent(id)}>
            <Plus />
            Повторить настройки
          </a>
          <a className="btn" download={id + '.json'} href={'/api/' + path}>
            <Download />
            JSON
          </a>
        </div>
      </div>
      {error && (
        <div className="notice" role="alert">
          {error}
        </div>
      )}
      {msg && (
        <div className="valid" role="status">
          <Check />
          {msg}
        </div>
      )}
      {working && (
        <div className="loading row" role="status">
          <Clock3 />
          {run.progress_message} · Страница обновится автоматически
        </div>
      )}
      {run.progress_message.includes('sync failed') && (
        <div role="alert" className="notice">
          {run.progress_message}
        </div>
      )}
      {run.error && (
        <div className="notice" role="alert">
          {run.error}
        </div>
      )}
      <details className="panel runConfig">
        <summary>
          <Settings2 />
          Параметры запуска <span>{run.experiment_id}</span>
        </summary>
        <div className="facts">
          <span>
            Задача <strong>{names[c.task_type]}</strong>
          </span>
          <span>
            Метрика <strong>{title}</strong>
          </span>
          <span>
            Train / dev / test{' '}
            <strong>
              {c.train_size} / {c.dev_size} / {c.test_size}
            </strong>
          </span>
          <span>
            Seed <strong>{c.random_seed}</strong>
          </span>
          <span>
            Температура <strong>{c.temperature}</strong>
          </span>
          <span>
            Лимит токенов <strong>{c.max_tokens}</strong>
          </span>
          {c.optimizer === 'dspy_copro' && (
            <span>Глубина COPRO <strong>{coproDepth(run)}</strong></span>
          )}
          {c.optimizer === 'dspy_gepa' && (
            <span>
              Бюджет оценок <strong>{c.max_metric_calls}</strong>
            </span>
          )}
          <span>
            Датасет <strong>{c.dataset_id}</strong>
          </span>
          <span>
            Хеш выборок <strong>{run.split_hash || '—'}</strong>
          </span>
          <span>
            Время запуска{' '}
            <strong>
              {r.optimization_time_sec != null ? r.optimization_time_sec.toFixed(1) + ' с' : '—'}
            </strong>
          </span>
        </div>
        <details>
          <summary>Исходная инструкция</summary>
          <pre>{c.prompt.instruction}</pre>
        </details>
        <div className="row">
          <a className="text" href={'?dataset=' + encodeURIComponent(c.dataset_id)}>
            <Plus />
            Новый запуск на этих данных
          </a>
          {health?.neo4j.ok && !working && (
            <button disabled={busy} className="text" onClick={sync}>
              <Database />
              Синхронизировать с Neo4j
            </button>
          )}
        </div>
      </details>
      {!!focus && (
        <>
          <div className="title scoresTitle">
            <h2>
              {title} · {split}
            </h2>
            {!!c.test_size && (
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
            <p className="caution">
              Проверяйте test после выбора промпта. Версия для оценки выбрана по dev.
            </p>
          )}
          <div className="scoreGrid">
            <div>
              <span>Исходная · v0</span>
              <strong>{fmt(score(root, split))}</strong>
            </div>
            {candidate && (
              <div>
                <span>Кандидат DSPy · {versionName(candidate)}</span>
                <strong>{fmt(score(candidate, split))}</strong>
                <Change value={delta(score(root, split), score(candidate, split))} />
              </div>
            )}
            <div className="chosen">
              <span>
                <Trophy />
                Выбрана по dev · {versionName(best)}
              </span>
              <strong>{fmt(score(best, split))}</strong>
              <Change value={delta(score(root, split), score(best, split))} />
            </div>
          </div>
          <div className="analysis">
            <section className="panel treePanel">
              <div className="title">
                <h2>
                  <GitFork />
                  Версии
                </h2>
                <span className="count">{nodes.length}</span>
              </div>
              <Tree
                nodes={nodes}
                best={r.best_node_id}
                candidate={r.optimizer_node_id}
                selected={focus.node_id}
                split={split}
                choose={(nodeId) => {
                  if (!busy && nodeId !== focus.node_id) {
                    select(nodeId)
                    notify('')
                    fail('')
                    if (tab === 'edit') open('prompt')
                  }
                }}
              />
              <p className="note">
                <Info />
                Оценки в ветках относятся к {split}. Нажмите на версию, чтобы изучить её ответы.
              </p>
            </section>
            <section className="panel insight">
              <div className="title">
                <h2>
                  <span className="vnum">{versionName(focus)}</span>
                  {operator(focus.mutation_operator)}
                </h2>
                <div className="row">
                  <b>{fmt(score(focus, split))}</b>
                  {parent && <Change value={delta(score(parent, split), score(focus, split))} />}
                </div>
              </div>
              {parent && (
                <p className="hint">
                  Изменение относительно {versionName(parent)} · {focus.mutation_reason}
                </p>
              )}
              <Metrics v={focus} split={split} task={c.task_type} />
              {tab === 'samples' && candidate?.evaluation_summary.search && (
                <button className="btn" onClick={() => {
                  select(candidate.node_id)
                  open('prompt')
                }}>
                  Посмотреть варианты инструкций
                </button>
              )}
              <div className="tabs">
                {[
                  ['samples', 'Ответы'],
                  ['prompt', 'Промпт'],
                  ['edit', 'Новая версия'],
                ].map(([k, v]) => (
                  <button
                    key={k}
                    className={tab === k ? 'on' : ''}
                    disabled={busy || (working && k === 'edit')}
                    onClick={() => open(k)}
                  >
                    {k === 'edit' ? <FilePenLine /> : k === 'prompt' ? <BookOpen /> : null}
                    {v}
                  </button>
                ))}
              </div>
              {tab === 'samples' && (
                <Predictions
                  key={focus.node_id + split}
                  version={focus}
                  parent={parent}
                  split={split}
                  run={run}
                />
              )}
              {tab === 'prompt' && (
                <>
                  <SearchHistory key={focus.node_id} version={focus} parent={parent} />
                  <p>
                    Шаблон запроса{' '}
                    {focus.evaluation_summary.adapter
                      ? '· реконструкция для ' + focus.evaluation_summary.adapter
                      : ''}
                  </p>
                  <pre>{focus.prompt_text}</pre>
                  {!focus.evaluation_summary.search && focus.evaluation_summary.signature_instructions && (
                    <details>
                      <summary>Инструкция DSPy</summary>
                      <pre>{focus.evaluation_summary.signature_instructions}</pre>
                    </details>
                  )}
                  {parent && (
                    <details>
                      <summary>Сравнить с {versionName(parent)}</summary>
                      {focus.evaluation_summary.prompt_diff ? (
                        <pre>{focus.evaluation_summary.prompt_diff}</pre>
                      ) : (
                        <>
                          <p>
                            {parent.prompt_text === focus.prompt_text
                              ? 'Тексты шаблонов совпадают.'
                              : 'Родительский шаблон'}
                          </p>
                          {parent.prompt_text !== focus.prompt_text && <pre>{parent.prompt_text}</pre>}
                        </>
                      )}
                      <p>
                        Примеры в промпте · {parent.components.few_shot_examples.length} →{' '}
                        {focus.components.few_shot_examples.length}
                      </p>
                    </details>
                  )}
                  <details>
                    <summary>Подробности оценки</summary>
                    <pre>{focus.execution_feedback}</pre>
                    <pre>{JSON.stringify(visibleMetrics, null, 2)}</pre>
                  </details>
                </>
              )}
              <div hidden={tab !== 'edit'}>
                <Manual
                  key={focus.node_id}
                  version={focus}
                  save={add}
                  busy={busy || working}
                  health={health}
                  run={run}
                />
              </div>
              {error && tab === 'edit' && <div className="notice">{error}</div>}
            </section>
          </div>
        </>
      )}
      {!focus && !working && (
        <div className="panel empty">
          <p>В этом запуске нет оценённых версий.</p>
          <a className="btn" href={'?dataset=' + encodeURIComponent(c.dataset_id)}>
            Настроить новый запуск <ArrowRight />
          </a>
        </div>
      )}
    </>
  )
}
