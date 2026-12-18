import { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Cloud,
  Database,
  FlaskConical,
  GitFork,
  RefreshCw,
  Plus,
  Search,
  ChevronRight,
  ArrowRight,
  ArrowLeft,
  Layers3,
  WandSparkles,
  Network,
  BookOpen,
  History,
  SlidersHorizontal,
  ExternalLink,
} from 'lucide-react'
import {
  api,
  Data,
  Health,
  Summary,
  Run,
  methods,
  statuses,
  date,
  fmt,
  active,
  Templates,
  delta,
  metric,
} from './domain'
import { ExperimentForm } from './Setup'
import { Comparison, PickBar } from './ComparePage'
import { cap } from './comparison'
import { CloudSettings } from './Cloud'
import { Details } from './Details'
import { Change, State } from './Shared'
import '../style.css'
import './lab.css'

const query = new URLSearchParams(location.search)
const cloud = query.has('cloud')
const run = query.get('run')
const dataset = query.get('dataset')
const repeat = query.get('repeat')
const compareIds = query.has('compare') ? (query.get('compare') || '').split(',') : null
const setup = !!repeat || !!dataset || query.has('new')
const appPath = location.pathname
export function App() {
  const [source, setSource] = useState<Run>()
  const [datasets, setDatasets] = useState<Data[]>()
  const [health, setHealth] = useState<Health>()
  const [ping, setPing] = useState(0)
  const [busy, setBusy] = useState(true)
  const [offline, setOffline] = useState(false)
  const [error, setError] = useState('')
  const [templates, setTemplates] = useState<Templates>()
  useEffect(() => {
    if (cloud) return
    const ac = new AbortController()
    api<Health>('health', undefined, ac.signal)
      .then((h) => {
        setHealth(h)
        setOffline(false)
      })
      .catch(() => {
        if (!ac.signal.aborted) setOffline(true)
      })
      .finally(() => {
        if (!ac.signal.aborted) setBusy(false)
      })
    setBusy(true)
    return () => ac.abort()
  }, [ping])
  useEffect(() => {
    if (cloud || run || compareIds) return
    if (repeat) {
      if (!/^exp-[a-z0-9_-]+$/i.test(repeat)) {
        setError('Неверный ID запуска.')
        return
      }
      api<Run>('experiments/' + encodeURIComponent(repeat))
        .then(setSource)
        .catch((e) => setError(e.message))
    }
    api<Data[]>('datasets')
      .then(setDatasets)
      .catch((e) => setError(e.message))
    if (setup)
      api<Templates>('prompt-templates')
        .then(setTemplates)
        .catch((e) => setError(e.message))
  }, [])
  const h = offline ? undefined : health
  return (
    <>
      <header>
        <div className="wrap nav">
          <a className="brand" href={appPath}>
            <i>
              <GitFork />
            </i>
            Prompt Lineage <em>Lab</em>
          </a>
          <nav>
            <a href="/datasets">
              <Database />
              Датасеты
            </a>
            <a className={cloud ? '' : 'active'} href={appPath}>
              <FlaskConical />
              Эксперименты
            </a>
            <a className={cloud ? 'active' : ''} href="?cloud">
              <Cloud />
              Облако
            </a>
          </nav>
          {!cloud && (
            <button
              className={'ping ' + (h?.ollama.ok ? 'online' : '')}
              onClick={() => setPing(ping + 1)}
              disabled={busy}
              title="Проверить подключение к Ollama"
            >
              <i />
              {busy
                ? 'Проверяем…'
                : offline
                  ? 'Нет связи'
                  : h?.ollama.mock
                    ? 'Тестовый режим'
                    : h?.ollama.ok
                      ? 'Ollama онлайн'
                      : 'Ollama выключена'}
              <RefreshCw size={14} />
            </button>
          )}
        </div>
      </header>
      <main className="wrap lab">
        {(cloud || setup || run || compareIds) && (
          <a className="text back" href={appPath}>
            <ArrowLeft />
            Все эксперименты
          </a>
        )}
        {cloud ? (
          <CloudSettings />
        ) : error ? (
          <div className="notice" role="alert">
            {error}
            <a href={location.href}>Обновить</a>
          </div>
        ) : compareIds ? (
          <Comparison ids={compareIds} />
        ) : run ? (
          <Details id={run} health={h} />
        ) : !datasets || (setup && !templates) || (repeat && !source) ? (
          <p role="status">Загружаем данные…</p>
        ) : setup ? (
          <ExperimentForm
            data={datasets}
            templates={templates!}
            health={h}
            requested={source?.config.dataset_id || dataset}
            source={source}
          />
        ) : (
          <Journal data={datasets} />
        )}
        <footer>
          <span>Prompt Lineage Lab</span>
          <a className="text" href="/static/legacy.html">
            Прежний интерфейс <ExternalLink />
          </a>
        </footer>
      </main>
    </>
  )
}
function Journal({ data }: { data: Data[] }) {
  const [picked, pick] = useState<string[]>(() =>
    Array.from(
      new Set((query.get('pick') || '').split(',').filter((id) => /^exp-[a-z0-9_-]+$/i.test(id))),
    ).slice(0, cap),
  )
  const [rows, setRows] = useState<Summary[]>()
  const [reload, setReload] = useState(0)
  const [error, setError] = useState('')
  const [filter, setFilter] = useState('')
  const [method, setMethod] = useState('')
  const [status, setStatus] = useState('')
  const [busy, setBusy] = useState(true)
  useEffect(() => {
    if (cloud) return
    const ac = new AbortController()
    let timer: number
    async function load() {
      try {
        setBusy(true)
        const result = await api<Summary[]>('experiments', undefined, ac.signal)
        if (ac.signal.aborted) return
        setRows(result)
        setError('')
        if (result.some((r) => active(r.status))) timer = window.setTimeout(load, 4500)
      } catch (e) {
        if (!ac.signal.aborted) setError((e as Error).message)
      } finally {
        if (!ac.signal.aborted) setBusy(false)
      }
    }
    load()
    return () => {
      ac.abort()
      clearTimeout(timer)
    }
  }, [reload])
  const sets = new Map(data.map((ds) => [ds.dataset_id, ds]))
  const repeated = new Set<string>()
  const seen = new Set<string>()
  for (const d of data) {
    if (seen.has(d.name)) repeated.add(d.name)
    seen.add(d.name)
  }
  const filtered = rows?.filter(
    (r) =>
      (!method || r.optimizer === method) &&
      (!status || r.status === status) &&
      [r.experiment_id, sets.get(r.dataset_id)?.name, r.dataset_id, r.model, methods[r.optimizer]]
        .join(' ')
        .toLowerCase()
        .includes(filter.trim().toLowerCase()),
  )
  const reset = () => {
    setMethod('')
    setStatus('')
    setFilter('')
  }
  return (
    <>
      <div className="title hero">
        <div>
          <h1>Эксперименты</h1>
          <p>Отметьте от 2 до 6 завершённых запусков для сравнения.</p>
        </div>
        <a href={data.length ? '?new' : '/datasets'} className="btn solid">
          <Plus />
          {data.length ? 'Новый эксперимент' : 'Импортировать датасет'}
        </a>
      </div>
      <div className="panel journal">
        <div className="controls">
          <label className="search">
            <Search />
            <input
              type="search"
              placeholder="Датасет, модель или ID"
              aria-label="Поиск экспериментов"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            />
          </label>
          <select aria-label="Метод" value={method} onChange={(e) => setMethod(e.target.value)}>
            <option value="">Все методы</option>
            {Object.entries(methods).map(([k, v]) => (
              <option key={k} value={k}>
                {v}
              </option>
            ))}
          </select>
          <select aria-label="Статус" value={status} onChange={(e) => setStatus(e.target.value)}>
            <option value="">Все статусы</option>
            {Object.entries(statuses).map(([k, v]) => (
              <option key={k} value={k}>
                {v}
              </option>
            ))}
          </select>
          <button
            className="btn"
            disabled={busy}
            title="Обновить историю"
            aria-label="Обновить историю"
            onClick={() => setReload(reload + 1)}
          >
            <RefreshCw />
          </button>
        </div>
        {error && (
          <div className="notice" role="alert">
            {error}
          </div>
        )}
        {!rows && !error && <p className="empty">Загружаем историю…</p>}
        {filtered?.length === 0 && (
          <div className="empty">
            <History />
            <h2>{rows?.length ? 'Совпадений нет' : 'Пока нет экспериментов'}</h2>
            {rows?.length ? (
              <button className="btn" onClick={reset}>
                Сбросить фильтры
              </button>
            ) : (
              <p>Выберите датасет и запустите оценку исходного промпта.</p>
            )}
          </div>
        )}
        {!!filtered?.length && (
          <div className="scroll">
            <table className="runs">
              <thead>
                <tr>
                  <th>Метод и запуск</th>
                  <th>Датасет и модель</th>
                  <th>Статус</th>
                  <th>Исходный → лучший · dev</th>
                  <th>Изменение</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {filtered.map((r) => {
                  const ds = sets.get(r.dataset_id)
                  const base = r.base_score_dev ?? r.base_accuracy_dev
                  const best = r.optimized_score_dev ?? r.optimized_accuracy_dev
                  const Icon =
                    {
                      dspy_bootstrap: Layers3,
                      dspy_gepa: Network,
                      dspy_copro: WandSparkles,
                      manual_evolution: SlidersHorizontal,
                      none: BookOpen,
                    }[r.optimizer] ?? FlaskConical
                  const link = '?run=' + encodeURIComponent(r.experiment_id)
                  return (
                    <tr
                      key={r.experiment_id}
                      className={picked.includes(r.experiment_id) ? 'selected' : ''}
                      onClick={() => location.assign(link)}
                    >
                      <td>
                        <div className="row pickRow">
                          <input
                            type="checkbox"
                            className="pick"
                            checked={picked.includes(r.experiment_id)}
                            disabled={
                              r.status !== 'succeeded' ||
                              (picked.length >= cap && !picked.includes(r.experiment_id))
                            }
                            aria-label={'Сравнить ' + r.experiment_id}
                            title={
                              r.status !== 'succeeded'
                                ? 'Дождитесь успешного завершения'
                                : 'Сравнить ' + r.experiment_id
                            }
                            onClick={(e) => e.stopPropagation()}
                            onChange={(e) =>
                              pick(
                                e.target.checked
                                  ? [...picked, r.experiment_id]
                                  : picked.filter((id) => id !== r.experiment_id),
                              )
                            }
                          />
                          <span className={'icon ' + r.optimizer}>
                            <Icon />
                          </span>
                          <div>
                            <a href={link} onClick={(e) => e.stopPropagation()} title={r.experiment_id}>
                              {methods[r.optimizer] ?? r.optimizer}
                            </a>
                            <small>{date(r.timestamp)}</small>
                          </div>
                        </div>
                      </td>
                      <td>
                        <strong title={r.dataset_id}>
                          {ds?.name || r.dataset_id}
                          {ds && repeated.has(ds.name) && (
                            <span className="shortId"> · {r.dataset_id.slice(-6)}</span>
                          )}
                        </strong>
                        <small title={r.model}>
                          {r.provider === 'openrouter' ? 'OpenRouter · ' : ''}
                          {r.model}
                        </small>
                      </td>
                      <td>
                        <State status={r.status} />
                      </td>
                      <td>
                        <div className="row numbers">
                          {fmt(base)}
                          <ArrowRight />
                          <strong>{fmt(best)}</strong>
                        </div>
                        {ds && <small>{metric(ds.detected_task_type, ds.task?.metrics.primary)}</small>}
                      </td>
                      <td>
                        <Change value={delta(base, best)} />
                      </td>
                      <td>
                        <ChevronRight />
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
        {!!rows?.length && (
          <div className="tableFoot">
            Показано {filtered?.length} из {rows.length} <span>Выбираем лучшую версию по dev</span>
          </div>
        )}
      </div>
      {picked.length > 0 && <PickBar rows={rows ?? []} ids={picked} change={pick} />}
    </>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
