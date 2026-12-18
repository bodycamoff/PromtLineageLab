import { Consent } from './Cloud'
import { minimumRequests } from './domain'
import { useState } from 'react'
import {
  Database,
  ChevronRight,
  Play,
  LockKeyhole,
  Info,
  Settings2,
  FilePenLine,
  ArrowUpRight,
} from 'lucide-react'
import {
  api,
  Config,
  Data,
  descriptions,
  expert,
  Health,
  initial,
  Method,
  methods,
  metric,
  names,
  problem,
  Templates,
} from './domain'
import type { Run } from './domain'
import { repeatConfig } from './comparison'
import { PromptEditor } from './Shared'

type SetupProps = {
  data: Data[]
  templates: Templates
  health?: Health
  requested: string | null
  source?: Run
}
export function ExperimentForm({ data, templates, health, requested, source }: SetupProps) {
  const [id, choose] = useState(requested || data[0]?.dataset_id)
  const ds = data.find((d) => d.dataset_id === id)
  let copied: Config | undefined
  if (ds && source && source.config.dataset_id === id) {
    try {
      copied = repeatConfig(source, ds)
    } catch (e) {
      return (
        <p className="notice" role="alert">
          {(e as Error).message}
        </p>
      )
    }
  }
  const [busy, setBusy] = useState(false)

  return (
    <>
      <div className="title hero">
        <div>
          <h1>Новый эксперимент</h1>
          <p>Настройте исходный промпт и способ оценки.</p>
        </div>
        <a href="/datasets" className="btn">
          <Database />
          Импорт датасета
          <ArrowUpRight />
        </a>
      </div>
      {copied && (
        <div className="valid">
          <Info />
          <div>
            Настройки из {source?.experiment_id}
            <p>
              Перенесены параметры и исходный промпт. Измените метод для сравнения. Новый запуск начнётся
              только по кнопке.
            </p>
          </div>
        </div>
      )}
      {!data.length ? (
        <section className="panel empty">
          <h2>Сначала добавьте датасет</h2>
          <p>Можно начать со встроенного примера в конвертере.</p>
        </section>
      ) : (
        <>
          <section className="panel datasetBar">
            <label>
              Датасет
              <select
                disabled={busy}
                value={ds ? id : ''}
                onChange={(e) => {
                  choose(e.target.value)
                }}
              >
                {!ds && (
                  <option value="" disabled>
                    Набор не найден. Выберите другой
                  </option>
                )}
                {data.map((d) => (
                  <option value={d.dataset_id} key={d.dataset_id}>
                    {d.name} · {d.row_count} строк · {d.dataset_id}
                  </option>
                ))}
              </select>
            </label>
            {ds && (
              <>
                <div>
                  <small>Тип задачи</small>
                  <strong>{names[ds.detected_task_type] || 'Выберите ниже'}</strong>
                </div>
                <div>
                  <small>Метрика</small>
                  <strong>
                    {ds.detected_task_type
                      ? metric(ds.detected_task_type, ds.task?.metrics.primary)
                      : 'По типу задачи'}
                  </strong>
                </div>
                <span className="tag">v{ds.schema_version}</span>
              </>
            )}
          </section>
          {ds && (
            <Launch
              key={id}
              copied={copied}
              ds={ds}
              health={health}
              templates={templates}
              busy={busy}
              setBusy={setBusy}
            />
          )}
        </>
      )}
    </>
  )
}
type LaunchProps = {
  copied?: Config
  ds: Data
  health?: Health
  templates: Templates
  busy: boolean
  setBusy: (v: boolean) => void
}
function Launch({ ds, health, templates, busy, setBusy, copied }: LaunchProps) {
  const oldCloud = copied?.provider === 'openrouter'
  const [selection, setSelection] = useState(oldCloud ? '' : (copied?.model ?? ''))
  const [remote, setRemote] = useState(oldCloud ? copied.model : 'qwen/qwen3-30b-a3b-instruct-2507')
  const [consent, agree] = useState(false)
  const [cfg, set] = useState(() => copied ?? initial(ds, templates, ''))
  const [error, setError] = useState('')
  const models = health?.ollama.models ?? []
  const cloud = cfg.provider === 'openrouter'
  const model = cloud
    ? remote.trim()
    : selection ||
      (models.includes(health?.defaults.model || '')
        ? health!.defaults.model
        : models[0] || health?.defaults.model || '')
  const update = (patch: Partial<Config>) => {
    set({ ...cfg, ...patch })
    setError('')
  }
  const total = cfg.train_size + cfg.dev_size + cfg.test_size
  const config = {
    ...cfg,
    model,
    sync_neo4j: !!(cfg.sync_neo4j && health?.neo4j.ok && health.defaults.sync_neo4j),
  }
  const issue = problem(config, ds, health) ||
    (config.optimizer === 'dspy_copro' && (config.copro_depth ?? 1) > 1 && health?.defaults.copro_depth == null
      ? 'Для изменения глубины COPRO перезапустите сервер приложения и обновите страницу.'
      : '')
  const ready = cloud ? consent : !!health?.ollama.ok
  const allowed = ready && (cloud || models.includes(model))
  const labels = ds.task?.output.labels ?? []
  const splitKeys = ['train', 'dev', 'test'] as const
  async function launch() {
    if (busy || issue || !allowed) return
    setBusy(true)
    setError('')
    try {
      const { experiment_id } = await api<{ experiment_id: string }>(
        'experiments',
        config,
        undefined,
        cloud,
      )
      location.assign('?run=' + encodeURIComponent(experiment_id))
    } catch (e) {
      setError((e as Error).message)
      setBusy(false)
    }
  }
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault()
        launch()
      }}
    >
      <fieldset disabled={busy} className="grid configure">
        <div>
          <section className="panel form">
            <div className="title">
              <h2>
                <FilePenLine />
                Исходный промпт
              </h2>
              <div className="row">
                <button
                  type="button"
                  className="text"
                  onClick={() => update({ prompt: expert(ds, templates, cfg.task_type) })}
                >
                  {ds.task ? 'Из датасета' : 'Экспертный'}
                </button>
                <button
                  type="button"
                  className="text"
                  onClick={() =>
                    update({
                      prompt: ds.task
                        ? {
                            role: '',
                            instruction: 'Ответь на основе входных данных.',
                            constraints: '',
                            context: '',
                            output_format: '',
                            few_shot_examples: [],
                          }
                        : templates.weak,
                    })
                  }
                >
                  Простой
                </button>
              </div>
            </div>
            {!ds.detected_task_type && (
              <label>
                Задача
                <select
                  value={cfg.task_type}
                  onChange={(e) =>
                    update({ task_type: e.target.value, prompt: expert(ds, templates, e.target.value) })
                  }
                >
                  {['extractive_qa', 'yes_no_qa', 'rte', 'argument_relation'].map((t) => (
                    <option key={t} value={t}>
                      {names[t]}
                    </option>
                  ))}
                </select>
              </label>
            )}
            {ds.task && (
              <div className="schemaInfo">
                <p>Вход модели</p>
                <div className="row">
                  {Object.keys(ds.task.inputs).map((k) => (
                    <code key={k}>{'{' + k + '}'}</code>
                  ))}
                </div>
                {labels.length > 0 && <p>Допустимые классы · {labels.join(', ')}</p>}
              </div>
            )}
            <PromptEditor value={cfg.prompt} onChange={(prompt) => update({ prompt })} />
          </section>
          <section className="panel form">
            <div className="title">
              <h2>
                <Database />
                Выборки
              </h2>
              <span className="tag">
                {total} из {ds.row_count}
              </span>
            </div>
            <div className="bar">
              {splitKeys.map((k) => (
                <span
                  key={k}
                  style={{
                    width:
                      (cfg[(k + '_size') as 'dev_size' | 'train_size' | 'test_size'] /
                        Math.max(1, total)) *
                        100 +
                      '%',
                  }}
                />
              ))}
            </div>
            <div className="trio">
              {splitKeys.map((k) => {
                const key = (k + '_size') as 'dev_size' | 'train_size' | 'test_size'
                return (
                  <label key={k}>
                    {k}
                    <input
                      required
                      type="number"
                      min={k === 'dev' ? 1 : 0}
                      disabled={!!ds.split_sizes}
                      value={cfg[key]}
                      onChange={(e) => update({ [key]: +e.target.value })}
                    />
                  </label>
                )
              })}
            </div>
            {ds.split_sizes ? (
              <p className="note">
                <LockKeyhole />
                Разбиение закреплено в датасете{ds.split_seed != null ? ' · seed ' + ds.split_seed : ''}.
              </p>
            ) : (
              <label>
                Seed перемешивания
                <input
                  type="number"
                  required
                  value={cfg.random_seed}
                  onChange={(e) => update({ random_seed: +e.target.value })}
                />
              </label>
            )}
          </section>
        </div>
        <section className="panel form side">
          <h2>
            <Settings2 />
            Параметры запуска
          </h2>
          <label>
            Провайдер
            <select
              value={cloud ? 'openrouter' : 'ollama'}
              onChange={(e) => update({ provider: e.target.value as Config['provider'] })}
            >
              <option value="ollama">Ollama · локально</option>
              <option value="openrouter">OpenRouter · облако</option>
            </select>
          </label>
          {cloud ? (
            <>
              <label>
                ID модели OpenRouter
                <input
                  required
                  maxLength={180}
                  value={remote}
                  onChange={(e) => setRemote(e.target.value)}
                  placeholder="автор/модель"
                  autoComplete="off"
                />
              </label>
              <label>
                Лимит запросов за запуск
                <input
                  required
                  type="number"
                  min={1}
                  max={1000}
                  value={cfg.cloud_max_requests ?? 60}
                  onChange={(e) => update({ cloud_max_requests: +e.target.value })}
                />
              </label>
            </>
          ) : (
            <label>
              Модель Ollama
              <select required value={model} onChange={(e) => setSelection(e.target.value)}>
                {!models.includes(model) && (
                  <option value={model}>{model || 'Нет доступных моделей'}</option>
                )}
                {models.map((m) => (
                  <option key={m}>{m}</option>
                ))}
              </select>
            </label>
          )}
          <label>
            Метод
            <select
              value={cfg.optimizer}
              onChange={(e) => update({ optimizer: e.target.value as Method })}
            >
              {Object.entries(methods).map(([k, v]) => (
                <option key={k} value={k}>
                  {k.startsWith('dspy_') ? 'DSPy · ' : ''}
                  {v}
                </option>
              ))}
            </select>
          </label>
          <p className="note">
            <Info />
            {descriptions[cfg.optimizer]}
          </p>
          {cfg.optimizer === 'dspy_copro' && (
            <label>
              Глубина поиска COPRO
              <input
                required
                type="number"
                min={1}
                max={10}
                value={cfg.copro_depth ?? 1}
                onChange={(e) => update({ copro_depth: +e.target.value })}
              />
              <small>На первом шаге сравниваются исходная и предложенная инструкции. На следующих шагах модель учитывает оценки на train. Больше шагов потребует больше вызовов.</small>
            </label>
          )}
          {cfg.optimizer === 'dspy_gepa' && (
            <label>
              Бюджет оценок GEPA
              <input
                required
                type="number"
                min={1}
                max={10000}
                value={cfg.max_metric_calls}
                onChange={(e) => update({ max_metric_calls: +e.target.value })}
              />
              <small>Число вычислений метрики внутри поиска. GEPA может закончить текущий этап сверх бюджета. Генерация инструкций и внешняя оценка версий учитываются отдельно.</small>
            </label>
          )}
          {ds.task?.metrics.primary === 'macro_f1' && cfg.optimizer.startsWith('dspy_') && (
            <p className="note">
              DSPy оценивает отдельные ответы по точности. Итоговый выбор версии идёт по Macro-F1 на dev.
            </p>
          )}
          <div className="duo">
            <label>
              Температура
              <input
                required
                type="number"
                min={0}
                max={2}
                step="any"
                value={cfg.temperature}
                onChange={(e) => update({ temperature: +e.target.value })}
              />
            </label>
            <label>
              Лимит токенов
              <input
                required
                type="number"
                min={1}
                max={512}
                value={cfg.max_tokens}
                onChange={(e) => update({ max_tokens: +e.target.value })}
              />
            </label>
          </div>
          <label className="check">
            <input
              type="checkbox"
              checked={config.sync_neo4j}
              disabled={!health?.neo4j.ok || !health.defaults.sync_neo4j}
              onChange={(e) => update({ sync_neo4j: e.target.checked })}
            />
            Синхронизация с Neo4j
          </label>
          <div className="launch">
            {cloud && (
              <Consent
                key={[model, cfg.optimizer, cfg.cloud_max_requests, cfg.copro_depth, cfg.max_metric_calls].join('-')}
                ready={agree}
                minimum={minimumRequests(cfg)}
                limit={cfg.cloud_max_requests ?? 60}
              />
            )}
            {!cloud && !health && (
              <p className="note">Дождитесь подключения к серверу или обновите статус в шапке.</p>
            )}
            {!cloud && health && !ready && (
              <p className="caution">
                Для запуска откройте Ollama и обновите подключение кнопкой в шапке. Настройки останутся
                на месте.
              </p>
            )}
            {!cloud && ready && !models.length && (
              <p className="caution">Ollama не вернула ни одной установленной модели.</p>
            )}
            {!cloud && ready && models.length > 0 && !models.includes(model) && (
              <p className="caution">Выберите установленную модель.</p>
            )}
            {health?.ollama.mock && (
              <p className="caution">
                Тестовые ответы. Результаты нельзя использовать для оценки качества.
              </p>
            )}
            {issue && (ready || cloud) && <p className="caution">{issue}</p>}
            {error && (
              <p className="notice" role="alert">
                {error}
              </p>
            )}
            <button type="submit" disabled={!allowed || !!issue || busy} className="btn solid">
              <Play />
              {busy ? 'Создаём запуск…' : 'Запустить эксперимент'}
              <ChevronRight />
            </button>
          </div>
        </section>
      </fieldset>
    </form>
  )
}
