import { useEffect, useRef, useState } from 'react'
import { Cloud, KeyRound, Trash2 } from 'lucide-react'

type Status = { supported: boolean; configured: boolean; temporary?: boolean }

async function settings(method = 'GET', key?: string): Promise<Status> {
  const response = await fetch('/api/cloud/openrouter', {
    method,
    cache: 'no-store',
    redirect: 'error',
    headers: { 'X-PromptLab': 'settings', 'Content-Type': 'application/json' },
    body: key === undefined ? undefined : JSON.stringify({ key }),
  })
  const data = await response.json().catch(() => null)
  if (response.status === 404 || response.status === 405)
    throw Error('Перезапустите сервер приложения, чтобы включить настройки облака.')
  if (!response.ok || typeof data?.configured !== 'boolean')
    throw Error(typeof data?.detail === 'string' ? data.detail : 'Не удалось прочитать настройки.')
  return data
}

export function CloudSettings() {
  const input = useRef<HTMLInputElement>(null)
  const [state, set] = useState<Status>()
  const [pending, busy] = useState(false)
  const [error, fail] = useState('')
  const [message, notify] = useState('')
  useEffect(() => {
    settings()
      .then(set)
      .catch((e) => fail(e.message))
  }, [])
  async function change(method: 'PUT' | 'DELETE') {
    if (pending || !input.current) return
    if (method === 'DELETE' && !confirm('Удалить локальную копию ключа OpenRouter?')) return
    busy(true)
    fail('')
    notify('')
    const key = method === 'PUT' ? input.current.value.trim() : undefined
    input.current.value = ''
    try {
      set(await settings(method, key))
      notify(
        method === 'PUT'
          ? state?.temporary
            ? 'Ключ сохранён в памяти до перезапуска приложения.'
            : 'Ключ сохранён на этом компьютере. Проверка у провайдера не выполнялась.'
          : 'Ключ удалён с компьютера.',
      )
    } catch (e) {
      fail((e as Error).message)
    } finally {
      busy(false)
    }
  }
  return (
    <section className="panel form cloud-settings">
      <h2>
        <Cloud />
        Облако · OpenRouter
      </h2>
      <p>
        Один ключ для моделей из{' '}
        <a href="https://openrouter.ai/models" target="_blank" rel="noreferrer">
          каталога OpenRouter
        </a>
        . При сохранении приложение не обращается к провайдеру.
      </p>
      {state && !state.supported && <p className="caution">Для защиты ключа нужен профиль Windows.</p>}
      {state?.supported && (
        <form
          onSubmit={(e) => {
            e.preventDefault()
            change('PUT')
          }}
        >
          <label>
            {state.configured ? 'Ключ сохранён · введите новый для замены' : 'API-ключ OpenRouter'}
            <input
              required
              ref={input}
              type="password"
              autoComplete="off"
              spellCheck={false}
              maxLength={100}
              disabled={pending}
              placeholder="sk-or-v1-…"
            />
          </label>
          <div className="row">
            <button type="submit" className="btn solid" disabled={pending}>
              <KeyRound />
              {state.configured ? 'Заменить ключ' : 'Сохранить ключ'}
            </button>
            {state.configured && (
              <button type="button" className="btn" disabled={pending} onClick={() => change('DELETE')}>
                <Trash2 />
                Удалить
              </button>
            )}
            <a
              className="text"
              href="https://openrouter.ai/settings/keys"
              rel="noreferrer"
              target="_blank"
            >
              Получить ключ ↗
            </a>
          </div>
        </form>
      )}
      {message && <p role="status">{message}</p>}
      {error && (
        <p role="alert" className="notice">
          {error}
        </p>
      )}
      <p>
         {state?.temporary
          ? 'В Docker ключ хранится только в памяти процесса и сбрасывается при перезапуске.'
          : 'Ключ шифруется Windows для вашей учётной записи.'}{' '}
        Используйте отдельный ключ с лимитом расходов.
        Удаление здесь не отзывает его у провайдера.
      </p>
      {state?.configured && (
        <a href="?new" className="text">
          Создать эксперимент →
        </a>
      )}
    </section>
  )
}

export function Consent({
  limit,
  ready,
  minimum,
}: {
  limit: number
  ready: (ok: boolean) => void
  minimum: number
}) {
  const [saved, set] = useState<boolean>()
  const [error, fail] = useState('')
  useEffect(() => {
    settings()
      .then((s) => set(s.configured))
      .catch((e) => fail(e.message))
    return () => ready(false)
  }, [ready])
  if (error) return <p className="caution">{error}</p>
  if (!saved)
    return (
      <p className="caution">
        {saved === false ? (
          <a href="?cloud" target="_blank" rel="noreferrer">
            Сохраните ключ в разделе «Облако» ↗
          </a>
        ) : (
          'Читаем локальные настройки…'
        )}{' '}
        {saved === false && (
          <button
            type="button"
            className="text"
            onClick={() =>
              settings()
                .then((s) => set(s.configured))
                .catch((e) => fail(e.message))
            }
          >
            Обновить статус
          </button>
        )}
      </p>
    )
  return (
    <>
      <p>
        На оценку нужно от {minimum} запросов. Оптимизация может потребовать больше. При превышении
        лимита ({limit}) запуск остановится.
      </p>
      <label className="check">
        <input type="checkbox" onChange={(e) => ready(e.target.checked)} />
        Согласен отправить промпты и примеры, включая возможные эталоны, в OpenRouter и поставщику
        модели. Возможны расходы.
      </label>
    </>
  )
}
