import { useState } from 'react'
import { ChevronDown, ChevronLeft, ChevronRight, Search } from 'lucide-react'
import { delta, fmt, paired, Run, samples, Split, Version } from './domain'
import { Change } from './Shared'

export function Predictions({
  version,
  parent,
  split,
  run,
}: {
  version: Version
  parent?: Version
  split: Split
  run: Run
}) {
  const [filter, select] = useState('all')
  const [search, query] = useState('')
  const [page, setPage] = useState(0)
  const [legacy, showLegacy] = useState(false)
  const unmarked = samples(version, 'legacy')
  const rows = samples(version, legacy ? 'legacy' : split)
  const expected = split === 'dev' ? run.config.dev_size : run.config.test_size
  const compare = parent && !legacy ? paired(samples(parent, split), rows, expected) : null
  const changes = (s: (typeof rows)[number]) => delta(compare?.lookup.get(s.row_id)?.score, s.score) ?? 0
  const filtered = rows.filter((s) => {
    if (
      (filter === 'bad' && s.correct) ||
      (filter === 'good' && !s.correct) ||
      (filter === 'better' && changes(s) <= 0) ||
      (filter === 'worse' && changes(s) >= 0)
    )
      return false
    return [s.row_id, s.passage, s.question, s.gold, s.predicted]
      .join(' ')
      .toLowerCase()
      .includes(search.trim().toLowerCase())
  })
  const errors = rows.filter((s) => !s.correct).length
  const isText = ['extractive_qa', 'text'].includes(run.config.task_type)
  const pages = Math.ceil(filtered.length / 10)
  return (
    <>
      {unmarked.length > 0 && (
        <p className="caution">
          В архиве есть ответы без указания выборки.
          <button
            className="text"
            onClick={() => {
              showLegacy(!legacy)
              select('all')
              setPage(0)
            }}
          >
            {legacy ? 'К ответам ' + split : 'Открыть отдельно (' + unmarked.length + ')'}
          </button>
        </p>
      )}
      {compare && (
        <>
          <div className="pairStats">
            <span className="up">
              Лучше <b>{compare.better}</b>
            </span>
            <span className="down">
              Хуже <b>{compare.worse}</b>
            </span>
            <span>
              Без изменений <b>{compare.same}</b>
            </span>
          </div>
          <div className="bar pairBar">
            <span style={{ width: (100 * compare.better) / expected + '%' }} />
            <span style={{ width: (100 * compare.worse) / expected + '%' }} />
            <span style={{ width: (100 * compare.same) / expected + '%' }} />
          </div>
          <p className="hint">
            Сравнение с родительской версией по{' '}
            {run.config.primary_metric === 'macro_f1'
              ? 'правильности отдельных ответов'
              : 'оценке каждого ответа'}
            .
          </p>
        </>
      )}
      {!!parent && !legacy && !compare && !!rows.length && (
        <p className="hint">
          Для парного сравнения нужны полные результаты с уникальными ID в обеих версиях.
        </p>
      )}
      {!rows.length ? (
        <p>Нет сохранённых ответов для этой выборки.</p>
      ) : (
        <>
          <div className="controls answerControls">
            <label className="search">
              <Search />
              <input
                aria-label="Поиск по ответам"
                type="search"
                placeholder="Текст, ответ или ID"
                value={search}
                onChange={(e) => {
                  query(e.target.value)
                  setPage(0)
                }}
              />
            </label>
            <select
              aria-label="Фильтр ответов"
              value={filter}
              onChange={(e) => {
                select(e.target.value)
                setPage(0)
              }}
            >
              <option value="all">Все ответы · {rows.length}</option>
              <option value="bad">Ошибки · {errors}</option>
              <option value="good">Верные · {rows.length - errors}</option>
              {compare && (
                <>
                  <option value="better">Стало лучше · {compare.better}</option>
                  <option value="worse">Стало хуже · {compare.worse}</option>
                </>
              )}
            </select>
          </div>
          {isText && (
            <p className="hint">
              Ошибки отмечены по точному совпадению. За частичный ответ Token-F1 может быть выше нуля.
            </p>
          )}
          {!filtered.length && <p>Нет ответов по этому фильтру.</p>}
          {filtered.slice(page * 10, page * 10 + 10).map((s, i) => {
            const before = compare?.lookup.get(s.row_id)
            const prompt = run.dataset?.task ? s.passage : [s.passage, s.question].join('\n\n')
            return (
              <details className="answerRow" key={String(s.row_id) + i}>
                <summary>
                  <i
                    className={s.correct ? 'good' : 'bad'}
                    aria-label={s.correct ? 'Верно' : 'Ошибка'}
                  />
                  <div>
                    <b>
                      {s.inference_error
                        ? 'Ошибка запроса'
                        : s.parsed_pred || s.predicted || 'Пустой ответ'}
                    </b>
                    <small>Эталон · {s.gold}</small>
                  </div>
                  <strong>{fmt(s.score)}</strong>
                  {before && <Change value={changes(s)} />}
                  <ChevronDown />
                </summary>
                <small>
                  {s.row_id ? 'ID ' + s.row_id + ' · ' : ''}
                  {Math.round(s.latency_ms)} мс
                </small>
                <p>Вход из журнала</p>
                <pre>{prompt}</pre>
                {before && (
                  <>
                    <p>Родительская версия · {fmt(before.score)}</p>
                    <pre>{before.inference_error || before.predicted || 'Пустой ответ'}</pre>
                  </>
                )}
                <p>Ответ модели</p>
                <pre>{s.inference_error || s.predicted || 'Пустой ответ'}</pre>
                <p>Основной эталон</p>
                <pre>{s.gold}</pre>
              </details>
            )
          })}
          {pages > 1 && (
            <div className="row pager">
              <button
                aria-label="Предыдущая страница"
                disabled={!page}
                onClick={() => setPage(page - 1)}
              >
                <ChevronLeft />
              </button>
              {page + 1} из {pages}
              <button
                aria-label="Следующая страница"
                disabled={page + 1 >= pages}
                onClick={() => setPage(page + 1)}
              >
                <ChevronRight />
              </button>
            </div>
          )}
        </>
      )}
    </>
  )
}
