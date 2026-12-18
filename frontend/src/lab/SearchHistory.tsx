import { fmt, type Version } from './domain'

export function SearchHistory({ version, parent }: { version: Version; parent?: Version }) {
  const info = version.evaluation_summary
  const search = info.search
  const first = parent?.evaluation_summary.signature_instructions
  if (!search || !first || !info.signature_instructions) return null
  const isTrain = search.split === 'train'
  const kept = first === info.signature_instructions
  const sorted = [...search.candidates].sort((a, b) => (a.depth ?? 0) - (b.depth ?? 0))
  return (
    <section className="searchLog">
      <h3>Что выбрал оптимизатор</h3>
      <p>
        {kept ? 'Текст инструкции не изменился.' : 'Оптимизатор изменил инструкцию.'}
        {parent?.evaluation_summary.answer_prefix !== info.answer_prefix && ' Изменился префикс ответа.'}
      </p>
      <details>
        <summary>{kept ? 'Исходная и итоговая инструкция' : 'До и после оптимизации'}</summary>
        {!kept && (
          <>
            <strong>До</strong>
            <pre>{first}</pre>
            <strong>После</strong>
          </>
        )}
        <pre>{info.signature_instructions}</pre>
      </details>
      <h3>Варианты поиска · {search.split}</h3>
      <p className="hint">
        {isTrain
          ? 'COPRO выбирал по обучающей выборке. Здесь показаны сохранённые варианты, включая исходный. Оценка на dev может отличаться.'
          : 'GEPA использовал dev при поиске. Здесь показаны версии, дошедшие до полной проверки. Это не независимый тест.'}
      </p>
      {search.metric_calls != null && <p>Вычислений метрики по данным GEPA — {search.metric_calls}.</p>}
      {sorted.map((c, i) => (
        <details key={i}>
          <summary>
            {isTrain ? 'Шаг ' + c.depth : 'Версия ' + i} · {fmt(c.score)}
            {c.instruction === first &&
              c.prefix === parent?.evaluation_summary.answer_prefix &&
              ' · исходная'}
            {c.instruction === info.signature_instructions &&
              c.prefix === info.answer_prefix &&
              ' · результат поиска'}
          </summary>
          <pre>{c.instruction}</pre>
          {c.prefix && (
            <p>
              Префикс ответа <code>{c.prefix}</code>
            </p>
          )}
        </details>
      ))}
    </section>
  )
}
