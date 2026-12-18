import { Trash2, Plus } from 'lucide-react'
import { Prompt, statuses, Status, fmt } from './domain'

export function Change({ value }: { value: number | null }) {
  return (
    <span className={'change ' + (value == null || !value ? '' : value > 0 ? 'up' : 'down')}>
      {value != null && value > 0 ? '+' : ''}
      {fmt(value)}
    </span>
  )
}
export function State({ status }: { status: Status }) {
  return (
    <span className={'state ' + status}>
      <i />
      {statuses[status]}
    </span>
  )
}
export function PromptEditor({ value: p, onChange }: { value: Prompt; onChange: (p: Prompt) => void }) {
  const set = (patch: Partial<Prompt>) => onChange({ ...p, ...patch })
  const demos = p.few_shot_examples
  const edit = (index: number, key: 'input' | 'output', value: string) =>
    set({ few_shot_examples: demos.map((d, i) => (i === index ? { ...d, [key]: value } : d)) })
  return (
    <>
      <label>
        Инструкция
        <textarea
          required
          rows={4}
          value={p.instruction}
          onChange={(e) => set({ instruction: e.target.value })}
        />
      </label>
      <label>
        Формат ответа
        <textarea
          rows={2}
          value={p.output_format}
          onChange={(e) => set({ output_format: e.target.value })}
        />
      </label>
      <details className="fold">
        <summary>Роль, контекст и ограничения</summary>
        <label>
          Роль
          <input value={p.role} onChange={(e) => set({ role: e.target.value })} />
        </label>
        <label>
          Контекст
          <textarea rows={2} value={p.context} onChange={(e) => set({ context: e.target.value })} />
        </label>
        <label>
          Ограничения
          <textarea
            rows={3}
            value={p.constraints}
            onChange={(e) => set({ constraints: e.target.value })}
          />
        </label>
      </details>
      <details className="fold">
        <summary>Примеры в промпте · {demos.length}</summary>
        <p>Используйте примеры только из train.</p>
        {demos.map((demo, i) => (
          <div className="demoEdit" key={i}>
            <div className="title">
              <b>Пример {i + 1}</b>
              <button
                type="button"
                aria-label={'Удалить пример ' + (i + 1)}
                onClick={() => set({ few_shot_examples: demos.filter((_, j) => i !== j) })}
              >
                <Trash2 />
              </button>
            </div>
            <label>
              Вход
              <textarea rows={3} value={demo.input} onChange={(e) => edit(i, 'input', e.target.value)} />
            </label>
            <label>
              Ответ
              <textarea
                rows={2}
                value={demo.output}
                onChange={(e) => edit(i, 'output', e.target.value)}
              />
            </label>
          </div>
        ))}
        <button
          type="button"
          className="text add"
          onClick={() => set({ few_shot_examples: [...demos, { input: '', output: '' }] })}
        >
          <Plus />
          Добавить пример
        </button>
      </details>
    </>
  )
}
