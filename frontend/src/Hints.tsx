import {Eye, LockKeyhole, Lightbulb} from 'lucide-react'
import {display, roles} from './contract'
import type {Kind, Plan, Role, Table} from './contract'

export const roleHelp:Record<Role,string> = {
  input:'То, что модель прочитает для решения задачи.',
  reference:'Правильный ответ для проверки. В вопрос он не попадёт.',
  id:'Уникальный номер строки. По нему сравниваются ответы.',
  group:'Один диалог или документ должен целиком попасть в одну выборку.',
  split:'Готовая разбивка строк на train, dev и test.',
  metadata:'Сохранить для анализа, скрыть от модели.',
  ignore:'Исключить столбец из готового набора.',
}

const types:Record<Kind,[string,string]> = {
  classification:['Выбрать одну метку из списка.','Отзыв «Всё пришло вовремя» → positive. Выбор A, B, C или D тоже относится к классификации.'],
  extractive_qa:['Найти в тексте ответ на вопрос.','«Поезд прибыл в Омск». Куда прибыл поезд? → Омск.'],
  text:['Написать короткий ответ своими словами или вычислить его.','Сколько будет 6 × 7? → 42. Проверка по словам может не засчитать синоним.'],
  structured:['Вернуть объект или массив JSON.','«Две ручки» → {"товар":"ручка","количество":2}. Эталон тоже должен быть корректным JSON.'],
}

export function Assignment({plan,table}:{plan:Plan;table:Table}){
  const row=table.sample[0]??{}
  const inputs=plan.columns.filter(c=>c.role==='input')
  const answers=plan.columns.filter(c=>c.role==='reference')
  const first=(source:string)=>display(row[source]).slice(0,160)
  return <>
    <div className="role-view" aria-live="polite">
      <div className={inputs.length?'':'missing'}>
        <strong><Eye/> Что получит модель</strong>
        {inputs.length ? inputs.map(c=><div className="clip" key={c.source}>{c.name||c.source} · {first(c.source)}</div>):
          <span>Выберите для текста или вопроса роль «Вход модели».</span>}
      </div>
      <div className={answers.length?'':'missing'}>
        <strong><LockKeyhole/> С чем сравним ответ</strong>
        {answers.length?answers.map(c=><div className="clip" key={c.source}>{c.source} · {first(c.source)}</div>):
          <span>Назначьте столбцу с правильным ответом роль «Эталон».</span>}
      </div>
    </div>
    <details className="coach"><summary>Что значат роли столбцов?</summary>
      <p>Вверху показаны исходные значения первой строки. На следующем шаге можно изменить названия классов. Не передавайте правильный ответ среди входных данных.</p>
      <dl>{(Object.keys(roles) as Role[]).map(k=><div key={k}><dt>{roles[k]}</dt><dd>{roleHelp[k]}</dd></div>)}</dl>
    </details>
  </>
}

export function TaskHelp({kind}:{kind:Kind}){
  return <aside className="task-hint"><Lightbulb/><div><strong>{types[kind][0]}</strong> {types[kind][1]}</div></aside>
}

export function SplitHelp(){
  return <details className="coach"><summary>Для чего нужны train, dev и test?</summary>
    <dl>
      <div><dt>train · обучение</dt><dd>Оптимизатор ищет удачные примеры и варианты инструкции. Веса модели остаются прежними.</dd></div>
      <div><dt>dev · проверка</dt><dd>Здесь сравниваем версии и выбираем лучшую. Нужна хотя бы одна запись.</dd></div>
      <div><dt>test · итог</dt><dd>Оценка на отложенных вопросах. Если test загружен, приложение оценивает его при запуске. На этапе подбора можно оставить 0% и хранить эти вопросы отдельно.</dd></div>
    </dl><p>Seed задаёт воспроизводимое перемешивание. Если несколько строк относятся к одному документу, назначьте его номеру роль «Группа».</p>
  </details>
}
