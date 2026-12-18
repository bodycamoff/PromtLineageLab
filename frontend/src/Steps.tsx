import {Assignment,TaskHelp,SplitHelp} from './Hints'
import {useState,useRef} from 'react'
import {ArrowRight, CheckCircle2, ChevronLeft, ChevronRight, Eye, FileUp, Info, LockKeyhole} from 'lucide-react'
import {Plan, Table, Kind, Col, Report, roles, tasks, splits, display} from './contract'

type Edit = {plan:Plan;table:Table;set:(p:Plan)=>void}
const metricTitle:Record<string,string> = {accuracy:'Accuracy',macro_f1:'Macro-F1',token_f1:'Token-F1',json_exact:'JSON Exact Match',exact_match:'Exact Match'}
export function Mapping({plan,table,set,fail}:Edit & {fail:(s:string)=>void}){
  const input=useRef<HTMLInputElement>(null)
  function update(i:number, patch:Partial<Col>){
    const reset=patch.role && (patch.role==='reference' || plan.columns[i].role==='reference')
    set({...plan,...(reset?{aliases:{},labels:[]}:{}),columns:plan.columns.map((c,j)=>i===j?{...c,...patch}:c)})
  }
  async function template(file:File){
    try{
      const p:Plan=JSON.parse(await file.text())
      if(!p.columns || p.columns.length!==table.fields.length || !p.columns.every(c=>table.fields.some(f=>f.source===c.source) && Object.hasOwn(roles,c.role) && typeof c.name==='string') ||
        !Object.hasOwn(tasks,p.kind) || !Array.isArray(p.labels) || !Array.isArray(p.percentages) || p.percentages.length!==3 || !p.aliases) throw Error()
      if(new Set(p.columns.map(c=>c.source)).size!==p.columns.length ||
        p.columns.some(c=>!['string','number','boolean','json'].includes(c.type) || typeof c.description!=='string') ||
        ![p.language,p.description,...p.labels,...Object.values(p.aliases)].every(v=>typeof v==='string') ||
        typeof p.aliases!=='object' || Array.isArray(p.aliases) || !p.percentages.every(Number.isInteger) ||
        !Number.isSafeInteger(p.seed) || !tasks[p.kind].metrics.includes(p.primary) ||
        (table.separate && !p.columns.some(c=>c.source==='split' && c.role==='split'))) throw Error()
      set({...p,name:plan.name});fail('')
    }catch{fail('Выберите JSON настроек для таблицы с таким же набором столбцов.')}
  }
  return <>
    <section className="panel">
      <div className="title"><div><h2>Назначьте роли столбцам</h2><p>Укажите хотя бы один вход и один эталон. Проверьте подсказки на первой строке.</p></div>
      <input type="file" hidden accept=".json" ref={input} onChange={e=>{const f=e.target.files?.[0]; if(f)template(f);e.target.value=''}}/>
      <button className="btn" onClick={()=>input.current?.click()}><FileUp/>Загрузить настройки</button></div>
      <Assignment plan={plan} table={table}/>
      <div className="scroll"><table className="mapping"><thead><tr><th>Столбец</th><th>Пример</th><th>Роль</th><th>Название входа</th><th>Тип данных</th></tr></thead>
        <tbody>{plan.columns.map((col,i)=>{
          const src=table.fields.find(f=>f.source===col.source)!
          return <tr key={col.source}>
            <td><strong>{col.source}</strong><small className={src.missing?'warn':''}>{src.missing?'Пустых ячеек '+src.missing:src.distinct+' уник.'}</small></td>
            <td><div className="clip">{display(table.sample[0][col.source])}</div></td>
            <td><select disabled={table.separate && col.source==='split'} aria-label={'Роль '+col.source} value={col.role} onChange={e=>update(i,{role:e.target.value as Col['role']})}>
              {Object.entries(roles).map(([key,label])=><option disabled={table.separate && key==='split'} key={key} value={key}>{label}</option>)}</select></td>
            {col.role==='input'?<>
            <td><input aria-label={'Имя '+col.source} value={col.name} onChange={e=>update(i,{name:e.target.value})}/>
              <details><summary>Описание поля</summary><input aria-label={'Описание '+col.source} value={col.description} onChange={e=>update(i,{description:e.target.value})}/></details></td>
            <td><select aria-label={'Тип '+col.source} value={col.type} onChange={e=>update(i,{type:e.target.value})}>
              <option value="string">Текст</option><option value="number">Число</option><option value="boolean">Да / нет</option><option value="json">JSON</option>
            </select></td></>:<td colSpan={2}><span className={'pill '+col.role}>{col.role==='reference'?'Для оценки':col.role==='split'?'train / dev / test':col.role==='group'?'Одна группа в одной выборке':roles[col.role]}</span></td>}
          </tr>
        })}</tbody></table></div>
      <p className="note"><Info/>Если у одного документа несколько вопросов, назначьте его идентификатору роль «Группа».</p>
    </section>
    <section className="panel"><div className="title"><h2>Исходная таблица</h2><span className="tag">Первые {table.sample.length} из {table.count}</span></div>
      <div className="scroll limited"><table><thead><tr>{table.fields.map(c=><th key={c.source}>{c.source}</th>)}</tr></thead><tbody>
      {table.sample.map((r,i)=><tr key={i}>{table.fields.map(c=><td key={c.source}><div className="cell">{display(r[c.source])}</div></td>)}</tr>)}</tbody></table></div>
    </section>
  </>
}

export function Settings({plan,table,set}:Edit){
  const change=(patch:Partial<Plan>)=>set({...plan,...patch})
  const preset=plan.columns.some(c=>c.role==='split')
  const targets=plan.columns.filter(c=>c.role==='reference')
  const labels=table.fields.find(f=>f.source===targets[0]?.source)?.values??[]
  const metric=plan.primary
  const [classNames, setClasses]=useState(plan.labels.join(', '))
  const setKind=(kind:Kind)=>{
    setClasses('')
    change({kind,primary:tasks[kind].metrics[0],labels:[],aliases:{},description:Object.values(tasks).some(t=>t.description===plan.description)?tasks[kind].description:plan.description})
  }
  return <div className="grid">
    <section className="panel form"><h2>Описание задачи</h2>
      <div className="pair"><label>Название датасета<input value={plan.name} onChange={e=>change({name:e.target.value})}/></label>
      <label>Язык<input value={plan.language} onChange={e=>change({language:e.target.value})}/></label></div>
      <label>Тип задачи<select value={plan.kind} onChange={e=>setKind(e.target.value as Kind)}>
        {Object.entries(tasks).map(([k,t])=><option key={k} value={k}>{t.label}</option>)}</select></label>
      <TaskHelp kind={plan.kind}/>
      <label>Инструкция для модели<textarea rows={3} value={plan.description} onChange={e=>change({description:e.target.value})}/></label>
      <label>Основная метрика<select value={metric} onChange={e=>change({primary:e.target.value})}>
        {tasks[plan.kind].metrics.map(m=><option key={m} value={m}>{metricTitle[m]}</option>)}</select></label>
      <p className="note"><Info/>{metric==='macro_f1'?'У каждого класса одинаковый вес, даже если он редкий. Учитываем пропущенные и ошибочно назначенные метки. В ходе поиска на отдельных примерах DSPy проверяет точность.':
        metric==='json_exact'?'Порядок ключей в объектах не влияет на оценку. Порядок в массивах важен.':
        metric==='accuracy'?'Доля верных ответов. Модель должна вернуть одну из меток.':
        metric==='token_f1'?'Учитывается совпадение слов с лучшим из эталонов.':'Сравнивается текст после нормализации регистра, пробелов и знаков.'}</p>
    </section>
    <div className="stack">
      <section className="panel form"><h2>Разбиение данных</h2><SplitHelp/>
      {preset?<p>Используем разбиение из столбца «{plan.columns.find(c=>c.role==='split')?.source}» без перемешивания.</p>:<>
        <div className="bar">{splits.map((s,i)=><span key={s} style={{width:plan.percentages[i]+'%'}}/>)}</div>
        <div className="trio">{splits.map((s,i)=><label key={s}>{s} · %<input type="number" min="0" max="100" value={plan.percentages[i]} onChange={e=>change({percentages:plan.percentages.map((v,j)=>i===j?Number(e.target.value):v)})}/></label>)}</div>
        <label>Seed перемешивания<input type="number" value={plan.seed} onChange={e=>change({seed:Number(e.target.value)})}/></label>
        <p>Всего {table.count} строк. Точные размеры выборок появятся после проверки.</p>
      </>}</section>
      {plan.kind==='classification' && <section className="panel form">
        <h2>Метки классов</h2><p>Замените коды на понятные слова, например 0 → сбой и 1 → тариф. В инструкции используйте те же метки.</p>
        {targets.length!==1 && <p className="warn">Для классификации оставьте один столбец с эталонами.</p>}
        <div className="label-list">{labels.map(l=><label className="label-map" key={l}><span>{l}</span><ArrowRight/><input aria-label={'Метка '+l} value={Object.hasOwn(plan.aliases,l)?plan.aliases[l]:l} onChange={e=>change({aliases:{...plan.aliases,[l]:e.target.value}})}/></label>)}</div>
        <label>Допустимые классы через запятую<input placeholder="Автоматически из данных" value={classNames} onChange={e=>{
          setClasses(e.target.value);change({labels:e.target.value.split(',').map(v=>v.trim()).filter(Boolean)})
        }}/></label>
      </section>}
    </div>
  </div>
}

export function Preview({report:r}:{report:Report}){
  const [index,choose]=useState(0)
  const row=r.sample[index]
  const labels=r.task.output.labels
  return <><div className="valid"><CheckCircle2/><div><strong>{r.name} · {r.count} строк</strong>
    <p>{tasks[r.task.type].label} · {metricTitle[r.task.metrics.primary]} · Входы и идентификаторы уникальны</p></div></div>
    <div className="grid">
      <section className="panel preview">
        <p className="review-note">Пролистайте несколько записей. В вопросе не должно быть подсказки с правильным ответом. Сохранение добавит набор в библиотеку без запуска модели.</p>
        <div className="title"><h2>Пример записи</h2><div className="row">
          <button aria-label="Предыдущая" disabled={!index} onClick={()=>choose(index-1)}><ChevronLeft/></button>
          {index+1} / {r.sample.length}
          <button aria-label="Следующая" disabled={index===r.sample.length-1} onClick={()=>choose(index+1)}><ChevronRight/></button>
        </div></div>
        <p>ID {row.id} · {row.split}</p>
        <h3><Eye/>Вход модели</h3><pre>{r.task.description}{labels.length?'\n\nКлассы: '+labels.join(', '):''}{'\n\n'}{row.input}</pre>
        <h3><LockKeyhole/>Эталон для оценки</h3><pre className="answer">{row.references.map(display).join('\n')}</pre>
        {!!Object.keys(row.metadata).length && <details><summary>Метаданные</summary><pre>{JSON.stringify(row.metadata,null,2)}</pre></details>}
      </section>
      <section className="panel"><h2>Состав выборок</h2>
        <div className="bar">{splits.map(s=><span key={s} style={{width:r.sizes[s]*100/r.count+'%'}}/>)}</div>
        <div className="trio sizes">{splits.map(s=><div key={s}>{s}<strong>{r.sizes[s]}</strong></div>)}</div>
        {labels.length>0 && <div className="scroll limited"><table><thead><tr><th>Класс</th>{splits.map(s=><th key={s}>{s}</th>)}</tr></thead>
        <tbody>{labels.map(l=><tr key={l}><td>{l}</td>{splits.map(s=><td key={s}>{Object.hasOwn(r.distribution[s],l)?r.distribution[s][l]:0}</td>)}</tr>)}</tbody></table></div>}
        {labels.some(l=>splits.some(s=>r.sizes[s]>0 && !Object.hasOwn(r.distribution[s],l))) && <p className="warn">В некоторых выборках представлены не все классы. Проверьте распределение перед сравнением.</p>}
        {!r.sizes.train && <p className="warn">Без train доступны только запуски без оптимизаторов DSPy.</p>}
        <p className="note"><LockKeyhole/>Разбиение сохраняется вместе с набором. При повторном запуске строки останутся в своих выборках.</p>
      </section>
    </div></>
}
