import {useState, useRef, useEffect} from 'react'
import {createRoot} from 'react-dom/client'
import {ArrowLeft, ArrowRight, ArrowUpRight, BookOpen, Braces, Check, ChevronDown, ChevronRight, CircleAlert, Cloud, CloudOff,
  Database, Download, FileCheck2, FileSpreadsheet, FileText, FlaskConical, GitFork, ListChecks,
  MessageSquareText, Network, Plus, ScanLine, Settings2, Table2, Upload, X} from 'lucide-react'
import {Dataset, Table, Plan, Report, Parts, request, submit, suggest, tasks, download} from './contract'
import {Mapping, Settings, Preview} from './Steps'
import './style.css'

const headings = ['Источник', 'Столбцы', 'Задача и выборки', 'Проверка']
const miniLabels = {RuReviews:'тональность',RuCoS:'поиск ответа',TERRa:'логический вывод',RCB:'три отношения',PARus:'причина и следствие',ruOpenBookQA:'знания',MathLogicQA:'математика',ruMMLU:'разные дисциплины'}
const demos = [
  {file:'reviews.csv',title:'Тональность отзывов',text:'CSV · 15 строк · 3 класса',Icon:MessageSquareText},
  {file:'arguments_tiny.tsv',title:'Доводы и тезисы',text:'TSV · 12 строк · 3 класса',Icon:Network},
  {file:'rucos_tiny.json',title:'Извлечение ответа',text:'RuCoS · JSON · 4 вопроса',Icon:ScanLine}
]
const urlFor = (id:string) => '/?dataset='+encodeURIComponent(id)

type Choose = (file:File,parts?:Parts,preset?:Plan)=>void

function SeparateFiles({select}:{select:Choose}){
  const [files,update]=useState<Parts & {dev?:File}>({})
  return <details className="separate">
    <summary>У меня отдельные файлы train, dev и test</summary>
    <p>Выберите dev и хотя бы ещё одну выборку. У файлов должны совпадать столбцы.</p>
    {(['train','dev','test'] as const).map(key=><label key={key}>{key}
      <input type="file" accept=".csv,.tsv,.json,.jsonl" onChange={e=>update({...files,[key]:e.target.files?.[0]})}/>
    </label>)}
    <button className="btn solid" disabled={!files.dev || !(files.train || files.test)}
      onClick={()=>files.dev && select(files.dev,files)}>Открыть выборки <ArrowRight/></button>
  </details>
}

function Source({select}:{select:Choose}) {
  const [drag, setDrag] = useState(false)
  const input=useRef<HTMLInputElement>(null)
  async function openDemo(name:string){
    const res=await fetch('/api/datasets/demo?name='+encodeURIComponent(name))
    if (!res.ok) throw new Error('Не удалось открыть пример')
    return new File([await res.blob()],name)
  }
  const [demoError,setError]=useState('')
  const [mini,choose]=useState('reviews')
  const [legacy, setLegacy] = useState(false)
  const [available, setAvailable] = useState<string[]>([])
  useEffect(() => {
    const controller = new AbortController()
    fetch('/api/datasets/mini', {signal: controller.signal}).then(async response => {
      if (response.status === 404) {
        // Older servers only expose the individual preset endpoint.
        setAvailable(Object.keys(miniLabels))
        setLegacy(true)
        choose('RuReviews')
      } else if (response.ok) {
        setAvailable(await response.json())
      }
    }).catch(() => {})
    return () => controller.abort()
  }, [])
  const [loading,load]=useState(false)
  async function openMini(){
    load(true);setError('')
    try{
      const data=await request<{csv:string;plan:Plan}>('/api/datasets/mini/'+mini)
      select(new File([data.csv],mini+'.csv',{type:'text/csv'}),undefined,data.plan)
    }catch{setError('Не удалось открыть набор. Перезапустите сервер или выберите CSV из data/russian-mini.')}
    finally{load(false)}
  }
  return <section className="source">
    <div className="panel upload">
      <h2>Своя задача</h2><p>Загрузите таблицу. На следующем шаге укажите, где вопрос и где правильный ответ.</p>
      <input type="file" hidden ref={input} accept=".csv,.tsv,.json,.jsonl" onChange={e=>{
        const f=e.target.files?.[0]; if(f) select(f); e.target.value=''
      }}/>
      <button className={'zone'+(drag?' drag':'')} onDragOver={e=>{e.preventDefault();setDrag(true)}}
        onDragLeave={()=>setDrag(false)} onDrop={e=>{e.preventDefault();setDrag(false);const f=e.dataTransfer.files[0];if(f)select(f)}}
        onClick={()=>input.current?.click()}>
        <span className="files"><span><FileText/></span><span><Braces/></span><span><Table2/></span></span>
        <strong>Перетащите файл сюда</strong>
        <span>CSV, TSV, JSON или JSONL в UTF-8</span>
        <span className="btn solid"><Upload/>Выбрать файл</span>
      </button>
      <p className="note"><CloudOff/>Данные обрабатываются локально. На этом этапе модель не вызывается.</p>
      <details className="coach"><summary>Как подготовить свою таблицу?</summary>
        <p>Для начала хватит двух столбцов. В каждой строке один пример, в первой строке названия полей. Сохраните файл в UTF-8.</p>
        <table><thead><tr><th>text · вход</th><th>label · эталон</th></tr></thead><tbody><tr><td>Не могу войти в приложение</td><td>сбой</td></tr><tr><td>Сколько стоит подписка?</td><td>тариф</td></tr></tbody></table>
        <p>Можно задать собственную тему и инструкцию. Попробуйте <a href="/static/guide/tickets.csv" download>скачать учебный CSV</a> и <a href="/static/guide/index.html#own" target="_blank" rel="noopener">свериться с разбором</a>.</p>
      </details>
      <SeparateFiles select={select}/>
    </div>
    <aside className="panel demos"><h2>Готовый пример</h2><p>Роли столбцов и метрика уже настроены.</p>
      <div className="mini-picker">
        <label>Учебный набор
          <select value={mini} onChange={e=>choose(e.target.value)} disabled={loading}>
            {!legacy && <option value="reviews">Тональность отзывов · 15 строк</option>}
            {Object.entries(miniLabels).filter(([id]) => available.includes(id)).map(([id,title])=><option value={id} key={id}>{id} · {title} · 24 строки</option>)}
          </select>
        </label>
        <button className="btn solid" disabled={loading} onClick={openMini}>{loading?'Открываем…':'Открыть с настройками'} <ArrowRight/></button>
      </div>
      <p className="more-demos">Другие примеры для ручной настройки</p>
      {demos.map(({file,title,text,Icon})=><button className="demo" key={file} onClick={()=>openDemo(file).then(select).catch(e=>setError(e.message))}>
        <span className="icon"><Icon/></span><span><strong>{title}</strong><small>{text}</small></span><ChevronRight/>
      </button>)}{demoError && <p role="alert">{demoError}</p>}
    </aside>
  </section>
}

function Library({items}:{items:Dataset[]}) {
  const [all,show]=useState(false)
  return <section className="library">
    <div className="title"><h2>Мои датасеты <span className="count">{items.length}</span></h2>
      {items.length>4 && <button className="text" onClick={()=>show(!all)}>{all?'Свернуть':'Показать все'} <ChevronDown/></button>}</div>
    {!items.length && <p>Сохранённые наборы появятся здесь.</p>}
    {items.length>0 && <div className="panel scroll"><table><thead><tr><th>Название</th><th>Тип задачи</th><th>Строки</th><th>Версия</th><th>Действия</th></tr></thead>
      <tbody>{items.slice(0,all?items.length:4).map(d=><tr key={d.dataset_id}>
        <td><strong>{d.name}</strong><small>{d.dataset_id}</small></td>
        <td>{Object.entries(tasks).find(([k])=>k===d.detected_task_type)?.[1].label??d.detected_task_type}</td>
        <td>{d.row_count}</td><td><span className="tag">{d.schema_version}</span></td>
        <td><div className="row">{d.conversion_plan && <button className="text" title="Скачать настройки" onClick={()=>download(d.conversion_plan!)}><Settings2/>Настройки</button>}
        <a className="text" href={'/api/datasets/'+encodeURIComponent(d.dataset_id)+'/export'} download={d.name+'.json'}><Download/>JSON</a>
        <a className="text" href={urlFor(d.dataset_id)}>Эксперимент <ArrowUpRight/></a></div></td>
      </tr>)}</tbody></table></div>}
  </section>
}

function App() {
  const [items,setItems] = useState<Dataset[]>([])
  const [file,setFile] = useState<File>()
  const [parts,setParts] = useState<Parts>()
  const [table,setTable] = useState<Table>()
  const [plan,setPlan] = useState<Plan>()
  const [report,setReport] = useState<Report>()
  const [saved,setSaved] = useState<Dataset>()
  const [error,setError] = useState('')
  const [busy,setBusy]=useState(false)
  const [step,setStep] = useState(0)
  function go(value:number){setStep(value);setError('');window.scrollTo(0,0)}
  function loadLibrary(){request<Dataset[]>('/api/datasets').then(setItems).catch(e=>setError(e.message))}
  useEffect(loadLibrary,[])
  async function run(fn:()=>Promise<void>){
    setBusy(true);setError('')
    try {await fn()} catch(e) {setError((e as Error).message);window.scrollTo(0,0)} finally {setBusy(false)}
  }
  function reset(){setSaved(undefined);setPlan(undefined);setFile(undefined);setParts(undefined);setReport(undefined);setTable(undefined);go(0)}
  function select(f:File,extra?:Parts,preset?:Plan){run(async()=>{
    const result=await submit<Table|{document:Report}>(f,'inspect',undefined,extra)
    setFile(f);setParts(extra)
    if ('document' in result){setReport(result.document);setPlan(undefined);setTable(undefined);go(3)}
    else {setTable(result);setPlan(preset??suggest(f,result));go(1)}
  })}
  function next(){run(async()=>{
    if (step===1 && plan){
      const inputs=plan.columns.filter(c=>c.role==='input').map(c=>c.name.trim().toLowerCase())
      if(!inputs.length || !plan.columns.some(c=>c.role==='reference')) throw new Error('Укажите хотя бы один вход и один эталон.')
      if (inputs.some(s=>!s)||new Set(inputs).size!==inputs.length) throw new Error('Названия входов должны быть уникальными и непустыми.')
      go(2)
    } else if(step===2 && file){
      setReport(await submit<Report>(file,'preview',plan,parts));go(3)
    } else if(step===3 && file){
      setSaved(await submit<Dataset>(file,'save',plan,parts))
      loadLibrary();go(4)
    }
  })}
  return <>
    <header><div className="wrap nav">
      <a className="brand" href="/datasets"><i><GitFork/></i>Prompt Lineage <em>Lab</em></a>
      <nav><a className="active" href="/datasets"><Database/>Датасеты</a><a href="/"><FlaskConical/>Эксперименты</a><a href="/?cloud"><Cloud/>Облако</a></nav>
      <a className="text schema" href="/api/datasets/schema/v2" download="dataset-v2.schema.json"><Braces/>Схема 2.0 <Download/></a>
    </div></header>
    <main className="wrap">
     <div className="title"><div><h1>{saved?'Датасет сохранён':'Импорт датасета'}</h1>
      {!step && <p>Слева загрузите свой файл или справа откройте готовый пример.</p>}</div>
      {!step && <a className="btn" href="/static/guide/index.html" target="_blank" rel="noopener"><BookOpen/>Как пройти мастер ↗</a>}
      {!!step && !saved && <a className="text" href={'/static/guide/index.html#'+(step===1?'own':step===2?'tasks':'study')} target="_blank" rel="noopener"><BookOpen/>Подсказка к шагу ↗</a>}
      {file && !saved && <button onClick={reset} className="btn" disabled={busy}><FileSpreadsheet/>{parts?[parts.train,file,parts.test].filter(Boolean).map(f=>f!.name).join(' · '):file.name}<X/></button>}</div>
     <fieldset disabled={busy} aria-busy={busy}>
      {!saved && <div className="steps">{headings.map((label,i)=><button className={i===step?'now':i<step?'done':''}
        key={i} disabled={i>=step || (!plan && i>0)} onClick={()=>i===0?reset():go(i)}>
        <span>{i<step?<Check/>:i+1}</span>{label}</button>)}</div>}
      {error && <div className="notice" role="alert"><CircleAlert/><span>{error}</span></div>}
      {busy && <div role="status" className="loading">Проверяем данные…</div>}
      {step===0 && <><Source select={select}/><Library items={items}/></>}
      {step===1 && plan && table && <Mapping plan={plan} set={setPlan} table={table} fail={setError}/>}
      {step===2 && plan && table && <Settings plan={plan} set={setPlan} table={table}/>}
      {step===3 && report && <Preview report={report}/>}
      {step>0 && step<4 && <div className="actions">
        <button className="btn" onClick={()=>step===1 || !plan ? reset():go(step-1)}><ArrowLeft/>Назад</button>
        {plan && <button className="text" onClick={()=>download(plan)}><Download/>Скачать настройки</button>}
        <button className="btn solid" onClick={next}>{step===3?<><Check/>Сохранить датасет</>:step===2?<><ListChecks/>Проверить данные</>:<>Настроить задачу<ArrowRight/></>}</button>
      </div>}
      {saved && <div className="panel success"><span className="icon"><FileCheck2/></span>
        <h2>{saved.name}</h2><p>{saved.row_count} строк · {saved.dataset_id} · версия {saved.schema_version}</p>
        <div className="row">
          <button className="btn" onClick={reset}><Plus/>Новый импорт</button>
          <a className="btn" href={'/api/datasets/'+saved.dataset_id+'/export'} download={saved.name+'.json'}><Download/>Скачать JSON</a>
          <a className="btn solid" href={urlFor(saved.dataset_id)}>К эксперименту <ArrowRight/></a>
        </div></div>}
     </fieldset>
    </main>
  </>
}

createRoot(document.getElementById('root')!).render(<App/>)
