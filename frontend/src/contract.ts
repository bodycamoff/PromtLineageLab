export type Role = 'input'|'reference'|'ignore'|'metadata'|'split'|'id'|'group'
export type Kind = 'classification'|'extractive_qa'|'text'|'structured'
export type Col = {source:string; role:Role; name:string; type:string; description:string}
export type Parts = {train?:File;test?:File}
export type Table = {separate:boolean;count:number; fields:{source:string;missing:number;distinct:number;values:string[]}[]; sample:Record<string,unknown>[]}
export type Plan = {
  name:string; language:string; kind:Kind; description:string; primary:string; columns:Col[]
  aliases:Record<string,string>; labels:string[]; percentages:number[]; seed:number
}
export type Report = {
  count:number; name:string; seed:number|null; task:{description:string;type:Kind;output:{labels:string[]};metrics:{primary:string}}
  sizes:Record<string,number>; distribution:Record<string,Record<string,number>>
  sample:{id:string;split:string;input:string;references:unknown[];metadata:Record<string,unknown>}[]
}
export type Dataset = { name:string;dataset_id:string;row_count:number;schema_version:string;detected_task_type:string;conversion_plan?:Plan }
export const roles:Record<Role,string> = {
  input:'Вход модели', reference:'Эталон', metadata:'Метаданные', id:'ID записи', split:'Выборка', group:'Группа', ignore:'Пропустить'
}
export const tasks:Record<Kind,{label:string;description:string;metrics:string[]}> = {
  classification:{label:'Классификация',description:'Выбери один класс для приведённых данных.',metrics:['accuracy','macro_f1']},
  extractive_qa:{label:'Извлечение ответа',description:'Найди ответ в тексте. Верни только нужный фрагмент.',metrics:['token_f1','exact_match']},
  text:{label:'Текстовый ответ',description:'Дай краткий ответ по входным данным.',metrics:['exact_match','token_f1']},
  structured:{label:'Структурированный JSON',description:'Извлеки данные из текста. Верни результат в формате JSON.',metrics:['json_exact']},
}
export const splits = ['train','dev','test']
export const display = (v:unknown) => v == null ? '—' : typeof v === 'string' ? v : JSON.stringify(v)
export function suggest(file:File, table:Table): Plan {
  const columns = table.fields.map(({source}):Col => {
    const s=source.trim().toLowerCase()
    let role:Role='metadata'
    if (['id','uid','idx','номер','идентификатор'].includes(s)) role='id'
    else if (['split','выборка','subset'].includes(s)) role='split'
    else if (['group','group_id','source_idx','document_id','группа'].includes(s)) role='group'
    else if (['answer','answers','label','target','gold','ответ','класс','оценка','тональность','sentiment','связь','relation','позиция','эталон'].includes(s)) role='reference'
    else if (['текст','вопрос','тезис','довод','отзыв','контекст','text','passage','question','context','premise','hypothesis','review','claim','argument','query','candidates','input'].includes(s)) role='input'
    return {source,role,name:source,type:s==='candidates'?'json':'string',description:''}
  })
  const target=columns.find(c=>c.role==='reference')?.source
  const values=table.fields.find(f=>f.source===target)?.values??[]
  const binary=values.length===2 && values.every(v=>['yes','no','true','false','да','нет','0','1'].includes(v.toLowerCase()))
  const kind=(!target || (!binary && ['answer','ответ','answers'].includes(target.trim().toLowerCase()))) ? 'extractive_qa' : 'classification'
  let description=tasks[kind].description
  if (target==='тональность') description='Определи тональность отзыва. Верни только один класс.'
  if (target==='связь') description='Определи отношение довода к тезису. support — за, attack — против, neutral — нейтрально.'
  if (columns.some(c=>c.source==='hypothesis')) description='Определи, следует ли гипотеза из текста.'
  return {name:file.name.replace(/\.[^.]+$/,''),language:'ru',kind,description,primary:tasks[kind].metrics[0],
    labels:[],aliases:{},columns,percentages:table.count===1?[0,100,0]:table.count===2?[50,50,0]:[60,20,20],seed:42}
}
export async function request<T>(url:string,init?:RequestInit):Promise<T>{
  const response=await fetch(url,init)
  const body=await response.json()
  if (!response.ok) throw new Error(typeof body.detail==='string'?body.detail:'Проверьте формат файла и настройки.')
  return body
}
export function submit<T>(file:File,action:string,plan?:Plan,parts?:Parts) {
  const data=new FormData()
  data.set('file',file)
  if(parts?.train) data.set('train_file',parts.train)
  if(parts?.test) data.set('test_file',parts.test)
  data.set('action',action)
  if(plan) data.set('plan',JSON.stringify(plan))
  return request<T>('/api/datasets/convert',{method:'POST',body:data})
}
export function download(plan:Plan) {
  const link=document.createElement('a')
  link.href=URL.createObjectURL(new Blob([JSON.stringify(plan,null,2)],{type:'application/json'}))
  link.download=plan.name+'.mapping.json'
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}
