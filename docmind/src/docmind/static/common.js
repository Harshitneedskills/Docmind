const $=(s,r=document)=>r.querySelector(s),$$=(s,r=document)=>[...r.querySelectorAll(s)];
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const fmt={n:(v,d=3)=>v==null?'–':Number(v).toFixed(d),pct:(v,d=1)=>v==null?'–':(v*100).toFixed(d)+'%',int:v=>v==null?'–':Number(v).toLocaleString()};
const STOP=new Set("the a an of to in on for and or is are was were be it this that with as by at from how what why when which who does do can i you we they than then so if not into about their there has have had should would could use".split(" "));
function toast(m){const t=$('#toast');t.textContent=m;t.classList.add('show');clearTimeout(toast._t);toast._t=setTimeout(()=>t.classList.remove('show'),3200)}
async function api(path,opts){const r=await fetch(path,opts);const j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(typeof j.detail==='string'?j.detail:JSON.stringify(j.detail||r.statusText));return j}
const post=(p,b)=>api(p,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(b||{})});
function highlight(text,q){
  const words=[...new Set(q.toLowerCase().match(/[a-z0-9]+/g)||[])].filter(w=>w.length>2&&!STOP.has(w));
  const out=esc(text);if(!words.length)return out;
  return out.replace(new RegExp('\\b('+words.map(w=>w.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')+'\\w*').join('|')+')','gi'),'<mark>$1</mark>')}
function progressUI(el){el.innerHTML='<div class="prog"><div class="prog-bar"><i></i></div><div class="prog-msg">starting…</div></div>';
  return (f,m)=>{$('.prog-bar i',el).style.width=Math.round(f*100)+'%';$('.prog-msg',el).textContent=(m||'')+(f>0?` · ${Math.round(f*100)}%`:'')}}
async function runJob(jid,onProg){for(;;){const j=await api('/jobs/'+jid);onProg&&onProg(j.progress,j.message);
  if(j.status==='done')return j.result;if(j.status==='error')throw new Error(j.error);await sleep(600)}}
function table(cols,rows,{num=[],cls=''}={}){return `<table class="${cls}"><tr>${cols.map(c=>`<th>${esc(c)}</th>`).join('')}</tr>`+
  rows.map(r=>`<tr>${r.map((v,i)=>`<td class="${num.includes(i)?'num':''}">${v==null?'–':esc(typeof v==='number'?(Number.isInteger(v)?v:+v.toFixed(4)):v)}</td>`).join('')}</tr>`).join('')+`</table>`}
function subtabs(root,onSwitch){const bs=$$('.subtabs button',root);bs.forEach(b=>b.onclick=()=>{bs.forEach(x=>x.classList.toggle('on',x===b));
  $$('.pane',root).forEach(p=>p.classList.toggle('on',p.id.endsWith('-'+b.dataset.t)));onSwitch&&onSwitch(b.dataset.t)})}
function dropzone(el,onFiles,{accept='',multiple=false,label='Drop a file here'}={}){
  el.innerHTML=`<div class="drop"><div class="drop-ic">⬆</div><b>${label}</b> or <u>browse</u><input type="file" ${multiple?'multiple':''} accept="${accept}" hidden></div>`;
  const d=$('.drop',el),f=$('input',el);d.onclick=()=>f.click();f.onchange=()=>{onFiles(f.files);f.value=''};
  ['dragenter','dragover'].forEach(e=>d.addEventListener(e,ev=>{ev.preventDefault();d.classList.add('over')}));
  ['dragleave','drop'].forEach(e=>d.addEventListener(e,ev=>{ev.preventDefault();d.classList.remove('over')}));
  d.addEventListener('drop',ev=>onFiles(ev.dataTransfer.files))}

/* ---- shared dataset (used by Data Chat and AutoML) ---- */
const Dataset={cur:null,subs:[],on(fn){this.subs.push(fn)},set(d){this.cur=d;this.subs.forEach(f=>f(d))},
  async mount(el){
    let samples=[];try{samples=await api('/data/samples')}catch(e){}
    el.innerHTML=`<div class="card"><h3 class="t">Choose a dataset</h3><div class="row smp">${samples.map(s=>`<button class="btn ghost sm" data-n="${esc(s.name)}">${esc(s.name)} <span class="sub">${s.kb} KB</span></button>`).join('')}</div>
      <p class="sub">Real public datasets to try, or upload your own CSV (up to 25 MB):</p><div class="updz"></div></div>`;
    const load=async fn=>{toast('Loading dataset…');try{this.set(await fn())}catch(e){toast(e.message)}};
    $$('.smp button',el).forEach(b=>b.onclick=()=>load(()=>api('/data/sample/'+b.dataset.n,{method:'POST'})));
    dropzone($('.updz',el),fs=>load(()=>{const fd=new FormData();fd.append('file',fs[0]);return api('/data/upload',{method:'POST',body:fd})}),{accept:'.csv,.tsv,.txt',label:'Drop a CSV here'})}};

/* count-up animation for headline numbers */
function countUp(el){
  if(el.dataset.anim)return;el.dataset.anim=1;
  const m=el.textContent.trim().match(/^([^\d-]{0,3})(-?[\d,]*\.?\d+)(.{0,6})$/);if(!m)return;
  const target=parseFloat(m[2].replace(/,/g,''));if(!isFinite(target))return;
  const dec=(m[2].split('.')[1]||'').length,comma=m[2].includes(','),t0=performance.now(),D=900;
  const f=v=>{let s=v.toFixed(dec);if(comma)s=Number(s).toLocaleString(undefined,{minimumFractionDigits:dec,maximumFractionDigits:dec});return m[1]+s+m[3]};
  (function step(now){const p=Math.min(1,(now-t0)/D),e=1-Math.pow(1-p,3);if(p<1){el.textContent=f(target*e);requestAnimationFrame(step)}else el.textContent=m[1]+m[2]+m[3]})(t0)}

/* ---- app shell ---- */
const App={pages:{},cur:null,
  register(name,obj){this.pages[name]=obj},
  go(name){if(!this.pages[name])name='ask';this.cur=name;
    $$('.page').forEach(p=>p.classList.toggle('on',p.id==='pg-'+name));
    $$('#nav a').forEach(a=>a.classList.toggle('on',a.dataset.p===name));
    if(location.hash.slice(1)!==name)history.replaceState(null,'','#'+name);
    const pg=this.pages[name];if(pg&&pg.show)pg.show()},
  async stats(){try{const h=await api('/health');$('#s-docs').textContent=`${h.docs} docs · ${h.chunks} chunks`;
    const m=await api('/metrics');$('#s-lat').textContent=m.requests?`p50 ${m.p50_ms} ms · p95 ${m.p95_ms} ms`:'p50 –'}catch(e){}},
  start(){
    const root=document.documentElement;
    root.dataset.theme='dark';try{const t=localStorage.getItem('dm-theme');if(t)root.dataset.theme=t}catch(e){}
    let raf=0;addEventListener('pointermove',e=>{if(raf)return;raf=requestAnimationFrame(()=>{raf=0;root.style.setProperty('--mx',e.clientX+'px');root.style.setProperty('--my',e.clientY+'px')})});
    new MutationObserver(ms=>ms.forEach(m=>m.addedNodes.forEach(n=>{if(n.nodeType!==1)return;(n.matches('.kpi b,.big')?[n]:[]).concat([...n.querySelectorAll('.kpi b,.big')]).forEach(countUp)}))).observe(document.body,{childList:true,subtree:true});
    $('#theme').onclick=()=>{const d=root.dataset.theme==='dark'?'light':'dark';root.dataset.theme=d;try{localStorage.setItem('dm-theme',d)}catch(e){}};
    $$('#nav a').forEach(a=>a.onclick=()=>this.go(a.dataset.p));
    api('/status').then(s=>{$('#s-llm').textContent=s.llm?'LLM: connected':'LLM: off (offline mode)';$('#s-llm').title=s.llm?`Using ${s.model}`:'Set ANTHROPIC_API_KEY to enable written answers, reviews and free-form data questions'}).catch(()=>{});
    Object.values(this.pages).forEach(p=>p.init&&p.init());
    this.stats();this.go(location.hash.slice(1)||'ask');addEventListener('hashchange',()=>this.go(location.hash.slice(1)))}};
