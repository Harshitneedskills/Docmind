/* Data Chat */
App.register('data',{
  init(){
    Dataset.mount($('#data-pick'));Dataset.on(d=>this.loaded(d));
    subtabs($('#pg-data'));
    $('#ds-change').onclick=()=>{$('#data-main').style.display='none';$('#ds-actions').style.display='none';$('#data-pick').style.display='block'};
    $('#da-form').onsubmit=e=>{e.preventDefault();this.ask($('#da-q').value)};
  },
  show(){if(Dataset.cur){this.loaded(Dataset.cur,true)}},
  loaded(d,again){
    if(!again){$('#da-log').innerHTML=''}
    $('#data-pick').style.display='none';$('#data-main').style.display='block';$('#ds-actions').style.display='flex';
    $('#ds-name').textContent=`${d.name} · ${d.rows.toLocaleString()} rows × ${d.columns} cols`;
    const num=d.cols.filter(c=>c.kind==='numeric').length,cat=d.cols.filter(c=>c.kind==='categorical'||c.kind==='boolean').length;
    $('#data-over').innerHTML=`<div class="kpis"><div class="kpi"><b>${fmt.int(d.rows)}</b><span>rows</span></div><div class="kpi"><b>${d.columns}</b><span>columns (${num} numeric, ${cat} categorical)</span></div>
      <div class="kpi"><b>${d.cols.reduce((a,c)=>a+c.missing,0).toLocaleString()}</b><span>missing cells</span></div><div class="kpi"><b>${d.duplicates}</b><span>duplicate rows</span></div></div>
      ${d.flags.length?`<div class="card"><h3 class="t">Data quality</h3>${d.flags.map(f=>`<div class="flag"><b class="${f.level}">${f.level==='warn'?'⚠':'ⓘ'}</b><span>${f.column?`<b>${esc(f.column)}</b>: `:''}${esc(f.msg)}</span></div>`).join('')}</div>`:''}
      <div class="grid-auto mt">${d.charts.map(c=>`<div class="card"><h3 class="t">${esc(c.title)}</h3>${Charts.auto(c)}</div>`).join('')}</div>
      <div class="grid-auto mt"><div class="card"><h3 class="t">Strongest correlations</h3>${d.correlations.length?Charts.bar(d.correlations.map(p=>`${p.a} × ${p.b}`),d.correlations.map(p=>p.r),{fmt:v=>v.toFixed(2),styles:d.correlations.map(p=>p.r>=0?'solid':'stripe')}):'<div class="sub">Not enough numeric columns.</div>'}</div>
      <div class="card"><h3 class="t">Columns</h3><div class="scroll">${table(['Column','Type','Missing','Unique','Mean / top'],d.cols.map(c=>[c.name,c.kind,c.missing_pct+'%',c.unique,c.kind==='numeric'?+(+c.mean).toFixed(3):c.top?c.top[0].label:c.min?c.min+' → '+c.max:'']))}</div></div></div>
      <div class="card mt"><h3 class="t">Preview</h3><div class="scroll">${table(d.preview.columns,d.preview.rows)}</div></div>`;
    $('#da-chips').innerHTML=d.suggestions.map(s=>`<span class="chip">${esc(s)}</span>`).join('');
    $$('#da-chips .chip').forEach(c=>c.onclick=()=>this.ask(c.textContent));
    api('/status').then(s=>$('#da-hint').textContent=s.llm?'LLM connected: ask anything. Code is validated and run in a separate, time-limited process.':'Offline mode: supports averages/sums by group, top-N, counts, correlations, trends, missing values and summaries. Set ANTHROPIC_API_KEY for free-form questions.');
  },
  async ask(q){
    q=q.trim();if(q.length<3)return;$('#da-q').value='';const id='qa'+Date.now();
    $('#da-log').insertAdjacentHTML('afterbegin',`<div class="qa" id="${id}"><div class="qq">${esc(q)}</div><div class="skel" style="width:35%"></div><div class="skel"></div><div class="skel" style="width:70%"></div></div>`);
    let r;try{r=await post(`/data/${Dataset.cur.id}/ask`,{question:q})}catch(e){r={ok:false,error:e.message}}
    const box=$('#'+id);
    if(!r.ok){box.innerHTML=`<div class="qq">${esc(q)}</div><div class="err">${esc(r.error)}</div>${r.code?`<pre class="code">${esc(r.code)}</pre>`:''}${r.suggestions?`<div class="chips">${r.suggestions.map(s=>`<span class="chip">${esc(s)}</span>`).join('')}</div>`:''}`;
      $$('.chip',box).forEach(c=>c.onclick=()=>this.ask(c.textContent));return}
    const o=r.result;let res;
    if(o.kind==='scalar')res=`<div class="big">${esc(typeof o.value==='number'?+o.value.toFixed(4):o.value)}</div>`;
    else res=`<div class="scroll">${table(o.columns,o.rows.slice(0,100),{num:o.numeric.map((n,i)=>n?i:-1).filter(i=>i>=0)})}</div><div class="sub">${o.total_rows>100?`showing 100 of ${o.total_rows} rows`:`${o.total_rows} row(s)`}</div>`;
    box.innerHTML=`<div class="qq">${esc(q)}</div><div class="sub">${esc(r.explanation||'')} <span class="tag">${r.generator}</span></div><div class="mt">${res}</div>${r.chart?`<div class="mt">${Charts.auto(r.chart)}</div>`:''}
      <details class="cd"><summary>Show code</summary><pre class="code">${esc(r.code)}</pre></details>`}
});
