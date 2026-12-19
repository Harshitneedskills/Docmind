/* Insights + API pages */
const rel=ts=>{const d=(Date.now()/1000-ts)/60;return d<1?'just now':d<60?Math.round(d)+' min ago':d<1440?Math.round(d/60)+' h ago':Math.round(d/1440)+' d ago'};
App.register('insights',{
  init(){$('#exp').onclick=async e=>{e.preventDefault();const t=await fetch('/analytics/export.csv',{headers:{'x-admin-token':$('#k-admin').value}});if(!t.ok)return toast('Admin token needed: enter it on the API & keys page');Object.assign(document.createElement('a'),{href:URL.createObjectURL(await t.blob()),download:'docmind_queries.csv'}).click()}},
  async show(){
    try{const r=await api('/analytics');
      $('#ins-kpis').innerHTML=[[r.queries,'queries (14d)'],[r.answer_rate==null?'–':fmt.pct(r.answer_rate,0),'answered'],[r.satisfaction==null?'–':fmt.pct(r.satisfaction,0),`satisfaction (${r.feedback_votes} vote${r.feedback_votes===1?'':'s'})`],[r.p50_ms==null?'–':r.p50_ms+' ms','median latency'],[r.knowledge_gaps.length,'knowledge gaps']].map(([v,l])=>`<div class="kpi"><b>${v}</b><span>${l}</span></div>`).join('');
      $('#ins-daily').innerHTML=r.queries?Charts.line(r.daily.labels,[{name:'queries',values:r.daily.values}],{fmt:v=>Math.round(v)}):'<div class="empty">No queries yet. Ask something first.</div>';
      const list=(a,f)=>a.length?a.map(f).join(''):'<div class="empty">Nothing yet.</div>';
      $('#ins-src').innerHTML=r.top_sources.length?Charts.bar(r.top_sources.map(x=>x.doc),r.top_sources.map(x=>x.count),{styles:r.top_sources.map((_,i)=>i?'mid':'solid')}):'<div class="empty">Nothing yet.</div>';
      $('#ins-gaps').innerHTML=r.knowledge_gaps.length?table(['Question','Asked','Last'],r.knowledge_gaps.map(g=>[g.question,g.count,rel(g.last)]),{num:[1]}):'<div class="empty">No unanswered questions. Every question found support.</div>';
      $('#ins-top').innerHTML=list(r.top_questions,x=>`<div class="doc-row"><span class="nm">${esc(x.question)}</span><span>${x.count}×</span></div>`);
      $('#ins-bad').innerHTML=list(r.downvoted,x=>`<div class="doc-row"><span class="nm">${esc(x.question)}</span><span class="sub">${esc(x.comment)}</span></div>`);
    }catch(e){toast(e.message)}}
});
App.register('api',{
  init(){$('#k-new').onclick=async()=>{const name=$('#k-name').value.trim();if(!name)return toast('Name the key');
    try{const r=await api('/keys',{method:'POST',headers:{'content-type':'application/json','x-admin-token':$('#k-admin').value},body:JSON.stringify({name})});
      $('#k-name').value='';$('#k-shown').innerHTML=`<div class="banner mt"><span>Copy now, it is shown once: <code>${esc(r.key)}</code></span><button class="btn sm" id="cp">Copy</button></div>`;
      $('#cp').onclick=()=>{navigator.clipboard&&navigator.clipboard.writeText(r.key);toast('Copied')};this.keys(r.key)}catch(e){toast(e.message)}}},
  async keys(sample){
    try{const k=await api('/keys',{headers:{'x-admin-token':$('#k-admin').value}});
      $('#k-list').innerHTML=k.length?table(['Name','Key','Requests','Status',''],k.map(x=>[x.name,x.prefix,x.requests,x.revoked?'revoked':'active',x.revoked?'':'revoke'])):'<div class="empty">No keys yet.</div>';
      $$('#k-list tr').forEach((tr,i)=>{if(!i)return;const x=k[i-1];if(x.revoked)return;const td=tr.lastElementChild;td.innerHTML='<button class="btn ghost sm">Revoke</button>';
        td.firstChild.onclick=async()=>{await api('/keys/'+x.id,{method:'DELETE',headers:{'x-admin-token':$('#k-admin').value}});toast('Key revoked');this.keys()}})}
    catch(e){$('#k-list').innerHTML=`<div class="empty">${esc(e.message)}</div>`}},
  async show(){
    this.keys();const i=await api('/api-info').catch(()=>({}));
    $('#api-mode').textContent=(i.require_key?'Keys are required on /query.':'Keys are optional (set DOCMIND_REQUIRE_KEY=1 to enforce them).')+` Rate limit: ${i.rate_limit_per_min||60} requests/min per key. ${i.admin_protected?'Key management needs the admin token.':'Set DOCMIND_ADMIN_TOKEN to protect key management.'}`;
    $('#api-snip').textContent=`curl -X POST ${location.origin}/query \\\n  -H "Authorization: Bearer dm_YOUR_KEY" \\\n  -H "content-type: application/json" \\\n  -d '{"question": "How does dropout prevent overfitting?"}'\n\n# rate which answers were useful\ncurl -X POST ${location.origin}/feedback -H "content-type: application/json" \\\n  -d '{"query_id": "<from /query response>", "vote": "up"}'`}
});
