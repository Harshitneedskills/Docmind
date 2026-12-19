/* Ask / Documents / Benchmarks pages */
const EXAMPLES=["How does dropout prevent overfitting?","Which penalty selects features?","How do I handle a rare fraud class?","Why is accuracy misleading on skewed labels?","How can I detect drift after deployment?","How tall is Mount Everest?"];

App.register('ask',{
  init(){
    $('#form').onsubmit=e=>{e.preventDefault();this.ask()};
  },
  async show(){
    try{
      const d=await api('/docs-list'),mine=d.filter(x=>x.origin==='yours').length,samples=d.length-mine;
      $('#chips').innerHTML=samples>0?EXAMPLES.map(e=>`<span class="chip">${esc(e)}</span>`).join(''):'';
      $$('#chips .chip').forEach(c=>c.onclick=()=>{$('#q').value=c.textContent;this.ask()});
      $('#q').placeholder=d.length?(mine?'Ask anything about your documents…':'e.g. How does dropout prevent overfitting?'):'Add documents first (Documents page)';
      $('#banner').innerHTML=!d.length?'<div class="banner"><span>No documents indexed.</span><button class="btn sm" id="bn">Add documents</button></div>'
        :!mine?'<div class="banner"><span>You are searching the <b>sample machine-learning notes</b>. Upload your own PDFs or notes to search those instead.</span><button class="btn sm" id="bn">Upload documents</button></div>':'';
      const bn=$('#bn');if(bn)bn.onclick=()=>App.go('docs');
    }catch(e){}
    App.stats();
  },
  async ask(){
    const q=$('#q').value.trim();if(q.length<3)return toast('Type a longer question');
    const btn=$('#go');btn.disabled=true;btn.innerHTML='<span class="spin"></span>Searching';
    $('#result').innerHTML='<div class="card answer"><div class="skel" style="width:30%"></div><div class="skel"></div><div class="skel" style="width:75%"></div></div>';
    try{const r=await post('/query',{question:q,k:5,mode:$('#mode').value});this.render(r,q);App.stats()}
    catch(err){$('#result').innerHTML=`<div class="card answer abstain"><h3>Error</h3><div class="text">${esc(err.message)}</div></div>`}
    btn.disabled=false;btn.textContent='Search';
  },
  render(r,q){
    const top=Math.max(...r.retrieved.map(h=>h.score),1e-9);
    const ans=esc(r.answer).replace(/\[(\d+)\]/g,'<span class="cite" data-n="$1">$1</span>');
    const tags=r.abstained?`<span class="tag warn">abstained · support ${r.support}</span>`
      :`<span class="tag ok">grounded · support ${r.support}</span><span class="tag">${esc(r.generator)}</span>`;
    const srcs=(r.sources||[]).map(s=>`<span class="src"><b>[${s.n}]</b>${esc(s.title)}</span>`).join('');
    $('#result').innerHTML=`<div class="card answer ${r.abstained?'abstain':''}"><h3>${r.abstained?'No supported answer':'Answer'} ${tags}<span class="tag">${r.latency_ms} ms</span></h3>
      <div class="text">${ans}</div>${srcs?`<div class="srcs">${srcs}</div>`:''}
      <div class="fb" id="fb"><span class="sub">Was this helpful?</span><button class="btn ghost sm" data-v="up">👍</button><button class="btn ghost sm" data-v="down">👎</button></div></div>
      <h2 class="sec"><span>Retrieved passages</span><span>${esc($('#mode').selectedOptions[0].text)}</span></h2>`+
      r.retrieved.map((h,i)=>`<div class="hit" id="hit-${i+1}"><div class="hit-top"><span class="rank">${i+1}</span><span class="hit-title">${esc(h.title)}</span><span class="cid">${esc(h.chunk_id)}</span>
        <div class="bar" title="score ${h.score}"><i style="width:${Math.max(4,h.score/top*100)}%"></i></div></div><p>${highlight(h.text,q)}</p></div>`).join('');
    $$('#fb button').forEach(b=>b.onclick=async()=>{let comment='';if(b.dataset.v==='down')comment=prompt('What was wrong? (optional)')||'';
      try{await post('/feedback',{query_id:r.query_id,vote:b.dataset.v,comment});$('#fb').innerHTML='<span class="sub">Thanks, feedback saved.</span>'}catch(e){toast(e.message)}});
    $$('.cite').forEach(c=>c.onclick=()=>{const el=$('#hit-'+c.dataset.n);if(!el)return;el.scrollIntoView({behavior:'smooth',block:'center'});el.classList.add('flash');setTimeout(()=>el.classList.remove('flash'),1400)});
  }
});

App.register('docs',{
  init(){
    dropzone($('#drop').parentElement,fs=>this.upload(fs),{accept:'.pdf,.txt,.md,.markdown',multiple:true,label:'Drop your files here'});
    $('#ingest').onclick=async()=>{
      const title=$('#d-title').value.trim(),text=$('#d-text').value.trim();
      const doc_id=(title.toLowerCase().replace(/[^\w-]+/g,'-').replace(/^-+|-+$/g,'')||'note').slice(0,64);
      try{const r=await post('/ingest',{doc_id,title,text});toast(`Indexed “${title}” (${r.chunks_added} chunks)`);$('#d-title').value='';$('#d-text').value='';this.show()}
      catch(e){toast('Need a title and at least a couple of sentences')}};
    $('#restore').onclick=async()=>{await api('/reset?mode=samples',{method:'POST'});toast('Sample notes added back');this.show()};
    $('#clear').onclick=async()=>{if(!confirm('Remove all documents from the index?'))return;await api('/reset?mode=empty',{method:'POST'});toast('Index emptied');this.show()};
  },
  async upload(files){
    if(!files.length)return;const fd=new FormData();[...files].forEach(f=>fd.append('files',f));toast('Indexing '+files.length+' file(s)…');
    try{const r=await api('/upload',{method:'POST',body:fd});const ok=r.results.filter(x=>x.ok).length,bad=r.results.filter(x=>!x.ok);
      toast(ok?`Indexed ${ok} file(s)`+(bad.length?` · ${bad.length} failed (${bad[0].file}: ${bad[0].error})`:''):`Failed: ${bad[0].file}: ${bad[0].error}`)}
    catch(e){toast('Upload failed: '+e.message)}this.show()},
  async show(){
    try{const d=await api('/docs-list');$('#kb-count').textContent=d.length+' doc'+(d.length===1?'':'s');
      $('#docs').innerHTML=d.length?d.map(x=>`<div class="doc-row"><span class="nm" title="${esc(x.title)}">${esc(x.title)}</span><span class="badge ${x.origin}">${x.origin}</span><span>${x.words.toLocaleString()} words</span><button class="x" data-id="${esc(x.doc_id)}" title="Remove">✕</button></div>`).join(''):'<div class="empty">Nothing indexed yet.</div>';
      $$('#docs .x').forEach(b=>b.onclick=async()=>{await api('/docs/'+encodeURIComponent(b.dataset.id),{method:'DELETE'});toast('Removed');this.show()})}catch(e){}
    App.stats()}
});

App.register('bench',{
  loaded:false,
  async show(){
    if(this.loaded)return;
    try{const r=await api('/eval');this.loaded=true;const a=r.abstention,best=r.retrieval.hybrid_rerank;
      $('#kpis').innerHTML=[[r.n_docs,'documents'],[r.n_chunks,'chunks'],[(best['recall@5']*100).toFixed(0)+'%','recall@5 (standard)'],[best.mrr.toFixed(3),'MRR (standard)'],
        [(a.abstain_precision*100).toFixed(0)+'%','abstention precision'],[(a.answerable_kept*100).toFixed(0)+'%','answerable kept']].map(([v,l])=>`<div class="kpi"><b>${v}</b><span>${l}</span></div>`).join('');
      const cols=['recall@1','recall@3','recall@5','mrr','ndcg@5'];
      const tbl=data=>{const best={};cols.forEach(c=>best[c]=Math.max(...Object.values(data).map(m=>m[c])));
        return `<tr><th>Retriever</th>${cols.map(c=>`<th>${c}</th>`).join('')}</tr>`+Object.entries(data).map(([k,m])=>`<tr><td>${k}</td>${cols.map(c=>`<td class="${m[c]===best[c]?'best':''}">${m[c].toFixed(3)}</td>`).join('')}</tr>`).join('')};
      $('#t1').innerHTML=tbl(r.retrieval);$('#t2').innerHTML=tbl(r.retrieval_hard)}
    catch(e){$('#kpis').innerHTML=`<div class="empty">${esc(e.message)}</div>`}}
});
