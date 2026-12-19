/* RAG Lab */
App.register('lab',{
  init(){$('#lab-run').onclick=()=>this.run()},
  show(){},
  async run(){
    const btn=$('#lab-run');btn.disabled=true;$('#lab-out').innerHTML='';const p=progressUI($('#lab-prog'));
    try{const r=await post('/lab/run',{target:$('#lab-target').value,n_questions:+$('#lab-n').value});
      const res=await runJob(r.job,p);$('#lab-prog').innerHTML='';this.render(res)}
    catch(e){$('#lab-prog').innerHTML=`<div class="card err">${esc(e.message)}</div>`}
    btn.disabled=false},
  render(r){
    const b=r.baseline.val,t=r.best.val,d=r.delta_mrr,pp=x=>x.toFixed(3),ci=r.ci95;
    const P=r.best.params;
    const tallyTotal=Object.values(r.failure_tally).reduce((a,c)=>a+c,0)||1;
    $('#lab-out').innerHTML=(r.weak_eval?`<div class="card mt"><div class="flag"><b class="warn">⚠</b><span>These auto-generated questions rarely find their source document (baseline recall@5 under 30%): the corpus is too homogeneous or too large for keyword-style questions to single out one passage. Treat every number below as unreliable.</span></div></div>`:'')+`
    <div class="kpis mt">
      <div class="kpi"><b>${pp(b.mrr)}</b><span>baseline MRR (held-out)</span></div>
      <div class="kpi"><b class="${r.verdict==='better'?'good':r.verdict==='worse'?'bad':''}">${pp(t.mrr)}</b><span>tuned MRR (held-out) ${d>=0?'+':''}${pp(d)}, 95% CI [${pp(ci[0])}, ${pp(ci[1])}]</span></div>
      <div class="kpi"><b>${fmt.pct(t['recall@1'],0)}</b><span>recall@1 tuned (was ${fmt.pct(b['recall@1'],0)})</span></div>
      <div class="kpi"><b>${r.n_val}</b><span>held-out questions (${r.n_train} used to tune)</span></div>
      <div class="kpi"><b>${r.configs_tried}</b><span>configurations searched</span></div></div>
    <div class="grid-auto">
      <div class="card"><h3 class="t">Best configuration</h3>${table(['Parameter','Default','Tuned'],[
        ['BM25 k1',r.baseline.params.k1,P.k1],['BM25 b',r.baseline.params.b,P.b],['Semantic weight in fusion',r.baseline.params.w_dense,P.w_dense],
        ['Rerank weights (coverage / bigram / fused)',r.baseline.params.rerank.join(' / '),P.rerank.join(' / ')]])}
        <p class="sub">${r.verdict==='better'?'Tuning gave a statistically reliable improvement on held-out questions (the 95% interval excludes zero).':r.verdict==='worse'?'Tuning did not generalise: the defaults are reliably better on held-out questions.':'No statistically reliable difference on these held-out questions: the interval includes zero, so any gain may be noise. Try more questions.'}
        ${r.held_out?'':' (Too few questions for a held-out split: numbers are optimistic.)'}</p></div>
      <div class="card"><h3 class="t">Which retriever wins? (default settings, held-out)</h3>${table(['Retriever','MRR','recall@1','recall@5'],
        Object.entries(r.ablation).map(([k,m])=>[k,m.mrr,m['recall@1'],m['recall@5']]),{num:[1,2,3]})}</div></div>
    <div class="card mt"><h3 class="t">Top configurations: train vs held-out MRR</h3>${table(['k1','b','semantic w','rerank','train MRR','held-out MRR'],
      r.leaderboard.map(x=>[x.k1,x.b,x.w_dense,x.rerank.join('/'),x.train.mrr,x.val?x.val.mrr:null]),{num:[4,5]})}
      <p class="sub">A big gap between the train and held-out columns means the search is overfitting to the training questions.</p></div>
    <div class="card mt"><h3 class="t">Failure analysis (${r.failures.length} of the held-out questions ranked the right document below 3rd)</h3>
      ${Object.keys(r.failure_tally).length?Charts.bar(Object.keys(r.failure_tally),Object.values(r.failure_tally),{fmt:v=>v+' ('+Math.round(v/tallyTotal*100)+'%)'}):'<div class="empty">No failures: every held-out question found its document in the top 3. The questions may be too easy; try a larger corpus.</div>'}
      ${r.failures.length?`<div class="scroll mt">${table(['Question','Should find','Rank','Got instead','Why'],r.failures.map(f=>[f.q,f.gold,f.rank||'>10',f.got.join(' | '),f.why]))}</div>`:''}</div>
    <p class="note">Questions were generated ${r.generator==='llm'?'by an LLM (natural paraphrases)':'automatically from mid-frequency keywords of random passages (no LLM key): a lexical proxy that favours keyword search, so semantic retrieval looks weaker than it would on human questions'}.
    Example: <i>${esc((r.examples[0]||{}).q||'')}</i></p>`}
});
