/* AutoML Studio */
const ML={run:null};
App.register('automl',{
  init(){
    Dataset.mount($('#ml-pick'));Dataset.on(d=>this.loaded(d));
    $('#ml-change').onclick=()=>{$('#ml-main').style.display='none';$('#ml-actions').style.display='none';$('#ml-pick').style.display='block'};
    $('#ml-run').onclick=()=>this.train();
    $('#ml-target').onchange=()=>this.hint();
  },
  show(){if(Dataset.cur)this.loaded(Dataset.cur,true)},
  loaded(d,again){
    const first=!(ML.dsid===d.id);ML.dsid=d.id;
    $('#ml-pick').style.display='none';$('#ml-main').style.display='block';$('#ml-actions').style.display='flex';
    $('#ml-name').textContent=`${d.name} · ${d.rows.toLocaleString()} rows × ${d.columns} cols`;
    if(first){$('#ml-target').innerHTML=d.cols.filter(c=>c.kind!=='id'&&c.kind!=='text').map(c=>`<option value="${esc(c.name)}">${esc(c.name)}</option>`).join('');
      const guess={titanic:'survived',tips:'tip',penguins:'species',diamonds:'price'}[d.name.replace('.csv','')];if(guess)$('#ml-target').value=guess;
      $('#ml-out').innerHTML='';$('#ml-prog').innerHTML=''}
    this.hint()},
  hint(){const d=Dataset.cur,c=d.cols.find(x=>x.name===$('#ml-target').value);if(!c)return;
    const cls=c.kind==='categorical'||c.kind==='boolean'||(c.kind==='numeric'&&c.unique<=10);
    $('#ml-hint').textContent=`Detected task: ${cls?'classification':'regression'}${c.missing?` · ${c.missing} rows with no target are dropped`:''}`},
  async train(){
    const btn=$('#ml-run');btn.disabled=true;$('#ml-out').innerHTML='';const p=progressUI($('#ml-prog'));
    try{const r=await post(`/automl/${Dataset.cur.id}/run`,{target:$('#ml-target').value});ML.run=r.run_id;
      const res=await runJob(r.job,p);$('#ml-prog').innerHTML='';this.render(res)}
    catch(e){$('#ml-prog').innerHTML=`<div class="card err mt">${esc(e.message)}</div>`}
    btn.disabled=false},
  render(r){
    const cls=r.task==='classification',T=r.test,best=r.leaderboard.find(x=>x.model===r.best);
    const kp=cls?[[fmt.pct(T.accuracy),`accuracy (baseline ${fmt.pct(T.baseline_accuracy,0)})`],[fmt.n(T.f1_macro),'macro-F1'],[fmt.n(T.roc_auc),'ROC-AUC']]
      :[[fmt.n(T.r2),'R² on held-out rows'],[fmt.n(T.rmse,2),`RMSE (baseline ${fmt.n(T.baseline_rmse,2)})`],[fmt.n(T.mae,2),'MAE']];
    const warn=[...r.dropped.filter(d=>/leakage/.test(d.reason)).map(d=>`<b>${esc(d.column)}</b> was removed: ${esc(d.reason)}. Keeping it would have inflated every score.`),...r.notes.map(esc)];
    $('#ml-out').innerHTML=`
    <div class="card mt answer"><h3>Winner <span class="tag ok">${esc(r.best)}</span><span class="tag">${r.task}</span><span class="tag">${r.train_seconds}s</span></h3>
      <div class="sub">Trained on ${fmt.int(r.n_train)} rows, tested on ${fmt.int(r.n_test)} rows it never saw. ${r.features.length} features used.</div>
      <div class="kpis mt" style="margin-bottom:0">${kp.map(([v,l])=>`<div class="kpi"><b>${v}</b><span>${l}</span></div>`).join('')}</div></div>
    ${warn.length?`<div class="card mt">${warn.map(w=>`<div class="flag"><b class="warn">⚠</b><span>${w}</span></div>`).join('')}</div>`:''}
    <div class="grid-auto mt">
      <div class="card"><h3 class="t">Model leaderboard (5-fold CV, ${cls?'macro-F1':'R²'})</h3>
        ${Charts.bar(r.leaderboard.map(x=>x.model),r.leaderboard.map(x=>x[r.primary]),{errs:r.leaderboard.map(x=>x[r.primary+'_std']),fmt:v=>v.toFixed(3),styles:r.leaderboard.map(x=>x.model===r.best?'solid':'mid')})}
        <div class="scroll mt">${table(['Model',...(cls?['accuracy','macro-F1','ROC-AUC']:['R²','RMSE','MAE']),'fit s'],r.leaderboard.map(x=>[x.model,...(cls?[x.accuracy,x.f1_macro,x.roc_auc]:[x.r2,x.rmse,x.mae]),x.fit_s]),{num:[1,2,3,4]})}</div></div>
      <div class="card"><h3 class="t">What drives the predictions (permutation importance)</h3>
        ${Charts.bar(r.importance.map(x=>x.feature),r.importance.map(x=>x.mean),{errs:r.importance.map(x=>x.std),fmt:v=>v.toFixed(3)})}
        <p class="sub">Drop in held-out ${cls?'macro-F1':'R²'} when that column is shuffled. Near zero = the model ignores it.</p></div></div>
    <div class="grid-auto mt">
      ${cls?`<div class="card"><h3 class="t">Confusion matrix (held-out)</h3>${Charts.heat(T.classes,T.confusion)}</div>
        <div class="card"><h3 class="t">Per class</h3><div class="scroll">${table(['Class','Precision','Recall','F1','Rows'],T.per_class.map(c=>[c.class,c.precision,c.recall,c.f1,c.support]),{num:[1,2,3,4]})}</div></div>`
      :`<div class="card"><h3 class="t">Predicted vs actual (held-out sample)</h3>${Charts.scatter(r.scatter,{xlabel:'actual',ylabel:'predicted',diag:true})}</div>`}
      <div class="card"><h3 class="t">Try the model</h3><div class="row" style="margin-bottom:10px"><button class="btn ghost sm" id="ml-ex">Fill from a real row</button><button class="btn sm" id="ml-pred">Predict</button></div>
        <div class="formgrid" id="ml-form">${r.schema.map(s=>`<div><label>${esc(s.name)}</label>${s.type==='cat'?`<select class="f" data-f="${esc(s.name)}">${s.options.map(o=>`<option ${o===s.default?'selected':''}>${esc(o)}</option>`).join('')}</select>`
          :`<input class="f" data-f="${esc(s.name)}" type="${s.type==='date'?'date':'number'}" step="any" value="${esc(s.default)}">`}</div>`).join('')}</div>
        <div id="ml-res" class="mt"></div><p class="sub">Model saved to <code>data/store/models/${esc(r.run_id)}.joblib</code></p></div></div>`;
    let exi=0;
    $('#ml-ex').onclick=()=>{const ex=r.examples[exi++%r.examples.length];$$('#ml-form [data-f]').forEach(el=>{const v=ex[el.dataset.f];if(v!=null)el.value=v;else if(el.tagName==='INPUT')el.value=''})};
    $('#ml-pred').onclick=async()=>{const row={};$$('#ml-form [data-f]').forEach(el=>row[el.dataset.f]=el.value);
      try{const o=await post(`/automl/${r.run_id}/predict`,row);
        $('#ml-res').innerHTML=`<div class="big">${esc(o.prediction)}</div>${o.probabilities?Charts.bar(o.probabilities.map(p=>p.class),o.probabilities.map(p=>p.p),{fmt:v=>(v*100).toFixed(1)+'%'}):''}`}
      catch(e){$('#ml-res').innerHTML=`<div class="err">${esc(e.message)}</div>`}}}
});
