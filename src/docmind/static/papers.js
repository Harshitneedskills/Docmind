/* Paper Navigator */
const PP={state:null,topics:null,map:null,sel:null,mapCtl:null};

App.register('papers',{
  init(){
    subtabs($('#pg-papers'),t=>{if(t==='map')this.drawMap();if(t==='trends')this.drawTrends()});
    $('#pp-fetch').onclick=async()=>{
      try{const r=await post('/papers/load',{category:$('#pp-cat').value.trim(),months:+$('#pp-months').value,per_month:+$('#pp-per').value});this.watch(r.job)}catch(e){toast(e.message)}};
    $('#pp-file').onchange=async e=>{const fd=new FormData();fd.append('file',e.target.files[0]);
      try{const r=await api('/papers/upload',{method:'POST',body:fd});this.watch(r.job)}catch(err){toast(err.message)}};
    $('#pp-replace').onclick=()=>{$('#pp-main').style.display='none';$('#pp-actions').style.display='none';$('#pp-empty').style.display='block'};
    $('#pp-clear').onclick=async()=>{if(!confirm('Remove the loaded papers?'))return;await api('/papers',{method:'DELETE'});PP.topics=null;PP.map=null;this.show()};
    $('#pp-go').onclick=()=>this.search();$('#pp-q').onkeydown=e=>{if(e.key==='Enter')this.search()};
    $('#rv-go').onclick=()=>this.review();$('#rv-q').onkeydown=e=>{if(e.key==='Enter')this.review()};
  },
  async show(){
    const s=await api('/papers/state');PP.state=s;
    if(s.job&&s.job.status==='running'){this.watch(s.job.id,true);return}
    if(s.ready){await this.ready(s)}else{$('#pp-empty').style.display='block';$('#pp-main').style.display='none';$('#pp-actions').style.display='none';
      if(s.count&&!s.ready){$('#pp-job').style.display='block';progressUI($('#pp-job'))(.9,'analysing saved papers…');setTimeout(()=>this.show(),2000)}else $('#pp-job').style.display='none'}
  },
  async watch(jid,resume){
    $('#pp-empty').style.display='none';$('#pp-main').style.display='none';$('#pp-job').style.display='block';
    const p=progressUI($('#pp-job'));
    try{await runJob(jid,p);$('#pp-job').style.display='none';PP.topics=null;PP.map=null;await this.show();toast('Papers ready')}
    catch(e){$('#pp-job').innerHTML=`<div class="err">Failed: ${esc(e.message)}</div><div class="mt"><button class="btn ghost sm" id="pp-back">Back</button></div>`;$('#pp-back').onclick=()=>this.show();}
  },
  async ready(s){
    $('#pp-empty').style.display='none';$('#pp-job').style.display='none';$('#pp-main').style.display='block';$('#pp-actions').style.display='flex';
    $('#pp-count').textContent=`${s.count.toLocaleString()} papers · ${s.span[0]||'?'} → ${s.span[1]||'?'}`;
    PP.topics=await api('/papers/topics');
    $('#pp-topic').innerHTML='<option value="">All topics</option>'+PP.topics.clusters.map(c=>`<option value="${c.id}">${esc(c.label)}</option>`).join('');
    const years=[...new Set(PP.topics.months.map(m=>m.slice(0,4)))];$('#pp-year').innerHTML='<option value="">Any year</option>'+years.map(y=>`<option>${y}</option>`).join('');
  },
  async search(){
    const q=$('#pp-q').value.trim();if(q.length<2)return;
    const params=new URLSearchParams({q,k:12});if($('#pp-topic').value)params.set('cluster',$('#pp-topic').value);if($('#pp-year').value)params.set('year',$('#pp-year').value);
    try{const r=await api('/papers/search?'+params);$('#pp-results').innerHTML=r.results.length?r.results.map(p=>this.card(p,q)).join(''):'<div class="empty">No matching papers.</div>';
      $$('#pp-results [data-sim]').forEach(b=>b.onclick=async()=>{const box=$('#sim-'+CSS.escape(b.dataset.sim.replace(/[.\/]/g,'_')));if(box.dataset.on){box.innerHTML='';box.dataset.on='';return}
        const s=await api('/papers/similar/'+encodeURIComponent(b.dataset.sim));box.dataset.on=1;box.innerHTML='<div class="sub" style="margin-top:8px">Similar papers</div>'+s.results.map(x=>this.card(x,'',true)).join('')})}
    catch(e){toast(e.message)}
  },
  card(p,q,mini){
    const sent=p.abstract.split(/(?<=[.!?])\s+/).slice(0,mini?1:2).join(' ');
    return `<div class="paper"><h4>${p.url?`<a href="${esc(p.url)}" target="_blank" rel="noopener">${esc(p.title)}</a>`:esc(p.title)}</h4>
      <div class="meta">${p.topic?`<span class="tagc">${Charts.swatch(p.cluster,11)}${esc(p.topic)}</span>`:''}<span>${esc(p.published)}</span><span>${esc((p.authors||[]).slice(0,3).join(', '))}${(p.authors||[]).length>3?' et al.':''}</span>${p.score!=null?`<span>score ${p.score}</span>`:''}
      ${mini?'':`<button class="link" data-sim="${esc(p.id)}">similar papers</button>`}</div>
      <p>${q?highlight(sent,q):esc(sent)}</p><div id="sim-${esc(p.id.replace(/[.\/]/g,'_'))}"></div></div>`},
  async drawMap(){
    if(!PP.map){PP.map=(await api('/papers/map')).points}
    PP.sel=null;
    PP.mapCtl=Charts.topicMap($('#mapbox'),PP.map,PP.topics.clusters,PP);
    $('#map-legend').innerHTML=PP.topics.clusters.map(c=>`<div class="cl" data-c="${c.id}"><span class="sw">${Charts.swatch(c.id,13)}</span><div><b>${esc(c.label)}</b><small>${c.size} papers</small><small class="ex" style="display:none">${c.examples.map(esc).join('<br>')}</small></div></div>`).join('');
    $$('#map-legend .cl').forEach(el=>el.onclick=()=>{const id=+el.dataset.c;PP.sel=PP.sel===id?null:id;
      $$('#map-legend .cl').forEach(x=>{const on=+x.dataset.c===PP.sel;x.classList.toggle('on',on);$('.ex',x).style.display=on?'block':'none'});PP.mapCtl.redraw()});
  },
  drawTrends(){
    const t=PP.topics,order=[...t.clusters].sort((a,b)=>b.size-a.size),top=order.slice(0,6);
    $('#tr-chart').innerHTML=Charts.line(t.months,top.map(c=>({name:c.label,values:c.monthly,cid:c.id})));
    const rows=[...t.clusters].sort((a,b)=>b.growth-a.growth);
    $('#tr-table').innerHTML=`<tr><th>Topic</th><th>Papers</th><th>Share early</th><th>Share late</th><th>Growth</th></tr>`+rows.map(c=>
      `<tr><td><span class="tagc">${Charts.swatch(c.id,11)}${esc(c.label)}</span></td><td class="num">${c.size}</td><td class="num">${fmt.pct(c.share_early)}</td><td class="num">${fmt.pct(c.share_late)}</td>
       <td class="${c.growth>1.2?'up':c.growth<.8?'down':''}">${c.growth>1.2?'▲':c.growth<.8?'▼':'•'} ${c.growth.toFixed(2)}×</td></tr>`).join('');
  },
  async review(){
    const q=$('#rv-q').value.trim();if(q.length<5)return toast('Ask a fuller question');
    const btn=$('#rv-go');btn.disabled=true;btn.innerHTML='<span class="spin"></span>Writing';
    try{const r=await post('/papers/review',{question:q,k:8});
      const ans=esc(r.answer).replace(/\n/g,'<br>').replace(/\[(\d+)\]/g,'<span class="cite" data-n="$1">$1</span>');
      $('#rv-out').innerHTML=`<div class="card answer"><h3>Literature review <span class="tag ${r.generator==='llm'?'ok':'warn'}">${r.generator}</span></h3><div class="text">${ans}</div>
        ${r.generator==='extractive'?'<p class="sub">Extractive mode: key sentences from the top papers. Set ANTHROPIC_API_KEY for a written, synthesised review.</p>':''}</div>
        <h2 class="sec"><span>Cited papers</span></h2>`+r.papers.map(p=>`<div id="rp-${p.n}">${this.card({...p,n:p.n},q).replace('<h4>',`<h4><span class="cite">${p.n}</span> `)}</div>`).join('');
      $$('#rv-out .cite[data-n]').forEach(c=>c.onclick=()=>{const el=$('#rp-'+c.dataset.n);el&&el.scrollIntoView({behavior:'smooth',block:'center'})})}
    catch(e){toast(e.message)}
    btn.disabled=false;btn.textContent='Write review'}
});
