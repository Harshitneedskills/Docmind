/* Dependency-free charts in strict black & white. Categories are told apart by SHAPE and FILL STYLE
   (solid / translucent / outline) and lines by DASH, never by colour. */
const _e=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const SHAPES=['M5 .8a4.2 4.2 0 1 0 .01 0z','M1 1h8v8H1z','M5 .8 9.4 9H.6z','M5 .4 9.6 5 5 9.6.4 5z','M2.7 1h4.6L9.6 5 7.3 9H2.7L.4 5z','M5 .5 9.5 3.9 7.8 9.3H2.2L.5 3.9z'];
const DASHES=['','7 4','2.5 3.2'];
const variantOf=c=>Math.floor(c/6)%3;
const lineDash=c=>DASHES[c%3];
function markStyle(c){const v=variantOf(c);return v===0?'fill:var(--ink)':v===1?'fill:var(--ink);fill-opacity:.4;stroke:var(--ink);stroke-width:.9':'fill:none;stroke:var(--ink);stroke-width:1.4'}
function ticks(lo,hi,n=5){if(hi===lo){hi=lo+1}const raw=(hi-lo)/n,p=Math.pow(10,Math.floor(Math.log10(raw))),f=raw/p,step=(f<1.5?1:f<3?2:f<7?5:10)*p;const out=[];for(let v=Math.ceil(lo/step)*step;v<=hi+1e-9;v+=step)out.push(+v.toFixed(10));return out}
function nf(v){const a=Math.abs(v);return a>=1e6?(v/1e6).toFixed(1)+'M':a>=1e4?(v/1e3).toFixed(0)+'k':a>=100?v.toFixed(0):a>=1?v.toFixed(2).replace(/\.?0+$/,''):v.toFixed(3).replace(/\.?0+$/,'')||'0'}
let _clip=0;
const Charts={
  swatch(c,s=12){const v=variantOf(c);return `<svg class="sw" width="${s}" height="${s}" viewBox="0 0 10 10" aria-hidden="true"><path ${v<2?'data-fill="solid"':''} d="${SHAPES[c%6]}" style="${markStyle(c)}"/></svg>`},
  lineSwatch(c){return `<svg class="sw" width="30" height="12" viewBox="0 0 30 12" aria-hidden="true"><line x1="1" x2="29" y1="6" y2="6" stroke="var(--ink)" stroke-width="2" stroke-dasharray="${lineDash(c)}"/><g transform="translate(10 1) scale(1)"><path d="${SHAPES[c%6]}" style="${markStyle(c)}"/></g></svg>`},
  bar(labels,values,o={}){ // horizontal bars; o.styles: 'solid'|'mid'|'stripe' per bar
    const mx=Math.max(...values.map(v=>Math.abs(v||0)),1e-9),fmt=o.fmt||nf;
    return `<div class="hbar">`+labels.map((l,i)=>`<div class="l" title="${_e(l)}">${_e(l)}</div><div class="tr"><i class="${(o.styles&&o.styles[i])||''}" style="--d:${i};width:${Math.max(1.5,Math.abs(values[i]||0)/mx*100)}%"></i></div><div class="v">${values[i]==null?'–':fmt(values[i])}${o.errs?` ±${fmt(o.errs[i])}`:''}</div>`).join('')+`</div>`},
  hist(edges,counts,W=520,H=170){
    const m={l:34,r:8,t:8,b:22},w=W-m.l-m.r,h=H-m.t-m.b,mx=Math.max(...counts,1),bw=w/counts.length;
    return `<svg class="ch" viewBox="0 0 ${W} ${H}">`+ticks(0,mx,3).map(v=>`<line class="grid" x1="${m.l}" x2="${W-m.r}" y1="${m.t+h-v/mx*h}" y2="${m.t+h-v/mx*h}"/><text x="${m.l-5}" y="${m.t+h-v/mx*h+4}" text-anchor="end">${nf(v)}</text>`).join('')+
      counts.map((c,i)=>`<rect class="hb ink" style="--d:${i}" x="${m.l+i*bw+1}" y="${m.t+h-c/mx*h}" width="${Math.max(1,bw-2)}" height="${c/mx*h}" rx="2"><title>${nf(edges[i])} – ${nf(edges[i+1])}: ${c}</title></rect>`).join('')+
      `<text x="${m.l}" y="${H-5}">${nf(edges[0])}</text><text x="${W-m.r}" y="${H-5}" text-anchor="end">${nf(edges[edges.length-1])}</text></svg>`},
  line(labels,series,o={}){ // series:[{name,values,cid?}]; style follows cid (or index): dash + marker shape
    const W=o.W||640,H=o.H||240,m={l:40,r:12,t:12,b:28},w=W-m.l-m.r,h=H-m.t-m.b,id='clip'+(++_clip);
    const all=series.flatMap(s=>s.values.filter(v=>v!=null)),lo=o.zero===false?Math.min(...all):0,hi=Math.max(...all,1e-9);
    const X=i=>m.l+(labels.length<2?w/2:i/(labels.length-1)*w),Y=v=>m.t+h-(v-lo)/((hi-lo)||1)*h,step=Math.ceil(labels.length/8),fm=o.fmt||nf;
    let s=`<svg class="ch" viewBox="0 0 ${W} ${H}"><defs><clipPath id="${id}"><rect x="0" y="0" height="${H}" width="0"><animate attributeName="width" from="0" to="${W}" dur="1.3s" begin="0s" fill="freeze" calcMode="spline" keySplines=".2 .8 .2 1" keyTimes="0;1"/></rect></clipPath></defs>`+
      ticks(lo,hi,4).map(v=>`<line class="grid" x1="${m.l}" x2="${W-m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${m.l-5}" y="${Y(v)+4}" text-anchor="end">${fm(v)}</text>`).join('');
    labels.forEach((l,i)=>{if(i%step===0)s+=`<text x="${X(i)}" y="${H-8}" text-anchor="middle">${_e(l)}</text>`});
    s+=`<g clip-path="url(#${id})">`;
    series.forEach((se,k)=>{const c=se.cid??k,pts=se.values.map((v,i)=>v==null?null:[X(i),Y(v)]).filter(Boolean);
      s+=`<polyline fill="none" stroke="var(--ink)" stroke-width="1.8" stroke-linejoin="round" stroke-dasharray="${lineDash(c)}" points="${pts.map(p=>p.join(',')).join(' ')}"/>`});
    s+='</g>';
    series.forEach((se,k)=>{const c=se.cid??k;se.values.forEach((v,i)=>{if(v==null)return;
      s+=`<g class="mk" style="--d:${i}" transform="translate(${X(i)-3} ${Y(v)-3}) scale(.6)"><path d="${SHAPES[c%6]}" style="${markStyle(c)}"/><title>${_e(se.name||'')} ${_e(labels[i])}: ${fm(v)}</title></g>`})});
    s+='</svg>';
    if(series.length>1||series[0].name)s+=`<div class="legend">`+series.map((se,k)=>`<span>${Charts.lineSwatch(se.cid??k)}${_e(se.name||'')}</span>`).join('')+`</div>`;
    return s},
  scatter(points,o={}){
    const W=o.W||520,H=o.H||300,m={l:46,r:10,t:10,b:36},w=W-m.l-m.r,h=H-m.t-m.b,xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
    let x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
    if(o.diag){x0=y0=Math.min(x0,y0);x1=y1=Math.max(x1,y1)}
    const X=v=>m.l+(v-x0)/((x1-x0)||1)*w,Y=v=>m.t+h-(v-y0)/((y1-y0)||1)*h;
    let s=`<svg class="ch" viewBox="0 0 ${W} ${H}">`+ticks(y0,y1,4).map(v=>`<line class="grid" x1="${m.l}" x2="${W-m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${m.l-5}" y="${Y(v)+4}" text-anchor="end">${nf(v)}</text>`).join('')+ticks(x0,x1,5).map(v=>`<text x="${X(v)}" y="${H-18}" text-anchor="middle">${nf(v)}</text>`).join('');
    if(o.diag)s+=`<line x1="${X(x0)}" y1="${Y(y0)}" x2="${X(x1)}" y2="${Y(y1)}" stroke="var(--ink)" stroke-dasharray="5 5" opacity=".55"/>`;
    s+=points.map((p,i)=>`<circle class="dot" style="--d:${Math.min(i,400)}" cx="${X(p[0])}" cy="${Y(p[1])}" r="3" fill="var(--ink)" fill-opacity=".5" stroke="var(--ink)" stroke-width=".6"/>`).join('');
    return s+`<text x="${m.l+w/2}" y="${H-3}" text-anchor="middle">${_e(o.xlabel||'')}</text><text transform="translate(11 ${m.t+h/2}) rotate(-90)" text-anchor="middle">${_e(o.ylabel||'')}</text></svg>`},
  auto(c){if(!c)return '';
    if(c.type==='bar')return Charts.bar(c.labels,c.values);if(c.type==='hist')return Charts.hist(c.edges,c.counts);
    if(c.type==='line')return Charts.line(c.labels,[{name:'',values:c.values}],{zero:false});if(c.type==='scatter')return Charts.scatter(c.points,c);return ''},
  heat(classes,m){ // diagonal (correct) = solid ink; off-diagonal (errors) = hatched
    const mx=Math.max(...m.flat(),1);
    return `<div class="scroll"><table class="matrix"><tr><th>actual ↓ / predicted →</th>${classes.map(c=>`<th>${_e(c)}</th>`).join('')}</tr>`+
      m.map((r,i)=>`<tr><th>${_e(classes[i])}</th>`+r.map((v,j)=>{const a=Math.round(v/mx*100);
        const bg=i===j?`color-mix(in srgb,var(--ink) ${a}%,transparent)`:`repeating-linear-gradient(135deg,color-mix(in srgb,var(--ink) ${Math.round(a*.6)}%,transparent) 0 3px,transparent 3px 7px)`;
        return `<td style="background:${bg};${i===j&&a>55?'color:var(--inv);font-weight:700':''}">${v}</td>`}).join('')+`</tr>`).join('')+`</table></div><p class="sub">Solid = correct predictions, hatched = mistakes.</p>`},
  topicMap(host,points,clusters,state){
    const W=1000,H=700,tt=document.getElementById('tt');let vb=[0,0,W,H],first=true;
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox',vb.join(' '));
    const draw=()=>{svg.innerHTML=points.map((p,i)=>{const on=state.sel==null||state.sel===p.c,sc=on?1.15:.7,x=30+p.x*(W-60)-5*sc,y=30+p.y*(H-60)-5*sc;
      return `<path class="pt ${first?'':'still'}" data-i="${i}" d="${SHAPES[p.c%6]}" transform="translate(${x.toFixed(1)} ${y.toFixed(1)}) scale(${sc})" style="${markStyle(p.c)};opacity:${on?.9:.1};--d:${first?(p.c*70+(i%40)*9)+'ms':'0s'}"/>`}).join('');first=false};
    draw();host.innerHTML='';host.appendChild(svg);
    svg.addEventListener('mousemove',e=>{const t=e.target;if(t.dataset&&t.dataset.i!==undefined){const p=points[+t.dataset.i];tt.style.display='block';tt.style.left=e.clientX+14+'px';tt.style.top=e.clientY+14+'px';tt.textContent=p.t+' · '+clusters[p.c].label}else tt.style.display='none'});
    svg.addEventListener('mouseleave',()=>tt.style.display='none');
    svg.addEventListener('wheel',e=>{e.preventDefault();const r=svg.getBoundingClientRect(),k=e.deltaY<0?.85:1.18,px=vb[0]+(e.clientX-r.left)/r.width*vb[2],py=vb[1]+(e.clientY-r.top)/r.height*vb[3];
      const nw=Math.min(W,Math.max(120,vb[2]*k)),nh=nw*H/W;vb=[Math.max(0,Math.min(W-nw,px-(px-vb[0])*nw/vb[2])),Math.max(0,Math.min(H-nh,py-(py-vb[1])*nh/vb[3])),nw,nh];svg.setAttribute('viewBox',vb.join(' '))},{passive:false});
    let drag=null;svg.addEventListener('mousedown',e=>{drag=[e.clientX,e.clientY,...vb]});window.addEventListener('mouseup',()=>drag=null);
    svg.addEventListener('mousemove',e=>{if(!drag)return;const r=svg.getBoundingClientRect(),dx=(e.clientX-drag[0])/r.width*drag[4],dy=(e.clientY-drag[1])/r.height*drag[5];
      vb=[Math.max(0,Math.min(W-vb[2],drag[2]-dx)),Math.max(0,Math.min(H-vb[3],drag[3]-dy)),vb[2],vb[3]];svg.setAttribute('viewBox',vb.join(' '))});
    return {redraw:draw,reset(){vb=[0,0,W,H];svg.setAttribute('viewBox',vb.join(' '))}}}
};
