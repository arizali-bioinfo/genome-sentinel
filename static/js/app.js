/* Genome Sentinel dashboard. Talks to the Flask API and draws only what it fetched. */
const C={ink:'#14213D',ink2:'#34435A',mut:'#66768C',faint:'#94A3B8',line:'#E3E8EF',line2:'#CBD5E1',
  panel2:'#EEF2F7',cyan:'#0F7C80',violet:'#4F5BA8',coral:'#C8483A',amber:'#B7791F',green:'#2F855A',blue:'#2B6CB0'};
const CLS_COL=[C.cyan,C.violet,C.amber,C.green,C.blue,C.coral];
const el=id=>document.getElementById(id);
const pct=(x,d=1)=>(x*100).toFixed(d)+'%';
const nice=s=>String(s).replace(/_/g,' ').replace(/\b\w/g,c=>c.toUpperCase());
const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const BASES=['A','C','G','T'];

const S={profile:null,card:null,comparison:[],selected:null,classes:[],seqs:[],cur:null,base:'',work:'',
  edits:new Set(),ins:new Set(),frame:0,baseline:null,last:null,report:null,ic:[],cases:[],
  res:{},step:0,visited:new Set()};

/* ------------------------------------------------------------ components */
const COMPS=[
 {n:1,ph:1,name:'Ingestion',tag:'reads the file',file:'ingestion.py',
  q:'<em>What data am I looking at, and is it clean?</em> Any labelled FASTA, CSV or TSV goes in; the layer works out the rest on its own.',
  io:['A raw sequence file','Detects format, alphabet and label column; audits quality','A profiled, clean dataset']},
 {n:2,ph:1,name:'Features',tag:'letters to numbers',file:'features.py',
  q:'<em>How does a model read DNA?</em> It cannot read letters, so each sequence is turned into a fixed list of numbers.',
  io:['Sequences as letters','k-mer counts, positional flags and base composition','One fixed-length vector per sequence']},
 {n:3,ph:1,name:'Model',tag:'trains and picks',file:'models.py',
  q:'<em>Which classifier is best, and how good is it really?</em> Several models compete on the same features; the winner is frozen.',
  io:['Feature vectors and labels','Trains candidates, 5-fold cross-validation, ranks by macro F1','One frozen winning model']},
 {n:4,ph:2,name:'Mutation',tag:'changes the DNA',file:'mutations.py',
  q:'<em>What happens when the sequence changes the way real genomes change?</em> Typed, biological edits, with the codon translated before and after.',
  io:['A held-out sequence','Applies a typed mutation and translates the affected codon','A mutant and a before/after verdict']},
 {n:5,ph:2,name:'Annotation',tag:'names the change',file:'annotation.py',
  q:'<em>What would a geneticist call this change?</em> Notation, molecular consequence, motif overlap and a transparent score.',
  io:['One mutation record','Variant class, consequence, context and score terms','A variant-style annotation']},
 {n:6,ph:2,name:'Robustness',tag:'measures the cost',file:'robustness.py',
  q:'<em>How much change can the model take before it breaks?</em> The measurements that test-set accuracy cannot give you.',
  io:['The frozen model and many mutants','Tolerance, positional scan, load sweep, class comparison','Robustness numbers and curves']},
 {n:7,ph:2,name:'Explainability',tag:'finds the cause',file:'explain.py',
  q:'<em>Why does it break? Which positions is the model actually reading?</em>',
  io:['The frozen model and a sequence','Feature importance, positional attribution, counterfactual search','The reason behind the behaviour']},
 {n:8,ph:3,name:'Report',tag:'writes the record',file:'report.py',
  q:'<em>Can someone else reproduce every number?</em> Everything packaged with its seeds and settings.',
  io:['Results from every component','Assembles profile, model card, mutation log and metrics','A JSON and Markdown experiment record']},
 {n:9,ph:3,name:'Verdict',tag:'shows it all',file:'api.py',
  q:'<em>So, can this model be trusted?</em> One summary drawn from every component above.',
  io:['Every measurement','Scores each check against a threshold','One verdict about one model']}];

const EXTRA={
 1:{t:'A hospital reception desk',a:'Before a patient sees a doctor, reception checks who they are, what forms they brought and whether anything is missing. Ingestion does that for data: it reads whatever file arrives, works out what it is, and flags problems before anything else touches it.',
    how:['<b>Read the file</b> and guess its format: FASTA, CSV or TSV.','<b>Find the columns</b>: which one holds the sequence and which one the label.','<b>Detect the alphabet</b>: DNA, RNA or protein, from the letters used.','<b>Audit quality</b>: duplicates, ambiguous letters like N, class imbalance. Reported, never hidden.']},
 2:{t:'Describing a book by counting words',a:'You can summarise a book by counting how often each word appears, and by noting which words sit on page one. Features do the same with DNA: count every short "word" (k-mer) and record which letter sits at each position.',
    how:['<b>Slide a window</b> of k letters along the sequence (k = 4 gives 256 possible words).','<b>Count each k-mer</b> and turn the counts into frequencies.','<b>Add positional flags</b>: one switch for each letter at each position.','<b>Freeze the layout</b> so every sequence, original or mutant, uses the same coordinates.']},
 3:{t:'Auditions, then a contract',a:'Several candidates audition for the same role on the same script. The judges score them fairly, pick one, and sign the contract. After that, the cast does not change for the rest of the show.',
    how:['<b>Split the data</b>: 70% to learn from, 30% locked away for testing.','<b>Train every candidate</b> (Random Forest, Gradient Boosting, Logistic Regression, SVM) on the same features.','<b>Cross-validate</b> 5 times and rank by macro F1.','<b>Freeze the winner</b> with its feature recipe. It is never retrained after this.']},
 4:{t:'A crash-test lab',a:'Engineers do not wait for real accidents. They crash cars on purpose in controlled ways, then compare before and after. Here the "crash" is a real kind of DNA change, applied on purpose to one sequence while the model stays fixed.',
    how:['<b>Pick a held-out sequence</b> the model never saw in training.','<b>Choose a mutation type</b>: silent, missense, nonsense, frameshift, splice-site and more.','<b>Translate the codon</b> before and after, so we know what the change means biologically.','<b>Ask the frozen model again</b> and compare the two verdicts.']},
 5:{t:'The doctor\'s written diagnosis',a:'After an X-ray, the radiologist writes down exactly what they see in standard medical language. Annotation turns each mutation into that standard language, so a geneticist can read it without knowing any code.',
    how:['<b>Write the notation</b>, for example c.30G>A.','<b>Name the consequence</b>: silent, missense, nonsense or frameshift.','<b>Check the context</b>: nearby bases, GC content, known motifs like splice sites.','<b>Build a transparent score</b> where every term and weight is shown.']},
 6:{t:'A stress test on a bridge',a:'Engineers load a bridge with more and more weight until it bends, and they note exactly where it gives way. Robustness adds more and more mutations until the model\'s accuracy falls below an acceptable line.',
    how:['<b>Tolerance</b>: 80 random small changes. How often does the answer hold?','<b>Positional scan</b>: change every position, map where the model is sensitive.','<b>Load sweep</b>: raise the mutation rate until accuracy breaks the floor.','<b>Class comparison</b>: which kinds of mutation hurt the most.']},
 7:{t:'A detective explaining the case',a:'A good detective does not just name the culprit; they show the clues that led there. Explainability shows which positions and patterns the model looked at to make its call, and the smallest change that would change its mind.',
    how:['<b>Read feature importance</b> straight out of the frozen model.','<b>Map it back onto the DNA</b>, so importance is shown per position.','<b>Search for the smallest flip</b>: the fewest letter changes that reverse the verdict.','<b>Compare with biology</b>: is it looking where a scientist would look?']},
 8:{t:'A lab notebook',a:'A scientist records every setting, sample and result so anyone can repeat the experiment exactly. The report is that notebook, written automatically.',
    how:['<b>Collect the dataset profile</b> and the model card.','<b>Add the mutation log</b> and every robustness number.','<b>Record seeds and settings</b> so each number can be regenerated.','<b>Save as JSON and Markdown</b> in the reports folder.']},
 9:{t:'The safety certificate',a:'At the end of the vehicle test the car gets one certificate: pass, or pass with warnings. The verdict brings every component\'s result into one page about one model.',
    how:['<b>Gather every check</b> from components 3, 6, 7 and 8.','<b>Grade each one</b> against a clear threshold: pass, caution or fail.','<b>Combine into a trust score</b> out of 100.','<b>State the verdict</b> in one plain sentence.']}};
const PHASES={1:['Set up once','Run when a dataset is loaded. Ends with a frozen model.'],
  2:['Run for every experiment','The model is never retrained here. Only the sequence changes.'],
  3:['Wrap up','Packaged so it can be reproduced and read.']};

async function api(path,body){
  const opt=body!==undefined?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{};
  const r=await fetch('/api'+path,opt);
  const j=await r.json().catch(()=>({ok:false,error:'bad JSON from server'}));
  if(!j.ok) throw new Error(j.error||'request failed');
  return j;
}
function busy(node,msg){node.innerHTML=`<div class="busy"><span class="spin"></span>${msg}</div>`;}
function oops(node,e){node.innerHTML=`<div class="note coral"><b>Something went wrong.</b> ${esc(e.message||e)}</div>`;}
function tile(c,n,l){return `<div class="stat ${c}"><div class="n">${n}</div><div class="l">${l}</div></div>`;}
function setLive(msg,ok=true){el('livemsg').innerHTML=msg;el('livedot').className='dot'+(ok?'':' warn');}

/* ------------------------------------------------------------ layout */
function buildChrome(){
  // landing overview
  el('phases').innerHTML=[1,2,3].map(p=>`<div class="phase p${p}"><h4>${PHASES[p][0]}</h4>
    <div class="why">${PHASES[p][1]}</div><div class="cards">${COMPS.filter(c=>c.ph===p).map(c=>
    `<button class="pc" data-go="${c.n}"><span class="num">${c.n}</span><span><b>${c.name}</b>
     <span>${c.tag}</span></span></button>`).join('')}</div></div>`).join('');
  // sidebar
  let h='';
  [1,2,3].forEach(p=>{h+=`<div class="grp">${PHASES[p][0]}</div>`;
    COMPS.filter(c=>c.ph===p).forEach(c=>{h+=`<button class="step" data-go="${c.n}" id="st${c.n}">
      <span class="n">${c.n}</span><span class="t"><b>${c.name}</b><span>${c.tag}</span></span></button>`;});});
  h+=`<div class="progress"><span id="progtxt">0 of 9 visited</span><div class="bar"><i id="progbar"></i></div></div>`;
  el('side').innerHTML=h;
  // component headers
  COMPS.forEach(c=>{
    const hd=document.querySelector(`#c${c.n} .chead`);
    hd.classList.add('ph'+c.ph);
    hd.innerHTML=`<div class="kick">Component ${c.n} of 9 · ${PHASES[c.ph][0]}</div>
      <h2>${c.name}</h2><div class="q">${c.q}</div>
      <div class="io"><div class="in"><small>Takes in</small>${c.io[0]}</div><div class="arrow">→</div>
        <div class="does"><small>Does</small>${c.io[1]}</div><div class="arrow">→</div>
        <div class="out"><small>Hands on</small>${c.io[2]}</div></div>
      <div class="file">Lives in <code>genome_sentinel/${c.file}</code></div>`;
    const x=EXTRA[c.n];
    hd.insertAdjacentHTML('afterend',`<div class="explain2"><div class="analog">
      <small>Think of it like</small><h4>${x.t}</h4><p>${x.a}</p></div>
      <div class="howto"><small>How it works</small><ol>${x.how.map(h=>`<li><span>${h}</span></li>`).join('')}</ol></div></div>`);
  });
  document.addEventListener('click',e=>{const b=e.target.closest('[data-go]');if(b) go(+b.dataset.go);});
  el('home').onclick=()=>go(0);
}
const ONOPEN={};
function go(n){
  S.step=n;
  el('landing').classList.toggle('hidden',n!==0);
  el('app').classList.toggle('hidden',n===0);
  helixRun(n===0);
  window.scrollTo({top:0,behavior:'instant'});
  if(n===0) return;
  S.visited.add(n);
  document.querySelectorAll('.comp').forEach(x=>x.classList.toggle('on',x.id==='c'+n));
  COMPS.forEach(c=>{const b=el('st'+c.n);b.classList.toggle('on',c.n===n);b.classList.toggle('done',S.visited.has(c.n));});
  el('progtxt').textContent=`${S.visited.size} of 9 visited`;
  el('progbar').style.width=(S.visited.size/9*100)+'%';
  const prev=COMPS[n-2],next=COMPS[n];
  el('stepnav').innerHTML=(prev?`<div><small>Previous</small><button class="btn ghost" data-go="${prev.n}">← ${prev.n} · ${prev.name}</button></div>`
      :`<div><small>Start</small><button class="btn ghost" data-go="0">← Overview</button></div>`)
    +(next?`<div class="nxt"><small>Next step</small><button class="btn" data-go="${next.n}">${next.n} · ${next.name} →</button></div>`
      :`<div class="nxt"><small>Done</small><button class="btn" data-go="0">Back to the overview</button></div>`);
  if(ONOPEN[n]) ONOPEN[n]();
}

/* ------------------------------------------------------------ DNA helix */
let helixOn=false,helixT=0,flash=[];
function helixRun(on){helixOn=on;if(on) requestAnimationFrame(helixDraw);}
function helixDraw(){
  if(!helixOn) return;
  const cv=el('helix'),dpr=window.devicePixelRatio||1,W=cv.clientWidth,H=cv.clientHeight;
  if(cv.width!==W*dpr){cv.width=W*dpr;cv.height=H*dpr;}
  const g=cv.getContext('2d');g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,W,H);
  helixT+=0.012;
  const N=34,cx=W/2,amp=Math.min(W*0.26,150),top=20,step=(H-40)/(N-1);
  const pal=[C.green,C.blue,C.amber,C.coral];
  if(Math.random()<0.02) flash.push({i:Math.floor(Math.random()*N),life:1});
  const pts=[];
  for(let i=0;i<N;i++){
    const a=helixT+i*0.36,y=top+i*step,x1=cx+Math.sin(a)*amp,x2=cx+Math.sin(a+Math.PI)*amp,z=Math.cos(a);
    pts.push({x1,x2,y,z});
    const f=flash.find(q=>q.i===i);
    g.strokeStyle=f?`rgba(200,72,58,${0.4+0.6*f.life})`:`rgba(196,207,224,${0.08+0.14*(1-Math.abs(z))})`;
    g.lineWidth=f?3:1.6;g.beginPath();g.moveTo(x1,y);g.lineTo(x2,y);g.stroke();
  }
  [['x1',C.cyan],['x2',C.violet]].forEach(([k,col])=>{g.strokeStyle=col;g.globalAlpha=.55;g.lineWidth=2.4;g.beginPath();
    pts.forEach((p,i)=>i?g.lineTo(p[k],p.y):g.moveTo(p[k],p.y));g.stroke();g.globalAlpha=1;});
  pts.forEach((p,i)=>{
    const f=flash.find(q=>q.i===i);
    [[p.x1,p.z],[p.x2,-p.z]].forEach(([x,z],j)=>{
      const r=3+2.6*(z+1)/2;g.beginPath();g.arc(x,p.y,r,0,7);
      g.fillStyle=f?C.coral:pal[(i*3+j)%4];g.globalAlpha=0.35+0.65*(z+1)/2;
      g.fill();g.globalAlpha=1;});
  });
  flash.forEach(q=>q.life-=0.012);flash=flash.filter(q=>q.life>0);
  requestAnimationFrame(helixDraw);
}

/* ------------------------------------------------------------ SVG helpers */
function sv(h,inner,label){return `<svg viewBox="0 0 1000 ${h}" role="img" aria-label="${label}" font-family="Inter,Segoe UI,sans-serif">${inner}</svg>`;}
function tx(x,y,s,o={}){return `<text x="${x}" y="${y}" font-size="${o.s||14}" fill="${o.f||C.ink2}" font-weight="${o.w||400}" text-anchor="${o.a||'start'}">${s}</text>`;}
function mix(a,b,t){const p=c=>[1,3,5].map(i=>parseInt(c.substr(i,2),16));const x=p(a),y=p(b);
  return '#'+x.map((v,i)=>Math.round(v+(y[i]-v)*t).toString(16).padStart(2,'0')).join('');}
function ramp(v){const st=[[0,'#F1F5F9'],[.35,'#B2DFDB'],[.65,'#26A69A'],[1,'#0B4F52']];
  v=Math.max(0,Math.min(1,v));
  for(let i=0;i<st.length-1;i++) if(v<=st[i+1][0]) return mix(st[i][1],st[i+1][1],(v-st[i][0])/(st[i+1][0]-st[i][0]));
  return st[st.length-1][1];}
function ring(v,col,label,sub='out of 1.0'){const r=52,c=2*Math.PI*r,f=Math.max(0,Math.min(1,v));
  return `<svg class="ring" viewBox="0 0 130 130"><circle cx="65" cy="65" r="${r}" fill="none" stroke="${C.panel2}" stroke-width="12"/>
   <circle cx="65" cy="65" r="${r}" fill="none" stroke="${col}" stroke-width="12" stroke-linecap="round"
    stroke-dasharray="${(c*f).toFixed(1)} ${c.toFixed(1)}" transform="rotate(-90 65 65)"/>
   <text x="65" y="66" text-anchor="middle" font-size="26" font-weight="800" fill="${C.ink}">${label}</text>
   <text x="65" y="86" text-anchor="middle" font-size="10.5" fill="${C.mut}">${sub}</text></svg>`;}

/* ================================ 1 · INGESTION ================================ */
function renderProfile(p){
  S.profile=p;
  const cc=Object.entries(p.class_counts),tot=cc.reduce((a,[,v])=>a+v,0);
  el('profile').innerHTML=`
   <div class="stats" style="margin-bottom:16px">
     ${tile('',p.n_records.toLocaleString(),'records')}${tile('c3',p.n_classes,'classes')}
     ${tile('c6',p.alphabet,'alphabet')}${tile('',p.length_min===p.length_max?p.length_min:p.length_min+'–'+p.length_max,'length')}
     ${tile('c5',p.gc_content!=null?pct(p.gc_content,0):'—','mean GC')}${tile('c2',p.n_duplicates,'duplicates')}</div>
   <label class="fld">Class balance</label>
   <div class="balance">${cc.map(([k,v],i)=>`<i style="width:${v/tot*100}%;background:${CLS_COL[i%6]}" title="${k}: ${v}"></i>`).join('')}</div>
   <div class="bkeys">${cc.map(([k,v],i)=>`<span><i style="background:${CLS_COL[i%6]}"></i>${k} · ${v.toLocaleString()}</span>`).join('')}
     <span>imbalance ${p.imbalance_ratio.toFixed(2)} : 1</span></div>
   <table style="margin-top:14px"><tr><th>Detected</th><th>Value</th></tr>
     <tr><td>Source</td><td class="mono">${esc(p.source||'—')}</td></tr>
     <tr><td>Ambiguous records</td><td>${p.n_ambiguous_records}${Object.keys(p.ambiguous_symbols||{}).length?
       ' &nbsp;'+Object.keys(p.ambiguous_symbols).map(s=>`<span class="tag t-grey">${s}</span>`).join(' '):''}</td></tr></table>
   ${p.flags.length?`<div class="note amber"><b>Quality flags, reported and not silently corrected</b>
     <ul>${p.flags.map(f=>`<li>${esc(f)}</li>`).join('')}</ul></div>`:''}`;
  el('h-n').textContent=p.n_records.toLocaleString();
}
async function afterNewData(r){
  S.ic=r.information_content||[];renderProfile(r.profile);renderModel(r);await loadSequences();
}

/* ================================ 2 · FEATURES ================================ */
function renderAnatomy(){
  if(!S.card) return;
  const f=S.card.features,k=f.k,km=Math.pow(4,k),L=S.profile?S.profile.length_max:0;
  const pos=f.positional?Math.min(f.n_features-km,L*4):0,comp=Math.max(0,f.n_features-km-pos);
  const parts=[[`${k}-mer counts`,km,C.cyan],['positional flags',pos,C.violet],['composition',comp,C.amber]].filter(p=>p[1]>0);
  el('anat').innerHTML=`<div class="stats" style="margin-bottom:12px">${tile('',f.n_features,'numbers per sequence')}
     ${tile('c3','k = '+k,'window length')}${tile('c5',f.positional?'on':'off','positional encoding')}</div>
    <div class="anat">${parts.map(p=>`<div style="flex:${p[1]};background:${p[2]}">${p[1]}</div>`).join('')}</div>
    <div class="bkeys">${parts.map(p=>`<span><i style="background:${p[2]}"></i>${p[0]} · ${p[1]}</span>`).join('')}</div>
    <div class="note"><b>Why it is fixed.</b> The baseline sequence and its mutant are always measured in these same
      ${f.n_features} coordinates, so any change in the verdict can only come from the change in the sequence.</div>`;
  el('h-f').textContent=f.n_features;
}
let kTimer=null;
function drawWindow(i){
  const s=S.base||(S.seqs[0]&&S.seqs[0].sequence)||'',k=S.card?S.card.features.k:4;
  if(!s){el('kwin').innerHTML='';return;}
  i=Math.min(i,s.length-k);
  el('kwin').innerHTML=s.slice(0,i)+`<span class="w">${s.slice(i,i+k)}</span>`+s.slice(i+k);
  const km=s.slice(i,i+k);let cnt=0;for(let j=0;j<=i;j++) if(s.slice(j,j+k)===km) cnt++;
  el('kmsg').innerHTML=`position ${i+1}: k-mer <b class="mono" style="color:var(--cyan)">${km}</b> seen ${cnt}× so far`;
}
function playWindow(){
  clearInterval(kTimer);let i=0;const s=S.base||'',k=S.card?S.card.features.k:4;
  kTimer=setInterval(()=>{drawWindow(i);i++;if(i>s.length-k){clearInterval(kTimer);
    el('kmsg').innerHTML+=` · done: ${s.length-k+1} windows counted`;}},90);
}
ONOPEN[2]=()=>{renderAnatomy();drawWindow(0);};

/* ================================ 3 · MODEL ================================ */
function renderModel(d){
  S.card=d.card;S.classes=d.card.classes;S.comparison=d.comparison;S.selected=d.selected;
  const t=d.card.test_metrics;
  el('modelstats').innerHTML=tile('c4',pct(t.accuracy),'test accuracy')+tile('',pct(t.f1_macro),'macro F1')
    +tile('c3',pct(d.card.cross_validation.mean_f1_macro)+' ± '+(d.card.cross_validation.std*100).toFixed(1),'cross-validated F1')
    +tile('c6',t.roc_auc!=null?t.roc_auc.toFixed(3):'—','ROC-AUC')+tile('c5',d.card.split.n_test,'held-out sequences');
  const rows=[...d.comparison].sort((a,b)=>(b.model===d.selected)-(a.model===d.selected)||b.cv_f1_macro-a.cv_f1_macro);
  el('leader').innerHTML=rows.map((r,i)=>`<div class="lbr ${r.model===d.selected?'win':''}">
     <div class="rk">#${i+1}</div><div class="nm"><b>${nice(r.model)}</b><span>${r.model===d.selected?'selected and frozen':'trained in '+r.train_seconds+' s'}</span></div>
     <div class="tr"><i style="width:0" data-w="${(r.accuracy*100).toFixed(1)}"></i></div>
     <div class="v">${pct(r.accuracy,2)}<small>CV F1 ${pct(r.cv_f1_macro)}</small></div></div>`).join('');
  requestAnimationFrame(()=>document.querySelectorAll('#leader .tr i').forEach(b=>b.style.width=b.dataset.w+'%'));
  el('comparison').innerHTML=`<tr><th>Model</th><th>Acc.</th><th>Bal.</th><th>F1</th><th>AUC</th><th>Brier</th></tr>`+
    rows.map(r=>`<tr class="${r.model===d.selected?'hl':''}"><td><b>${nice(r.model)}</b></td><td>${pct(r.accuracy)}</td>
      <td>${pct(r.balanced_accuracy)}</td><td>${pct(r.f1_macro)}</td><td>${r.roc_auc!=null?r.roc_auc.toFixed(3):'—'}</td>
      <td>${r.brier!=null?r.brier.toFixed(3):'—'}</td></tr>`).join('');
  const cm=t.confusion,cls=d.card.classes,n=cls.length;
  let g=`<div class="cm" style="grid-template-columns:90px repeat(${n},1fr)"><div class="h">true ↓ / pred →</div>`
    +cls.map(c=>`<div class="h">${c}</div>`).join('');
  cm.forEach((row,i)=>{const s=row.reduce((a,b)=>a+b,0)||1;g+=`<div class="h">${cls[i]}</div>`;
    row.forEach((v,j)=>{const f=v/s;g+=`<div style="background:${i===j?`rgba(15,124,128,${0.12+0.6*f})`:`rgba(200,72,58,${Math.min(0.7,f*4)})`}">${v}</div>`;});});
  el('confusion').innerHTML=g+'</div>'+`<div class="note">Seed ${d.card.random_state} · stratified split ·
    ${d.card.split.n_train} train / ${d.card.split.n_test} test. Diagonal = correct calls.</div>`;
  el('h-acc').textContent=pct(t.accuracy,0);
  setLive(`<b style="color:var(--ink)">${nice(d.selected)}</b> · k=${d.card.features.k}${d.card.features.positional?' + positional':''}
    · ${d.card.features.n_features} features · accuracy ${pct(t.accuracy)}`);
  S.res={};renderAnatomy();
}
async function showModel(){
  /* First paint: read the frozen model instead of training one. */
  setLive('<span class="spin"></span> loading the frozen model\u2026',false);
  busy(el('leader'),'loading the frozen model\u2026');
  try{
    const d=await api('/model');
    el('k').value=d.config.k;
    el('positional').value=d.config.positional?'1':'0';
    el('fast').value=d.config.fast?'1':'0';
    renderModel(d);await loadSequences();
  }catch(e){await retrain();}
}
async function retrain(){
  setLive('<span class="spin"></span> rebuilding features and training candidates…',false);
  busy(el('leader'),'training candidates…');
  const d=await api('/train',{k:+el('k').value,positional:el('positional').value==='1',fast:el('fast').value==='1'});
  renderModel(d);await loadSequences();
}
async function loadSequences(){
  const r=await api('/sequences?n=60');S.seqs=r.sequences;
  el('seqpick').innerHTML=S.seqs.map((s,i)=>`<option value="${i}">${esc(s.id)} · true class ${esc(s.label)}</option>`).join('');
  await selectSeq(0);
}

/* ================================ 4 · MUTATION ================================ */
async function useSequence(seq,title,origin){
  S.base=seq;S.work=seq;S.edits=new Set();S.ins=new Set();S.last=null;
  el('seqTitle').textContent=title;el('seqOrigin').innerHTML=origin;
  S.baseline=await api('/predict',{sequence:S.base,frame:S.frame});
  el('mutinfo').innerHTML='';
  el('driftlist').innerHTML='<div class="empty">Apply a mutation to see which features moved.</div>';
  ['tolerance','scan','cf'].forEach(k=>delete S.res[k]);
  el('mpos').max=seq.length;
  renderAnnot();await refresh();
}
async function selectSeq(i){
  S.cur=S.seqs[i];
  await useSequence(S.cur.sequence,`Benchmark sequence ${S.cur.id}`,
    `Held out from training · true class <b>${esc(S.cur.label)}</b> · ${S.cur.sequence.length} bases.`);
}
function verdictHTML(lab,p,flip){
  return `<div class="lab">${lab}</div><div class="cls">${p.predicted_class}${flip?'<span class="flipb">FLIPPED</span>':''}</div>`+
    S.classes.map((c,i)=>{const v=p.probabilities[c]||0;return `<div class="pbar"><span>${c}</span>
      <div class="tr"><i style="width:${(v*100).toFixed(1)}%;background:${CLS_COL[i%6]}"></i></div><span>${pct(v)}</span></div>`;}).join('');
}
function drawSeq(protein){
  let r='',s='',a='';
  for(let i=0;i<S.work.length;i++){
    r+=`<div>${(i+1)%10===0||i===0?(i+1):''}</div>`;
    const b=S.work[i];let c='base '+(BASES.includes(b)?b:'');
    if(S.ins.has(i))c+=' ins';else if(S.edits.has(i))c+=' edit';
    s+=`<div class="${c}" data-i="${i}" title="position ${i+1}">${b}</div>`;
    const rel=i-S.frame,show=protein&&rel>=0&&rel%3===1&&Math.floor(rel/3)<protein.length;
    const aa=show?protein[Math.floor(rel/3)]:'';
    a+=`<div class="aa ${aa==='*'?'stop':''}">${aa}</div>`;
  }
  el('ruler').innerHTML=r;el('seqview').innerHTML=s;el('aaview').innerHTML=a;
}
async function refresh(){
  const p=await api('/predict',{sequence:S.work,frame:S.frame});
  drawSeq(p.protein);
  const flip=p.predicted_class!==S.baseline.predicted_class;
  el('vbase').innerHTML=verdictHTML('Before',S.baseline,false);
  el('vmut').innerHTML=verdictHTML('After',p,flip);
  el('vmut').classList.toggle('flip',flip);
  const b0=S.baseline.probabilities[S.baseline.predicted_class],b1=p.probabilities[S.baseline.predicted_class];
  el('robustnums').innerHTML=tile(flip?'c2':'c4',((b1-b0)*100).toFixed(1),'Δ confidence, points')
    +tile('c3',S.edits.size+S.ins.size,'positions altered')+tile(flip?'c2':'c4',flip?'YES':'no','class flip');
}
async function doMutate(cls){
  let pos=parseInt(el('mpos').value)-1;
  if(isNaN(pos)||pos<0||pos>=S.work.length) pos=0;
  busy(el('mutinfo'),'applying…');
  try{
    const r=await api('/mutate',{sequence:S.work,mutation_class:cls,position:pos,frame:S.frame});
    S.work=r.mutated;S.last=r;
    (r.changed_positions||[]).forEach(i=>S.edits.add(i));(r.inserted_positions||[]).forEach(i=>S.ins.add(i));
    el('mutinfo').innerHTML=`<div class="note ${r.class_flip?'coral':''}"><b>${nice(cls)}</b> · <span class="mono">${esc(r.notation||'')}</span><br>${esc(r.description)}</div>`;
    const cf=r.changed_features||[];
    el('driftlist').innerHTML=cf.length?`<div class="stats" style="margin-bottom:12px">${tile('c3',r.feature_drift.toFixed(3),'total feature drift')}
       ${tile('',cf.length,'features that moved')}</div><div style="display:flex;flex-wrap:wrap;gap:8px">${cf.slice(0,12).map(f=>
       `<span class="tag ${f[2]>f[1]?'t-green':'t-coral'}">${esc(f[0])} &nbsp;${f[1].toFixed(2)} → ${f[2].toFixed(2)}</span>`).join('')}</div>`
      :'<div class="empty">No feature moved.</div>';
    renderAnnot();await refresh();
  }catch(e){oops(el('mutinfo'),e);}
}

/* ================================ 5 · ANNOTATION ================================ */
function renderAnnot(){
  const r=S.last;
  if(!r){el('annot').innerHTML=`<div class="empty">No mutation applied yet.<br>
     <button class="btn coral" id="demoSilent">Apply a silent mutation at position 30 for me</button></div>`;
    el('demoSilent').onclick=async()=>{el('mpos').value=30;el('mclass').value='silent';await doMutate('silent');};return;}
  const a=r.annotation,cons=a.consequence;
  const ct=cons==='silent'?'t-green':cons==='missense'?'t-amber':'t-coral';
  const sc=a.proxy_score,col=sc<0.34?C.green:sc<0.67?C.amber:C.coral;
  el('annot').innerHTML=`<div class="ann" style="margin-bottom:16px">
     <div><small>Notation</small><div class="big mono">${esc(a.notation)}</div></div>
     <div><small>Variant class</small><div class="big">${nice(a.variant_class)}</div></div>
     <div><small>Molecular consequence</small><div class="big"><span class="tag ${ct}" style="font-size:13px">${esc(cons)}</span></div>
       ${a.codon_change?`<div style="font-size:12.5px;margin-top:6px">codon <span class="mono">${esc(a.codon_change)}</span>, residue <span class="mono">${esc(a.residue_change)}</span></div>`:''}</div>
     <div><small>Sequence context</small><div class="mono" style="color:var(--ink);font-size:14px">${esc(a.flanking)}</div>
       <div style="font-size:12px;color:var(--mut)">local GC ${pct(a.local_gc,0)}</div></div>
     <div><small>Motif overlap</small>${a.motif_overlap.length?a.motif_overlap.map(m=>`<span class="tag t-violet">${esc(m)}</span>`).join(' '):'<span class="tag t-grey">none</span>'}</div>
     <div><small>Model response</small><div class="big">${r.baseline_class} → ${r.mutated_class}</div>
       <div style="font-size:12.5px">Δ ${r.confidence_delta.toFixed(3)} ${r.class_flip?'<span class="tag t-coral">flip</span>':''}</div></div></div>
   <div class="score">${ring(sc,col,sc.toFixed(2),'proxy score')}<div class="terms"><label class="fld">How the proxy score is built</label>
     ${a.score_terms.map(t=>`<div class="term"><span class="tag t-grey">+${t.weight.toFixed(3)}</span>
       <div><b>${esc(t.name)}</b><br><span>${esc(t.rationale)}</span></div></div>`).join('')}</div></div>`;
}
async function runCases(){
  busy(el('cases'),'running case studies and their controls…');
  const rows=[];
  for(const cs of S.cases){
    const out={name:cs.name,mechanism:cs.mechanism};
    for(const [key,cls] of [['case',cs.mutation_class],['control',cs.control_class]]){
      try{const r=await api('/mutate',{sequence:S.base,mutation_class:cls,position:30,frame:S.frame});
        out[key]={cls,delta:r.confidence_delta,flip:r.class_flip};}catch(e){out[key]={cls,error:e.message};}
    }
    rows.push(out);
  }
  const cell=x=>x.delta!=null?`<b>${x.delta.toFixed(3)}</b>${x.flip?' <span class="tag t-coral">flip</span>':''}`:'—';
  el('cases').innerHTML=`<tr><th>Case study</th><th>Mutation</th><th>Δ</th><th>Control</th><th>Δ</th><th>What the contrast isolates</th></tr>`+
    rows.map(r=>`<tr><td><b>${esc(r.name)}</b></td><td><span class="tag t-coral">${nice(r.case.cls||'')}</span></td><td>${cell(r.case)}</td>
      <td><span class="tag t-green">${nice(r.control.cls||'')}</span></td><td>${cell(r.control)}</td>
      <td style="color:var(--mut)">${esc(r.mechanism)}</td></tr>`).join('');
}
ONOPEN[5]=renderAnnot;

/* ================================ 6 · ROBUSTNESS ================================ */
async function runTolerance(){
  busy(el('tolout'),'sampling random mutation loads…');
  const r=await api('/tolerance',{sequence:S.work,trials:80,rate:0.02});S.res.tolerance=r;
  const col=r.tolerance_score>=0.8?C.green:r.tolerance_score>=0.6?C.amber:C.coral;
  el('tolout').innerHTML=`<div class="score" style="margin-top:14px">${ring(r.tolerance_score,col,pct(r.tolerance_score,0),'stable calls')}
    <div style="flex:1;min-width:260px"><div class="stats">${tile('c2',pct(r.class_flip_rate),'class-flip rate')}
      ${tile('',r.mean_abs_delta.toFixed(3),'mean |Δ confidence|')}${tile('c3',r.p95_abs_delta.toFixed(3),'95th percentile |Δ|')}</div>
    <div class="note">${r.n_trials} random loads at ${(r.rate_per_base*100).toFixed(0)} mutations per 100 bases. A trial counts as
      stable when the class holds and confidence moves by no more than ${r.prob_tolerance}.</div></div></div>`;
}
async function runScan(){
  busy(el('scanmsg'),'scanning every position…');
  const r=await api('/scan',{sequence:S.work});S.res.scan=r;
  const prof=r.profile,ic=r.information_content||[],N=prof.length;
  const mx=Math.max(...prof,1e-9),icmx=Math.max(...ic,1e-9),X0=30,W=950,cw=W/N;
  let g=tx(0,18,'Model sensitivity, position by position',{s:15,w:700,f:C.ink});
  for(let i=0;i<N;i++) g+=`<rect x="${(X0+i*cw).toFixed(1)}" y="30" width="${(cw-1).toFixed(1)}" height="50" rx="3" fill="${ramp(prof[i]/mx)}"/>`;
  g+=tx(0,112,'How conserved each position is across the dataset (bits)',{s:13,w:700,f:C.violet});
  const base=196;
  for(let i=0;i<Math.min(N,ic.length);i++){const h=4+(ic[i]/icmx)*66;
    g+=`<rect x="${(X0+i*cw).toFixed(1)}" y="${(base-h).toFixed(1)}" width="${(cw-1).toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${C.violet}" opacity="${(0.3+0.7*ic[i]/icmx).toFixed(2)}"/>`;}
  g+=`<line x1="${X0}" y1="${base}" x2="${X0+W}" y2="${base}" stroke="${C.line2}"/>`;
  for(let i=0;i<N;i+=10) g+=tx(X0+i*cw+cw/2,base+20,String(i+1),{s:12,f:C.mut,a:'middle'});
  g+=tx(X0+W,base+40,'sequence position →',{s:12,f:C.faint,a:'end'});
  el('scanfig').innerHTML=sv(base+48,g,'sensitivity versus constraint');
  const ca=r.constraint_agreement,good=ca.r!=null&&ca.r>=0.3;
  el('scanverdict').innerHTML=`<div class="stats" style="margin-top:14px">${tile(good?'c4':'c2',ca.r!=null?ca.r:'—','correlation r')}
     ${tile('c3',ca.strength||'—','agreement')}${tile('c5',r.top_positions.slice(0,4).join(', '),'most sensitive positions')}</div>
    <div class="note ${good?'':'coral'}"><b>${good?'The model is tracking real biological constraint.':'The model is not tracking biological constraint.'}</b> ${esc(ca.note||'')}</div>`;
  el('scanmsg').textContent=`${r.n_evaluations.toLocaleString()} model evaluations`;
}
async function runDose(){
  busy(el('dosemsg'),'sweeping mutation load across the test set…');
  const r=await api('/dose',{floor:+el('floor').value/100,replicates:3,n_sequences:80});S.res.dose=r;
  const pts=r.points,xmax=Math.max(...pts.map(p=>p.load));
  const PX0=80,PX1=960,PY0=30,PY1=250,ymin=0.2,ymax=1;
  const X=v=>PX0+(v/xmax)*(PX1-PX0),Y=v=>PY1-(v-ymin)/(ymax-ymin)*(PY1-PY0);
  let g=`<defs><linearGradient id="ar" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${C.cyan}" stop-opacity=".35"/><stop offset="1" stop-color="${C.cyan}" stop-opacity="0"/></linearGradient></defs>`;
  for(let v=0.2;v<=1.001;v+=0.2){g+=`<line x1="${PX0}" y1="${Y(v).toFixed(1)}" x2="${PX1}" y2="${Y(v).toFixed(1)}" stroke="${C.line}"/>`;
    g+=tx(PX0-10,Y(v)+5,Math.round(v*100)+'%',{s:12,f:C.mut,a:'end'});}
  pts.forEach(p=>{g+=tx(X(p.load),PY1+22,String(p.load),{s:12,f:C.mut,a:'middle'});});
  g+=tx(PX1,PY1+46,'mutations per 100 bases →',{s:13,w:600,f:C.ink2,a:'end'});
  const line=pts.map(p=>X(p.load).toFixed(1)+' '+Y(p.accuracy).toFixed(1)).join(' L');
  g+=`<path d="M${line} L${X(pts[pts.length-1].load)} ${PY1} L${X(pts[0].load)} ${PY1}Z" fill="url(#ar)"/>`;
  g+=`<line x1="${PX0}" y1="${Y(r.floor).toFixed(1)}" x2="${PX1}" y2="${Y(r.floor).toFixed(1)}" stroke="${C.amber}" stroke-dasharray="6 5"/>`;
  g+=tx(PX1,Y(r.floor)-8,'acceptable floor '+Math.round(r.floor*100)+'%',{s:12,f:C.amber,a:'end'});
  g+=`<path d="M${line}" fill="none" stroke="${C.cyan}" stroke-width="3" stroke-linecap="round"/>`;
  g+=`<path d="M${pts.map(p=>X(p.load).toFixed(1)+' '+Y(p.mean_confidence).toFixed(1)).join(' L')}" fill="none" stroke="${C.violet}" stroke-width="2" stroke-dasharray="5 4"/>`;
  pts.forEach(p=>{g+=`<circle cx="${X(p.load).toFixed(1)}" cy="${Y(p.accuracy).toFixed(1)}" r="4.5" fill="${C.cyan}"/>`;});
  if(r.tolerance_threshold!=null){const tx0=X(r.tolerance_threshold);
    g+=`<line x1="${tx0.toFixed(1)}" y1="${Y(r.floor).toFixed(1)}" x2="${tx0.toFixed(1)}" y2="${PY1}" stroke="${C.coral}" stroke-width="1.6" stroke-dasharray="4 3"/>`;
    g+=`<circle cx="${tx0.toFixed(1)}" cy="${Y(r.floor).toFixed(1)}" r="7" fill="${C.coral}"/>`;
    g+=tx(tx0-10,Y(r.floor)-14,'breaks at '+r.tolerance_threshold,{s:13,w:700,f:C.coral,a:'end'});}
  const LY=PY1+42;g+=`<line x1="${PX0}" y1="${LY}" x2="${PX0+26}" y2="${LY}" stroke="${C.cyan}" stroke-width="3"/>`+tx(PX0+34,LY+5,'accuracy',{s:12});
  g+=`<line x1="${PX0+110}" y1="${LY}" x2="${PX0+136}" y2="${LY}" stroke="${C.violet}" stroke-width="2" stroke-dasharray="5 4"/>`+tx(PX0+144,LY+5,'mean confidence',{s:12});
  el('dosefig').innerHTML=sv(PY1+56,g,'dose response');
  el('dosemsg').innerHTML=r.tolerance_threshold!=null?`<b style="color:var(--coral)">Tolerance threshold: ${r.tolerance_threshold} ${esc(r.unit||'')}</b>`
    :'Accuracy stays above the floor across the whole sweep.';
}
async function runClass(){
  busy(el('classfig'),'applying every mutation class…');
  const r=await api('/class-comparison',{n_sequences:35});S.res.classes=r.rows;
  const rows=[...r.rows].sort((a,b)=>b.class_flip_rate-a.class_flip_rate),BW=560,X0=250,rowH=30;
  const mx=Math.max(...rows.map(d=>d.class_flip_rate),0.05);
  let g=tx(X0,16,'class-flip rate',{s:12,w:700,f:C.mut})+tx(990,16,'mean |Δ|',{s:12,w:700,f:C.mut,a:'end'});
  rows.forEach((d,i)=>{const y=28+i*rowH,m=d.mutation_class;
    const col=m.includes('silent')?C.green:(m.includes('frameshift')||m.includes('nonsense'))?C.coral:m.includes('splice')?C.amber:C.violet;
    const w=Math.max(3,d.class_flip_rate/mx*BW);
    g+=tx(X0-14,y+15,nice(m),{s:13,f:m.includes('silent')?C.green:C.ink2,w:m.includes('silent')?700:400,a:'end'});
    g+=`<rect x="${X0}" y="${y+3}" width="${BW}" height="16" rx="8" fill="${C.panel2}"/>`;
    g+=`<rect x="${X0}" y="${y+3}" width="${w.toFixed(1)}" height="16" rx="8" fill="${col}"/>`;
    g+=tx(X0+w+8,y+16,pct(d.class_flip_rate,0),{s:12.5,w:700,f:col});
    g+=tx(990,y+16,d.mean_abs_delta.toFixed(3),{s:12.5,f:C.mut,a:'end'});});
  el('classfig').innerHTML=sv(34+rows.length*rowH,g,'class flip rates');
}

/* ================================ 7 · EXPLAINABILITY ================================ */
async function renderExplain(){
  busy(el('impfig'),'reading the model…');
  const r=await api('/explain',{sequence:S.work});
  const imp=r.importance,mx=Math.max(...imp.map(d=>d.importance),1e-9),BW=600,X0=200,rowH=25;
  let g='';
  imp.forEach((d,i)=>{const y=6+i*rowH,col=d.feature.startsWith('pos:')?C.violet:d.feature.startsWith('comp:')?C.amber:C.cyan;
    const w=Math.max(3,d.importance/mx*BW);
    g+=tx(X0-12,y+14,esc(d.feature),{s:12.5,f:C.ink2,a:'end'});
    g+=`<rect x="${X0}" y="${y+3}" width="${w.toFixed(1)}" height="15" rx="7" fill="${col}" opacity=".9"/>`;
    g+=tx(X0+w+8,y+15,d.importance.toFixed(4),{s:11.5,f:C.mut});});
  el('impfig').innerHTML=sv(14+imp.length*rowH,g,'feature importance')+`<div class="bkeys" style="margin-top:8px">
    <span><i style="background:${C.violet}"></i>positional flag</span><span><i style="background:${C.cyan}"></i>k-mer</span>
    <span><i style="background:${C.amber}"></i>composition</span></div>`;
  const at=r.attribution||[];
  if(at.length){
    const N=at.length,X0b=30,W=950,cw=W/N,mid=96,H=70,m2=Math.max(...at.map(Math.abs),1e-9);
    let h=`<rect x="${X0b}" y="${mid-H}" width="${W}" height="${2*H}" fill="none"/>`;
    for(let i=0;i<N;i++){const hh=Math.abs(at[i])/m2*H,up=at[i]>=0,v=Math.abs(at[i])/m2;
      h+=`<rect x="${(X0b+i*cw).toFixed(1)}" y="${(up?mid-hh:mid).toFixed(1)}" width="${(cw-1).toFixed(1)}" height="${Math.max(0.8,hh).toFixed(1)}" rx="2" fill="${up?mix('#B2DFDB',C.cyan,v):C.coral}"/>`;}
    h+=`<line x1="${X0b}" y1="${mid}" x2="${X0b+W}" y2="${mid}" stroke="${C.line2}"/>`;
    for(let i=0;i<N;i+=10) h+=tx(X0b+i*cw+cw/2,mid+H+22,String(i+1),{s:12,f:C.mut,a:'middle'});
    h+=tx(X0b+W,mid+H+22,'sequence position →',{s:12,f:C.faint,a:'end'});
    el('attrfig').innerHTML=sv(mid+H+30,h,'positional attribution');
  }
}
async function runCF(){
  busy(el('cfout'),'searching for the smallest flip…');
  const r=await api('/counterfactual',{sequence:S.work,max_edits:6});S.res.cf=r;
  el('cfout').innerHTML=`<div class="stats" style="margin-bottom:12px">${tile(r.flipped?'c2':'c4',r.flipped?r.n_edits:'none','substitutions needed to flip')}
     ${tile('',pct(r.baseline_prob),'starting confidence')}${tile('c3',r.baseline_class,'starting class')}</div>
   ${r.steps.length?`<div class="scroll"><table><tr><th>Step</th><th>Position</th><th>Change</th><th>Class after</th><th>Confidence</th></tr>
   ${r.steps.map((s,i)=>`<tr><td>${i+1}</td><td><b>${s.position}</b></td><td class="mono">${s.ref} → ${s.alt}</td>
     <td>${s.predicted_class}</td><td>${pct(s.prob)}</td></tr>`).join('')}</table></div>`:''}
   <div class="note ${r.flipped&&r.n_edits<=2?'coral':''}">${esc(r.note||'')}</div>`;
}
ONOPEN[7]=()=>renderExplain().catch(e=>oops(el('impfig'),e));

/* ================================ 8 · REPORT ================================ */
async function makeReport(){
  busy(el('repout'),'assembling the record…');
  const rob={};
  if(S.res.tolerance) rob.tolerance_score=S.res.tolerance.tolerance_score;
  if(S.res.dose) rob.tolerance_threshold=S.res.dose.tolerance_threshold;
  if(S.res.scan) rob.constraint_r=S.res.scan.constraint_agreement.r;
  if(S.res.cf) rob.minimal_flip=S.res.cf.flipped?S.res.cf.n_edits:null;
  const r=await api('/report',{notes:'Exported from the dashboard.',robustness:rob});
  S.report=r;S.res.report=r;
  el('dljson').disabled=false;el('dlmd').disabled=false;
  el('repout').innerHTML=`<div class="note"><b>${esc(r.experiment_id)}</b> saved to <span class="mono">${esc(r.path)}</span></div>
    <pre style="margin-top:12px">${esc(r.markdown)}</pre>`;
}
function download(name,text,type){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type}));
  a.download=name;a.click();URL.revokeObjectURL(a.href);}

/* ================================ 9 · VERDICT ================================ */
function grade(v,good,ok,higher=true){if(v==null) return 'wait';
  return higher?(v>=good?'ok':v>=ok?'mid':'bad'):(v<=good?'ok':v<=ok?'mid':'bad');}
function renderVerdict(){
  const t=S.card?S.card.test_metrics:null,R=S.res;
  const silent=R.classes?R.classes.find(d=>d.mutation_class==='silent'):null;
  const checks=[
   {c:3,name:'Accuracy on unseen data',d:'Does it classify held-out sequences correctly?',v:t?pct(t.accuracy):null,g:grade(t&&t.accuracy,0.9,0.75)},
   {c:3,name:'Stable across data splits',d:'Cross-validated F1 spread',v:S.card?'± '+(S.card.cross_validation.std*100).toFixed(1)+' pts':null,g:grade(S.card&&S.card.cross_validation.std,0.02,0.05,false)},
   {c:6,name:'Tolerates everyday mutation',d:'Calls that survive 2 random mutations per 100 bases',v:R.tolerance?pct(R.tolerance.tolerance_score,0):null,g:grade(R.tolerance&&R.tolerance.tolerance_score,0.8,0.6)},
   {c:6,name:'Mutation load before it breaks',d:'Mutations per 100 bases until accuracy hits the floor',v:R.dose?(R.dose.tolerance_threshold!=null?R.dose.tolerance_threshold:'never'):null,
    g:R.dose?(R.dose.tolerance_threshold==null?'ok':grade(R.dose.tolerance_threshold,10,5)):'wait'},
   {c:6,name:'Learned real biology',d:'Sensitivity tracks conserved positions (correlation r)',v:R.scan&&R.scan.constraint_agreement.r!=null?'r = '+R.scan.constraint_agreement.r:null,g:grade(R.scan&&R.scan.constraint_agreement.r,0.5,0.3)},
   {c:6,name:'Ignores silent changes',d:'Flip rate for changes that leave the protein identical',v:silent?pct(silent.class_flip_rate,0):null,g:grade(silent&&silent.class_flip_rate,0.05,0.15,false)},
   {c:7,name:'Not fragile to a single edit',d:'Fewest substitutions that flip the selected sequence',v:R.cf?(R.cf.flipped?R.cf.n_edits+' edit'+(R.cf.n_edits>1?'s':''):'no flip in 6'):null,
    g:R.cf?(R.cf.flipped?grade(R.cf.n_edits,3,2):'ok'):'wait'},
   {c:8,name:'Reproducible record saved',d:'Seeds, settings and results written to disk',v:R.report?'saved':null,g:R.report?'ok':'wait'}];
  const ic={ok:'✓',mid:'!',bad:'✕',wait:'·'};
  el('checks').innerHTML=checks.map(k=>`<div class="chk ${k.g}"><div class="ic">${ic[k.g]}</div>
    <div><b>${k.name}</b><span>${k.d} · component ${k.c}</span></div>
    <div class="val">${k.v!=null?k.v:`<button class="btn ghost" data-go="${k.c}">open ${k.c} →</button>`}</div></div>`).join('');
  const done=checks.filter(k=>k.g!=='wait'),score=done.length?done.reduce((a,k)=>a+({ok:1,mid:.5,bad:0}[k.g]),0)/done.length:0;
  const col=score>=0.8?C.green:score>=0.55?C.amber:C.coral;
  el('gauge').innerHTML=`<svg viewBox="0 0 300 190">
    <path d="M30 160 A120 120 0 0 1 270 160" fill="none" stroke="${C.panel2}" stroke-width="22" stroke-linecap="round"/>
    <path d="M30 160 A120 120 0 0 1 270 160" fill="none" stroke="${col}" stroke-width="22" stroke-linecap="round"
      stroke-dasharray="${(377*score).toFixed(1)} 400"/>
    <text x="150" y="140" text-anchor="middle" font-size="54" font-weight="850" fill="${C.ink}">${done.length?Math.round(score*100):'–'}</text>
    <text x="150" y="172" text-anchor="middle" font-size="13" fill="${C.mut}">trust score · ${done.length} of ${checks.length} checks</text></svg>`;
  const FAIL={'Accuracy on unseen data':'it misclassifies too many unseen sequences','Stable across data splits':'its scores vary between data splits',
    'Tolerates everyday mutation':'small random changes often flip it','Mutation load before it breaks':'it breaks under light mutation load',
    'Learned real biology':'it is not reading the biologically important positions','Ignores silent changes':'it reacts to silent changes',
    'Not fragile to a single edit':'a single letter change can flip its verdict','Reproducible record saved':'no record was saved'};
  const bad=done.filter(k=>k.g==='bad').map(k=>FAIL[k.name]);
  el('headline').textContent=done.length<checks.length?`${checks.length-done.length} checks still to run.`
    :bad.length?`${score>=0.8?'Accurate and largely robust':'Accurate'}, but ${bad.join(', and ')}.`
    :score>=0.8?'Accurate, and robust where it matters.':'Accurate, with some robustness caveats.';
  el('subline').textContent=done.length<checks.length?'Run the full audit below, or open a component to run its check yourself.'
    :'Test-set accuracy alone would not have shown this. Every number comes from the frozen model, on the same feature space.';
}
async function runAll(){
  const b=el('runall');b.disabled=true;
  const steps=[['Tolerance',runTolerance],['Positional scan',runScan],['Load sweep',runDose],['Class comparison',runClass],
    ['Counterfactual',runCF],['Report',makeReport]];
  try{for(let i=0;i<steps.length;i++){el('allmsg').innerHTML=`<span class="spin"></span>${i+1}/${steps.length} · ${steps[i][0]}…`;
      await steps[i][1]();renderVerdict();}
    el('allmsg').innerHTML='<b style="color:var(--green)">Audit complete.</b>';
  }catch(e){el('allmsg').innerHTML=`<span style="color:var(--coral)">${esc(e.message)}</span>`;}
  b.disabled=false;
}
ONOPEN[9]=renderVerdict;


/* =========================== NCBI RETRIEVAL (component 4) =========================== */
async function loadPresets(){
  try{
    const r=await api('/fetch/presets');
    el('ncbiPreset').innerHTML='<option value="">— choose a gene —</option>'+
      r.presets.map(p=>`<option value="${p.accession}" title="${esc(p.why)}">${esc(p.label)} · ${p.accession}</option>`).join('');
    S.presets=r.presets;
  }catch(e){ /* presets are optional */ }
}
function showSource(which){
  const n=which==='ncbi';
  el('ncbiPane').classList.toggle('hidden',!n);
  el('benchPane').classList.toggle('hidden',n);
  el('srcNcbi').classList.toggle('on',n);el('srcBench').classList.toggle('on',!n);
}
async function ncbiFetch(){
  const q=el('ncbiQuery').value.trim()||el('ncbiPreset').value;
  if(!q){ el('ncbiOut').innerHTML='<div class="note coral">Type an accession or pick a gene first.</div>'; return; }
  busy(el('ncbiOut'),`asking NCBI for ${esc(q)}…`);
  try{
    const r=await api('/fetch',{query:q});
    S.fetched=r;
    const rec=r.record,pre=(S.presets||[]).find(p=>p.accession.split('.')[0]===rec.accession.split('.')[0]);
    el('ncbiOut').innerHTML=`<div class="stats" style="margin:12px 0">
       ${tile('c3',esc(rec.accession),'accession')}${tile('',rec.length.toLocaleString(),'bases retrieved')}
       ${tile('c6',r.n_windows.toLocaleString(),`windows of ${r.window_size} bases`)}</div>
      <div class="note"><b>${esc(rec.description)}</b><br>Retrieved live from ${esc(rec.source)}.
        ${rec.truncated?' Only the first 100,000 bases were taken.':''}
        ${pre?'<br>'+esc(pre.why):''}</div>
      <div class="row" style="margin-top:12px">
        <div><label class="fld">Window to audit · bases <b id="winlab">1–${r.window_size}</b></label>
          <input type="range" id="winpick" min="0" max="${Math.min(r.windows.length,400)-1}" step="1" value="0"></div>
        <div class="narrow"><button class="btn" id="winload">Load this window</button></div>
      </div>`;
    el('winpick').oninput=e=>{const w=r.windows[+e.target.value];el('winlab').textContent=`${w.start}–${w.end}`;};
    el('winload').onclick=()=>{
      const w=r.windows[+el('winpick').value];
      useSequence(w.sequence,`${rec.accession} · bases ${w.start}–${w.end}`,
        `Real record from NCBI · ${esc(rec.description)} · no class label, so this is a test subject rather than training data.`)
        .catch(e=>oops(el('ncbiOut'),e));
    };
  }catch(e){ oops(el('ncbiOut'),e); }
}

/* ================================ EVENTS ================================ */
function wire(){
  el('k').oninput=e=>el('klab').textContent=e.target.value;
  el('floor').oninput=e=>el('florlab').textContent=e.target.value;
  el('retrain').onclick=()=>retrain().catch(e=>setLive('error: '+esc(e.message),false));
  el('kplay').onclick=playWindow;
  el('seqpick').onchange=e=>{if(e.target.value!=='own') selectSeq(+e.target.value);};
  el('srcBench').onclick=()=>showSource('bench');
  el('srcNcbi').onclick=()=>{showSource('ncbi');if(!S.presets) loadPresets();};
  el('ncbiGo').onclick=ncbiFetch;
  el('ncbiQuery').onkeydown=e=>{if(e.key==='Enter') ncbiFetch();};
  el('ncbiPreset').onchange=e=>{if(e.target.value){el('ncbiQuery').value='';ncbiFetch();}};
  el('frame').onchange=e=>{S.frame=+e.target.value;refresh();};
  el('resetseq').onclick=()=>useSequence(S.base,el('seqTitle').textContent,el('seqOrigin').innerHTML);
  el('seqview').onclick=async e=>{const d=e.target.closest('.base');if(!d) return;
    const i=+d.dataset.i,cur=BASES.indexOf(S.work[i]),nb=BASES[(cur+1)%4];
    S.work=S.work.slice(0,i)+nb+S.work.slice(i+1);S.edits.add(i);await refresh();};
  el('applymut').onclick=()=>doMutate(el('mclass').value);
  el('randmut').onclick=()=>{const o=[...el('mclass').options],c=o[Math.floor(Math.random()*o.length)].value;
    el('mclass').value=c;el('mpos').value=1+Math.floor(Math.random()*(S.work.length-10));doMutate(c);};
  el('runtol').onclick=()=>runTolerance().catch(e=>oops(el('tolout'),e));
  el('runcases').onclick=()=>runCases().catch(e=>oops(el('cases'),e));
  el('runscan').onclick=()=>runScan().catch(e=>el('scanmsg').textContent=e.message);
  el('rundose').onclick=()=>runDose().catch(e=>el('dosemsg').textContent=e.message);
  el('runclass').onclick=()=>runClass().catch(e=>oops(el('classfig'),e));
  el('runcf').onclick=()=>runCF().catch(e=>oops(el('cfout'),e));
  el('mkreport').onclick=()=>makeReport().catch(e=>oops(el('repout'),e));
  el('runall').onclick=runAll;
  el('dljson').onclick=()=>S.report&&download(S.report.experiment_id+'.json',JSON.stringify(S.report.report,null,2),'application/json');
  el('dlmd').onclick=()=>S.report&&download(S.report.experiment_id+'.md',S.report.markdown,'text/markdown');
  el('loaduser').onclick=async()=>{const text=el('userdata').value.trim();
    if(!text){el('profile').insertAdjacentHTML('beforeend','<div class="note coral">Nothing pasted yet.</div>');return;}
    busy(el('profile'),'detecting format and training…');
    try{await afterNewData(await api('/dataset/upload',{text,name:'pasted input'}));}
    catch(e){oops(el('profile'),e);setTimeout(()=>api('/dataset').then(d=>renderProfile(d.profile)),3000);}};
  el('revert').onclick=async()=>{busy(el('profile'),'reloading the benchmark…');
    try{await afterNewData(await api('/dataset/reset',{}));}catch(e){oops(el('profile'),e);}};
  el('labeldemo').onclick=()=>{el('labeldata').value=LABEL_DEMO;};
  el('labelgo').onclick=()=>runLabel().catch(e=>oops(el('labelout'),e));
}

/* ---- label unlabelled DNA with the frozen model (nothing is retrained) ---- */
const LABEL_DEMO='>junction_hidden_at_81\n'+
  'ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT'+
  'AAAAATGATTGTATTTCCTTTCCTCTCCAGACTCTGAGGATTCCTGTTCCTGTACATAAA'+
  'TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT\n'+
  '>plain_window\nCCAGCTGCATCACAGGAGGCCAGCGAGCAGGTCTGTTCCAAGGGCCTTCGAGCCAGTCTG';

async function runLabel(){
  const text=el('labeldata').value.trim();
  if(!text){el('labelmsg').innerHTML='<span style="color:var(--coral)">Nothing pasted yet.</span>';return;}
  el('labelmsg').innerHTML='<span class="spin"></span>reading it with the frozen model…';
  el('labelout').innerHTML='';
  const d=await api('/label',{text});
  el('labelmsg').innerHTML='<b>'+d.n_sequences+'</b> sequence'+(d.n_sequences>1?'s':'')+
    ' labelled by <b>'+nice(d.model)+'</b> over '+d.n_windows+' window'+(d.n_windows>1?'s':'')+
    ' of '+d.width+' bases. Nothing was retrained.';
  el('labelout').innerHTML='<div class="scroll"><table><thead><tr><th>sequence</th><th>length</th>'+
    '<th>call</th><th>confidence</th><th>where</th><th></th></tr></thead><tbody>'+
    d.results.map((r,i)=>'<tr><td>'+esc(r.name)+'</td><td>'+r.length+'</td>'+
      '<td><b>'+esc(r.label)+'</b></td><td>'+(r.confidence*100).toFixed(1)+'%</td>'+
      '<td>'+(r.windows>1?('bases '+r.window_start+'–'+r.window_end):'whole sequence')+
      '</td><td><button class="btn ghost" data-audit="'+i+'">Audit it \u2192</button></td>'+
      '</tr>').join('')+'</tbody></table></div>'+
    '<div class="row" style="margin-top:12px">'+
      '<div class="narrow"><button class="btn" id="labelsend">Use this as a dataset</button></div>'+
      '<div class="narrow"><button class="btn ghost" id="labelcopy">Copy the labelled FASTA</button></div>'+
    '</div><div id="labelhand" class="sub" style="margin-top:8px"></div>';
  // the model read 60-base windows, so those windows - not the long input -
  // are what carries a label forward into the ingestion box.
  const fasta=d.results.map(r=>'>'+r.name.split(/\s+/)[0]+' |'+r.label+'\n'+r.window_sequence).join('\n');
  // one press: the labelled windows become the dataset, are featurised and
  // trained, and the rest of the pipeline follows them. The frozen benchmark
  // model is replaced here - "Use the benchmark" brings it back from cache.
  el('labelsend').onclick=async()=>{
    el('userdata').value=fasta;
    el('labelhand').innerHTML='<span class="spin"></span>featurising and training on '+
      d.n_sequences+' labelled record'+(d.n_sequences>1?'s':'')+'\u2026';
    try{
      const r=await api('/dataset/upload',{text:fasta,name:'labelled by the frozen model'});
      await afterNewData(r);
      el('labelhand').innerHTML='Trained on <b>'+r.profile.n_records+'</b> of your own records. '+
        'Features and Model are showing them now. These labels are the model\u2019s own '+
        'predictions, not ground truth, so anything trained on them inherits its mistakes. '+
        'Press <b>Use the benchmark</b> to put the frozen model back.';
      go(2);
    }catch(e){
      el('labelhand').innerHTML='<span style="color:var(--coral)">'+esc(e.message)+'</span>';
    }
  };
  // send one scored window into phase 2. Nothing is retrained: this is the same
  // path a fetched NCBI window takes - only the sequence under test changes.
  el('labelout').querySelectorAll('[data-audit]').forEach(b=>{
    b.onclick=async()=>{
      const r=d.results[+b.dataset.audit];
      go(4);
      // the picker lists benchmark sequences; say plainly that this is not one
      const pick=el('seqpick');
      if(!pick.querySelector('[value="own"]'))
        pick.insertAdjacentHTML('afterbegin','<option value="own">your labelled sequence</option>');
      pick.value='own';
      await useSequence(r.window_sequence,'Labelled sequence '+r.name,
        'Your own sequence, labelled <b>'+esc(r.label)+'</b> by the frozen model at '+
        (r.confidence*100).toFixed(1)+'% confidence'+
        (r.windows>1?(' (bases '+r.window_start+'–'+r.window_end+' of '+r.length+')'):'')+
        '. Never seen in training.');
    };
  });
  el('labelcopy').onclick=async()=>{
    try{await navigator.clipboard.writeText(fasta);el('labelhand').textContent='Copied.';}
    catch(e){el('labeldata').value=fasta;el('labelhand').textContent='Clipboard blocked; the labelled FASTA is in the box above instead.';}
  };
}
async function boot(){
  buildChrome();wire();go(0);
  try{
    const ds=await api('/dataset');renderProfile(ds.profile);S.ic=ds.information_content||[];
    const mc=await api('/mutation-classes');
    el('mclass').innerHTML=Object.entries(mc.classes).map(([k,v])=>`<option value="${k}" title="${esc(v)}">${nice(k)}</option>`).join('');
    el('h-m').textContent=Object.keys(mc.classes).length;
    S.cases=mc.case_studies;
    await showModel();
    el('mclass').value='silent';
  }catch(e){setLive('error: '+esc(e.message),false);}
}
boot();
