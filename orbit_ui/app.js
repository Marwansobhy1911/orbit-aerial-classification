'use strict';
const q=s=>document.querySelector(s);
const all=s=>document.querySelectorAll(s);
const logo='<svg width="40" height="34" viewBox="0 0 44 36" aria-hidden="true"><g fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="22" cy="18" r="13"/><ellipse cx="22" cy="18" rx="22" ry="6" transform="rotate(-36 22 18)"/></g><circle cx="36" cy="5" r="3.8" fill="currentColor" stroke="#050a14"/></svg>ORBIT';
const icon=x=>'<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+x+'"/></svg>';
const pct=x=>(100*x).toFixed(1)+'%', top=a=>a.indexOf(Math.max(...a));

const popup=q('.popup'), frame=q('.frame'), detail=q('.decision');
const names={vgg:'VGG',resnet:'ResNet',multiscale_se:'MultiScaleSE',convnext:'ConvNeXt',hybrid_vit:'Hybrid ViT'};
const samples={'7a0eea445237':'Harbor','4c3fe94fc4a9':'Beach','f42050e83730':'Farmland',
 '8f7c1d59594b':'River','3772d3a31b72':'Baseball field','00256416b908':'Parking lot'};
const offlineMessage='Orbit is offline. Run python orbit.py --open on this computer, then try again.';
function say(selector,value){
 const el=q(selector);
 if(el.textContent!==value)el.textContent=value;
}
function messageFor(err){
 if(err.name==='TimeoutError')return 'This is taking too long. Please try again.';
 if(err instanceof TypeError||err instanceof DOMException)return offlineMessage;
 if(err instanceof SyntaxError)return 'Orbit returned an unreadable response. Refresh the page and try again.';
 return err.message||'Analysis failed. Try again.';
}
let partialSelection=false;
let priorY=0,originButton,sampleRequest,remaining=[],batchState=null,badFile=null;
function enterView(panel){
 if(frame.style.visibility!=='hidden'){
  priorY=window.scrollY;
  originButton=document.activeElement;
 }
 frame.inert=true;frame.style.visibility='hidden';panel.hidden=false;
 window.scrollTo(0,0);
 document.documentElement.classList.add('result-open');
 panel.scrollTop=0;
}
const label=(j,classes=output.classes)=>classes[j].replaceAll('_',' ').replace(/^./,c=>c.toUpperCase());
const foldCount=s=>Object.values(s.folds).reduce((n,folds)=>n+folds.length,0);
let statusInfo, previousFocus, tab=0, job=0, file, previewUrl, output, modal='';
const batch=q('.batch');
let selection=[], rows=[], busyBatch=false, pending, batchKey, stopping=false, stoppedInstance;
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));

all('.mark').forEach(el=>el.innerHTML=logo);
q('.upload').insertAdjacentHTML('afterbegin',icon('M12 16V3M7 8l5-5 5 5M3 15v5h18v-5'));
q('.mast .models').insertAdjacentHTML('afterbegin',icon('M12 2 2 7l10 5 10-5-10-5ZM2 12l10 5 10-5M2 17l10 5 10-5'));

function showDialog(id,title,html){
 previousFocus=document.activeElement;
 modal=id;
 q('#dialogTitle').textContent=title;
 q('.inside').innerHTML=html;
 frame.inert=detail.inert=batch.inert=true;
 popup.hidden=false;document.documentElement.classList.add('dialog-open');q('.sheet').scrollTop=0;
 q('.close').focus({preventScroll:true});
}
function closeDialog(){
 modal='';
 popup.hidden=true;document.documentElement.classList.remove('dialog-open');
 frame.inert=!detail.hidden||!batch.hidden;
 detail.inert=batch.inert=false;
 const fallback=!batch.hidden?q('.cancel'):!detail.hidden?q('.back'):q('.upload');
 const target=previousFocus?.matches('button:enabled, a, summary')&&previousFocus.getClientRects().length?previousFocus:fallback;
 target.focus({preventScroll:true});
}
popup.onkeydown=e=>{
 if(e.key!=='Tab')return;
 const targets=[...popup.querySelectorAll('button:enabled,a[href],summary')].filter(t=>t.getClientRects().length);
 if(e.shiftKey&&document.activeElement===targets[0]){e.preventDefault();targets.at(-1).focus()}
 else if(!e.shiftKey&&document.activeElement===targets.at(-1)){e.preventDefault();targets[0].focus()}
};
q('.close').onclick=closeDialog;
popup.onclick=e=>{if(e.target===popup)closeDialog()};
q('.about').onclick=()=>showDialog('about','How Orbit works',
 '<div class="aboutcopy"><p><strong>1. Pick aerial photos.</strong> Select or drop one or more JPG or PNG files, each up to 12 MB, 25 megapixels and 16,384 pixels per side. Use a still image with visible content.</p>'+
 '<p><strong>2. Get a prediction.</strong> Five models look at the whole image and combine their scores to pick one of 11 aerial scenes.</p>'+
 '<p><strong>3. Inspect the result.</strong> Confidence shows how strongly the models favor a scene. Even an unrelated photo will receive a prediction.</p>'+
 '<p><strong>4. Save your results.</strong> Download a CSV with one prediction per file. Each image ID is its filename without the extension. Photos and results stay on this device.</p></div>'+
 '<div class="small">Earth maps by <a href="https://www.solarsystemscope.com/textures/" target="_blank" rel="noopener noreferrer">Solar System Scope</a> · <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener noreferrer">CC BY 4.0</a>. Adapted lighting and projection.</div>');

// Show the same scan on the home screen and while a selected job waits.
function renderStartup(s){
 const active=!!s?.checking;
 const scan=s?.loading;
 const indexed=active&&scan?.total>0&&Object.hasOwn(names,scan.model);
 const fraction=indexed?Math.round(100*scan.done/scan.total):null;
 const title=indexed?'Preparing '+names[scan.model]:s?.version?'Updating models…':'Starting Orbit…';
 q('.intro .minor').hidden=active;
 q('.batch .progress').hidden=active;
 for(const box of all('.startup')){
  box.hidden=!active;
  if(!active)continue;
  const bar=box.querySelector('.track');
  box.querySelector('strong').textContent=title;
  box.querySelector('b').textContent=indexed?fraction+'%':'';
  box.querySelector('.checked').textContent=indexed?scan.done+' of '+scan.total+' files checked':'';
  if(indexed)bar.setAttribute('aria-valuenow',fraction);
  else bar.removeAttribute('aria-valuenow');
  bar.querySelector('i').style.width=indexed?fraction+'%':'';
 }
}
function statusText(s){
 if(!s)return 'Starting…';
 if(s.offline)return 'Start Orbit to reconnect';
 if(s.preview)return 'Preview only. Open Models for setup.';
 if(s.fatal)return 'Startup failed';
 if(s.checking)return 'Preparing models…';
 return s.ready?'Local inference':'Check models';
}
function updateModels(){
 const s=statusInfo;
 q('.engine').textContent=statusText(s);
 const stop=q('.stop');
 const stopped=stoppedInstance&&(s?.offline||s?.instance===stoppedInstance);
 stop.disabled=!s||s.offline||s.checking||s.busy||busyBatch||(!detail.hidden&&!q('.running').hidden)||stopping||!!stopped;
 if(stopped)stop.textContent='Stopped · run python orbit.py --open to restart';
 else if(stopping)stop.textContent='Stopping…';
 else if(!stop.dataset.failed)stop.textContent='Stop local server';
 const complete=!!s&&!s.offline&&!s.fatal&&!s.checking;
 const missing=[],partial=[];
 const lines=Object.entries(names).map(([key,n])=>{
  const used=s?.folds?.[key]||[],weight=s?.weights?.[key];
  const gaps=[0,1,2,3,4].filter(i=>!used.includes(i));
  if(complete&&gaps.length){
   missing.push(n+' — '+gaps.map(i=>key+'_fold'+i+'.weights.h5').join(', '));
   if(used.length)partial.push(n);
  }
  const availability=complete?(used.length===5?'5/5 folds':used.length?used.length+'/5 folds':'Unavailable'):'…';
  return '<div class="model-line"><b>'+n+'</b><span>'+(complete&&weight?pct(weight)+' share':'')+'</span><span class="'+(complete&&gaps.length?'warning':'')+'">'+availability+'</span></div>';
 }).join('');
 const modelTable=q('.model-table');
 modelTable.hidden=!complete;
 if(modelTable.innerHTML!==lines)modelTable.innerHTML=lines;
 const info=!s||s.checking?'Checking local model files. You can select images while you wait.':
  s.preview?'Train the five models as described in the README, then restart ORBIT to enable predictions.':s.offline?offlineMessage:s.fatal?'Orbit could not start. Check the project files and reopen the app.':
  !s.ready?'Some models are unavailable. Check setup below.':
  foldCount(s)+' of 25 checkpoints verified. Each model averages its available folds before blending.';
 say('.model-info',info);
 const altered=!!s?.alternate?.length;
 const warn=[];
 if(partial.length)warn.push(partial.join(', ')+(partial.length===1?' is':' are')+' running with fewer model files.');
 if(complete&&s.ready&&altered)warn.push('Local ConvNeXt weights differ from the competition version.');
 say('.version-note',complete&&altered?'These files passed separate checks against local reference predictions.':'');
 if(complete&&Object.keys(s.errors||{}).length)warn.push('A file needs attention. See setup below.');
 q('.local-warning').hidden=!warn.length;
 say('.local-warning',warn.join(' '));
 say('.guide',complete?foldCount(s)+' of 25 verified files. '+(missing.length?'Add the following files to outputs/weights. Orbit checks every 4 seconds.\n\n'+missing.join('\n'):'All folds are available.'):'');
 say('.inline-error',Object.entries(s?.errors||{}).map(([n,msg])=>n+' — '+msg).join('\n'));
 q('.location').hidden=!complete;
}
function openModels(){
 showDialog('models','Models',
  '<div class="engine small"></div><div class="model-start"></div><p class="model-info small"></p><div class="model-table"></div>'+
  '<div class="card-note local-warning"></div>'+
  '<details class="setup"><summary>Advanced settings</summary>'+
  '<div class="guide note"></div><div class="small version-note"></div><div class="inline-error small"></div>'+
  '<div class="location"><code class="folder">outputs/weights</code><button>Copy path</button></div>'+
  '<button class="textlink stop">Stop local server</button></details>');
 q('.model-start').append(q('.intro .startup').cloneNode(true));
 updateModels();
 q('.stop').onclick=async e=>{
  const btn=e.currentTarget;
  if(!confirm('Stop Orbit on this computer? Run python orbit.py --open to start it again.'))return;
  stopping=true;
  const instance=statusInfo.instance;
  updateModels();
  try{
   const res=await fetch('/api/stop',{method:'POST',headers:{'X-Orbit':'local'},signal:AbortSignal.timeout(8000)});
   if(!res.ok)throw Error();
   stoppedInstance=instance;
   delete btn.dataset.failed;
  }catch{btn.dataset.failed='1';btn.textContent='Could not stop. Try again.'}
  finally{stopping=false;if(modal==='models')updateModels()}
 };
 q('.location button').onclick=async e=>{
  const btn=e.currentTarget;
  try{
   const res=await fetch('/api/copy-path',{method:'POST',headers:{'X-Orbit':'local'}});
   if(!res.ok)throw Error();
   await navigator.clipboard.writeText((await res.json()).folder);btn.textContent='Copied';
  }catch{btn.textContent='Copy failed'}
  setTimeout(()=>{btn.textContent='Copy path'},2000);
 };
}
all('.models').forEach(btn=>btn.onclick=openModels);

let sampleSet=null, retrySamplesAt=0;
function makeSamples(ids){
 const key=ids.join('/');
 if(key===sampleSet&&(!retrySamplesAt||Date.now()<retrySamplesAt))return;
 sampleSet=key;retrySamplesAt=0;
 const wrap=q('.samples'),run=q('.run-all');
 wrap.replaceChildren();
 function refresh(){
  const ready=[...wrap.querySelectorAll('button')].map(btn=>btn.dataset.id);
  run.hidden=ready.length<2;
  run.textContent='Run all '+ready.length+' ↗';
  run.onclick=()=>fetchSamples(ready);
  say('.sample-label',ready.length?'Try a sample':'No samples available');
 }
 for(const id of ids){
  if(!Object.hasOwn(samples,id))continue;
  const btn=document.createElement('button'),img=new Image(),cap=document.createElement('span');
  btn.className='sample';btn.dataset.id=id;
  img.alt='';img.draggable=false;
  img.onerror=()=>{if(btn.isConnected){btn.remove();refresh();retrySamplesAt=Date.now()+30000}};
  img.src='/sample/'+id+'.jpg';
  cap.textContent=samples[id];btn.append(img,cap);wrap.append(btn);
  btn.onclick=()=>fetchSamples([id]);
 }
 refresh();
}
async function fetchSamples(ids){
 if(sampleRequest||modal)return;
 const seq=++job;
 const controller=sampleRequest=new AbortController();
 const timer=setTimeout(()=>controller.abort(),15000);
 say('.file-note','Opening samples…');
 q('.shelves').setAttribute('aria-busy','true');
 all('.samples button,.run-all').forEach(btn=>btn.setAttribute('aria-disabled','true'));
 try{
  const files=await Promise.all(ids.map(async id=>{
   const res=await fetch('/sample/'+id+'.jpg',{signal:controller.signal});
   if(!res.ok)throw Error('Choose another sample or upload your own image.');
   return new File([await res.blob()],id+'.jpg',{type:'image/jpeg'});
  }));
  if(seq===job&&!modal)choose(files);
 }catch(err){
  if(seq===job&&!modal)showDialog('missing','Sample unavailable',messageFor(err));
 }finally{
  clearTimeout(timer);sampleRequest=null;
  q('.shelves').removeAttribute('aria-busy');
  all('.samples button,.run-all').forEach(btn=>btn.removeAttribute('aria-disabled'));
  say('.file-note',statusInfo?.checking?'':statusText(statusInfo));
 }
}
function modelKey(s){
 if(typeof s?.instance!=='string'||!s.instance.trim()||!Number.isSafeInteger(s.version)||s.version<0)return null;
 return s.instance+'/'+s.version;
}
function updateFreshness(){
 const current=statusInfo?.ready&&!statusInfo.checking?modelKey(statusInfo):null;
 q('.changes').hidden=!current||!output||modelKey(output)===current;
 q('.batch-changes').hidden=!current||!batchKey||batchKey===current;
}
async function readStatus(signal){
 const res=await fetch('/api/status',{signal});
 if(!res.ok)throw TypeError();
 const s=await res.json();
 if(s?.app!=='orbit-local'||!modelKey(s)||!Array.isArray(s.samples)||!s.folds||
    !Object.values(s.folds).every(Array.isArray)||
    (s.ready&&Object.keys(names).some(key=>!s.folds[key]?.length)))throw TypeError();
 return s;
}
async function poll(){
 try{
  const wasOffline=statusInfo?.offline;
  try{statusInfo=await readStatus(AbortSignal.timeout(8000))}
  catch{statusInfo={offline:true,folds:{}}}
  const s=statusInfo;
  if(!s.offline){
   if(wasOffline)sampleSet='reconnected';
   makeSamples(s.samples);
  }
  q('.upload').disabled=!!s.preview;
  q('.upload-hint').hidden=!!s.preview;
  const count=Object.values(s.folds).filter(f=>f.length).length;
  say('.counter',s.offline?'Offline':s.checking?'Loading':count+'/5');
  q('.live').className='live '+(s.checking?'':s.ready?'online':'bad');
  if(!sampleRequest)say('.file-note',s.checking?'':statusText(s));
  renderStartup(s);
  if(modal==='models')updateModels();
  updateFreshness();
 }finally{setTimeout(poll,statusInfo?.checking?250:2500)}
}

function draw(){
 const s=output,win=top(s.scores),score=s.scores[win];
 q('.predtitle').textContent=label(win);
 q('.value').textContent=pct(score);
 q('.answer .track i').style.width=(100*score)+'%';
 all('.switches button').forEach((b,i)=>b.setAttribute('aria-pressed',String(tab===i)));
 const list=q('.list');
 list.replaceChildren();
 const rows=tab===0?Object.entries(names).map(([k,n])=>{
  const v=s.votes[k],t=top(v);
  return [n,label(t),pct(v[t]),s.folds[k].length+'/5',t!==win];
 }):s.scores.map((p,j)=>[label(j),p,pct(p)]).sort((a,b)=>b[1]-a[1]).slice(0,5);
 for(const [title,mid,val,meta,disagree] of rows){
  const el=document.createElement('div');
  el.className='model-line';el.setAttribute('role','listitem');
  const left=document.createElement('span'),center=document.createElement('span'),right=document.createElement('b');
  left.textContent=title;
  if(meta){
   center.textContent=mid;
   if(disagree){center.className='warning';const mark=document.createElement('span');mark.className='sr';mark.textContent=' (different prediction)';center.append(mark)}
  }else{
   center.className='track';const bar=document.createElement('i');
   bar.style.width=100*mid+'%';center.append(bar);
  }
  right.textContent=val;el.append(left,center,right);list.append(el);
 }
 const agrees=Object.values(s.votes).filter(v=>top(v)===win).length;
 say('.summary',agrees===1?'1 of 5 models chose this scene':agrees===0?'Combined prediction':agrees+' of 5 models agree');
 say('.announcement',label(win)+' · '+pct(score)+' confidence');
 updateFreshness();
}
all('.switches button').forEach((btn,i)=>btn.onclick=()=>{tab=i;draw()});
function release(){
 if(previewUrl)URL.revokeObjectURL(previewUrl);
 previewUrl=null;
}
function reset(){
 const y=priorY;
 document.documentElement.classList.remove('result-open');
 releaseRows();batchState=null;badFile=null;remaining=[];partialSelection=false;

 job++;pending?.abort();output=null;file=null;release();
 selection=[];rows=[];busyBatch=false;batchKey=null;
 batch.hidden=true;q('.batch-rows').replaceChildren();
 q('.snap img').removeAttribute('src');q('input').value='';
 detail.hidden=true;frame.inert=false;frame.style.visibility='';
 window.scrollTo(0,y);
 const target=originButton?.matches('button:enabled')&&originButton.isConnected?originButton:q('.upload');
 target.focus({preventScroll:true});
}
function leaveResults(){
 if(busyBatch&&!confirm('Stop analyzing these images? Progress will be lost.'))return false;
 reset();return true;
}
q('.back').onclick=q('.cancel').onclick=leaveResults;
document.addEventListener('keydown',e=>{
 if(e.key==='Escape'){
  if(!q('.dragging').hidden){clearDrop();return}
  if(modal)closeDialog();
  else if(!detail.hidden||!batch.hidden)leaveResults();
 }
});
async function requestJSON(path,options={},group=[]){
 pending?.abort();
 const controller=pending=new AbortController();
 const timer=setTimeout(()=>controller.abort('timeout'),120000);
 try{
  for(let i=0;;i++){
   const res=await fetch(path,{...options,signal:controller.signal});
   if(res.status===429&&i<3){
    await res.body?.cancel();
    const slot=batch.hidden?'.busytitle':'.batch-note',previous=q(slot).textContent;
    say(slot,'Waiting for another analysis to finish…');
    try{
     do{
      await sleep(500);
     }while((await readStatus(controller.signal)).busy);
    }finally{
     if(pending===controller)say(slot,previous);
    }
    continue;
   }
   const data=await res.json().catch(()=>null);
   if(!res.ok){
    const name=group[data?.index]?.name;
    const err=Error((name?name+' — ':'')+(data?.error||'Orbit could not complete this request. Try again.'));
    if(res.status===400&&Number.isInteger(data?.index))err.invalid=group[data.index]||true;
    throw err;
   }
   if(!data)throw Error('Invalid response from Orbit. Run again.');
   return data;
  }
 }catch(err){
  if(controller.signal.reason==='timeout')throw Error('Analysis timed out. Please try again.');
  throw err;
 }finally{
  clearTimeout(timer);
  if(pending===controller)pending=null;
 }
}
function checkScores(scores,classes){
 if(!Array.isArray(classes)||classes.length!==11||new Set(classes).size!==classes.length||!classes.every(s=>typeof s==='string'&&/^[a-z_]+$/.test(s))||
    !Array.isArray(scores)||scores.length!==classes.length||
    !scores.every(s=>Number.isFinite(s)&&s>=0&&s<=1.0001)||Math.abs(scores.reduce((x,y)=>x+y,0)-1)>.001){
  throw Error('Incomplete prediction. Run again.');
 }
}
async function analyze(image){
 pending?.abort();
 const seq=++job;
 file=image;tab=0;output=null;
 release();
 say('.saved-one','');say('.announcement','');
 q('.snap').classList.remove('empty');
 const preview=q('.snap img');
 preview.hidden=true;
 previewUrl=URL.createObjectURL(image);
 preview.onload=()=>{if(seq===job)preview.hidden=false};
 preview.onerror=()=>{if(seq===job){preview.hidden=true;q('.snap').classList.add('empty')}};
 preview.src=previewUrl;
 q('.snap small').textContent=image.name;
 enterView(detail);
 q('.back').focus({preventScroll:true});
 q('.answer').hidden=q('.failure').hidden=true;
 q('.snap').classList.add('busy');
 q('.running').hidden=false;
 try{
  while(!statusInfo||statusInfo.checking){
   say('.busytitle','Image queued');
   say('.busydetail','Your image will be analyzed automatically.');
   await sleep(300);if(seq!==job)return;
  }
  if(statusInfo.offline)throw Error(offlineMessage);
  if(!statusInfo.ready)throw Error('Open Models to check which models are unavailable.');
  q('.busytitle').textContent='Analyzing your image…';
  q('.busydetail').textContent='Running five models on this computer.';
  const data=await requestJSON('/api/predict',{method:'POST',body:image,headers:{'X-Orbit':'local'}});
  if(seq!==job)return;
  if(!modelKey(data))throw Error('Model version unavailable. Reload Orbit and try again.');
  checkScores(data.scores,data.classes);
  for(const k in names)checkScores(data.votes?.[k],data.classes);
  output=data;draw();q('.answer').hidden=false;
 }catch(err){
  if(seq!==job)return;
  q('.problem').textContent=messageFor(err);
  q('.retry').textContent=err.invalid?'Choose another image':'Try again';
  q('.retry').onclick=err.invalid?()=>{reset();q('input').click()}:()=>analyze(file);
  q('.failure').hidden=false;
 }finally{
  if(seq===job){q('.running').hidden=true;q('.snap').classList.remove('busy')}
 }
}
q('.rerun').onclick=()=>analyze(file);
q('.upload').onclick=()=>q('input').click();

const stem=f=>f.name.replace(/\.[^.]+$/,'');
const safeId=id=>id.trim().length>0&&!/^[\s\uFEFF]*[=+@-]|[\x00-\x1f]/.test(id);
function choose(files){
 if(!files.length||modal)return;
 if(!batch.hidden||!detail.hidden){
  if(!busyBatch&&!confirm('Replace these results with the new images?'))return;
  if(!leaveResults())return;
 }
 job++;
 q('input').value='';
 const supported=f=>['image/jpeg','image/png'].includes(f.type)||(!f.type&&/\.(jpe?g|png)$/i.test(f.name));
 const invalid=files.find(f=>!supported(f)||!f.size||f.size>12*1024*1024);
 if(invalid){
  showDialog('format','Check your images',!invalid.size?'Select image files instead of folders or empty files.':
   invalid.size>12*1024*1024?'This file is larger than 12 MB. Resize it and try again.':'Select a JPG or PNG file.');
  q('.inside').append(document.createElement('br'),invalid.name);
  return;
 }
 const ids=new Set();
 for(const f of files){
  const id=stem(f);
  if(!safeId(id)||ids.has(id)){
   showDialog('format','Rename this file',ids.has(id)?
    'Each image needs a unique filename before the extension.':
    'Choose a non-empty name without control characters or a leading =, +, - or @.');
   q('.inside').append(document.createElement('br'),f.name);
   return;
  }
  ids.add(id);
 }
 if(files.length===1)return analyze(files[0]);
 selection=files;
 runBatch();
}
q('input').onchange=e=>choose([...e.target.files]);
function clearDrop(){q('.dragging').hidden=true}
window.ondragover=e=>{
 e.preventDefault();
 if(!modal&&e.dataTransfer.types.includes('Files'))q('.dragging').hidden=false;
};
window.ondragleave=e=>{if(!e.relatedTarget)clearDrop()};
window.ondragend=clearDrop;
window.addEventListener('blur',clearDrop);
window.ondrop=e=>{
 if(statusInfo?.preview){e.preventDefault();return}
 e.preventDefault();clearDrop();
 if(!modal&&e.dataTransfer.types.includes('Files')){
  if(!e.dataTransfer.files.length||[...e.dataTransfer.items].some(item=>item.webkitGetAsEntry?.()?.isDirectory)){
   return showDialog('format','Choose image files','Open the folder and select the JPG or PNG files inside.');
  }
  choose([...e.dataTransfer.files]);
 }
};

function saveCSV(records,name='submission.csv'){
 const escape=s=>/[",\r\n]/.test(s)?'"'+s.replaceAll('"','""')+'"':s;
 const csv=['image_id,label',...records.map(r=>escape(r.id)+','+escape(r.label))].join('\r\n')+'\r\n';
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
 a.download=name;
 document.body.append(a);a.click();a.remove();
 say(batch.hidden?'.saved-one':'.saved-batch','Download requested · '+name);
 setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
q('.save-one').onclick=()=>saveCSV([{id:stem(file),label:output.classes[top(output.scores)]}]);
q('.save').onclick=()=>{if(!busyBatch&&batchKey&&rows.length===selection.length)saveCSV(rows,q('.save').dataset.filename)};
q('.restart').onclick=q('.repeat').onclick=()=>runBatch();
q('.exclude').onclick=()=>{
 if(!badFile||busyBatch)return;
 partialSelection=true;
 selection=selection.filter(f=>f!==badFile);
 remaining=remaining.filter(f=>f!==badFile);
 runBatch(true);
};

function batchProgress(total){
 say('.batch-title h2',rows.length===total?total+(total===1?' image analyzed':' images analyzed'):rows.length+' / '+total+' images');
 q('.progress i').style.width=100*rows.length/total+'%';
 q('.progress').setAttribute('aria-valuemax',String(total));
 q('.progress').setAttribute('aria-valuenow',String(rows.length));
 const step=Math.floor(10*rows.length/total);
 say('.progress-note',step===10?'All images analyzed. CSV ready.':step*10+'% analyzed');
}
function releaseRows(){
 for(const row of rows)URL.revokeObjectURL(row.url);
 q('.batch-rows').replaceChildren();rows=[];
}
function appendResult(image,scores,classes){
 const j=top(scores),url=URL.createObjectURL(image);
 rows.push({id:stem(image),label:classes[j],url});
 const line=document.createElement('div');
 line.className='batch-line';line.setAttribute('role','row');
 for(const [i,val] of [image.name,label(j,classes),pct(scores[j])].entries()){
  const cell=document.createElement('span');
  cell.setAttribute('role','cell');
  if(i===0){
   const img=new Image(),text=document.createElement('bdi');
   img.alt='';img.loading='lazy';img.decoding='async';img.draggable=false;img.src=url;
   text.textContent=val;cell.append(img,text);
  }else cell.textContent=val;
  line.append(cell);
 }
 q('.batch-rows').append(line);
}

// Bound both the browser payload and GPU batch. Filenames stay in the browser.
function* chunks(files){
 let group=[], size=0;
 for(const f of files){
  if(group.length===8||(group.length&&size+f.size>24*1024*1024)){
   yield group;group=[];size=0;
  }
  group.push(f);size+=f.size;
 }
 if(group.length)yield group;
}
async function runBatch(resume=false){
 pending?.abort();
 const seq=++job, total=selection.length;
 const note=q('.batch-note'),save=q('.save'),error=q('.batch-error');
 enterView(batch);
 q('.cancel').textContent='Cancel';
 q('.cancel').focus({preventScroll:true});
 busyBatch=save.disabled=error.hidden=true;
 badFile=batchKey=null;updateFreshness();
 q('.exclude').hidden=true;
 say('.saved-batch','');
 if(!resume){
  releaseRows();
  batchState={official:false,version:null,classes:null,custom:false};
  remaining=[...selection];
 }
 const state=batchState;
 batchProgress(total);
 note.textContent='Your images will be analyzed automatically.';
 const format=q('.batch .format');
 format.classList.remove('warning');
 format.textContent='CSV columns · image_id, label';
 save.dataset.filename='submission.csv';save.textContent='Download CSV ↓';
 try{
  while(!statusInfo||statusInfo.checking){await sleep(300);if(seq!==job)return}
  if(!statusInfo.ready)throw Error(statusInfo.offline?offlineMessage:'Open Models to check which models are unavailable.');
  if(total===1100&&!resume){
   const ids=await requestJSON('/api/test-ids');
   if(seq!==job)return;
   const byId=new Map(selection.map(f=>[stem(f),f]));
   const valid=Array.isArray(ids)&&ids.length===total&&new Set(ids).size===total&&
    ids.every(id=>typeof id==='string'&&id.trim().length>0);
   state.official=valid&&ids.every(id=>byId.has(id));
   if(state.official)remaining=ids.map(id=>byId.get(id));
   else state.custom=valid?'Missing competition ID '+ids.find(id=>!byId.has(id)):'No valid competition template';
  }
  if(partialSelection){state.official=false;state.custom='One or more images were excluded'}
  if(state.custom){
   save.dataset.filename='predictions.csv';save.textContent='Download custom CSV ↓';
   format.classList.add('warning');
   format.textContent=state.custom+' · Custom results only · predictions.csv';
  }
  for(const group of chunks(remaining)){
   note.textContent='Analyzing images '+(rows.length+1)+'–'+(rows.length+group.length)+' of '+total;
   const data=await requestJSON('/api/predict',{
    method:'POST',body:new Blob(group),
    headers:{'X-Orbit':'local','X-Orbit-Lengths':group.map(f=>f.size).join(',')}
   },group);
   if(seq!==job)return;
   const key=modelKey(data);
   if(!key)throw Error('Model version unavailable. Reload Orbit and try again.');
   if(state.version&&state.version!==key)throw Error('Weights changed during analysis. Run again to use one set of models.');
   if(!Array.isArray(data.scores)||data.scores.length!==group.length)throw Error('Incomplete results. Run again.');
   data.scores.forEach(scores=>checkScores(scores,data.classes));
   const mapping=JSON.stringify(data.classes);
   if(state.classes&&state.classes!==mapping)throw Error('Scene labels changed. Please run the full batch again.');
   state.classes=mapping;state.version=key;
   group.forEach((image,i)=>appendResult(image,data.scores[i],data.classes));
   batchProgress(total);
  }
  if(rows.length!==total)throw Error('Incomplete results. Run again.');
  note.textContent=state.official?'CSV ready · Competition order':'CSV ready · One row per image';
  if(!state.custom)format.textContent='submission.csv · image_id, label';
  batchKey=state.version;updateFreshness();save.disabled=false;
 }catch(err){
  if(seq!==job)return;
  if(err.invalid instanceof File&&total>1){
   badFile=err.invalid;
   const processed=new Set(rows.map(row=>row.id));
   remaining=remaining.filter(f=>!processed.has(stem(f)));
   q('.exclude').hidden=false;
  }
  note.textContent='Analysis stopped · CSV not ready';
  q('.batch-error span').textContent=messageFor(err);
  error.hidden=false;
 }finally{
  if(seq===job){busyBatch=false;q('.cancel').textContent='← New images'}
 }
}
for(const host of ['.running .busydetail','.batch .progress']){
 q(host).before(q('.intro .startup').cloneNode(true));
}
poll();
