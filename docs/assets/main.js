import {Scene} from './scene.js';

const get=id=>document.getElementById(id);
const fileUrls=new Map(), framesCache=new Map();
const lensNames={baseline:'原实拍机位',coarse:'首轮推荐',expanded:'总可见面积优先',occlusion:'互挡优先试拍',iterative:'查看迭代搜索'};
const modeNames={orbit:'自由观察',current:'原镜头',candidate:'候选镜头'};
const codes=['008','011','013','014'];
const signed=n=>(n<0?'−':'+')+Math.abs(n).toFixed(2);
const pct=n=>(n*100).toFixed(2)+'%';
const time=n=>String(Math.floor(n/60)).padStart(2,'0')+':'+String(Math.floor(n%60)).padStart(2,'0');
const angle=n=>Math.abs(n).toFixed(2).replace(/\.?0+$/,'')||'0';
const video=get('video');
let library,stage,clip,code,rows=[],current=0,lens,mode='orbit',playing=false,rate=1;
let loadId=0,frameId=-1,tickId=0,lastTick=0,localReady=false;

function rowAt(t){
  const stamp=t*1000;let lo=0,hi=rows.length-1;
  while(lo<hi){const mid=Math.ceil((lo+hi)/2);if(rows[mid][0]<=stamp)lo=mid;else hi=mid-1;}
  return lo;
}
function paint(force=false){
  if(!clip)return;
  get('clock').textContent=time(current)+' / '+time(clip.duration);
  get('seek').value=current;
  if(rows.length){
    const idx=rowAt(current);
    if(force||idx!==frameId){frameId=idx;stage?.frame(rows[idx],get('shape').value==='detailed');}
  }
}
function setTime(next){
  if(!clip)return;
  current=Math.max(0,Math.min(clip.duration,next));
  if(localReady&&Math.abs(video.currentTime-current)>.035)video.currentTime=Math.min(current,video.duration);
  paint();
}
function pause(){
  playing=false;cancelAnimationFrame(tickId);video.pause();get('play').textContent='播放';get('play').setAttribute('aria-label','播放');
}
function tick(now){
  if(!playing)return;
  current=localReady?video.currentTime:Math.min(clip.duration,current+Math.max(0,(now-lastTick)/1000)*rate);
  lastTick=now;paint();
  if(current>=clip.duration-.01||(localReady&&video.ended)){pause();return;}
  tickId=requestAnimationFrame(tick);
}
async function play(){
  if(playing){pause();return;}
  if(!rows.length)return;
  if(current>=clip.duration-.1)setTime(0);
  if(localReady){
    video.playbackRate=rate;
    try{await video.play();}catch{get('media-error').textContent='本地录像无法播放。请重新选择，或返回参考帧使用三维时钟。';return;}
  }
  playing=true;lastTick=performance.now();get('play').textContent='暂停';get('play').setAttribute('aria-label','暂停');tickId=requestAnimationFrame(tick);
}
function setView(next){
  mode=next;for(const b of get('views').querySelectorAll('button'))b.setAttribute('aria-pressed',String(b.dataset.view===mode));
  get('view-label').textContent=modeNames[mode];get('hint').textContent=mode==='orbit'?'拖动旋转，滚轮缩放':mode==='candidate'?'固定候选镜头 · 水平视场 90°':'随实拍时刻转动 · 水平视场 90°';
  if(lens)stage?.apply(mode,lens);paint(true);
}
function selectLens(switchView=false){
  if(!clip)return;
  const key=get('pose').value, iter=key==='iterative',step=Number(get('step').value||0);
  const steps=clip.iterations||[];
  lens=iter?steps[step]:clip.poses[key];
  get('steps').hidden=!iter;
  const [x,y,h]=lens.position,parts=[];
  if(x)parts.push((x<0?'左移 ':'右移 ')+Math.abs(x).toFixed(2)+' m');
  if(y)parts.push((y<0?'后退 ':'前移 ')+Math.abs(y).toFixed(2)+' m');
  get('position').textContent=(parts.length?parts.join('，'):'原地')+'，高 '+h.toFixed(2)+' m';
  get('aim').textContent=(Math.abs(lens.yaw)<.005?'正前方':(lens.yaw<0?'左转 ':'右转 ')+angle(lens.yaw)+'°')+'，'+(lens.pitch<0?'上仰 ':'下俯 ')+angle(lens.pitch)+'°';
  get('score').textContent=pct(lens.score);get('loss').textContent=pct(lens.loss);
  get('metric-note').textContent='主样本模型面积，行人与机动车各占一半。';
  const verdict=get('validation');verdict.hidden=true;
  if(iter){
    if(step===steps.length-1){
      const v=clip.holdout;
      verdict.hidden=false;
      verdict.textContent='未参与选位的 +3.75 秒样本，相对迭代起点：互挡损失'+(v.occ>=0?'下降 ':'增加 ')+Math.abs(v.occ).toFixed(3)+' 个百分点，总可见面积变化 '+signed(v.vis)+' 个百分点。'+(v.occ>0?'建议同场试拍核对这项细微变化。':'现场优先保留互挡优先试拍机位。');
    }else{
      get('metric-note').textContent=(step===0?'迭代起点使用上一轮互挡优先机位。':lens.accepted?'本轮接受新姿态。':'本轮沿用上一姿态。')+'显示选位主样本得分。';
    }
  }
  if(switchView)setView('candidate');else setView(mode);
}
function unsetMedia(){
  localReady=false;video.pause();video.removeAttribute('src');video.load();
  video.hidden=true;get('poster').hidden=false;get('unload').hidden=true;
  get('media-note').textContent='公众页面显示该路口的固定参考帧。选择对应录像，可与上方模型同步播放。文件只在本机浏览器中读取。';
  get('media-error').textContent='';
}
function adoptFile(){
  unsetMedia();
  if(!fileUrls.has(code))return;
  video.src=fileUrls.get(code);
  get('unload').hidden=false;get('media-error').textContent='正在读取本地录像…';
  video.load();
}
video.addEventListener('loadedmetadata',()=>{
  if(!fileUrls.has(code)||video.currentSrc!==fileUrls.get(code))return;
  if(!Number.isFinite(video.duration)||Math.abs(video.duration-clip.duration)>2){
    get('media-error').textContent='录像时长与本段不符。请选择对应的完整原片或同步代理文件。';
    return;
  }
  localReady=true;video.hidden=false;get('poster').hidden=true;get('media-error').textContent='';
  get('media-note').textContent='已载入本地录像。使用上方的播放、速度和进度控制同步查看。';
  video.currentTime=current;video.playbackRate=rate;
  if(playing){pause();}
});
video.addEventListener('error',()=>{
  if(video.currentSrc&&fileUrls.has(code)){
    localReady=false;video.hidden=true;get('poster').hidden=false;pause();
    get('media-error').textContent='浏览器无法解码此文件。可选用同段 H.264 MP4，三维回放仍可单独播放。';
  }
});
async function selectClip(next,updateHash=true){
  const request=++loadId;pause();rows=[];frameId=-1;
  code=next;clip=library.clips[code];current=clip.reference;
  get('play').disabled=true;get('seek').max=clip.duration;
  for(const b of get('clips').children)b.setAttribute('aria-pressed',String(b.dataset.clip===code));
  get('poster').src='./assets/reference-'+code+'.jpg';get('poster').alt='GX010'+code+' '+clip.name+'的实拍参考帧';
  get('ref-time').textContent='GX010'+code+'　参考帧 '+time(clip.reference);
  get('events').replaceChildren();
  for(const [sec,label] of clip.events){
    const b=document.createElement('button');b.textContent=time(sec)+'　'+label;b.onclick=()=>setTime(sec);get('events').append(b);
  }
  get('pose').replaceChildren();
  for(const [key,label] of Object.entries(lensNames))if(clip.poses[key]||key==='iterative'&&clip.iterations){
    get('pose').add(new Option(label,key));
  }
  get('pose').value='occlusion';get('step').replaceChildren();
  (clip.iterations||[]).forEach((s,i)=>get('step').add(new Option(i===0?'起点':('第 '+i+' 轮'+(i===clip.iterations.length-1?' · 最终候选':s.accepted?' · 已更新':' · 保持')),String(i))));
  if(clip.iterations)get('step').value=String(clip.iterations.length-1);
  lens=null;stage?.load(clip);mode='orbit';selectLens();adoptFile();
  if(updateHash&&location.hash!=='#clip='+code)history.replaceState(null,'','#clip='+code);
  get('status').textContent='正在读取 GX010'+code+' 回放…';
  try{
    if(!framesCache.has(code))framesCache.set(code,readJSON('./assets/'+code+'.json'));
    const loaded=await framesCache.get(code);if(request!==loadId)return;
    rows=loaded;get('play').disabled=false;paint(true);
    get('status').textContent=stage?'':'此浏览器无法启动 WebGL 三维视图。仍可选择机位查看评分或载入本地实拍。';
  }catch(e){
    framesCache.delete(next);if(request===loadId)get('status').textContent='回放数据未能加载。请刷新页面重试。';
  }
}
async function readJSON(url){const r=await fetch(url);if(!r.ok)throw new Error('HTTP '+r.status);return r.json();}
get('play').onclick=play;get('seek').oninput=e=>setTime(Number(e.target.value));
get('views').onclick=e=>{const b=e.target.closest('[data-view]');if(b)setView(b.dataset.view);};
get('pose').onchange=()=>selectLens(true);get('step').onchange=()=>selectLens(true);get('shape').onchange=()=>paint(true);
get('speed').onchange=e=>{rate=Number(e.target.value);video.playbackRate=rate;};
get('load').onclick=()=>get('file').click();
get('file').onchange=e=>{
  const f=e.target.files[0];if(!f)return;pause();if(fileUrls.has(code))URL.revokeObjectURL(fileUrls.get(code));
  fileUrls.set(code,URL.createObjectURL(f));e.target.value='';adoptFile();
};
get('unload').onclick=()=>{pause();const url=fileUrls.get(code);fileUrls.delete(code);unsetMedia();if(url)URL.revokeObjectURL(url);};
function hashClip(){const p=new URLSearchParams(location.hash.slice(1));return codes.includes(p.get('clip'))?p.get('clip'):'008';}
try{
  library=await readJSON('./assets/scenes.json');
  try{stage=new Scene(get('scene'),library.dimensions);}catch{stage=null;}
  for(const k of codes){
    const b=document.createElement('button');b.className='clip';b.dataset.clip=k;
    const image=new Image();image.src='./assets/reference-'+k+'.jpg';image.alt='';
    const copy=document.createElement('div'),n=document.createElement('b'),name=document.createElement('small');
    n.textContent='GX010'+k;name.textContent=library.clips[k].name;copy.append(n,name);b.append(image,copy);
    b.onclick=()=>{if(k!==code)selectClip(k);};get('clips').append(b);
  }
  window.addEventListener('hashchange',()=>{const next=hashClip();if(next!==code)selectClip(next,false);});
  await selectClip(hashClip(),false);
}catch{get('status').textContent='无法读取场景索引。请刷新页面重试。';}
