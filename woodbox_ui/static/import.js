'use strict';
let selectedFiles=[],token='',busy=false;
function busyState(value){
 busy=value;
 for(let i of ['pick','folder','clear','camera','meters','close','pair','files','dir'])$(i).disabled=value;
 $('start').disabled=true
}
function resetCheck(){
 const last=token;token='';
 if(last)api('import/'+last,'DELETE').catch(()=>{});
 $('start').disabled=true;$('feedback').replaceChildren();
 let rgb=selectedFiles.filter(f=>!f.name.toLowerCase().endsWith('.ply')).length;
 $('count').textContent=rgb+' 张图片 · '+(selectedFiles.length-rgb)+' 个点云'
}
function addFiles(files){
 if(busy)return;
 for(const f of files)if(/\.(png|jpe?g|ply)$/i.test(f.name)&&!f.name.startsWith('._'))selectedFiles.push(f);
 resetCheck()
}
$('import').onclick=()=>{$('modal').showModal();resetCheck()};
$('pick').onclick=()=>$('files').click();$('folder').onclick=()=>$('dir').click();
for(const id of ['files','dir'])$(id).onchange=e=>{addFiles(e.target.files);e.target.value=''};
$('drop').ondragover=e=>e.preventDefault();
$('drop').ondrop=e=>{e.preventDefault();addFiles(e.dataTransfer.files)};
$('clear').onclick=()=>{selectedFiles=[];resetCheck()};
$('camera').onchange=$('meters').onchange=resetCheck;
$('modal').oncancel=e=>{if(busy)e.preventDefault()};
$('close').onclick=()=>$('modal').close();
$('modal').onclose=()=>{selectedFiles=[];resetCheck()};
const feedback=$('feedback');
async function check(){
 if(!selectedFiles.length){feedback.textContent='请先选择图片或文件夹';return}
 resetCheck();busyState(true);
 let ready=false;
 try{
  const files=[],byHash=new Map();
  for(let i=0;i<selectedFiles.length;i++){
   const f=selectedFiles[i];if(f.size>170*1024**2)throw Error(f.name+' 超过单文件 170 MB 限制');
   feedback.textContent='正在计算文件指纹 '+(i+1)+' / '+selectedFiles.length;
   const hash=await crypto.subtle.digest('SHA-256',await f.arrayBuffer());
   const sha=Array.from(new Uint8Array(hash),x=>x.toString(16).padStart(2,'0')).join('');
   files.push({name:f.name,sha,size:f.size});byHash.set(sha,f)
  }
  const info=await api('prepare','POST',{files,camera:$('camera').value,meters:$('meters').checked});
  token=info.token;
  for(let i=0;i<info.need.length;i++){
   const h=info.need[i];feedback.textContent='传输新文件 '+(i+1)+' / '+info.need.length;
   await api('upload/'+token+'/'+h,'PUT',byHash.get(h))
  }
  feedback.textContent='正在核对配对关系和点云投影…';
  const r=await api('verify/'+token,'POST',{});
  ready=r.items.length>0;
  feedback.innerHTML='<b>已配对 '+r.items.length+' 组　跳过 '+r.errors.length+' 个文件</b>'+
    (r.errors.length?'<div class="bad">'+r.errors.map(z=>'<p>'+esc(z.name)+' · '+esc(z.message)+'</p>').join('')+'</div>':'')+
    (ready?'<details><summary>查看配对清单</summary>'+r.items.map(z=>'<p>'+esc(z.name)+' → '+camera(z.cam)+' · '+esc(z.key)+'<br>'+(z.source==='index'?'原始索引指纹匹配':'像素与点云抽样校验通过')+'</p>').join('')+'</details>':'')
 }catch(e){feedback.textContent=e.message}finally{busyState(false);$('start').disabled=!ready}
}
$('pair').onclick=check;
$('start').onclick=async()=>{
 if(!token||busy)return;
 busyState(true);
 try{
  const j=await api('start/'+token,'POST',{title:$('title').value.trim(),version:60});
  token='';$('title').value='';$('modal').close();await init(j.id);message('已启动第 '+j.id+' 批识别')
 }catch(e){feedback.textContent=e.message}finally{busyState(false);$('start').disabled=!token}
};
init().catch(e=>{blank('连接失败，请重新打开启动器');message(e.message)});
