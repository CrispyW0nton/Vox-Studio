import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {spawn} from 'node:child_process';
import {id} from './contract.mjs';
import {sha,readJson,exclusiveJson} from './store.mjs';
// Repository root; VOX_STUDIO_ROOT overrides (KAIGEN_VOX_ROOT is still honoured).
export const VOX=path.resolve(process.env.VOX_STUDIO_ROOT??process.env.KAIGEN_VOX_ROOT??path.join(import.meta.dirname,'../..'));
export const SIDECAR=path.join(VOX,'third_party/voxcpm_sidecar');
export const ROOT=path.resolve(process.env.VOX_MCP_STATE??path.join(process.env.LOCALAPPDATA,'VoxStudio/mcp-v1'));
export const PROFILES=path.join(process.env.LOCALAPPDATA,'VoxStudio/voxcpm_profiles');
export const ENGINE=path.join(process.env.LOCALAPPDATA,'VoxStudio/engines/voxcpm2');
export const PYTHON=path.join(ENGINE,'.venv/Scripts/python.exe');
const PIN=path.join(import.meta.dirname,'runtime-lock.json');
// Long-lived server: rehash only when a file's identity, size or modification time changes.
const hashCache=new Map();
export function fileHash(file){const s=fs.statSync(file,{bigint:true}),key=`${path.resolve(file)}|${s.ino}|${s.size}|${s.mtimeNs}`,cached=hashCache.get(key);if(cached)return cached;const fd=fs.openSync(file,'r'),buf=Buffer.allocUnsafe(1024*1024),hash=createHash('sha256');try{let count;while((count=fs.readSync(fd,buf,0,buf.length,null)))hash.update(buf.subarray(0,count));}finally{fs.closeSync(fd);}const digest=hash.digest('hex');hashCache.set(key,digest);return digest;}
export function runtimeFiles(){
 const venvConfig=path.join(ENGINE,'.venv/pyvenv.cfg');
 const baseHome=fs.readFileSync(venvConfig,'utf8').match(/^home\s*=\s*(.+)$/m)?.[1].trim();
 if(!baseHome)throw Error('Missing fixed native interpreter home');
 const roots={sidecar:SIDECAR,voxcpm:path.join(ENGINE,'.venv/Lib/site-packages/voxcpm'),model:path.join(ENGINE,'cache/models--openbmb--VoxCPM2/snapshots',fs.readFileSync(path.join(ENGINE,'cache/models--openbmb--VoxCPM2/refs/main'),'utf8').trim())};
 const files=[{root:'python',name:'python.exe',sha256:fileHash(PYTHON)},{root:'python',name:'pyvenv.cfg',sha256:fileHash(venvConfig)},{root:'python',name:'base/python.exe',sha256:fileHash(path.join(baseHome,'python.exe'))},{root:'python',name:'base/python312.dll',sha256:fileHash(path.join(baseHome,'python312.dll'))},{root:'adapter',name:'native.py',sha256:fileHash(path.join(import.meta.dirname,'native.py'))}];
 for(const [key,root] of Object.entries(roots)){
  function walk(dir){for(const item of fs.readdirSync(dir,{withFileTypes:true}).sort((a,b)=>a.name.localeCompare(b.name))){const file=path.join(dir,item.name);if(item.isDirectory()&&!item.name.startsWith('.')&&item.name!=='__pycache__')walk(file);else if(item.isFile()&&(key==='model'||/\.(py|json|txt)$/.test(item.name)))files.push({root:key,name:path.relative(root,file).replaceAll('\\','/'),sha256:fileHash(file)});}}
  walk(root);
 }
 return {modelRevision:path.basename(roots.model),files};
}
export function verifyRuntime(){if(process.platform!=='win32')throw Error('Only the qualified Windows runtime is supported');if(!fs.existsSync(PIN))throw Error('Runtime unqualified: missing exact runtime lock');const pin=readJson(PIN),current=runtimeFiles();if(sha(current)!==sha(pin.content))throw Error('Vox runtime or model content drift; requalification required');return {revision:sha(pin),runtime:pin.runtime,modelRevision:current.modelRevision,contentVerified:true};}
// Generous: model load + generation on a CPU/GPU shared with bakes can take many minutes.
export function runNative(command,ident=null,timeout=1800000){
 if(!['inspect','health','reference','render','validate-profile'].includes(command))throw Error('Unknown native operation');if(ident!==null)id.parse(ident);
 return new Promise((resolve,reject)=>{
  const child=spawn(PYTHON,['-B','-u',path.join(import.meta.dirname,'native.py'),command,...ident?[ident]:[]],{windowsHide:true,cwd:SIDECAR,env:{...process.env,MCPSTUDIO_VOX_PARENT_PID:String(process.pid),HF_HUB_OFFLINE:'1',TRANSFORMERS_OFFLINE:'1',HF_HUB_DISABLE_TELEMETRY:'1',PYTHONFAULTHANDLER:'1'},stdio:['ignore','pipe','pipe']});
  let out='',err='',timedOut=false;
  if(['render','validate-profile'].includes(command)&&child.pid)exclusiveJson(path.join(ROOT,'operations',ident,'worker.json'),{pid:child.pid,command});
  const timer=setTimeout(()=>{timedOut=true;child.kill();},timeout);
  child.stdout.on('data',b=>{out=(out+b.toString()).slice(-2_000_000);});child.stderr.on('data',b=>{err=(err+b.toString()).slice(-20000);});child.on('error',e=>{clearTimeout(timer);reject(e);});
  child.on('close',code=>{clearTimeout(timer);if(ident&&['render','validate-profile'].includes(command))fs.writeFileSync(path.join(ROOT,'operations',ident,'native-log.txt'),out+'\n'+err);if(timedOut)return reject(Error('Native process timed out; retained claim requires inspection, never automatic retry'));
   const line=out.split(/\r?\n/).filter(l=>l.startsWith('MCPSTUDIO_VOX:')).at(-1);if(!line)return reject(Error(`Native process failed (${code}); inspect local native log`));const result=JSON.parse(line.slice(14));if(code!==0||result.error)return reject(Error(result.error??`Native process failed (${code})`));resolve(result);
  });
 });
}
export function acquireLease(){return new Promise((resolve,reject)=>{
 const child=spawn(PYTHON,['-B','-u',path.join(import.meta.dirname,'native.py'),'lease'],{windowsHide:true,env:{...process.env,MCPSTUDIO_VOX_PARENT_PID:String(process.pid)},stdio:['pipe','pipe','pipe']});let output='',acquired=false,error='';let finishedResolve;const finished=new Promise(r=>{finishedResolve=r;});
 const timer=setTimeout(()=>{child.kill();reject(Error('Vox operation lease timed out'));},120000);
 child.stdout.on('data',data=>{output+=data;if(!acquired&&output.includes('"leased": true')){acquired=true;clearTimeout(timer);resolve(async()=>{child.stdin.end('\n');await finished;});}});
 child.stderr.on('data',data=>{error=(error+data).slice(-2000);});child.on('error',e=>{clearTimeout(timer);reject(e);finishedResolve();});child.on('close',()=>{clearTimeout(timer);if(!acquired)reject(Error(error.includes('adapter busy')?'Vox Studio adapter busy':'Vox operation lease failed'));finishedResolve();});
});}
