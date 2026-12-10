import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {id,digest} from './contract.mjs';
export const sha=value=>createHash('sha256').update(typeof value==='string'||Buffer.isBuffer(value)?value:JSON.stringify(value)).digest('hex');
export const readJson=file=>JSON.parse(fs.readFileSync(file,'utf8'));
export function exclusiveJson(file,value){fs.writeFileSync(file,JSON.stringify(value,null,2),{flag:'wx'});}
export function inside(root,target){const relative=path.relative(path.resolve(root),path.resolve(target));return relative!==''&&!relative.startsWith('..')&&!path.isAbsolute(relative);}
export function regular(file){const s=fs.lstatSync(file);if(!s.isFile()||s.isSymbolicLink()||s.nlink!==1)throw Error('Expected an unlinked regular file');return s;}
export function safePath(root,...parts){
 const target=path.resolve(root,...parts);if(!inside(root,target))throw Error('Path outside fixed scope');
 let cursor=path.resolve(root);if(fs.existsSync(cursor)&&fs.lstatSync(cursor).isSymbolicLink())throw Error('Redirected root');
 for(const part of path.relative(root,target).split(path.sep)){cursor=path.join(cursor,part);if(fs.existsSync(cursor)&&fs.lstatSync(cursor).isSymbolicLink())throw Error('Redirected path');}
 return target;
}
export function hashTree(root){
 if(fs.lstatSync(root).isSymbolicLink())throw Error('Redirected output');const rows=[];
 function walk(dir){for(const name of fs.readdirSync(dir).sort()){const file=path.join(dir,name),stat=fs.lstatSync(file);if(stat.isSymbolicLink())throw Error('Redirected output');if(stat.isDirectory())walk(file);else{regular(file);rows.push([path.relative(root,file).replaceAll('\\','/'),sha(fs.readFileSync(file))]);}}}
 walk(root);return sha(rows);
}
export function alive(pid){if(!Number.isSafeInteger(pid)||pid<1)return true;try{process.kill(pid,0);return true;}catch(e){return e.code!=='ESRCH';}}
export class Store{
 constructor(root,profileRoot=null,acquireLease=null){this.root=path.resolve(root);this.profileRoot=profileRoot?path.resolve(profileRoot):null;this.acquireLease=acquireLease;fs.mkdirSync(this.root,{recursive:true});if(fs.lstatSync(this.root).isSymbolicLink())throw Error('Redirected private root');fs.mkdirSync(safePath(this.root,'operations'),{recursive:true});}
 directory(operationId){return safePath(this.root,'operations',id.parse(operationId));}
 get(operationId){const dir=this.directory(operationId),request=readJson(path.join(dir,'request.json'));let status='incomplete',result=null;if(fs.existsSync(path.join(dir,'result.json'))){status='complete';result=readJson(path.join(dir,'result.json'));}else if(fs.existsSync(path.join(dir,'failure.json'))){status='failed';result=readJson(path.join(dir,'failure.json'));}if(fs.existsSync(path.join(dir,'rollback.json'))){status='archived';result=readJson(path.join(dir,'rollback.json'));}return {operationId,status,revision:request.revision,request:request.request,result};}
 claim(operationId,revision,request){digest.parse(revision);const directory=this.directory(operationId);try{fs.mkdirSync(directory);}catch(e){if(e.code!=='EEXIST')throw e;const previous=this.get(operationId),stored=readJson(path.join(directory,'request.json'));if(stored.revision!==revision||sha(stored.request)!==sha(request))throw Error('Operation identity collision');if(previous.status!=='complete')throw Error(`Operation ${previous.status}; inspect receipt or explicitly archive before choosing a new operation`);if(!this.outputAllowed(operationId,previous.result.output,previous.result.kind)||!fs.existsSync(previous.result.output)||hashTree(previous.result.output)!==previous.result.outputHash)throw Error('Completed output changed; preserve the current artifact and inspect its receipt');return {replay:true,result:previous.result,directory};}exclusiveJson(path.join(directory,'request.json'),{operationId,revision,request,pid:process.pid,createdAt:new Date().toISOString()});return {replay:false,directory};}
 outputAllowed(operationId,output,kind){const directory=this.directory(operationId);if(path.resolve(output)===path.join(directory,'payload'))return true;const request=readJson(path.join(directory,'request.json')).request;return kind==='profile'&&request.kind==='profile'&&request.request?.profileId?.startsWith('mcp_')&&this.profileRoot&&path.resolve(output)===path.join(this.profileRoot,request.request.profileId);}
 complete(operationId,result){if(!this.outputAllowed(operationId,result.output,result.kind))throw Error('Output outside owned scope');if(hashTree(result.output)!==result.outputHash)throw Error('Output changed before completion');exclusiveJson(path.join(this.directory(operationId),'result.json'),{...result,status:'complete',operationId});}
 fail(operationId,error){const file=path.join(this.directory(operationId),'failure.json');if(!fs.existsSync(file))exclusiveJson(file,{error,status:'failed',operationId});}
 rollbackPreview(operationId){
  const directory=this.directory(operationId),state=this.get(operationId);if(state.status==='archived')throw Error('Already archived');
  const claim=readJson(path.join(directory,'request.json'));
  if(state.status==='incomplete'&&alive(claim.pid))throw Error('Owning process may still be running; recovery blocked');
  if(fs.existsSync(path.join(directory,'worker.json'))&&alive(readJson(path.join(directory,'worker.json')).pid))throw Error('Native worker may still be running; recovery blocked');
  const prepared=fs.existsSync(path.join(directory,'prepared.json'))?readJson(path.join(directory,'prepared.json')):null;
  const result=state.status==='complete'?state.result:(prepared&&fs.existsSync(prepared.output)?{...prepared,kind:'profile'}:null),output=result?.output??path.join(directory,'payload');
  if(!this.outputAllowed(operationId,output,result?.kind))throw Error('Output outside owned scope');
  const present=fs.existsSync(output),outputHash=present?hashTree(output):null;if(result&&outputHash!==result.outputHash)throw Error('Output changed since completion; preserve artist edits');
  const snapshot={operationId,status:state.status,output,outputHash,scope:'archive owned output; preserve source profiles/references'};return {...snapshot,revision:sha(snapshot),intent:'dry-run'};
 }
 rollback(operationId,expectedRevision,rollbackId){id.parse(rollbackId);digest.parse(expectedRevision);const directory=this.directory(operationId),file=path.join(directory,'rollback.json');if(fs.existsSync(file)){const previous=readJson(file);if(previous.rollbackId!==rollbackId||previous.expectedRevision!==expectedRevision)throw Error('Rollback identity collision');return previous;}
  const preview=this.rollbackPreview(operationId);if(preview.revision!==expectedRevision)throw Error('Rollback state changed');
  const archive=path.join(directory,'archive');if(fs.existsSync(archive))throw Error('Archive already exists; inspect retained state');if(preview.outputHash)fs.renameSync(preview.output,archive);
  const result={status:'archived',operationId,rollbackId,expectedRevision,archive:preview.outputHash?archive:null,outputHash:preview.outputHash};exclusiveJson(file,result);return result;
 }
 async lock(fn){const release=this.acquireLease?await this.acquireLease():null;const file=safePath(this.root,'active.json');let held=false;try{if(fs.existsSync(file)){const prior=readJson(file);if(alive(prior.pid)||!release)throw Error('Vox Studio adapter busy');fs.unlinkSync(file);}exclusiveJson(file,{pid:process.pid});held=true;return await fn();}finally{if(held&&fs.existsSync(file)&&readJson(file).pid===process.pid)fs.unlinkSync(file);if(release)await release();}}
}
