import fs from 'node:fs';
import path from 'node:path';
import {CAPABILITIES,takeRequest,profileRequest,id,digest} from './contract.mjs';
import {ROOT,PROFILES,verifyRuntime,runNative,acquireLease,fileHash} from './runtime.mjs';
import {Store,sha,readJson,exclusiveJson,regular,safePath,hashTree} from './store.mjs';
const store=()=>new Store(ROOT,PROFILES,acquireLease);
// Flat or one/two-level relative assets: reference.wav, styles/style_001.wav, actions/laugh_01.wav, lora/lora_weights.safetensors.
const ASSET=/^(?:[A-Za-z0-9_-]+\/){0,2}[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}\.(?:wav|json|safetensors)$/;
function profileAssets(directory,profile){
 if(!Array.isArray(profile.style_anchors)||profile.style_anchors.length>512)throw Error('Unsupported profile anchor scope');
 const actions=profile.vocal_actions??{};if(!actions||typeof actions!=='object'||Array.isArray(actions))throw Error('Unsupported vocal action scope');
 const actionAudio=Object.values(actions).flatMap(v=>(Array.isArray(v)?v:[v]).map(item=>typeof item==='string'?item:item?.audio)).filter(a=>a!=='');
 const lora=profile.lora_adapter??'',loraFiles=[];if(typeof lora!=='string')throw Error('Unsupported LoRA adapter path');
 // Trained character adapters: a profile-local directory of safetensors weights and JSON config (pickled .ckpt is refused).
 if(lora.trim()){const name=lora.trim();if(!/^[A-Za-z0-9_-]+$/.test(name))throw Error('Unsupported LoRA adapter path');for(const item of fs.readdirSync(safePath(directory,name),{withFileTypes:true}))if(item.isFile()&&/\.(json|safetensors)$/.test(item.name))loraFiles.push(`${name}/${item.name}`);if(!loraFiles.includes(`${name}/lora_weights.safetensors`))throw Error('LoRA adapter requires lora_weights.safetensors');}
 const names=[...new Set(['profile.json',profile.reference_audio,...profile.style_anchors.map(a=>a?.audio),...actionAudio,...loraFiles])].sort();
 if(names.length>1024)throw Error('Unsupported profile asset count');return names;
}
function profileSnapshot(profileId,hash=true){
 id.parse(profileId);const directory=safePath(PROFILES,profileId),file=safePath(directory,'profile.json');regular(file);const profile=readJson(file);
 if(profile.engine!=='VoxCPM2')throw Error('Unsupported profile engine');
 const files=profileAssets(directory,profile).map(name=>{if(typeof name!=='string'||!ASSET.test(name))throw Error('Unsupported profile asset path');const source=safePath(directory,...name.split('/')),stat=regular(source);if(stat.size>(name.endsWith('.safetensors')?256:32)*1024*1024)throw Error('Profile asset too large');return hash?{name,sha256:fileHash(source)}:{name};});
 return {profileId,name:profile.name,engine:profile.engine,reviewStatus:profile.review_status??'unreviewed',directory,profile,files,...hash?{revision:sha(files)}:{}};
}
function publicProfile({profile,directory,files,...result},full=true){return {...result,...full?{files}:{fileCount:files.length},conditioned:true,trainedLora:Boolean(profile.lora_adapter?.trim?.()),vocalActions:Object.keys(profile.vocal_actions??{}),styleAnchors:profile.style_anchors.length,deliveryProfile:profile.delivery_profile??null};}
// Character profiles carry hundreds of MB (LoRA weights, anchors, action clips), so each profile
// revision is copied once into a shared snapshot and content-verified before every render.
function materializeSnapshot(source,operationId){
 const shared=safePath(ROOT,'snapshots',source.revision),verify=root=>sha(source.files.map(file=>({name:file.name,sha256:fileHash(path.join(root,source.profileId,...file.name.split('/')))})))===source.revision;
 if(!fs.existsSync(shared)){
  const staging=safePath(ROOT,'snapshots',`partial-${operationId}`);
  for(const file of source.files){const target=path.join(staging,source.profileId,...file.name.split('/'));fs.mkdirSync(path.dirname(target),{recursive:true});fs.copyFileSync(path.join(source.directory,...file.name.split('/')),target,fs.constants.COPYFILE_EXCL);}
  if(!verify(staging))throw Error('Profile changed during snapshot');fs.renameSync(staging,shared);
 }
 if(!verify(shared))throw Error('Shared profile snapshot drifted; inspect before rendering');
}
export function profiles(){if(!fs.existsSync(PROFILES))return [];return fs.readdirSync(PROFILES,{withFileTypes:true}).filter(x=>x.isDirectory()).map(x=>{try{return publicProfile(profileSnapshot(x.name,false),false);}catch(error){return {profileId:x.name,supported:false,reason:error.message};}});}
export function profileGet(args){return publicProfile(profileSnapshot(args.profileId));}
export async function health(){let qualification;try{qualification=verifyRuntime();}catch(error){return {ok:false,program:'Vox Studio',status:'unqualified',reason:error.message,capabilities:CAPABILITIES};}const native=await runNative('health',null,600000);if(sha({python:native.python,packages:native.packages})!==sha(qualification.runtime))throw Error('Runtime dependency version drift');return {...native,qualification,capabilities:CAPABILITIES};}
export async function referenceGet(args){id.parse(args.referenceId);const file=safePath(ROOT,'references',`${args.referenceId}.wav`);if(regular(file).size>12*1024*1024)throw Error('Reference exceeds 12 MB');const info=await runNative('reference',args.referenceId,60000);if(info.channels!==1||info.duration<3||info.duration>30||info.sampleRate!==48000||info.rms<0.00001||info.clippedSamples>0)throw Error('Reference requires unclipped, nonsilent, mono 48 kHz WAV, 3-30 seconds');return {referenceId:args.referenceId,...info,contentReview:'Clean single speaker, accurate transcript and permission must be reviewed; numeric checks are not that review'};}
export function takePreview(args){const request=takeRequest.parse(args.request),runtime=verifyRuntime(),profile=profileSnapshot(request.profileId);const snapshot={kind:'take',request,runtimeRevision:runtime.revision,profileRevision:profile.revision};return {...snapshot,revision:sha(snapshot),intent:'dry-run',affectedIds:[`new operation/take.wav`,request.profileId],rollback:'Archive only the owned take; profile and source references remain immutable',qualityStatus:'audition-unreviewed'};}
export async function profilePreview(args){const request=profileRequest.parse(args.request),runtime=verifyRuntime();if(fs.existsSync(safePath(PROFILES,request.profileId)))throw Error('Profile already exists; overwrite is prohibited');const reference=await referenceGet({referenceId:request.referenceId});if(reference.sha256!==request.referenceSha256)throw Error('Reference hash changed');const snapshot={kind:'profile',request,runtimeRevision:runtime.revision,reference};return {...snapshot,revision:sha(snapshot),intent:'dry-run',affectedIds:[request.profileId],rollback:'Archive the new owned profile only if unchanged; preserve staged reference',qualityStatus:'reference-conditioned audition; no identity or performance approval'};}
function applyCheck(args){id.parse(args.operationId);digest.parse(args.expectedRevision);if(args.intent!=='apply')throw Error('Explicit apply intent is required');}
export async function takeRender(args){applyCheck(args);const request=takeRequest.parse(args.request);return store().lock(async()=>{
 const previous=tryReplay(args,{kind:'take',request});if(previous)return previous;
 const preview=takePreview({request});if(preview.revision!==args.expectedRevision)throw Error('Take preview revision changed');const s=store(),claim=s.claim(args.operationId,args.expectedRevision,{kind:'take',request});
 try{
  const source=profileSnapshot(request.profileId);if(source.revision!==preview.profileRevision)throw Error('Profile changed after preview');
  materializeSnapshot(source,args.operationId);exclusiveJson(path.join(claim.directory,'snapshot.json'),{profileId:request.profileId,profileRevision:source.revision});
  const output=path.join(claim.directory,'payload');fs.mkdirSync(output);const audio=await runNative('render',args.operationId);
  if(profileSnapshot(request.profileId).revision!==source.revision)throw Error('Source profile changed during rendering');
  const result={kind:'take',output,outputHash:hashTree(output),audio,sourceProfileId:request.profileId,profileRevision:source.revision,runtimeRevision:preview.runtimeRevision,reviewStatus:'audition-unreviewed'};s.complete(args.operationId,result);return s.get(args.operationId).result;
 }catch(error){s.fail(args.operationId,error.message);throw error;}
 });}
function tryReplay(args,request){const s=store();if(fs.existsSync(s.directory(args.operationId)))return s.claim(args.operationId,args.expectedRevision,request).result;return null;}
export async function profileCreate(args){applyCheck(args);const request=profileRequest.parse(args.request);return store().lock(async()=>{
 const previous=tryReplay(args,{kind:'profile',request});if(previous)return previous;
 const preview=await profilePreview({request});if(preview.revision!==args.expectedRevision)throw Error('Profile preview revision changed');const s=store(),claim=s.claim(args.operationId,args.expectedRevision,{kind:'profile',request});
 let committed=false,expectedHash=null;const output=safePath(PROFILES,request.profileId);
 try{
  const input=safePath(claim.directory,'inputs',request.profileId);fs.mkdirSync(input,{recursive:true});const source=safePath(ROOT,'references',`${request.referenceId}.wav`);fs.copyFileSync(source,path.join(input,'reference.wav'),fs.constants.COPYFILE_EXCL);if(sha(fs.readFileSync(path.join(input,'reference.wav')))!==request.referenceSha256)throw Error('Reference changed during snapshot');
  // Directed narration keeps the reference timbre but bypasses continuation
  // anchors, whose existing sidecar branch intentionally clears style guidance.
  const directed=request.narrationMode==='directed';
  const profile={format_version:5,voice_id:request.profileId,name:request.name,engine:'VoxCPM2',reference_audio:'reference.wav',source_file_count:1,source_duration_seconds:preview.reference.duration,style_anchors:[{audio:'reference.wav',prompt_text:request.transcript,source:`staged:${request.referenceId}`,features:{}}],cfg_value:2,inference_timesteps:12,control_instruction:'',use_controlled_cloning:directed,lora_adapter:'',use_stable_character_identity:directed,vocal_actions:{},review_status:'audition-not-approved',provenance:{owner:'Vox Studio MCP adapter',referenceKind:request.referenceKind,consentConfirmed:true,referenceSha256:request.referenceSha256,transcript:request.transcript,operationId:args.operationId,runtimeRevision:preview.runtimeRevision,narrationMode:directed?'directed':'continuation'}};
  exclusiveJson(path.join(input,'profile.json'),profile);const native=await runNative('validate-profile',args.operationId,180000);expectedHash=hashTree(input);exclusiveJson(path.join(claim.directory,'prepared.json'),{output,outputHash:expectedHash});
  if(fs.existsSync(output))throw Error('Profile appeared during preview; overwrite is prohibited');fs.renameSync(input,output);committed=true;
  s.complete(args.operationId,{kind:'profile',output,outputHash:expectedHash,profileId:request.profileId,native,reviewStatus:'audition-not-approved'});return s.get(args.operationId).result;
 }catch(error){
  if(committed&&fs.existsSync(output)&&hashTree(output)===expectedHash)fs.renameSync(output,path.join(claim.directory,'payload'));
  s.fail(args.operationId,error.message);throw error;
 }
 });}
export function operationGet(args){return store().get(args.operationId);}
export function rollbackPreview(args){return store().rollbackPreview(args.operationId);}
export async function rollbackApply(args){applyCheck({...args,operationId:args.rollbackId});return store().lock(()=>store().rollback(args.operationId,args.expectedRevision,args.rollbackId));}
