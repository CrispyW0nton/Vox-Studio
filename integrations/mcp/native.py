"""Fixed private entry point into Vox Studio's own sidecar functions. No HTTP server."""
from __future__ import annotations
import asyncio
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import wave

# An owned Windows Job limits lifetime to this operation. The watched parent
# handle detects the original supervisor exiting, including PID reuse.
def own_process_lifetime():
    import ctypes as c
    from ctypes import wintypes as w
    import threading
    k=c.WinDLL('kernel32',use_last_error=True)
    class Basic(c.Structure):
        _fields_=[('user',c.c_longlong),('job',c.c_longlong),('flags',w.DWORD),('min',c.c_size_t),('max',c.c_size_t),('limit',w.DWORD),('affinity',c.c_size_t),('priority',w.DWORD),('scheduling',w.DWORD)]
    class IO(c.Structure):
        _fields_=[(n,c.c_ulonglong) for n in ('a','b','c','d','e','f')]
    class Extended(c.Structure):
        _fields_=[('basic',Basic),('io',IO),('process',c.c_size_t),('job',c.c_size_t),('peakProcess',c.c_size_t),('peakJob',c.c_size_t)]
    k.CreateJobObjectW.restype=w.HANDLE;k.CreateJobObjectW.argtypes=[c.c_void_p,w.LPCWSTR]
    k.SetInformationJobObject.argtypes=[w.HANDLE,c.c_int,c.c_void_p,w.DWORD]
    k.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE]
    k.GetCurrentProcess.restype=w.HANDLE
    k.OpenProcess.restype=w.HANDLE;k.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD]
    k.WaitForSingleObject.argtypes=[w.HANDLE,w.DWORD]
    job=k.CreateJobObjectW(None,None);limits=Extended();limits.basic.flags=0x2000
    if not job or not k.SetInformationJobObject(job,9,c.byref(limits),c.sizeof(limits)) or not k.AssignProcessToJobObject(job,k.GetCurrentProcess()):
        raise c.WinError(c.get_last_error())
    # uv's venv python.exe is a launcher; watch both it and the original Node
    # supervisor so either a request timeout or host loss terminates real Python.
    parent_ids={os.getppid(),int(os.environ.get('MCPSTUDIO_VOX_PARENT_PID',os.getppid()))}
    parents=[k.OpenProcess(0x100000,False,pid) for pid in parent_ids]
    if not all(parents):raise c.WinError(c.get_last_error())
    def watch(parent):
        k.WaitForSingleObject(parent,0xFFFFFFFF)
        os._exit(94)
    for parent in parents:threading.Thread(target=watch,args=(parent,),daemon=True).start()
    return job,parents

HERE = Path(__file__).resolve().parent
# Repository root; VOX_STUDIO_ROOT overrides (KAIGEN_VOX_ROOT is still honoured).
VOX = Path(os.environ.get('VOX_STUDIO_ROOT') or os.environ.get('KAIGEN_VOX_ROOT') or HERE.parent.parent)
SIDECAR = VOX / 'third_party/voxcpm_sidecar'
LOCAL = Path(os.environ['LOCALAPPDATA'])
ROOT = Path(os.environ['VOX_MCP_STATE']) if os.environ.get('VOX_MCP_STATE') else LOCAL / 'VoxStudio/mcp-v1'
ENGINE = LOCAL / 'VoxStudio/engines/voxcpm2'
PROFILES = LOCAL / 'VoxStudio/voxcpm_profiles'
# MCPSTUDIO_AUDIO_WORKER_THREADS: bound CPU initialization under shared load.
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HOME'] = str(ENGINE / 'cache')
os.environ['VOX_VOXCPM_ENGINE_ROOT'] = str(ENGINE)
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
sys.path.insert(0, str(SIDECAR))

def safe_id(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', value) or re.fullmatch(r'(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])',value):
        raise ValueError('Invalid stable ID')
    return value

def wav_info(file):
    import numpy as np
    import soundfile as sf
    audio, rate = sf.read(file, dtype='float32', always_2d=True)
    if not np.isfinite(audio).all() or not len(audio):
        raise ValueError('Invalid or empty audio')
    return {'sampleRate':rate,'channels':audio.shape[1],'duration':len(audio)/rate,
            'peak':float(np.abs(audio).max()),'rms':float(np.sqrt(np.mean(audio**2))),
            'clippedSamples':int(np.count_nonzero(np.abs(audio)>=0.9999)),
            'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}

def inspect():
    packages=['voxcpm','torch','numpy','soundfile','fastapi','faster-whisper','librosa','transformers','scipy']
    return {'python':sys.version.split()[0],'packages':{p:importlib.metadata.version(p) for p in packages}}

def native():
    import vox_voxcpm_server as vox
    return vox

class LocalRequest:
    async def is_disconnected(self):
        return False

async def execute(command, ident):
    if command=='lease':
        import ctypes as c
        from ctypes import wintypes as w
        k=c.WinDLL('kernel32',use_last_error=True)
        k.CreateMutexW.restype=w.HANDLE;k.CreateMutexW.argtypes=[c.c_void_p,w.BOOL,w.LPCWSTR]
        k.WaitForSingleObject.argtypes=[w.HANDLE,w.DWORD]
        mutex=k.CreateMutexW(None,False,'Local\\MCPStudio-Vox-v1-'+hashlib.sha256(str(ROOT).casefold().encode()).hexdigest()[:20])
        if not mutex or k.WaitForSingleObject(mutex,0) not in (0,0x80):
            raise RuntimeError('Vox Studio adapter busy')
        print('MCPSTUDIO_VOX:'+json.dumps({'leased':True}),flush=True)
        sys.stdin.read(1)
        return {'released':True}
    if command=='inspect':
        return inspect()
    expected=json.loads((HERE/'runtime-lock.json').read_text())['runtime']
    if inspect()!=expected:
        raise RuntimeError('Native dependency versions drifted; requalification required')
    if command=='health':
        vox=native()
        return {**inspect(),**json.loads(vox.health().body), 'apiVersion':vox.app.version,'route':'owned offline native sidecar functions'}
    if command=='reference':
        return wav_info(ROOT/'references'/f'{safe_id(ident)}.wav')
    if command not in ('render','validate-profile'):
        raise ValueError('Unknown fixed native operation')
    op=ROOT/'operations'/safe_id(ident)
    if op.resolve()!=op or op.parent.resolve()!=(ROOT/'operations').resolve():
        raise ValueError('Redirected operation')
    request=json.loads((op/'request.json').read_text())['request']
    # Takes load the shared hash-verified profile revision; profile creation validates its own inputs.
    snapshot=op/'snapshot.json'
    if snapshot.exists():
        revision=json.loads(snapshot.read_text())['profileRevision']
        if not isinstance(revision,str) or not re.fullmatch(r'[a-f0-9]{64}',revision):
            raise ValueError('Invalid profile snapshot revision')
        os.environ['VOX_VOXCPM_PROFILE_ROOT']=str(ROOT/'snapshots'/revision)
    else:
        os.environ['VOX_VOXCPM_PROFILE_ROOT']=str(op/'inputs')
    vox=native()
    profile_id=safe_id(request['request']['profileId'])
    profile, directory, reference=vox.load_profile(profile_id)
    # Selected from an immutable, previewed profile; never an arbitrary runtime
    # option supplied by a tool caller. Each take is its own process, so torch.compile
    # warmup is never amortized: 'offline' keeps trained LoRA adapters without compiling.
    os.environ['VOX_VOXCPM_RUNTIME_PROFILE'] = (
        'narration' if profile.get('provenance', {}).get('narrationMode') == 'directed'
        else 'offline'
    )
    if command=='validate-profile':
        return {'profileLoadedByVox':True,'engine':profile['engine'],'reference':wav_info(reference)}
    if request['kind']!='take':
        raise ValueError('Invalid native render request kind')
    args=request['request']
    response=await vox.render_text(LocalRequest(),voice_id=profile_id,text=args['text'],delivery=args['delivery'],mode=args['mode'],segmentation=args.get('segmentation','default'))
    if int(response.headers['x-vox-sample-rate'])!=48000 or not response.body:
        raise ValueError('Unexpected native audio format')
    output=op/'payload'/'take.wav'
    with output.open('xb') as stream:
        with wave.open(stream,'wb') as wav:
            wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(48000);wav.writeframes(response.body)
    info=wav_info(output)
    if info['duration']>300 or info['rms']<0.00001:
        raise ValueError('Native audio failed duration/silence bounds')
    if args.get('mp3'):
        # Same libsndfile MPEG Layer III settings as Vox Studio's AudioFile::writeMp3File.
        import soundfile as sf
        audio, rate = sf.read(output, dtype='float32')
        mp3 = op/'payload'/'take.mp3'
        with mp3.open('xb') as stream:
            sf.write(stream, audio, rate, format='MP3', subtype='MPEG_LAYER_III', compression_level=0.15, bitrate_mode='VARIABLE')
        info['mp3'] = {'file':'take.mp3','bytes':mp3.stat().st_size,'sha256':hashlib.sha256(mp3.read_bytes()).hexdigest()}
    return {**info,'nativeFunction':'vox_voxcpm_server.render_text','headers':dict(response.headers),
            'status':'rendered-and-wave-reopened; listening and identity acceptance pending'}

if __name__=='__main__':
    try:
        owned_handles=own_process_lifetime()
        if len(sys.argv) not in (2,3):raise ValueError('Expected fixed operation and optional stable ID')
        result=asyncio.run(execute(sys.argv[1],sys.argv[2] if len(sys.argv)==3 else None))
        print('MCPSTUDIO_VOX:'+json.dumps(result,allow_nan=False),flush=True)
    except Exception as error:
        print('MCPSTUDIO_VOX:'+json.dumps({'error':str(error),'type':type(error).__name__}),flush=True)
        raise
