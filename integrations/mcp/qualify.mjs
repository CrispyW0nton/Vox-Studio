// Local maintainer entry point. Not exposed by MCP. Does not render or approve voices.
import fs from 'node:fs';
import path from 'node:path';
import {Client} from '@modelcontextprotocol/sdk/client/index.js';
import {StdioClientTransport} from '@modelcontextprotocol/sdk/client/stdio.js';
import {runtimeFiles,runNative} from './runtime.mjs';
import {sha,exclusiveJson} from './store.mjs';
import {TOOL_NAMES} from './contract.mjs';
const client=new Client({name:'Vox private runtime qualification',version:'1.0.0'});
try{
 const runtime=await runNative('inspect',null,60000),content=runtimeFiles();
 await client.connect(new StdioClientTransport({command:process.execPath,args:[path.join(import.meta.dirname,'server.mjs')]}));
 const catalog=await client.listTools();if(JSON.stringify(catalog.tools.map(t=>t.name))!==JSON.stringify(TOOL_NAMES))throw Error('Unexpected native tool catalog');
 const pin={schemaVersion:1,program:'Vox Studio',sidecarVersion:'1.2',runtime,content};
 for(const [name,value] of [['runtime-lock.json',pin],['catalog.json',{sha256:sha(catalog.tools),tools:catalog.tools}]])exclusiveJson(path.join(import.meta.dirname,name),value);
 console.log(JSON.stringify({status:'runtime-pinned; native generation/recovery proof remains required',runtime,modelRevision:content.modelRevision,toolCount:catalog.tools.length,catalogSha256:sha(catalog.tools)}));
}finally{await client.close();}
