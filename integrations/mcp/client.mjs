import fs from 'node:fs';
import path from 'node:path';
import {Client} from '@modelcontextprotocol/sdk/client/index.js';
import {StdioClientTransport} from '@modelcontextprotocol/sdk/client/stdio.js';
import {sha} from './store.mjs';
const [name='vox_health',file]=process.argv.slice(2);
const client=new Client({name:'MCPStudio Vox private client',version:'1.0.0'});
try{
 await client.connect(new StdioClientTransport({command:process.execPath,args:[path.join(import.meta.dirname,'server.mjs')],stderr:'inherit'}));
 const catalog=await client.listTools();const current=sha(catalog.tools);const lock=JSON.parse(fs.readFileSync(path.join(import.meta.dirname,'catalog.json'),'utf8'));if(current!==lock.sha256)throw Error('Vox catalog drift');
 const result=name==='catalog'?{sha256:current,tools:catalog.tools}:await client.callTool({name,arguments:file?JSON.parse(fs.readFileSync(file,'utf8')):{}},undefined,{timeout:2400000});console.log(JSON.stringify(result,null,2));if(result.isError)process.exitCode=1;
}finally{await client.close();}
