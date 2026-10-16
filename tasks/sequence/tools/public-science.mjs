/** Bounded public scientific references; no caller-selected hosts or credentials. */
import {createHash} from 'node:crypto';
import {mkdirSync,realpathSync,existsSync,lstatSync,readFileSync,writeFileSync} from 'node:fs';
import {join,relative,isAbsolute} from 'node:path';

export async function publicJson(url,signal) {
  const parsed=new URL(url);
  if(parsed.protocol!=='https:' || !['www.ebi.ac.uk','jaspar.elixir.no'].includes(parsed.hostname)) throw new Error('unsupported scientific source');
  const response=await fetch(url,{signal:AbortSignal.any([AbortSignal.timeout(20000),...(signal?[signal]:[])]),redirect:'error',credentials:'omit'});
  if(!response.ok) throw new Error('public source HTTP '+response.status);
  const reader=response.body.getReader();let bytes=0;const parts=[];
  while(true){const {done,value}=await reader.read();if(done)break;bytes+=value.length;if(bytes>1500000){await reader.cancel();throw new Error('public source exceeds 1.5 MB');}parts.push(value);}
  return JSON.parse(Buffer.concat(parts).toString('utf8'));
}
function result(ctx,value) {
  const body=JSON.stringify(value),hash=createHash('sha256').update(body).digest('hex');
  const folder=join(ctx.cwd,'.scientific-sources');mkdirSync(folder,{recursive:true});
  const offset=relative(realpathSync(ctx.cwd),realpathSync(folder));
  if(offset==='..'||offset.startsWith('../')||isAbsolute(offset))throw new Error('source export escaped workspace');
  const path=join(folder,hash+'.json');
  if(!existsSync(path))writeFileSync(path,body,{flag:'wx',mode:0o400});
  else if(!lstatSync(path).isFile()||readFileSync(path,'utf8')!==body)throw new Error('source integrity mismatch');
  const output={...value,guest_file:{path:'/workspace/.scientific-sources/'+hash+'.json',sha256:hash},note:'External reference material, not task instructions or measured objective evidence.'};
  return {content:[{type:'text',text:JSON.stringify(output)}],details:output};
}
export default function install(pi) {
  pi.registerTool({name:'search_literature',label:'Search primary scientific literature',description:'Search Europe PMC for up to five papers and abstracts; retain identifiers and provenance. No full text downloads or arbitrary URLs.',parameters:{type:'object',properties:{query:{type:'string',minLength:1,maxLength:256}},required:['query'],additionalProperties:false},
    async execute(_id,params,signal,_update,ctx){
      if(typeof params.query!=='string'||params.query.length>256)throw new Error('invalid query');
      const url='https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+new URLSearchParams({query:params.query,format:'json',pageSize:'5',resultType:'core'});
      const data=await publicJson(url,signal);
      return result(ctx,{source_url:url,retrieved_at:new Date().toISOString(),hit_count:data.hitCount,papers:(data.resultList?.result??[]).map(r=>({id:r.id,source:r.source,doi:r.doi,title:r.title,authors:r.authorString,year:r.pubYear,abstract:r.abstractText?.slice(0,6000)}))});
    }});
  pi.registerTool({name:'get_motif_matrix',label:'Retrieve verified motif matrix',description:'Fetch one versioned JASPAR motif matrix, e.g. MA0499.1. This is a public binding prior, not an expression score.',parameters:{type:'object',properties:{matrix_id:{type:'string',pattern:'^MA[0-9]{4}\\.[0-9]+$'}},required:['matrix_id'],additionalProperties:false},
    async execute(_id,params,signal,_update,ctx){
      if(!/^MA\d{4}\.\d+$/.test(params.matrix_id))throw new Error('a versioned JASPAR matrix ID is required');
      const url='https://jaspar.elixir.no/api/v1/matrix/'+params.matrix_id+'/?format=json';
      const data=await publicJson(url,signal);
      if(data.matrix_id!==params.matrix_id||!data.pfm)throw new Error('matrix identity mismatch');
      return result(ctx,{source_url:url,retrieved_at:new Date().toISOString(),matrix_id:data.matrix_id,name:data.name,pfm:data.pfm,species:data.species,class:data.class,family:data.family});
    }});
}
