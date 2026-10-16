import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { readResearchContext } from '../../../harnesses/pi/dist/research-context.js';

const result = value => ({content:[{type:'text',text:JSON.stringify(value)}],details:value});
export function validate(payload) {
  if (!payload || Object.keys(payload).join(',') !== 'files' || !payload.files || Array.isArray(payload.files) || typeof payload.files !== 'object') return ['expected files mapping'];
  const files = Object.entries(payload.files);
  if (!Object.hasOwn(payload.files,'solver.py') || !files.length || files.length > 128) return ['solver.py required; at most 128 files'];
  if (files.some(([name,source]) => name.length > 240 || !/^(?:[A-Za-z_][A-Za-z0-9_]*\/)*[A-Za-z_][A-Za-z0-9_]*\.py$/.test(name) || typeof source !== 'string')) return ['only safe relative Python paths and text sources'];
  if (files.reduce((n,[,s])=>n+Buffer.byteLength(s),0) > 1024*1024) return ['source exceeds 1 MiB'];
  return [];
}
export async function methodSource(bound, candidateId, filename, offset=0) {
  const method = bound.methods.find(row=>row.candidate_id===candidateId);
  if (!method) throw new Error('candidate is not in this measured history cut');
  const ref = method.source;
  const raw = await readFile(fileURLToPath(ref.uri));
  if (raw.length !== ref.size_bytes || createHash('sha256').update(raw).digest('hex') !== ref.sha256) throw new Error('measured source integrity mismatch');
  const files = JSON.parse(raw);
  if (filename === undefined) return {candidate_id:candidateId, files:Object.keys(files)};
  if (!Object.hasOwn(files,filename) || !Number.isInteger(offset) || offset<0 || offset>files[filename].length) throw new Error('invalid source page');
  const source=files[filename];
  return {candidate_id:candidateId, filename, offset, source:source.slice(offset,offset+8000),
          next_offset:offset+8000<source.length ? offset+8000 : null, sha256:createHash('sha256').update(source).digest('hex')};
}
export default function(pi) {
  pi.registerTool({name:'inspect_task',label:'Inspect task',description:'Read the frozen method contract without evaluating code.',parameters:{type:'object',properties:{},additionalProperties:false},async execute(_id,_p,_s,_u,ctx){return result(JSON.parse(await readFile(ctx.cwd+'/task.json','utf8')));}});
  pi.registerTool({name:'validate_candidate',label:'Validate method',description:'Check source paths and sizes. Host admission also checks Python syntax; this never executes code.',parameters:{type:'object',required:['payload'],properties:{payload:{type:'object',additionalProperties:true}},additionalProperties:false},async execute(_id,p){const errors=validate(p.payload);return result({valid:!errors.length,errors});}});
  pi.registerTool({name:'get_method_source',label:'Read measured method',description:'Retrieve exact measured source, paged at 8000 characters. Omit filename to list files.',parameters:{type:'object',required:['candidate_id'],properties:{candidate_id:{type:'string'},filename:{type:'string'},offset:{type:'integer',minimum:0}},additionalProperties:false},async execute(_id,p,_s,_u,ctx){return result(await methodSource(readResearchContext(ctx.cwd),p.candidate_id,p.filename,p.offset));}});
}
