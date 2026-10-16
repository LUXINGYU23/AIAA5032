import assert from 'node:assert/strict';
import test from 'node:test';
import {mkdtemp,writeFile,readFile,rm,symlink} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {bindResearchContext} from './research-context.js';

// Task-owned extension loaded at runtime, exactly like the Pi worker.
const modulePath = new URL('../../../tasks/sequence/tools/comprehensive.mjs',import.meta.url).href;
const {default:install} = await import(modulePath);
test('compiler preserves parent, supports reversions, keeps agreement and rejects escapes and invented evidence',async()=>{
  const cwd=await mkdtemp(join(tmpdir(),'sequence-compiler-'));
  const start='ACGTACGT', parent={id:'measured-parent',payload:{mutations:[{position:1,base:'A'},{position:5,base:'T'}]},rationale:'parent'};
  bindResearchContext(cwd,{payload_json:JSON.stringify({task:{case:'test'},paired_start:{start_sequence:start,editable_positions:[0,1,2,3,4,5,6,7]},observations:[{candidate:parent,utility:1,status:'ok',research_annotations:['parent']}]})});
  const registered=new Map<string,any>();install({registerTool:(t:any)=>registered.set(t.name,t)});
  async function call(name:string,args:any){return (await registered.get(name).execute('id',args,undefined,undefined,{cwd})).details;}
  try {
    const design={parent_candidate_id:parent.id,placements:[{start:1,bases:'C'},{start:3,bases:'A'}],change_summary:'revert one site and add another',rationale:'test contrast',comparison_candidate_ids:[parent.id]};
    await writeFile(join(cwd,'designs.json'),JSON.stringify({designs:[design,design,{...design,comparison_candidate_ids:['invented']},{...design,placements:[{start:3,bases:'AC'},{start:3,bases:'T'}]}]}));
    const result=await call('compile_candidate_panel',{designs_path:'designs.json'});
    assert.equal(result.candidate_count,2);assert.equal(result.unique_candidate_count,1);
    assert.deepEqual(result.rejected.map((r:any)=>r.design_index),[2,3]);
    const panel=JSON.parse(await readFile(join(cwd,'candidates.json'),'utf8'));
    assert.deepEqual(panel.candidates[0].mutations,[{position:3,base:'A'},{position:5,base:'T'}]);
    const history=await call('get_measured_history',{limit:1,response_format:'detailed'});assert.equal(history.total,1);
    assert.deepEqual(history.observations[0].research_annotations,[{rationale:'parent'}]);
    assert.equal(history.observations[0].candidate_id,parent.id);
    const window=await call('get_sequence_window',{candidate_id:parent.id,start:0,end_exclusive:8});assert.equal(window.bases,'AAGTATGT');
    await assert.rejects(()=>call('get_sequence_window',{candidate_id:'private-other-agent',start:0,end_exclusive:4}),/unmeasured/);
    await symlink('/etc/hosts',join(cwd,'escape.json'));
    await assert.rejects(()=>call('compile_candidate_panel',{designs_path:'escape.json'}),/inside/);
    // Input file hashes are verified on reuse; altered evidence cannot be passed off as authoritative.
    const data=await call('get_task_context',{});
    const exported=join(cwd,data.guest_file.path.slice('/workspace/'.length));
    const {chmod}=await import('node:fs/promises');await chmod(exported,0o600);await writeFile(exported,'{}');
    await assert.rejects(()=>call('get_task_context',{}),/integrity/);
  } finally {bindResearchContext(cwd);await rm(cwd,{recursive:true,force:true});}
});

test('public references enforce versioned IDs, fixed endpoints, redirects and bounded responses',async()=>{
  const {publicJson}=await import(new URL('../../../tasks/sequence/tools/public-science.mjs',import.meta.url).href);
  await assert.rejects(()=>publicJson('https://attacker.invalid/'),/unsupported/);
  const original=globalThis.fetch;let calls=0;
  globalThis.fetch=(async(_url:any,options:any)=>{calls++;assert.equal(options.redirect,'error');assert.equal(options.credentials,'omit');return new Response(JSON.stringify({ok:true}));}) as typeof fetch;
  try {assert.deepEqual(await publicJson('https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json'),{ok:true});assert.equal(calls,1);}
  finally{globalThis.fetch=original;}
});
