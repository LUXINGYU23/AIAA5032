import assert from 'node:assert/strict';
import test from 'node:test';
import {mkdtemp,writeFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';

const {methodSource,validate}=await import(new URL('../../../tasks/coloring/tools/task.mjs',import.meta.url).href);
test('coloring source pages bind measured identity and reject changed artifacts and path escapes',async()=>{
  const root=await mkdtemp(join(tmpdir(),'coloring-source-'));
  try {
    const path=join(root,'source.json');
    const source='def solve(data):\n return {}\n'+'#'.repeat(9000);
    const raw=JSON.stringify({'solver.py':source});await writeFile(path,raw);
    const bound={methods:[{candidate_id:'measured',source:{uri:pathToFileURL(path).href,size_bytes:Buffer.byteLength(raw),sha256:createHash('sha256').update(raw).digest('hex')}}]};
    assert.deepEqual((await methodSource(bound,'measured')).files,['solver.py']);
    const first=await methodSource(bound,'measured','solver.py');
    const second=await methodSource(bound,'measured','solver.py',first.next_offset);
    assert.equal(first.source+second.source,source);
    await assert.rejects(()=>methodSource(bound,'unmeasured','solver.py'),/measured/);
    await assert.rejects(()=>methodSource(bound,'measured','../secret'),/page/);
    await writeFile(path,'{}');await assert.rejects(()=>methodSource(bound,'measured'),/integrity/);
    assert.deepEqual(validate({files:{'solver.py':source}}),[]);
    assert.ok(validate({files:{'solver.py':source,'../secret.py':''}}).length);
  } finally {await rm(root,{recursive:true,force:true});}
});
