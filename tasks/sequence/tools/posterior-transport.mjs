import {spawn} from 'node:child_process';
import {dirname,join} from 'node:path';
import {fileURLToPath} from 'node:url';
const directory = dirname(fileURLToPath(import.meta.url));
const root = join(directory,'../../..');
export function run(context, action, params, signal) {
  return new Promise((resolve,reject) => {
    const child = spawn(join(root,'.venv/bin/python'),[join(directory,'posterior.py')], {
      stdio:['pipe','pipe','pipe'], signal, timeout:30000,
      env:{PATH:'/usr/bin:/bin',PYTHONPATH:root,OPENBLAS_NUM_THREADS:'1',OMP_NUM_THREADS:'1'}});
    let output='', errors='';
    child.stdout.on('data',chunk => {output+=chunk; if(output.length>512000) child.kill();});
    child.stderr.on('data',chunk => {errors=(errors+chunk).slice(-4000);});
    child.on('error',reject); child.stdin.on('error',reject);
    child.on('close',code => {
      if(code!==0) return reject(new Error(errors || 'posterior query failed'));
      try {resolve(JSON.parse(output));} catch(error) {reject(error);}
    });
    child.stdin.end(JSON.stringify({context,action,params}));
  });
}
