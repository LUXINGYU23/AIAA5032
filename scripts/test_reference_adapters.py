"""Offline integration of every pinned optimizer and the actual metering worker.

Runs inside the oracle dependency image with a differentiable counting fixture.
No model API, real Enformer, or paid oracle is called by this engineering test.
"""
import io
import json
from pathlib import Path
import sys
import tempfile
import traceback

import numpy as np

from nucleobench.common.testing_utils import CountLetterModel
from nucleobench.common import string_utils
from research_loop import reference_worker
from research_loop.tasks.sequence import SequenceTask


class Model:
    def __init__(self):
        self.model=CountLetterModel(flip_sign=True)
        self.device='cpu';self.vocab=list('ACGT');self.vocab_array=np.array(self.vocab)
        self.vocab_to_idx={c:i for i,c in enumerate(self.vocab)}
    def inference_on_tensor(self,x):
        return self.model.inference_on_tensor(x)
    def __call__(self,sequences):
        return self.inference_on_tensor(string_utils.dna2tensor_batch(sequences)).detach().numpy()


class Task(SequenceTask):
    def __init__(self,config):
        super().__init__({'kind':'sequence','oracle':'demo'})
        self.oracle='official'
    def _load_model(self):
        self.model=Model()


class Channel(io.StringIO):
    def __init__(self,budget):
        super().__init__();self.budget=budget;self.requests=0;self.results=[];self.backward=0
    def write(self,value):
        row=json.loads(value)
        if row['event']=='evaluate':self.requests+=1
        elif row['event']=='result':self.results.append(row)
        elif row['event']=='backward':self.backward+=1
        return len(value)
    def readline(self,*args):
        return json.dumps({'action':'evaluate' if self.requests<=self.budget else 'stop'})+'\n'


def main():
    folder=Path(sys.argv[1]);output=Path(sys.argv[2])
    original=(sys.stdin,sys.stdout,sys.stderr,list(sys.argv))
    reference_worker.SequenceTask=Task
    reports={}
    for path in sorted(folder.glob('official-*.json')):
        config=json.loads(path.read_text());channel=Channel(40)
        with tempfile.TemporaryDirectory() as temporary:
            boot=Path(temporary)/'boot.json'
            boot.write_text(json.dumps({'config':{},'reference':config['reference'],'seed':7,'budget':40}))
            try:
                sys.stdin=channel;sys.stdout=channel;sys.stderr=io.StringIO();sys.argv=['worker',str(boot)]
                reference_worker.main()
                assert len(channel.results)==40
                assert channel.requests==41
                assert channel.backward==0
                reports[path.stem]={'status':'passed','forwards':len(channel.results),'backward_sequences':channel.backward}
            except Exception:
                reports[path.stem]={'status':'failed','traceback':traceback.format_exc(),'forwards':len(channel.results)}
            finally:
                sys.stdin,sys.stdout,sys.stderr,sys.argv=original
        print(json.dumps({path.stem:reports[path.stem]}),flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(reports,indent=2)+'\n')
    assert all(r['status']=='passed' for r in reports.values())


if __name__=='__main__':main()
