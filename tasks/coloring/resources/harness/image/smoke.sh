#!/bin/sh
set -eu
python -c 'import numpy as np; assert np.__version__=="2.2.5"; colors=np.array([0,1,0]); edges=np.array([[0,1],[1,2],[0,2]]); assert int(np.sum(colors[edges[:,0]]==colors[edges[:,1]]))==1; print("Conflict recount passed")'
