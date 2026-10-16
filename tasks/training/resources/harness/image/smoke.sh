#!/bin/sh
set -eu
python -c 'import torch; x=torch.tensor([1.], requires_grad=True); x.square().sum().backward(); assert x.grad.item()==2.; print(torch.__version__)'
