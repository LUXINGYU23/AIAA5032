#!/bin/sh
set -eu
python -c 'import numpy as np; a=np.array(list("ACGT")); assert int(np.sum(a!=np.array(list("AGGT"))))==1; print("DNA feature checks passed")'
python -c 'from Bio.Seq import Seq; import scipy, pandas, sklearn, statsmodels.api, patsy, pyDOE3, matplotlib, logomaker, RNA, pyfaidx; assert str(Seq("ACGT").reverse_complement()) == "ACGT"; print("Sequence scientific stack passed")'
for tool in seqkit bedtools samtools mafft pdftotext rg; do command -v "$tool"; done
