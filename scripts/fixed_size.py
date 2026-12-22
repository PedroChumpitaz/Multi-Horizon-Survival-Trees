"""Recompute matched-size minima on the training + validation samples."""
import csv
import json
import subprocess
import sys
from benchmark import DATASETS, destination, fit
from pathlib import Path

def losses(name, seed):
    root = destination(name, 2, seed) / 'final_prepared'
    if not (root/'metadata.json').exists():
        root = Path('results/matched',name,f'seed{seed}','final_prepared')
        if not (root/'metadata.json').exists():
            fit(name,seed,2,'cpu-reference',prepare=True)
    alpha = json.loads((root/'metadata.json').read_text())['time_weights']
    with (root/'train_multihorizon.csv').open() as stream:
        header, *rows = list(csv.reader(stream))
    p = len(DATASETS[name]['feature_cols'])
    if header != [f'{a}{i}' for a,n in [('x',p),('z',8),('w',8)] for i in range(n)]:
        raise ValueError(header)
    fields = [len(rows),p,DATASETS[name]['min_samples_leaf'],*alpha]
    inputs = ' '.join(map(str,fields))+'\n'+'\n'.join(' '.join(r) for r in rows)
    result = subprocess.run(['build/fixed_size'],input=inputs,text=True,stdout=subprocess.PIPE,check=True)
    for line in result.stdout.splitlines():
        print(name,seed,line,sep=',',flush=True)

if __name__ == '__main__':
    print('dataset,seed,m,independent,common,proposed,'+','.join(f'h{k}' for k in range(8)))
    for dataset in sys.argv[1:] or DATASETS:
        for index in range(1,6):
            losses(dataset,index)
