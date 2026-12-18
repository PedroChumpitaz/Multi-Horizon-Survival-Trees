"""Run the frozen split protocol from the repository root."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

DATASETS = json.loads(Path('configs/benchmark.json').read_text())

def destination(name, depth, seed):
    family = {'Pbc3':'Pbc3/independent_seeds_1_5','GBSG2':'GBSG2/independent_seeds_1_5',
              'colon':'colon/all_methods_seeds_1_5','TRACE':'benchmark/TRACE'}
    root = 'multihorizon_validation' if depth == 2 else 'depth3'
    return Path('results', root, family.get(name, 'benchmark/'+name), f'seed{seed}')

def fit(name, seed, depth, backend, prepare=False):
    cfg = DATASETS[name]
    file = Path(cfg['input'])
    if hashlib.sha256(file.read_bytes()).hexdigest() != cfg['sha256']:
        raise ValueError(f'Input differs from frozen data: {file}')
    cmd = [sys.executable,'scripts/core/validate.py','--input',str(file),
           '--output-dir',str(destination(name,depth,seed)), '--solver','build/survtree',
           '--time-col','time','--event-col','event','--id-col','pid',
           '--feature-cols',','.join(cfg['feature_cols']), '--missing-policy',cfg['missing_policy'],
           '--min-samples-leaf',str(cfg['min_samples_leaf']),
           '--lambda-values',','.join(map(str,cfg['lambda_values'])),
           '--time-weighting','trapezoid','--grid-max-quantile','0.75',
           '--depth',str(depth),'--backend',backend,'--seed',str(seed)]
    if name == 'Pbc3' and depth == 2:
        cmd.append('--prefer-larger')
    if prepare:
        cmd[cmd.index('--output-dir')+1] = f'results/matched/{name}/seed{seed}'
        cmd.append('--prepare-only')
    subprocess.run(cmd,check=True,stdout=sys.stderr if prepare else None)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS)
    parser.add_argument('--seed', type=int, choices=range(1,6))
    parser.add_argument('--depth',type=int, choices=[2, 3], help='Run a single depth (default: both on CUDA)')
    parser.add_argument('--cpu', action='store_true', help='Use the depth-two reference implementation')
    args = parser.parse_args()
    if args.cpu and args.depth == 3:
        parser.error('--cpu requires depth 2')
    depths = (2,) if args.cpu else (2, 3)
    if args.depth is not None:
        depths = (args.depth,)
    for depth in depths:
        for name in ([args.dataset] if args.dataset else DATASETS):
            for seed in ([args.seed] if args.seed else range(1, 6)):
                fit(name, seed, depth, 'cpu-reference' if args.cpu else 'cuda')
