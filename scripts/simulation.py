"""Run the 50 published replicates per cell in a clean output tree."""
import argparse
import itertools
import json
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--first', type=int, default=1)
parser.add_argument('--last', type=int, default=50)
args = parser.parse_args()
if not 1 <= args.first <= args.last <= 50:
    parser.error('Select replicates within 1..50')
design = json.loads(Path('configs/simulation.json').read_text())['design']
keys = ['scenarios','sample_sizes','censoring_targets','signal_levels']
root = Path('results/simulation/confirmatory/replicates')
for scenario,n,c,signal in itertools.product(*(design[k] for k in keys)):
    for i in range(args.first,args.last+1):
        name = f'{scenario}_n{n}_c{round(100*c)}_{signal}_confirmatory_r{i:03d}'
        subprocess.run([sys.executable, 'scripts/sim/replicate.py',
            '--solver','build/survtree','--output-dir',str(root/name),
            '--scenario',scenario,'--sample-size',str(n),'--censoring-target',str(c),
            '--signal-level',signal,'--stage','confirmatory','--replicate-index',str(i)],check=True)
