"""Paired binary endpoints. Run with Python 3.12 from the repository root."""
import csv
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DESIGNS = [
    ('decisions', 'success', 'method', 'parent_id', 'family', {'split': 'test'}, 'active', 'open_plan'),
    ('decisions', 'success', 'method', 'parent_id', 'family', {'split': 'test'}, 'active', 'immediate'),
    ('decisions', 'success', 'method', 'parent_id', 'family', {'split': 'test'}, 'active', 'probe'),
    ('decisions', 'success', 'method', 'parent_id', 'family', {'split': 'ood'}, 'active', 'open_plan'),
    ('decisions', 'success', 'method', 'parent_id', 'family', {'split': 'ood'}, 'active', 'immediate'),
    ('decisions', 'success', 'method', 'parent_id', 'family', {'split': 'ood'}, 'active', 'probe')
]

def compare(file, field, method, key, group, subset, a, b):
    with (ROOT/'evidence'/(file+'.csv')).open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if all(r[k]==v for k,v in subset.items())]
    pairs = defaultdict(dict)
    for row in rows:
        if row[method] not in (a,b):
            continue
        case = (row[group], row[key])
        if row[method] in pairs[case] or row[field] not in {'True','False','0','1'}:
            raise ValueError(case)
        pairs[case][row[method]] = int(row[field] in {'True','1'})
    block = defaultdict(list)
    diffs = []
    for (family,_), v in pairs.items():
        diff = v[a]-v[b]
        block[family].append(diff)
        diffs.append(diff)
    if len({len(l) for l in block.values()})!=1:
        raise ValueError('Expected balanced blocks')
    effects = [statistics.mean(block[k]) for k in sorted(block)]
    rng = random.Random(124)
    means = sorted(sum(rng.choices(effects,k=len(effects)))/len(effects) for _ in range(5000))
    w,l = diffs.count(1),diffs.count(-1)
    print(f"{file} {subset} | {a} vs {b} | +{w} -{l} ={diffs.count(0)} | "
          f"delta {100*statistics.mean(diffs):+.2f} pp | 95% bootstrap [{100*means[124]:+.2f}, {100*means[4874]:+.2f}] | "
          f"{len(effects)} {group} blocks")

if __name__=='__main__':
    for config in DESIGNS:
        compare(*config)
