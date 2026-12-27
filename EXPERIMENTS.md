# Is a better diagnosis worth the delay?

### Decision model

Each family pairs normal, slip, weakness and combined disturbances. For each parent, histories are shared up to the decision. A kernel model estimates future physical channels and action utility. The policy chooses immediate action, a time-matched wait or a brief probe. The second decision selects normal, gentle, unload or hybrid. The oracle uses realized outcomes and only supplies a retrospective upper bound.

The default distance target is 81% of commanded travel. Final tilt must be below 0.16 rad and height above 0.245 m. A peak tilt at or above 0.32 rad or a fall fails the trial. See [scoring](src/physics/core.py), [frozen design](src/learning/protocol.md), [policy](src/learning/model.py) and [study screening](docs/literature/screening.csv).

### What changes the conclusion?

On the standard split, always probing identifies the fault in 100% of cases against 74.48% for immediate action. Recovery drops from 234 to 180 successes. Masking the probe outcome leaves 160. Perfect diagnosis can arrive too late. Adaptive selection achieves 248, while removing rollout also achieves 248. This study does not establish that the rollout is necessary.

### Input map

- train.npz contains training and validation branches. Split by family before fitting.
- branches.npz supplies complete branch outcomes. prefixes.npz packs only the extended observation histories used by the cycle baseline.
- holdout.npz is a compact projection for checking inference. Each row carries a parent ID, family, histories and the action-indexed outcome grid.
- refit.py first copies training inputs to a temporary directory. Only after verification of the freeze does it supply complete evaluation inputs. Decision keys are split, parent ID and method. Oracle records are included only in the full comparison.

## Paired analysis

The standalone contrast report uses 5,000 paired bootstrap draws with random seed 124, grouped by family. Intervals are descriptive percentile ranges, unadjusted for multiple comparisons. A zero-width bootstrap interval reflects the observed pairs only.

~~~text
decisions {'split': 'test'} | active vs open_plan | +15 -16 =353 | delta -0.26 pp | 95% bootstrap [-3.12, +2.86] | 96 family blocks
decisions {'split': 'test'} | active vs immediate | +18 -4 =362 | delta +3.65 pp | 95% bootstrap [+1.30, +6.25] | 96 family blocks
decisions {'split': 'test'} | active vs probe | +88 -20 =276 | delta +17.71 pp | 95% bootstrap [+12.76, +22.92] | 96 family blocks
decisions {'split': 'ood'} | active vs open_plan | +12 -16 =356 | delta -1.04 pp | 95% bootstrap [-3.39, +1.30] | 96 family blocks
decisions {'split': 'ood'} | active vs immediate | +13 -8 =363 | delta +1.30 pp | 95% bootstrap [-0.78, +3.65] | 96 family blocks
decisions {'split': 'ood'} | active vs probe | +56 -17 =311 | delta +10.16 pp | 95% bootstrap [+5.99, +14.32] | 96 family blocks
~~~

[Reproduction instructions](README.md) · [Asset inventory](SHA256SUMS)
