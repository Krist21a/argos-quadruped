# ARGOS

[ARGOS 2.5 · Tactile feet and recovery experiments](extensions/argos_25/README.md)

**Is a better diagnosis worth the delay?**

[Interactive study](https://krist21a.github.io/argos.html) · [中文](README.zh-CN.md) · [Decision table](evidence/decisions.csv) · [Experiment notes](EXPERIMENTS.md) · [Paired outcomes](evidence/contrasts.txt) · [Sources](THIRD_PARTY_NOTICES.md)

[![Quadruped locomotion](media/cover.svg)](evidence/decisions.csv)

*Adaptive vs. plan once · Standard split*

A short probe can reveal what went wrong underfoot. Acting on that information still costs time. Planning once edged out the adaptive policy on both test splits.

## Experimental design

In MuJoCo, a controller sees 32 ticks of history and the alarm leg. It can act now, wait or probe, then choose one of four recovery actions. Each split pairs four fault conditions within each of 96 families.

### Standard

| Policy | Successes | Rate |
|:---|---:|---:|
| Plan once | 249 / 384 | 64.8% |
| Adaptive | 248 / 384 | 64.6% |
| Act now | 234 / 384 | 60.9% |
| Wait | 196 / 384 | 51.0% |
| Always probe | 180 / 384 | 46.9% |

### Shifted

| Policy | Successes | Rate |
|:---|---:|---:|
| Plan once | 202 / 384 | 52.6% |
| Adaptive | 198 / 384 | 51.6% |
| Act now | 193 / 384 | 50.3% |
| Wait | 167 / 384 | 43.5% |
| Always probe | 159 / 384 | 41.4% |

**Interpretation.** On the standard split, adapting wins 15 pairs, loses 16 and ties 353 against planning once. The 384-case study uses a simulated surrogate body.

## Reproduce

Start with a clean copy. These first two checks use only the Python standard library.

~~~bash
python -B verify_assets.py
python -B reproduce.py
~~~

In an activated Python 3.12 environment, run the deeper checks.

~~~bash
python -m pip install -r requirements.txt
python -B reproduce.py --deep
python -B paired.py
python -B refit.py
~~~

Re-evaluate the frozen policy and compare 4,224 decisions and outcomes against the standard split. Restore a MuJoCo state and check four continuations. Run python refit.py to fit from 1,024 training cases, validate on 256, freeze, then evaluate all 9,216 records across both splits, including the oracle.

Successful checks print PASS. Use normal Python mode with assertions enabled. The verified environment is CPython 3.12.3 on Windows x64. The scripts accept local inputs and require no network after dependency installation.

## Evidence

[decisions](evidence/decisions.csv) · [integrated](evidence/integrated.csv)

The standalone contrast report uses 5,000 paired bootstrap draws with random seed 124, grouped by family. Intervals are descriptive percentile ranges, unadjusted for multiple comparisons. A zero-width bootstrap interval reflects the observed pairs only.

See [experiment notes](EXPERIMENTS.md) for scoring, ablations and the separation between replay and regeneration. See [rights and reuse](LICENSE.md). Use the [citation metadata](CITATION.cff) for attribution.
