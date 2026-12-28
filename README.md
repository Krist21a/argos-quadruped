<div align="center">

# ARGOS & ARGOS 2.5

**Active Probing, Tactile Feet & Quadruped Fault Recovery — *Is a better diagnosis worth the delay?***

[![MuJoCo](https://img.shields.io/badge/MuJoCo-Physics_Sim-0F172A?style=flat-square)](https://mujoco.org/)
[![Paired Cohorts](https://img.shields.io/badge/ARGOS-96_Families_%2F_384_Cases-1E3A8A?style=flat-square)](evidence/decisions.csv)
[![ARGOS 2.5](https://img.shields.io/badge/ARGOS_2.5-Tactile_Feet_Extension-F59E0B?style=flat-square)](extensions/argos_25/README.md)
[![Interactive Report](https://img.shields.io/badge/Site-argos.html-10B981?style=flat-square)](https://krist21a.github.io/argos.html)

**English** · [中文](README.zh-CN.md) · [Interactive Study](https://krist21a.github.io/argos.html) · [ARGOS 2.5 Extension](extensions/argos_25/README.md) · [Decisions CSV](evidence/decisions.csv) · [Experiment Notes](EXPERIMENTS.md)

</div>

<div align="center">
  <a href="evidence/decisions.csv">
    <img src="media/cover.svg" alt="ARGOS quadruped recovery: adaptive vs plan once" width="92%" />
  </a>
  <br /><sub>Standard split overview · One square per paired family (adaptive probing vs. plan once)</sub>
</div>

A short probe can reveal what went wrong underfoot — yet **acting on that information still costs recovery time**. Across two paired MuJoCo studies, **ARGOS** evaluates when to probe vs. plan once, and **ARGOS 2.5** isolates whether extra tactile foot sensing changes recovery outcomes under sliding faults.

---

## 🧭 Study Architecture

```mermaid
flowchart LR
    A["ARGOS (Root)<br/>32-tick history + alarm leg"] --> B["Act Now · Wait · Probe<br/>→ 4 recovery actions"]
    B --> C["Standard &amp; Shifted Splits<br/>96 families × 4 faults = 384"]
    D["ARGOS 2.5 (Extension)<br/>Slip-with-foot vs slip-on-ground"] --> E["Tactile Pad On vs Masked<br/>M2 (64) · M3 OOD (48)"]
    E --> F["24-Pair Material Transfer<br/>+100 ms diagnosis vs action"]
```

---

## Part I · ARGOS (Probing vs. Planning Once)

In MuJoCo, a controller sees 32 ticks of history and the alarm leg, then chooses to **act now**, **wait**, or **probe** before executing one of four recovery actions. Each split pairs 4 fault conditions within 96 families (`384` cases per split).

| Policy | Standard Split | Shifted Split |
| :--- | :---: | :---: |
| **Plan once** | **249 / 384 (64.8%)** | **202 / 384 (52.6%)** |
| **Adaptive** | 248 / 384 (64.6%) | 198 / 384 (51.6%) |
| Act now | 234 / 384 (60.9%) | 193 / 384 (50.3%) |
| Wait | 196 / 384 (51.0%) | 167 / 384 (43.5%) |
| Always probe | 180 / 384 (46.9%) | 159 / 384 (41.4%) |

**Interpretation**: On the standard split, adaptive probing wins **15** pairs, loses **16**, and ties **353** against planning once (`9,216` total evaluated records across both splits).

---

## Part II · ARGOS 2.5 (Tactile Feet & Contact Separation)

When the same foot slips, low friction may travel **with the foot** or stay **fixed on the ground**. [`extensions/argos_25/`](extensions/argos_25/README.md) compares tactile pad **on** vs. **masked** from identical parent states:

| Comparison | Tactile Enabled | Tactile Masked | Blocked Two-Sided Test |
| :--- | :---: | :---: | :---: |
| **M2 primary test** | 44 / 64 | 44 / 64 | `p = 1` |
| **M3 out-of-distribution check** | 18 / 48 | 17 / 48 | `p = 1` |

- Neither cohort proved that extra tactile sensing raised task success rate.
- In an exploratory **24-pair material-swap follow-up**, after waiting `100 ms`, tactile sensing diagnosed **`48/48`** correctly — yet diagnostic action selection passed **`39/48`** vs. **`45/48`** for fixed compensation at the same instant.
- Highlights: [Preregistered protocol](extensions/argos_25/M2.md) · [Witness pair #79](extensions/argos_25/audit/witness.md) · [OpenSCAD tactile pad](extensions/argos_25/cad/tactile.scad) · [Independent audit](extensions/argos_25/audit/README.md) · [Failures CSV](extensions/argos_25/data/failures.csv).

---

## 🚀 Reproduce & Verify

Start with **Python 3.12** from a clean copy (standard library only for the first two checks; keep assertions enabled):

```bash
python -B verify_assets.py
python -B reproduce.py
```

Deeper verification (frozen replay, paired stats, full refit across `1,024` train / `256` val / `9,216` eval records, plus ARGOS 2.5 public evidence check):

```bash
python -m pip install -r requirements.txt
python -B reproduce.py --deep
python -B paired.py
python -B refit.py
python -B extensions/argos_25/check_public.py
```

---

## 📎 Evidence & Scope

[decisions.csv](evidence/decisions.csv) · [integrated.csv](evidence/integrated.csv) · [contrasts.txt](evidence/contrasts.txt) · [EXPERIMENTS.md](EXPERIMENTS.md) · [ARGOS 2.5 README](extensions/argos_25/README.md)

*Paired contrast reports use 5,000 family-grouped bootstrap draws (seed `124`), unadjusted for multiple comparisons. All experiments run on simulated surrogate bodies and conceptual tactile pads — no hardware calibration or safety certification is claimed.* [Third-party notices](THIRD_PARTY_NOTICES.md) · [License](LICENSE.md) · [Citation](CITATION.cff)
