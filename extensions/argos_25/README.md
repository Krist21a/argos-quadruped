# ARGOS 2.5 · Embodied Terrain Intelligence

**When does better diagnosis change the recovery outcome?** This extension uses paired simulated contact conditions to separate the effects of mechanics, information and action choice. The earlier ARGOS study remains at the repository root.

在同一只脚发生滑动时，低摩擦可能跟着脚移动，也可能固定在地面。我们在同一母状态下比较试探、等待和恢复动作，保留提前停止和未达标的轨迹。

| 比较 | 开放新增触觉 | 屏蔽新增触觉 | 双侧分块检验 |
|---|---:|---:|---:|
| M2 主检验 | 44/64 | 44/64 | p = 1 |
| M3 分布外复核 | 18/48 | 17/48 | p = 1 |

两组均未证实额外触觉提高任务成功率。在追加的 24 对材料交换场景中，多等 100 ms 后，触觉判断对了 48/48。按诊断选择保持或组合动作通过 39/48，同一时刻固定补偿通过 45/48。这是探索性对照，给定了触发时刻和探测腿。

### Recheck the public evidence

With Python 3.12 and NumPy 2.2.6, run from the repository root.

```sh
python -B verify_assets.py
python -B extensions/argos_25/check_public.py
```

The second check verifies the frozen inputs, paired primary endpoints, training curves, follow-up decisions and one small paired recording. It needs no network, simulator, external weights or GPU. The full independent simulation audits are documented separately.

- [预注册协议](M2.md) · [冻结哈希](lock.json) · [独立复算](audit/README.md) · [失败案例](data/failures.csv)
- [足垫设计](cad/README.md) · [OpenSCAD](cad/tactile.scad) · [观测与地图](perception/README.md) · [机电健康](health/README.md) · [惯性附件](tail/README.md)
- [物理环境](src/sim.py) · [物理分支](src/branches25.py) · [世界模型](src/world25.py) · [PPO](src/ppo25.py) · [全身控制](src/wbc25.py) · [导航](src/nav25.py) · [连续任务](src/mission25.py)
- [第 79 对](audit/witness.md) · [时间与噪声敏感性](data/delay.csv) · [24 对追加验证](data/transfer.csv) · [PPO 复训练](data/retrain/repeat.json)
- [文献对照](literature/matrix.csv) · [课程地图](course/00%20课程地图.md) · [学习曲线](data/learning.csv) · [控制器留出结果](data/policy.csv)

The witness was identified after searching 84 pairs. At 1.95 s the two 17 × 98 histories match exactly. Only different actions satisfy the original 6.50 s joint progress and stability criterion. Removing the final progress requirement admits a common action. Noise and integration changes also affect the result. The finding does not establish that a fall is unavoidable.

### Scope and dependencies

These are simulations. The pad is a dimensional concept with soft numerical limits, no hardware calibration or safety certification. The original global study and this extension use different experiments. Read [the asset notes](../../THIRD_PARTY_NOTICES.md) before reuse.

本文档与复核脚本可独立使用。其他实验脚本按本地研究目录组织。需自行提供有权使用的原型模型与步态，分别放到仓库根目录下的 `data/aliengo.xml` 和 `data/actor.npz`。转换脚本为 `core/model.py` 和 `core/export.py`，使用同级工程 `03_Webots_Aliengo/project` 的输入。物理解释器使用 MuJoCo 3.3.7、NumPy 2.2.6、SciPy 1.18.1。训练解释器使用 PyTorch 2.8 CPU，设置 `MJ_PY` 指向物理解释器。重跑实验请使用独立副本以保留表格。

The public branch omits third-party models and checkpoints, binaries, raw article snapshots, videos, large simulation banks and generated web assets. Some workflows, lesson exercises and rendering scripts rely on those local inputs or earlier projects. Reports referring to the full workspace describe the original experiments. The analysis here provides no claim of hardware readiness.
