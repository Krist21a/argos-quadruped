<div align="center">

# ARGOS & ARGOS 2.5 · 四足恢复与触觉足垫

**更准的诊断值得这段等待吗？**

[![MuJoCo](https://img.shields.io/badge/MuJoCo-Physics_Sim-0F172A?style=flat-square)](https://mujoco.org/)
[![Paired Cohorts](https://img.shields.io/badge/ARGOS-96_Families_%2F_384_Cases-1E3A8A?style=flat-square)](evidence/decisions.csv)
[![ARGOS 2.5](https://img.shields.io/badge/ARGOS_2.5-%E8%A7%A6%E8%A7%89%E8%B6%B3%E5%9E%AB%E6%89%A9%E5%B1%95-F59E0B?style=flat-square)](extensions/argos_25/README.md)
[![Interactive Report](https://img.shields.io/badge/Site-argos.html-10B981?style=flat-square)](https://krist21a.github.io/argos.html?lang=zh)

[English](README.md) · **中文** · [交互实验页](https://krist21a.github.io/argos.html?lang=zh) · [ARGOS 2.5 扩展](extensions/argos_25/README.md) · [逐例决策](evidence/decisions.csv) · [实验细节](EXPERIMENTS.md)

</div>

<div align="center">
  <a href="evidence/decisions.csv">
    <img src="media/cover.svg" alt="四足恢复与世界模型：主动策略与一次规划" width="92%" />
  </a>
  <br /><sub>常规测试概览 · 每个方块代表一组配对实验族（主动试探 vs. 一次规划）</sub>
</div>

短暂试探能改善故障辨别，却也占用宝贵的恢复时间。本仓库包含两项配对 MuJoCo 研究：**ARGOS** 对比试探与一次规划；**ARGOS 2.5** 进一步检验新增触觉足垫在滑动故障下究竟能否改变恢复结局。

---

## 🧭 研究结构

```mermaid
flowchart LR
    A["ARGOS（根目录）<br/>32 周期历史 + 报警腿"] --> B["立即干预 · 等待 · 试探<br/>→ 选择 4 种恢复动作"]
    B --> C["常规与分布偏移测试<br/>96 族 × 4 故障 = 384 例"]
    D["ARGOS 2.5（扩展）<br/>随脚滑动 vs 地面低摩擦"] --> E["开放触觉 vs 屏蔽触觉<br/>M2 (64) · M3 分布外 (48)"]
    E --> F["24 对材料交换追加验证<br/>+100 ms 诊断 vs 动作"]
```

---

## 第一部分 · ARGOS（试探 vs. 一次规划）

MuJoCo 中控制器获得 32 个周期历史与报警腿编号，可在**立即行动**、**等待**或**试探**后选择四种恢复动作之一；每组含 96 个家族 × 4 种故障（共 `384` 例）。

| 策略 | 常规测试 | 分布偏移 |
| :--- | :---: | :---: |
| **一次规划** | **249 / 384（64.8%）** | **202 / 384（52.6%）** |
| **主动策略** | 248 / 384（64.6%） | 198 / 384（51.6%） |
| 立即干预 | 234 / 384（60.9%） | 193 / 384（50.3%） |
| 等时等待 | 196 / 384（51.0%） | 167 / 384（43.5%） |
| 始终试探 | 180 / 384（46.9%） | 159 / 384（41.4%） |

常规组中，主动策略相对一次规划**胜 15、负 16、平 353**（两组共核对 `9,216` 条记录）。

---

## 第二部分 · ARGOS 2.5（触觉足垫与接触分离）

在同一只脚发生滑动时，低摩擦可能跟着脚移动，也可能固定在地面。[`extensions/argos_25/`](extensions/argos_25/README.md) 在同一母状态下对比开放与屏蔽新增触觉：

| 比较 | 开放新增触觉 | 屏蔽新增触觉 | 双侧分块检验 |
| :--- | :---: | :---: | :---: |
| **M2 主检验** | 44 / 64 | 44 / 64 | `p = 1` |
| **M3 分布外复核** | 18 / 48 | 17 / 48 | `p = 1` |

- 两组均**未证实**额外触觉提高任务成功率。
- 在追加的 **24 对材料交换场景**中，多等 `100 ms` 后触觉判断对了 **`48/48`**；但按诊断选动作通过 **`39/48`**，而同一时刻固定补偿通过 **`45/48`**。
- 关键入口：[预注册协议](extensions/argos_25/M2.md) · [第 79 对见证样例](extensions/argos_25/audit/witness.md) · [OpenSCAD 触觉足垫](extensions/argos_25/cad/tactile.scad) · [独立复算](extensions/argos_25/audit/README.md) · [失败案例](extensions/argos_25/data/failures.csv)。

---

## 🚀 复现与校验

在干净目录使用 **Python 3.12**（前两条仅依赖标准库，请保留 Python 断言）：

```bash
python -B verify_assets.py
python -B reproduce.py
```

深度核对（重放冻结模型、配对统计、重拟合 `1,024` 训练 / `256` 验证 / `9,216` 测试记录，以及 ARGOS 2.5 公开证据校验）：

```bash
python -m pip install -r requirements.txt
python -B reproduce.py --deep
python -B paired.py
python -B refit.py
python -B extensions/argos_25/check_public.py
```

---

## 📎 数据索引与范围说明

[decisions.csv](evidence/decisions.csv) · [integrated.csv](evidence/integrated.csv) · [contrasts.txt](evidence/contrasts.txt) · [EXPERIMENTS.md](EXPERIMENTS.md) · [ARGOS 2.5 README](extensions/argos_25/README.md)

*全部实验基于简化四足仿真模型与概念触觉足垫，无实机标定或安全认证宣称。* [资产来源](THIRD_PARTY_NOTICES.md) · [权利说明](LICENSE.md) · [引用](CITATION.cff)
