# 四足恢复与世界模型

[ARGOS 2.5 · 触觉足垫、恢复实验与复核方法](extensions/argos_25/README.md)

**更准的诊断值得这段等待吗？**

[交互实验](https://krist21a.github.io/argos.html?lang=zh) · [English](README.md) · [逐例决策](evidence/decisions.csv) · [实验细节](EXPERIMENTS.md) · [配对结果](evidence/contrasts.txt) · [资产来源](THIRD_PARTY_NOTICES.md)

[![四足恢复与世界模型](media/cover.svg)](evidence/decisions.csv)

*主动策略与一次规划 · 常规测试*

短暂试探能改善故障辨别，却也占用恢复时间。常规和分布偏移测试中，一次规划的成功数均略高于主动策略。

## 对照设计

MuJoCo 中控制器获得 32 个周期的历史和报警腿编号。它可立即行动、等待或试探，再选四种恢复动作之一。每组包含 96 个家族，每族四种故障条件。

### 常规测试

| 策略 | 成功数 | 成功率 |
|:---|---:|---:|
| 一次规划 | 249 / 384 | 64.8% |
| 主动策略 | 248 / 384 | 64.6% |
| 立即干预 | 234 / 384 | 60.9% |
| 等时等待 | 196 / 384 | 51.0% |
| 始终试探 | 180 / 384 | 46.9% |

### 分布偏移

| 策略 | 成功数 | 成功率 |
|:---|---:|---:|
| 一次规划 | 202 / 384 | 52.6% |
| 主动策略 | 198 / 384 | 51.6% |
| 立即干预 | 193 / 384 | 50.3% |
| 等时等待 | 167 / 384 | 43.5% |
| 始终试探 | 159 / 384 | 41.4% |

常规组中，主动策略相对一次规划胜 15、负 16、平 353。每组 384 例的实验使用简化四足模型。

## 复现

在干净目录使用 Python 3.12。前两条只需标准库。安装依赖后可断网运行。请保留 Python 断言。

~~~bash
python -B verify_assets.py
python -B reproduce.py
~~~

在已激活的独立环境中运行深度检查。

~~~bash
python -m pip install -r requirements.txt
python -B reproduce.py --deep
python -B paired.py
python -B refit.py
~~~

先重放冻结模型，再从训练集拟合并冻结，最后才装入测试数据。核对两组共 9,216 条选择和成败。原始仿真库无需重新生成。

## 数据索引

[decisions](evidence/decisions.csv) · [integrated](evidence/integrated.csv)

有关代码、数据与影像的使用范围，详见[权利说明](LICENSE.md)。
