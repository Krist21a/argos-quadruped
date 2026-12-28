---
tags: [ARGOS25, 反馈与决策]
lesson: 11
---

[10 MPC 与接触模式优化](10%20MPC%20与接触模式优化.md) · [00 课程地图](00%20课程地图.md) · [12 世界模型与条件概率](12%20世界模型与条件概率.md)

# 11 PPO 与 Residual PPO

> [!question] 概率比超过 1.2 时，负优势样本也会停止更新吗？

## 原理

先用当前策略与真实仿真交互，保存采样动作及旧分布，再用相同批次做有限轮更新。全量微调从已训练的 53 维步态网络出发。残差分支保留基座网络，在输出均值上加一个末层初始为零的小网络。触觉分支额外接收 36 维信号。固定标准差 0.075，计算概率时使用限幅前高斯样本。

## 公式

$$
\delta_t=r_t+\gamma(1-f_t)V_{t+1}-V_t,\quad \hat A_t=\delta_t+\gamma\lambda(1-e_t)\hat A_{t+1},\quad L=\mathbb E\min(\rho_t\hat A_t,\operatorname{clip}(\rho_t,0.8,1.2)\hat A_t)
$$

f 表示任务终止，e 还包含截断。截断后仍可从最后的有效观测估计后续价值，但不能把下个回合的优势递推回来。概率比 ρ 是各关节对数概率差求和后取指数。代码使用 γ=0.99、λ=0.95，并对策略均值偏离原步态施加二次惩罚。

## 代码

[实验函数与公共读取器](labs.py) · [项目对应文件](../src/ppo25.py) · [交叉核对](../src/roll25.py)

```python
def lab11():
    train=list((OLD/'data/ppo').glob('*/curve.json'))
    n=sum(t['steps'] for path in train for t in json.loads(path.read_text()))
    curves=sorted((R/'data/ppo').glob('*/curve.json'))
    steps=[sum(v['steps'] for v in json.loads(p.read_text())) for p in curves]
    assert len(curves)==8 and set(steps)=={8192}
    A=np.array([2.,-2.]);ratio=np.full(2,1.35)
    clip=np.minimum(ratio*A,np.clip(ratio,.8,1.2)*A)
    return f"M1 共 {len(train)} 组 {n} 步，2.5 共 {len(curves)} 组 {sum(steps)} 步。裁剪教学样本 {clip.round(2)}"
```

## 实验

检查 2.5 的 full、residual、touch、risk 两个种子各 8 轮、每轮 1024 步。用裁剪样本核对概率比 1.35、优势 ±2 时的目标。再打开 roll25.py 找出训练奖励中可用而控制输入中禁止的信号。三轮重复使用样本不能三倍计入环境交互。

在课程目录运行 `python -X utf8 -B labs.py 11`。下方记录来自训练日志与裁剪算例。

```text
M1 共 14 组 140592 步，2.5 共 8 组 65536 步。裁剪教学样本 [ 2.4 -2.7]
```

## 失败案例

将裁剪后的执行动作直接代回高斯概率会破坏旧策略重放检查。即使执行端动作有界，旧策略高斯样本的概率仍应在原采样空间计算。仅回归高分动作也不具备在策略更新和优势估计。

## 独立练习

如果奖励为 0、当前价值 1、下一状态价值 2，分别发生跌倒和时间截断时，末帧优势是多少？

> [!tip]- 展开核对答案
> 跌倒时为 −1，时间截断时为 0.99×2−1=0.98。两者都应切断跨回合递推。若最后观测被自动重置替换，先取出真正的末帧。

[10 MPC 与接触模式优化](10%20MPC%20与接触模式优化.md) · [00 课程地图](00%20课程地图.md) · [12 世界模型与条件概率](12%20世界模型与条件概率.md)
