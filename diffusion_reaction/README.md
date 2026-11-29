# diffusion_reaction/ — 多项式反应项扩散方程的 Teacher-Student 蒸馏完整示例

> 从 Multioperator-sgHMC 仓库整合，作为 diffusion-reaction equation 的独立可复现示例。
> 所有代码自包含；数据集生成见 `dataset/`；教师权重 `results/teacher_poly_params.pkl` 随仓分发。

## 快速开始

```bash
# 服务器上（需 teacher_poly_params.pkl + data_test_poly.mat 于运行目录）
PY=/home/wutong/.conda/envs/myjax/bin/python

# 1. 训练教师（~2 min）
$PY teacher_poly.py --mode train --gpu 0

# 2. 运行五臂消融（v1-v5 × 9 seen 参数 × seed 0，~10 min）
for k in 0 1 2 3 4 5 6 7 8; do
  for a in 1 2 3 4 5; do
    $PY student_poly.py --case g$k --arm $a --seed 0 --gpu 0
  done
done

# 3. 生成对照图
$PY fig_compare.py --gpu 0       # v5/E2/E4 真解-教师-学生对照图
$PY fig_e2.py --gpu 0            # E2 亚2%误差版
```

## 目录结构

```
diffusion_reaction/
├── README.md                    ← 本文件
├── teacher_poly.py              ← 教师训练（feature 输入 = (α,β)∈ℝ²）
├── student_poly.py              ← 五臂消融（v1-v5, E1-E2, 9 组合×4 远点）
├── fig_compare.py               ← Diffusion_1 风格对照图
├── fig_e2.py                    ← E2 亚2%学生误差图
├── dataset/
│   ├── README.md                ← 数据集参数文档
│   ├── generate_dataset.py      ← Python 求解器（与 MATLAB 等价）
│   └── verify_dataset.py        ← 数据集完整性检查
├── configs/
│   └── ablation_config.json     ← 消融实验完整配置
├── figures/                     ← 论文用图（PNG）
├── results/                     ← 结果 JSON + 教师权重
├── ABLATION_NOTES.md            ← 论文素材（设置+臂定义+结果+结论+LaTeX）
├── RESULTS_5K_LR4.md            ← 5k 直训聚合结果（混合口径）
└── RESULTS_CURR_VS_10K.md       ← 课程 vs 直训全矩阵
```

## 核心结果（RESULTS_5K_LR4.md 摘要）

| 臂 | err_in | err_out | err_full | 说明 |
|---|---|---|---|---|
| v1 随机+data † | 0.0769 | 0.3634 | 0.2555 | 从零基线 |
| v2 随机+data+phys † | 0.0446 | 0.1038 | 0.0789 | 从零+物理 |
| v3 聚类+data+phys | 0.0087 | 0.0187 | **0.0143** | 最优（seen） |
| v4 聚类+data+KD | 0.0118 | 0.2696 | 0.1846 | 负对照（无物理必崩） |
| v5 聚类+全配置 | 0.0091 | 0.0200 | **0.0153** | 完整管线 |
| E1 随机+KD+phys † | 0.0665 | 0.0957 | 0.0834 | 零数据+随机初始化 |
| E2 聚类+KD+phys | 0.0087 | 0.0214 | **0.0160** | 零数据+教师迁移 |

† = 从零臂用 lr=1e-3；聚类臂用 lr=1e-4（RESULTS_5K_LR4 §3 的乘性交互结论）。

## 论文引用

- 五臂设置、对照链、LaTeX 表格：`ABLATION_NOTES.md`
- 分参数明细（9 seen × 5 臂 + 4 unseen × 2 臂）：`RESULTS_5K_LR4.md`
- 训练协议归因（5k/10k/课程×2 lr）：`RESULTS_CURR_VS_10K.md`
