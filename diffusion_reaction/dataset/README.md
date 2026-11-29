# 数据集生成与验证（Python 端）

> 本目录提供 diffusion-reaction 数据集的 Python 读取/验证/复现接口。
> 原始 .mat 文件由 MATLAB 求解器生成（源码见下方"MATLAB 源码"节），
> 此处提供等价的 Python 求解器用于交叉验证，以及完整的数据集参数文档。

## 数据集参数文档（v4 摘要）

| 项 | 值 |
|---|---|
| PDE | u_t = u_xx − (αu² + βu) + sin(x)，x∈[0,2]，t∈[0,0.02] |
| 初值 | u(x,0) = 1 + Σw_k·sin(ν_k·πx)，ν_k∈{1,2,4,6}，w_k~U(−1,1) |
| 边界 | u(0,t) = u(2,t) = 1（非齐次 Dirichlet，恒为初值端点值） |
| 参数平面 | (α,β)∈[−1,1]²；训练网格 {−1,0,1}²（9 组合×100 初值=900 样本） |
| 测试集 | 650 样本 = part1（9 组合×50 新初值）+ part2（4 个远参数点×50 初值） |
| 训练集分辨率 | 18×41（[0,0.01]×[0,2]，稠密解子采样） |
| 测试集分辨率 | 273×161（[0,0.02]×[0,2]，稠密不下采样） |
| 远参数点 | 距训练网格 ≥0.5、彼此 ≥0.35、[-1,1]²内部；实际采到 4 个 |

## 文件清单

| 文件 | 功能 |
|---|---|
| `generate_dataset.py` | Python 求解器 + .mat 生成/验证（Crank-Nicolson + 中点外推） |
| `verify_dataset.py` | 数据集完整性检查（形状、初值、边界、参数对齐） |
| `数据集参数文档.md` | 完整参数文档（从服务器源目录复制） |

## Python 求解器（generate_dataset.py）

与 MATLAB `Solution_generator.m v2` 等价的 Python 实现：

- 时间推进：Crank-Nicolson（扩散项二阶）
- 反应项：中点外推 1.5·g(u^{j-1}) − 0.5·g(u^{j-2})
- 线性代数：稀疏三对角 + `scipy.linalg.solve_banded`
- 空间步长 dx = L/(P−1)；时间步长 dt = T/(K−1)

用法：
```bash
# 生成训练集（900 样本 × 18×41）
python generate_dataset.py --mode train --out data_train_poly.mat

# 生成测试集（650 样本 × 273×161）
python generate_dataset.py --mode test --out data_test_poly.mat

# 验证已有数据集
python verify_dataset.py --train data_train_poly.mat --test data_test_poly.mat
```

## MATLAB 源码（服务器路径）

```
~/ML/HBC-diffusion-reaction/
├── main.m                     ← 训练集生成（rng(2024)）
├── Generation_testdata.m      ← 测试集生成（rng(2025)）
├── Solution_generator.m       ← 求解器 v2（CN + 中点外推）
├── initial_generator.m        ← 初值生成
├── data_train_poly.mat        ← 4.8 MB（900×18×41）
├── data_test_poly.mat         ← 214 MB（650×273×161）
└── 数据集参数文档.md           ← 完整文档
```

MATLAB R2017b+（需 `decomposition` 函数）；`repelem` 需 R2015a+。
