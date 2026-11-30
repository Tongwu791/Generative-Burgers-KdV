# Generative-Burgers-KdV

Burgers–KdV 方程 `u_t + u u_x - ε u_xx + δ u_xxx = 0`（周期边界）的算子学习与
teacher–student 时域外推研究代码。

## 示例

- **[examples/burgers_kdv](examples/burgers_kdv/README.md)** — 完整可复现示例：
  数据生成（伪谱 IF-RK4）、稀疏 teacher、压缩 student、data/physics/KD 消融、
  physics 采样域对比、off-grid 参数泛化，以及全部图表与配置来源。
- **[diffusion_reaction](diffusion_reaction/README.md)** — 多项式反应项扩散方程的
  teacher-student 消融示例。

## 基准

- **[benchmark_student_extrap_26](benchmark_student_extrap_26/README.md)** — 稀疏 26×26
  多时域外推基准（T=1/1.5/2/3）与 plain-MLP 消融。

## 环境

- Python: jax、scipy、scikit-learn、torch、matplotlib
- MATLAB: 基础数据集生成（`Burgers_KdV.m` + `gen_TS_extrap_data.m`）
