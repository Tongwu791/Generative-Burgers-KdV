# 基准模型：稀疏 26×26 student 多时域时间外推（Burgers-KdV）

本文件夹将「稀疏 teacher（26×26 数据驱动，[0,0.5]）→ student（compress_layer + KD-only 预热 +
mix）外推到不同长度时间域 [0,T]」整理为一份可复现的**新基准**。

方程（Burgers-KdV，周期边界，x∈[0,1]）：

```
u_t + u*u_x - eps*u_xx + delta*u_xxx = 0
```

9 组参数组合：eps∈{0.01, 0.02, 0.03}，delta∈{1e-4, 4e-4, 9e-4}。

---

## 目录结构

```
benchmark_student_extrap_26/
├── README.md                          # 本文档：全流程 + 基准协议 + 结果
├── student_extrap_multidomain.py      # 基准主脚本：单 T 的 student 外推（压缩+KD预热+mix）
├── student_extrap_multidomain_curve.py# 带训练过程 L2 曲线的版本（评估早停）
├── eval_teacher_extrap.py              # 训练完整/稀疏 teacher 并在多 [0,T] 域评估（teacher 基线）
├── gen_extrap_refs.py                  # 生成 T=1.0/1.5/2.0/3.0 参考解（Python 求解器）
├── plot_curve.py                       # 绘制 L2 随训练步数曲线
├── teacher_student_extrap_26.py        # 26×26 teacher-student 基础流程（重训稀疏 teacher 用）
├── gen_TS_extrap_data.m                # MATLAB 数据生成器（u_train/u_test/fea）
├── Burgers_KdV.m                       # MATLAB 求解器（傅里叶伪谱 + IF-RK4）
└── results/
    ├── student_L2_curves.png           # 各 T 下 L2 随 mix 步数曲线
    └── curve_T{1,1.5,2,3}_sparse_26.npz# 曲线原始数据 (steps, l2)
```

---

## 1. 算法全流程

### 第 1 步：数据生成（MATLAB）

`gen_TS_extrap_data.m` 生成 `TS_extrap_data_robust.mat`：

| 变量 | 形状 | 含义 |
|---|---|---|
| u_train | (4500, 101, 101) | 训练解场 `(N,t,x)`，t∈[0,0.5]，9 组合 × 500 初值 |
| u_test | (900, 101, 101) | 测试解场 `(N,t,x)`，t∈[0,1]，9 组合 × 100 初值 |
| fea_train/fea_test | (N, 2) | 原始参数 `[eps, delta]` |

求解器：`Burgers_KdV.m`（N_grid=256, DT=5e-5, IF-RK4, 2/3 去混淆），与 Python 参考求解器一致。

### 第 2 步：稀疏 teacher 训练（数据驱动，[0,0.5]）

`teacher_student_extrap_26.py` / `eval_teacher_extrap.py` 中实现：

1. 把 u_train 从 101×101 降采样到 **26×26**（t、x 各插值到 26 点），初值 u0 由 26 点插值回 101 点
   送入 branch（网络输入口径不变，B_LAYERS=[101]+100×7）。
2. 网络：modified-MLP（双 U 门控），乘法式 feature DeepONet：
   - feature 网 [2]+100×7，输入缩放后的 `f=[eps/0.01, delta/1e-3]`；
   - branch [101]+100×7，输入初值 101 传感器；
   - trunk [3]+100×7，输入 `[t, sin(2πx), cos(2πx)]`（傅里叶嵌入）。
3. 损失：全网格 MSE（26×26 = 676 点）。
4. 优化器：Adam + exponential_decay(1e-3, 2000, 0.9)，**50000 步**。
5. 保存 teacher 参数（feature/branch/trunk）供 student 复用。

### 第 3 步：扩展时域参考解（T=1.0/1.5/2.0/3.0）

`gen_extrap_refs.py` 用同方案 Python 求解器（N_grid=256, DT=5e-5）生成
`TS_extrap_T{T}_refs.mat`：9 组合 × 100 测试初值（Burger.mat 第 1001–1100 行），101×101 网格。

### 第 4 步：student 外推训练（compress + KD-only 预热 + mix）

`student_extrap_multidomain.py <T> sparse_26`：

1. **继承 teacher**：冻结 feature 网参数，取 teacher 的 branch/trunk 参数。
2. **compress_layer（KMeans 压缩）**：对 branch/trunk 前 6 个隐层做 KMeans 聚类合并
   （`random_state=42`），宽度从 100 → **50**；同类权重取均值、下一层按类求和、
   首隐层同步压缩 U/V 嵌入；输出层保持 100。
3. **KD 目标**：teacher 在 [0,0.5] 细网格（101×101）上的输出，batch=32。
4. **KD-only 预热**：只拟合 teacher 输出，**10000 步**。
5. **mix 训练**：**40000 步**，损失 =
   `10·KD[0,0.5] + 100·ICS(t=0) + 1·残差(t,x∈[0,T]×[0,1])`（全部 RMSE 形式）；
   KD 网格与 KD 目标严格一致；ICS 的 x 坐标用 `tile` 与初值传感器对齐；
   残差每条初值在 [0,T]×[0,1] 随机采 2500 点，batch=20000。
6. 评估：目标时域 `TS_extrap_T{T}_refs.mat` 上 900 个测试样本的相对 L2
   （整体 / t≤0.5 / t>0.5 / 子集 (0.01,1e-4)）。

### 第 5 步：训练过程 L2 曲线（评估早停）

`student_extrap_multidomain_curve.py`：与主脚本相同流程，mix 每 1000 步在前 100 个测试样本
（组合 0.01/1e-4）上评估一次相对 L2（含预热结束的步 0），曲线存 `results/curve_T{T}_sparse_26.npz`。

---

## 2. 基准结果

### 2.1 teacher（[0,0.5] 数据驱动）多时域外推误差

| 时间域 | teacher(101×101) overall | teacher(26×26) overall |
|---|---:|---:|
| [0,1] | 0.0456 | 0.0455 |
| [0,1.5] | 0.1346 | 0.1437 |
| [0,2] | 0.2495 | 0.2728 |
| [0,3] | 0.5255 | 0.5732 |

teacher 误差随 T 超线性增长，[0,3] 时已近 0.53–0.57。

### 2.2 student（compress + KD 预热 + mix，残差域 [0,T]）多时域外推误差

| 时间域 | student overall | t≤0.5 | t>0.5 | 子集(0.01,1e-4) |
|---|---:|---:|---:|---:|
| [0,1] | 0.0317 | 0.0174 | 0.0513 | 0.0528 |
| [0,1.5] | 0.0487 | 0.0176 | 0.0764 | 0.0826 |
| [0,2] | 0.0635 | 0.0178 | 0.0993 | 0.1026 |
| [0,3] | 0.0909 | 0.0175 | 0.1417 | 0.1348 |

要点：

- student 误差随 T 增长**远慢于** teacher（[0,3] 时 0.091 vs 0.573，提升约 6 倍），
  因为 mix 的 PDE 残差覆盖整个 [0,T]，直接把外推域的方程约束加入训练；
- 训练域 t≤0.5 误差恒定 ~0.017–0.018，外推不污染训练域；
- 稀疏（26×26）与完整（101×101）student 表现相当（完整版 [0,3] 为 0.0972），
  证明 26×26 稀疏数据足以支撑该基准。

### 2.3 训练过程 L2 曲线与早停建议（稀疏 26×26）

![L2 曲线](results/student_L2_curves.png)

关键读数（子集相对 L2）：

| T | 步0（预热后） | 1k | 5k | 10k | 20k | 40k（最终） |
|---|---:|---:|---:|---:|---:|---:|
| [0,1] | 0.0837 | 0.0637 | 0.0586 | 0.0557 | 0.0597 | 0.0528 |
| [0,1.5] | 0.2306 | 0.0973 | 0.0901 | 0.0901 | 0.0910 | 0.0826 |
| [0,2] | 0.4358 | 0.1257 | 0.1128 | 0.1149 | 0.1134 | 0.1026 |
| [0,3] | 0.9554 | 0.1775 | 0.1468 | 0.1473 | 0.1495 | 0.1348 |

结论：前 1k–5k 步 mix 带来绝大部分收益，5k–20k 为平台期，20k–40k 仅缓慢改善；
停在 **5k–10k 步**（预算 12–25%）精度损失约 5–11%，可节约 75–87% 的 mix 训练时间。

---

## 3. 运行指南

```bash
# 1) 生成训练数据（MATLAB，需 Burger.mat）
matlab -batch "gen_TS_extrap_data"

# 2) 生成扩展时域参考解（服务器，Python，约 15 分钟）
python gen_extrap_refs.py

# 3) 训练 teacher 并给出多时域 teacher 基线（首次需运行，产出 teacher_extrap_params.pkl）
python eval_teacher_extrap.py

# 4) student 外推基准（每 T 一个任务，4 卡并行各约 50 分钟）
python student_extrap_multidomain.py 1.0 sparse_26
python student_extrap_multidomain.py 1.5 sparse_26
python student_extrap_multidomain.py 2.0 sparse_26
python student_extrap_multidomain.py 3.0 sparse_26

# 5) （可选）训练过程 L2 曲线
python student_extrap_multidomain_curve.py 1.5 sparse_26
python plot_curve.py
```

依赖：jax（example_libraries）、scipy、torch（Dataset）、scikit-learn、tqdm；
服务器环境 `/home/wutong/.conda/envs/myjax`，数据文件与参考解放同一目录。

---

## 4. 关键实现细节（踩坑记录）

1. **fea 缩放**：网络输入 `[eps/0.01, delta/1e-3]`，残差反缩放 `eps=f0*0.01, delta=f1*1e-3`；
2. **ICS x 坐标必须用 `tile`**（`tile(linspace(0,1,P), n)`）对齐 `u0[sample, sensor]`；
   用 `repeat` 会错位并使 mix 崩溃（历史根因）；
3. **KD 网格一致性**：`student.yf` 与 KD 目标同网格（[0,0.5]）；
4. **compress_layer**：KMeans 聚类合并、下一层按类求和、首隐层同步压缩 U/V、输出层不压；
5. **网格布局**：解场 `(N,t,x)`，全网格目标按 x 主序/t 快变展平，与 `make_grid` 一致。
