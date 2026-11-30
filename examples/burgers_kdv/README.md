# Burgers–KdV Teacher–Student Ablation Example

本目录是 Burgers–KdV 方程的完整可复现示例：稀疏 teacher（26×26 数据、[0,0.5]）
→ 压缩 student → 数据/物理/KD 消融 → 多时域外推与 off-grid 参数泛化。
所有图、JSON 与数据文件均有完整来源记录（见 [provenance/PROVENANCE.md](provenance/PROVENANCE.md)）。

方程（周期边界，x∈[0,1]）：

```
u_t + u*u_x - ε u_xx + δ u_xxx = 0
```

网格参数：ε∈{0.01,0.02,0.03}，δ∈{1e-4,4e-4,9e-4}（9 组合）；
off-grid 参数取 9 个网格点在 (ε,δ) 平面的 4 个单元中心：
(0.015,2.5e-4)、(0.015,6.5e-4)、(0.025,2.5e-4)、(0.025,6.5e-4)。

---

## 目录结构

```
examples/burgers_kdv/
├── README.md
├── configs/                 # 全局实验配置 + 71 个 per-run config
├── code/
│   ├── data_gen/            # MATLAB/Python 数据生成（伪谱 IF-RK4）
│   ├── experiments/         # teacher 训练、消融训练、评估、代表样本选择
│   ├── figures/             # 汇总与绘图脚本
│   └── repro/               # 一键复现脚本
├── results/
│   ├── figures/             # 6 张结果图
│   ├── aggregates/          # 汇总 JSON
│   └── runs/<run_id>/       # 每次运行的 config.json + results.json（+本地日志/参数）
└── provenance/
    ├── PROVENANCE.md        # 图/数据 → 脚本 → 配置 → 输入 的完整映射
    ├── run_manifest.json    # 71 次运行的配置汇总
    └── checksums_data.txt   # 数据文件 SHA256
```

---

## 1. 数据生成

| 文件 | 说明 |
|---|---|
| `code/data_gen/Burgers_KdV.m` | 傅里叶伪谱 + IF-RK4 求解器（N=256, Δt=5e-5, 2/3 去混淆） |
| `code/data_gen/gen_TS_extrap_data.m` | 生成 `TS_extrap_data_robust.mat`：u_train (4500,101,101, t≤0.5)、u_test (900,101,101, t≤1)、fea |
| `code/data_gen/gen_extrap_refs.py` | 生成 `TS_extrap_T{0.5,1,1.5,2,3}_refs.mat`（各 900 条测试解） |
| `code/data_gen/gen_offgrid_refs.py` | 生成 4 个 off-grid 参数的 `TS_offgrid_p{1..4}_refs.mat`（各 100 条，[0,2]） |

配置见 `configs/data_generation.json`；数据文件 SHA256 见 `provenance/checksums_data.txt`。
`.mat` 数据体积大，不入库，需要在服务器上按上述脚本生成。

---

## 2. Teacher 与消融协议

**Teacher**（`code/experiments/eval_teacher_extrap.py`，配置 `configs/teacher.json`）：
modified-MLP 乘性 DeepONet（feature/branch/trunk 均 100 宽），仅用 26×26 稀疏数据在
[0,0.5] 上训练 50k 步，输出 `teacher_extrap_params.pkl`。

**Student**：branch `[101,50×6,100]`、trunk `[3,50×6,100]`；两种初始化：

- **聚类初始化**：teacher branch/trunk 经 KMeans 压缩（100→50，random_state=42），frozen feature 网；
- **随机初始化**：普通 DON（plain MLP，Xavier）。

**损失**（`code/experiments/ablation_variants.py`）：

| 项 | 形式 | 权重 | 域 |
|---|---|---:|---|
| data | MSE（26×26 稀疏场） | 10 | [0,0.5] |
| ICS | RMSE（逐点 (u0,x) 配对） | 100 | t=0 |
| physics | RMSE（PDE 残差） | 1 | [0,T_stud] |
| KD | RMSE（teacher 输出） | 10 | [0,0.5] |

**预算**（快速训练）：无 KD 变体 10k 步；含 KD 变体 5k KD 预热 + 5k mix。
Adam，lr 1e-3（指数衰减 0.9/2000）；batch：data/KD 32，ICS 5000，残差 20000。

### 消融变体

| 编号 | 初始化 | data | physics | KD | 说明 |
|---|---|---:|:---:|:---:|---|
| v1 | 随机 | ✓ | – | – | 纯数据 |
| v2 | 随机 | ✓ | ✓ | – | 数据+物理 |
| v3 | 聚类 | ✓ | ✓ | – | 聚类先验 + 数据 + 物理 |
| v4 | 聚类 | ✓ | – | ✓ | 数据 + KD（无物理） |
| v5 | 聚类 | ✓ | ✓([0,1]) | ✓ | 完整流程，physics [0,1] |
| v6 | 聚类 | ✓ | ✓([0,1.5]) | ✓ | 完整流程，physics [0,1.5] |
| v7 | 聚类 | ✓ | ✓([0,2]) | ✓ | 完整流程，physics [0,2] |
| E1 | 随机 | – | ✓ | ✓ | off-grid（无数据），随机初始化 |
| E2 | 聚类 | – | ✓ | ✓ | off-grid（无数据），聚类初始化 |

网格实验：9 个参数各训练一个专用 student，在该参数 100 条测试初值上评估后对 9 个参数取均值。
测试域：[0,0.5]、[0.5,1]、[0,1]、[0,1.5]、[0,2]。

---

## 3. 结果（本次完整复现）

### 3.1 九参数平均（mean ± std，相对 L2）

![grid9_avg](results/figures/grid9_avg.png)

| 模型 | [0,0.5] | [0.5,1] | [0,1] | [0,1.5] | [0,2] |
|---|---:|---:|---:|---:|---:|
| teacher | 0.0130±0.0019 | 0.0863±0.0069 | 0.0455±0.0049 | 0.1437±0.0076 | 0.2728±0.0203 |
| v1 随机+data | 0.1550±0.0270 | 0.2780±0.0568 | 0.1986±0.0467 | 0.2469±0.0449 | 0.3040±0.0475 |
| v2 随机+data+physics | 0.1518±0.0336 | 0.2399±0.0788 | 0.1841±0.0563 | 0.1944±0.0653 | 0.1981±0.0683 |
| v3 聚类+data+physics | 0.0513±0.0246 | 0.0940±0.0525 | 0.0680±0.0384 | 0.0768±0.0430 | 0.0832±0.0438 |
| v4 聚类+data+KD（无 physics） | 0.0213±0.0038 | 0.1850±0.0141 | 0.0956±0.0152 | 0.3148±0.0446 | 0.6236±0.0841 |
| **v7 完整（physics [0,2]）** | **0.0193±0.0041** | **0.0505±0.0238** | **0.0326±0.0154** | **0.0431±0.0214** | **0.0512±0.0237** |

v7 逐参数明细：

| combo | ε, δ | [0,0.5] | [0.5,1] | [0,1] | [0,1.5] | [0,2] |
|---|---|---:|---:|---:|---:|---:|
| 1 | 0.01, 1e-4 | 0.0272 | 0.0930 | 0.0601 | 0.0790 | 0.0900 |
| 2 | 0.01, 4e-4 | 0.0245 | 0.0798 | 0.0519 | 0.0687 | 0.0783 |
| 3 | 0.01, 9e-4 | 0.0215 | 0.0760 | 0.0490 | 0.0702 | 0.0827 |
| 4 | 0.02, 1e-4 | 0.0187 | 0.0397 | 0.0261 | 0.0325 | 0.0378 |
| 5 | 0.02, 4e-4 | 0.0194 | 0.0398 | 0.0263 | 0.0334 | 0.0406 |
| 6 | 0.02, 9e-4 | 0.0160 | 0.0322 | 0.0216 | 0.0278 | 0.0333 |
| 7 | 0.03, 1e-4 | 0.0173 | 0.0387 | 0.0226 | 0.0323 | 0.0436 |
| 8 | 0.03, 4e-4 | 0.0156 | 0.0317 | 0.0197 | 0.0241 | 0.0289 |
| 9 | 0.03, 9e-4 | 0.0138 | 0.0236 | 0.0163 | 0.0202 | 0.0252 |

### 3.2 physics 采样域消融（九参数均值）

![physrange_ablation](results/figures/physrange_ablation.png)

| physics 域 | [0,0.5] | [0.5,1] | [0,1] | [0,1.5] | [0,2] |
|---|---:|---:|---:|---:|---:|
| v5: [0,1] | 0.0185 | 0.0445 | 0.0291 | 0.0516 | 0.1380 |
| v6: [0,1.5] | 0.0191 | 0.0488 | 0.0316 | 0.0414 | 0.0545 |
| v7: [0,2] | 0.0193 | 0.0505 | 0.0326 | 0.0431 | 0.0512 |

### 3.3 off-grid 参数（训练无 data，[0,2]）

![offgrid_results](results/figures/offgrid_results.png)
![offgrid_err_split](results/figures/offgrid_err_split.png)

E1（随机初始化）：

| 参数点 | err_in (t<0.5) | err_out (t>0.5) | err_overall |
|---|---:|---:|---:|
| p1 (0.015, 2.5e-4) | 0.0754 | 0.1522 | 0.1161 |
| p2 (0.015, 6.5e-4) | 0.0678 | 0.1288 | 0.0984 |
| p3 (0.025, 2.5e-4) | 0.0498 | 0.1071 | 0.0720 |
| p4 (0.025, 6.5e-4) | 0.0516 | 0.1107 | 0.0756 |
| **均值±std** | **0.0611±0.0108** | **0.1247±0.0179** | **0.0905±0.0179** |

E2（聚类初始化）：

| 参数点 | err_in (t<0.5) | err_out (t>0.5) | err_overall |
|---|---:|---:|---:|
| p1 (0.015, 2.5e-4) | 0.0433 | 0.0678 | 0.0550 |
| p2 (0.015, 6.5e-4) | 0.0417 | 0.0652 | 0.0529 |
| p3 (0.025, 2.5e-4) | 0.0168 | 0.0455 | 0.0289 |
| p4 (0.025, 6.5e-4) | 0.0156 | 0.0495 | 0.0291 |
| **均值±std** | **0.0294±0.0132** | **0.0570±0.0096** | **0.0415±0.0125** |

teacher 的 [0,2] overall 为 0.2702±0.0033（p1–p4：0.2736/0.2701/0.2724/0.2649）。

### 3.4 代表样本场图（误差面板标注 rel L2）

v7（combo 9，ε=0.03、δ=9e-4，IC#93，student rel=0.0507）：

![v7_combo9_field](results/figures/v7_combo9_field.png)

E2（off-grid p4，0.025、6.5e-4，IC#38，student rel=0.0414）：

![E2_offgrid_p4_field](results/figures/E2_offgrid_p4_field.png)

---

## 4. 主要结论

1. **physics 覆盖范围决定外推**：[0,2] 误差随 physics 域 [0,1]→[0,1.5]→[0,2]
   为 0.138→0.055→0.051；无 physics 的 v4 达 0.624。域内精度几乎不变（0.019–0.033）。
2. **KD 决定精度**：无 KD 的 v2/v3 在 [0,1] 为 0.184/0.068，v7 为 0.033；
   v4 域内好但外推崩溃。
3. **聚类初始化优于随机**：v3 vs v2（[0,1] 0.068 vs 0.184）；off-grid E2 0.042 vs E1 0.091。
4. **off-grid 无需数据**：仅 teacher KD + physics，E2 在 [0,2] 达 0.042（teacher 0.270），
   与网格参数 v7 的 0.051 相当。
5. **快速训练**：10k（无 KD）/ 5k+5k（有 KD）即可达到上述精度。

---

## 5. 复现

环境：Linux + NVIDIA GPU（本次 4×RTX 4090）+ `/home/wutong/.conda/envs/myjax`
（jax 0.4.30, scipy, scikit-learn, matplotlib, torch）；MATLAB 仅用于基础数据集生成。

```bash
bash code/repro/repro_burgers_kdv.sh
```

该脚本依次执行：重新生成 T 参考解与 off-grid 参考解 → 重训 teacher →
71 个消融训练（每 run 保存 config/log/result）→ 汇总 JSON → 6 张图。
本次复现：参考解约 15 分钟、teacher 约 8 分钟、71 个训练约 2 小时。

数据准备（首次运行）：

- `Burger.mat`（1200×101 初值）置于工作目录；
- `gen_TS_extrap_data.m` 需 MATLAB 生成 `TS_extrap_data_robust.mat`（约 402MB，未入库）。

---

## 6. 来源与校验

- 每个 run 的配置与结果：`results/runs/<run_id>/{config.json, results.json}`；
- 汇总与图的脚本映射：`configs/plots.json`；
- 完整清单：`provenance/run_manifest.json`；
- 数据文件 SHA256：`provenance/checksums_data.txt`。

### 已知修正（透明记录）

早期实现的 ICS 损失错误地把整条 t=0 剖面与单个传感器标量比较，导致初值接缝误差。
修复为按 (u0,x) 逐点配对后，v7 combo9（IC#42）[0,2] 误差由 0.0689 降到 0.0251，
t=0 接缝 MAE 由 0.173 降到 0.0017。**本目录所有结果均为修复后重新训练得到**。
