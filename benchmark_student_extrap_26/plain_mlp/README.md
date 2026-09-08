# modified-MLP vs 普通 MLP 消融（稀疏 26×26 多时域外推基准）

把基准中所有子网（feature/branch/trunk）的 modified-MLP（双 U 门控混合）换成普通 MLP，
其余完全不变：初始化随机种子与分层拆分方式一致（共享层初始权重相同，差异仅来自门控结构）、
fea 缩放、KMeans compress_layer（普通 MLP 无 U/V 嵌入，仅压缩权重列）、
KD-only 预热 10k、mix 40k（残差域 [0,T]）、评估口径。

## 文件

| 文件 | 说明 |
|---|---|
| `eval_teacher_extrap_plain.py` | 训练 plain teacher（101×101 与 26×26）并做多时域评估，存 `teacher_extrap_params_plain.pkl` |
| `student_extrap_multidomain_plain.py` | plain student 多时域外推主脚本：`python ... <T> sparse_26` |
| `plot_ablation.py` | 绘制 modified vs plain 对比图 |
| `ablation_mlp_compare.png` | 对比图 |

## 结果对比（相对 L2，900 测试样本，sparse 26×26）

### teacher（[0,0.5] 数据驱动）

| 时间域 | modified-MLP | plain MLP |
|---|---:|---:|
| [0,1] | 0.0455 | 0.0461 |
| [0,1.5] | 0.1437 | 0.0872 |
| [0,2] | 0.2728 | 0.1261 |
| [0,3] | 0.5732 | **0.1944** |

### student（compress + KD 预热 + mix）

| 时间域 | modified-MLP | plain MLP |
|---|---:|---:|
| [0,1] | **0.0317** | 0.0554 |
| [0,1.5] | **0.0487** | 0.0786 |
| [0,2] | **0.0635** | 0.0984 |
| [0,3] | **0.0909** | 0.1292 |

![对比图](ablation_mlp_compare.png)

## 结论

1. **teacher 侧（未压缩，宽 100）**：plain MLP 外推显著更优（[0,3] 时 0.194 vs 0.573，约 3 倍），
   但训练域 [0,0.5] 略差（0.021 vs 0.013）——modified-MLP 门控结构表达能力更强、更易"拟合过细"，
   短时域内损失更低但在域外发散更快；plain MLP 更平滑、外推更保守。
2. **student 侧（KMeans 压缩到宽 50）**：plain MLP 全面变差（约 1.4–1.7 倍），
   尤其训练域 t≤0.5（0.034 vs 0.017，约 2 倍）——压缩后宽度减半，普通 MLP 容量不足：
   预热终点 kd 0.0083 vs 0.0031、最终残差 0.057 vs 0.041 均印证；
   modified-MLP 的 U/V 门控相当于额外容量，压缩到 50 后仍保有较强表达能力。
3. 总体：门控结构对**压缩后的 student** 至关重要，但对**未压缩 teacher 的长时外推**不利；
   若以 student 外推精度为最终目标，保持 modified-MLP；若只关心 teacher 长时外推，可考虑普通 MLP。
