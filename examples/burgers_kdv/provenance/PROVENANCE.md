# 数据与图片来源清单

所有结果均来自 2026-11-30 在服务器 `/tmp/pidon_repro/repro_burgers_kdv` 的
**完整复现**（`code/repro/repro_burgers_kdv.sh`）。每个 run 的配置与结果见
`results/runs/<run_id>/`，汇总配置见 `configs/`，71 次运行的合并清单见
`provenance/run_manifest.json`。

## 1. 数据文件（大文件，不入库）

| 文件 | 生成脚本 | 配置 | 复现方式 | SHA256（见 checksums_data.txt） |
|---|---|---|---|---|
| `Burger.mat` | 外部给定（1200×101 初值） | — | 服务器现有文件 | 已记录 |
| `TS_extrap_data_robust.mat` (402MB) | `code/data_gen/gen_TS_extrap_data.m` + `Burgers_KdV.m` | `configs/data_generation.json` | MATLAB（未在本轮重算，保留原文件，校验和一致） | 已记录 |
| `TS_extrap_T{0.5,1,1.5,2,3}_refs.mat` | `code/data_gen/gen_extrap_refs.py` | `configs/data_generation.json` | **本轮重新生成** | 已记录 |
| `TS_offgrid_p{1..4}_refs.mat` | `code/data_gen/gen_offgrid_refs.py` | `configs/data_generation.json` | **本轮重新生成** | 已记录 |
| `teacher_extrap_params.pkl` | `code/experiments/eval_teacher_extrap.py` | `configs/teacher.json` | **本轮重新训练** | 未入库 |

说明：复现时基础数据集 `TS_extrap_data_robust.mat` 使用服务器既有文件（生成代码与配置齐全，
SHA256 记录在案）；其余参考解与 teacher 参数均重新生成/训练。

## 2. 图片与汇总数据

| 产物 | 生成脚本 | 输入 | 对应 run / 配置 |
|---|---|---|---|
| `results/figures/grid9_avg.png` | `code/figures/aggregate_ablation.py` | `results/aggregates/ablation_summary_all.json`、`teacher_eval_all.json` | v1–v4 + v7（`var{V}_C{c}_T2_{10k|5k5k}` 共 45 run），configs/ablation_grid.json |
| `results/figures/physrange_ablation.png` | `code/figures/aggregate_physrange.py` | `results/aggregates/physrange_summary.json` | v5/v6/v7（18+9 run），configs/ablation_physrange.json |
| `results/figures/offgrid_results.png` | `code/figures/aggregate_ablation.py` | `ablation_summary_all.json`、`teacher_eval_all.json` | E1 (`var6_offp{k}_T2_5k5k`) / E2 (`var5_offp{k}_T2_5k5k`)，configs/ablation_offgrid.json |
| `results/figures/offgrid_err_split.png` | `code/figures/plot_errsplit.py` | `results/aggregates/offgrid_errsplit_var{5,6}.json` | 同上；由 `eval_offgrid_errsplit.py` 从各 run 的 `params.pkl` 重算 |
| `results/figures/v7_combo9_field.png` | `code/figures/plot_field_diffusion.py` | `var5_C9_T2_5k5k` 参数、`TS_extrap_T2_refs.mat`、`teacher_extrap_params.pkl` | IC#93（由 `select_representative_ic.py` 选取，rel=0.0507≈均值 0.0512） |
| `results/figures/E2_offgrid_p4_field.png` | `code/figures/plot_field_diffusion.py` | `var5_offp4_T2_5k5k` 参数、`TS_offgrid_p4_refs.mat` | IC#38（rel=0.0414≈均值 0.0415） |
| `results/aggregates/ablation_summary_all.json` | `code/figures/aggregate_ablation.py` | 53 个 run 的 `results.json` | — |
| `results/aggregates/physrange_summary.json` | `code/figures/aggregate_physrange.py` | 27 个 run（v5/v6/v7 × 9） | — |
| `results/aggregates/teacher_eval_all.json` | `code/experiments/teacher_eval_all.py` | teacher pkl + T refs + off-grid refs + Burger.mat | — |
| `results/aggregates/offgrid_errsplit_var{5,6}.json` | `code/experiments/eval_offgrid_errsplit.py` | off-grid run 参数 + off-grid refs | — |

## 3. 复现命令

```bash
cd /path/to/workdir          # 含 Burger.mat / TS_extrap_data_robust.mat
bash code/repro/repro_burgers_kdv.sh
```

脚本会生成 `configs/<run_id>.json`（每次运行前）、`logs/<run_id>.log`、
`ablation_var*_results.json`、`ablation_var*_params.pkl`，并最终生成上述图与汇总 JSON。

## 4. 环境与耗时

- 4×RTX 4090；`XLA_PYTHON_CLIENT_MEM_FRACTION=0.2`，12 路并发；
- 参考解生成约 15 分钟；teacher 约 8 分钟；71 个训练约 2 小时；汇总与图约 10 分钟；
- 结果确定性：重复运行误差差异 <3%（FFT/内核非完全逐位确定；数据校验和仅对 `Burger.mat`
  与基础数据集保持不变）。
