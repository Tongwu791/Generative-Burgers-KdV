#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""学生测试集平均误差 + 随外推时间增长的不确定性图。

配置 = verify_sgld_full 的最佳运行点：5000 步 ens5 warmup（MAP）+ 中位数 σ 标定 +
回火 pSGLD（T=0.01, 12k 步, 450 样本）。评估 = data_test_poly part1 块 0
（(α,β)=(−1,−1)，前 8 个新初值 × 33×33 网格）。

产出：
  1. 数值：MAP / 后验均值 的 relL2 与分带平均误差；分带 sd 与 PICP；
  2. 图（student_error_uq.png）：
     左：随 t 的 RMSE_t（后验均值）与 sd_t（后验不确定性）同图——误差增长与
         不确定性增长是否同步 = 校准的直观检验；
     右：sd(t,x) 热图（对 8 个初值平均）——不确定性集中在 [0.01,0.02] 外推段。
"""
import os, sys, time, pickle
for _i, _a in enumerate(sys.argv):
    if _a == '--gpu' and _i + 1 < len(sys.argv):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', sys.argv[_i + 1])

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sgld_demo_poly as D
import verify_sgld_full as F      # 复用充分预算的 warmup / robust sigma / 长链

T0 = time.time()
TEMP = 0.01
OUT = os.path.join(D.OUT_DIR, 'student_error_uq.png')


def relL2(mu, truth):
    return float(np.sqrt(np.mean((mu - truth)**2))/np.sqrt(np.mean(truth**2)))


def main():
    print('devices: %s' % jax.devices(), flush=True)
    KD, RES = D.build_data()
    D.KD_G, D.RES_G = KD, RES
    with open('teacher_poly_params.pkl', 'rb') as fh:
        _, bp0, tp0 = pickle.load(fh)
    p0 = D.prune(bp0, tp0, 50)
    xr, unf = ravel_pytree(p0)
    D.UNF = unf
    x0 = jnp.asarray(xr, jnp.float32)

    # --- 充分 warmup + robust 标定 + 回火长链（全部确定性复用 F 的实现） ---
    x_map = F.warmup_ens5(x0)
    D.CENTER = jnp.asarray(x_map)
    F.robust_sigma(x_map)
    samples, drift = F.tempered_chain(x_map, TEMP)
    print('samples=%d' % len(samples), flush=True)

    # --- 评估：8 初值 × 33t × 33x ---
    ev, truth, m_x1 = D.build_eval_rows()
    mu, sd = D.posterior_predict(samples, ev)
    mu_map, _ = D.posterior_predict(np.asarray(x_map)[None, :], ev)

    n_t, n_x = 33, 33
    tsel = np.linspace(0, D.T_STUD, n_t)
    MU = mu.reshape(-1, n_t, n_x); SD = sd.reshape(-1, n_t, n_x)
    TR = truth.reshape(-1, n_t, n_x); MUm = mu_map.reshape(-1, n_t, n_x)

    # ---- 1) 测试集平均误差（数值汇总） ----
    from scipy.stats import norm
    z95, z90 = norm.ppf(0.975), norm.ppf(0.95)
    bands = {'in[0,.009]': ev['t'] <= 0.009,
             'bound[.009,.011]': (ev['t'] > 0.009) & (ev['t'] <= 0.011),
             'extrap(.011,.02]': ev['t'] > 0.011}
    print('== 学生在测试集上的平均误差（%d 初值 × 33×33 网格） ==' % MU.shape[0], flush=True)
    print('MAP           relL2(all) = %.4f' % relL2(mu_map, truth), flush=True)
    print('后验均值(T=%.2g) relL2(all) = %.4f' % (TEMP, relL2(mu, truth)), flush=True)
    for name, m in bands.items():
        rmse = float(np.sqrt(np.mean((mu[m] - truth[m])**2)))
        relb = float(np.linalg.norm(mu[m] - truth[m]) / np.linalg.norm(truth[m]))
        picp90 = float(np.mean(np.abs(truth[m] - mu[m]) <= z90*sd[m]))
        print('  %-16s RMSE=%.4f  relFro=%.4f  mean_sd=%.4f  PICP90=%.3f'
              % (name, rmse, relb, float(sd[m].mean()), picp90), flush=True)

    # ---- 2) 随外推时间的曲线：误差 vs 不确定性（对 x 与初值平均） ----
    rmse_t = np.sqrt(np.mean((MU - TR)**2, axis=(0, 2)))   # (33,)
    rmse_t_map = np.sqrt(np.mean((MUm - TR)**2, axis=(0, 2)))
    sd_t = SD.mean(axis=(0, 2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    ax.plot(tsel, rmse_t_map, '--', lw=1.6, label='MAP RMSE(t)')
    ax.plot(tsel, rmse_t, '-', lw=1.8, label='posterior-mean RMSE(t)')
    ax.plot(tsel, sd_t, '-', lw=1.8, label='posterior sd(t)')
    ax.axvline(D.TAU, color='gray', ls=':', label=r'$T^{teacher}=0.01$')
    ax.set_xlabel('t'); ax.set_ylabel('error / sd')
    ax.set_title('error vs uncertainty along extrapolation')
    ax.legend(fontsize=8)
    ax2 = axes[1]
    im = ax2.pcolormesh(tsel, np.linspace(0, D.L_DOMAIN, n_x), SD.mean(axis=0).T,
                        cmap='viridis', shading='auto')
    ax2.axvline(D.TAU, color='r', ls=':', lw=1.2)
    ax2.set_xlabel('t'); ax2.set_ylabel('x')
    ax2.set_title('posterior sd(t, x)  (mean over ICs)')
    plt.colorbar(im, ax=ax2)
    plt.tight_layout()
    plt.savefig(OUT, dpi=120)
    plt.close(fig)
    print('saved -> %s | FIG-DONE %.0fs' % (OUT, time.time() - T0), flush=True)


if __name__ == '__main__':
    main()
