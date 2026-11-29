#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Diffusion-reaction 数据集生成器（Python 端，与 MATLAB Solution_generator.m v2 等价）。

PDE: u_t = u_xx - (alpha*u^2 + beta*u) + sin(x),  x in [0,2],  t in [0,T]
IC:  u(x,0) = 1 + sum(w_k * sin(nu_k * pi * x)),  nu_k in {1,2,4,6}
BC:  u(0,t) = u(2,t) = 1  (non-homogeneous Dirichlet, frozen at IC endpoint values)

数值方法：
  - 时间推进：Crank-Nicolson（扩散项二阶精度）
  - 反应项：中点外推 1.5*g(u^{j-1}) - 0.5*g(u^{j-2})（与 CN 的 t^{j-1/2} 二阶匹配；
    首步用 g(u^0) 自举）
  - 线性代数：scipy.linalg.solve_banded（三对角）
  - 空间步长 dx = L/(P-1)；时间步长 dt = T/(K-1)

用法：
  python generate_dataset.py --mode train --out data_train_poly.mat    # 900×18×41
  python generate_dataset.py --mode test  --out data_test_poly.mat     # 650×273×161
  python generate_dataset.py --mode verify --train data_train_poly.mat --test data_test_poly.mat
"""
import argparse
import numpy as np
import scipy.io
import scipy.sparse
import scipy.linalg

# ============================================================ 参数 ==

def get_train_config():
    """训练集配置（对应 main.m 的 rng(2024)）"""
    return dict(
        alpha_grid=[-1, 0, 1],         # 9 组合
        beta_grid=[-1, 0, 1],
        n_per_combo=100,               # 每组合 100 初值
        P=161, K=273, T=0.01, L=2.0,   # 稠密求解
        t_stride=16,                   # 273→18 层
        x_stride=4,                    # 161→41 点
        seed=2024,
    )

def get_test_config():
    """测试集配置（对应 Generation_testdata.m 的 rng(2025)）"""
    return dict(
        alpha_grid=[-1, 0, 1],
        beta_grid=[-1, 0, 1],
        n_per_combo=50,                # part1: 9×50=450
        far_pts=4,                     # part2: 4×50=200
        far_min_dist=0.5,              # 距训练网格 ≥0.5
        far_min_mutual=0.35,           # 远点彼此 ≥0.35
        P=161, K=273, T=0.02, L=2.0,   # 稠密，不下采样
        seed=2025,
    )

# ============================================================ 初值 ==

def generate_w(rng, n):
    """w_k ~ U(-1,1) iid，每行 4 个系数（k=1,2,4,6）"""
    return rng.uniform(-1, 1, (n, 4))

def u_init(x, w):
    """参数化初值：u(x,0) = 1 + w0*sin(pi*x) + w1*sin(2pi*x) + w2*sin(4pi*x) + w3*sin(6pi*x)"""
    return (1.0
            + w[0] * np.sin(np.pi * x)
            + w[1] * np.sin(2 * np.pi * x)
            + w[2] * np.sin(4 * np.pi * x)
            + w[3] * np.sin(6 * np.pi * x))

def u_init_batch(x, W):
    """批量初值：W (n,4), x (P,) → (n, P)"""
    return (1.0
            + W[:, 0:1] * np.sin(np.pi * x)[None, :]
            + W[:, 1:2] * np.sin(2 * np.pi * x)[None, :]
            + W[:, 2:3] * np.sin(4 * np.pi * x)[None, :]
            + W[:, 3:4] * np.sin(6 * np.pi * x)[None, :])

# ============================================================ 求解器 ==

def solve_pde(u0, alpha, beta, P, K, T, L):
    """Crank-Nicolson + 中点外推求解单个样本。

    u0: (P,) 初值（在 x 网格上）
    返回: (K, P) 时空解
    """
    dx = L / (P - 1)
    dt = T / (K - 1)
    x = np.linspace(0, L, P)

    # 三对角矩阵系数（CN 的隐式部分）
    r = dt / (2 * dx**2)
    ab = np.zeros((3, P))
    ab[0, 1:] = -r          # upper diagonal
    ab[1, :] = 1 + 2*r      # main diagonal
    ab[2, :-1] = -r         # lower diagonal

    # 边界处理：Dirichlet u(0)=u(L)=u0[0]=u0[-1]=1
    ab[1, 0] = 1.0; ab[0, 1] = 0.0
    ab[1, -1] = 1.0; ab[2, -2] = 0.0

    # 源项
    g = lambda u: alpha * u**2 + beta * u
    f = np.sin(x)

    u = np.zeros((K, P))
    u[0] = u0

    for j in range(1, K):
        u_prev = u[j-1]
        # 反应项中点外推
        if j == 1:
            g_mid = g(u_prev)          # 首步自举
        else:
            g_mid = 1.5 * g(u_prev) - 0.5 * g(u[j-2])

        # CN 右端项
        rhs = u_prev.copy()
        # 扩散项显式部分
        rhs[1:-1] += r * (u_prev[2:] - 2*u_prev[1:-1] + u_prev[:-2])
        # 反应项（取负号进入方程：u_t = u_xx - g + f）
        rhs[1:-1] -= dt * g_mid[1:-1]
        # 源项（半步：t_{j-1/2} = (j-0.5)*dt）
        t_mid = (j - 0.5) * dt
        rhs[1:-1] += dt * np.sin(x[1:-1])
        # 边界
        rhs[0] = u0[0]; rhs[-1] = u0[-1]

        # 解三对角系统
        u[j] = scipy.linalg.solve_banded((1, 1), ab, rhs)

    return u

# ============================================================ 主流程 ==

def generate_train(cfg, out_path):
    """生成训练集：9 组合 × 100 初值 → 900×18×41"""
    rng = np.random.default_rng(cfg['seed'])
    P, K, T, L = cfg['P'], cfg['K'], cfg['T'], cfg['L']
    n_total = 9 * cfg['n_per_combo']

    u_all = np.zeros((n_total, K, P))
    alpha_all = np.zeros(n_total)
    beta_all = np.zeros(n_total)
    w_all = np.zeros((n_total, 4))

    idx = 0
    for a in cfg['alpha_grid']:
        for b in cfg['beta_grid']:
            W = generate_w(rng, cfg['n_per_combo'])
            x = np.linspace(0, L, P)
            U0 = u_init_batch(x, W)
            for i in range(cfg['n_per_combo']):
                u = solve_pde(U0[i], a, b, P, K, T, L)
                u_all[idx] = u
                alpha_all[idx] = a
                beta_all[idx] = b
                w_all[idx] = W[i]
                idx += 1
            print(f"  combo ({a:+d},{b:+d}) done [{idx}/{n_total}]", flush=True)

    # 子采样
    t_idx = np.arange(0, K, cfg['t_stride'])[:18]
    x_idx = np.arange(0, P, cfg['x_stride'])[:41]
    u_sub = u_all[:, t_idx][:, :, x_idx]

    scipy.io.savemat(out_path, {
        'u': u_sub, 'alpha': alpha_all, 'beta': beta_all, 'w': w_all,
    }, do_compression=True)
    print(f"saved -> {out_path}  shape={u_sub.shape}", flush=True)

def generate_test(cfg, out_path):
    """生成测试集：part1 (9×50) + part2 (4 far × 50) → 650×273×161"""
    rng = np.random.default_rng(cfg['seed'])
    P, K, T, L = cfg['P'], cfg['K'], cfg['T'], cfg['L']

    # 采样远参数点（拒绝采样）
    grid = np.array([(a, b) for a in cfg['alpha_grid'] for b in cfg['beta_grid']])
    far_pts = []
    max_try = 100000
    for _ in range(max_try):
        cand = rng.uniform(-1, 1, 2)
        d_grid = np.min(np.linalg.norm(grid - cand, axis=1))
        d_far = min([np.linalg.norm(np.array(p) - cand) for p in far_pts]) if far_pts else np.inf
        if d_grid >= cfg['far_min_dist'] and d_far >= cfg['far_min_mutual']:
            far_pts.append(cand.tolist())
            if len(far_pts) >= cfg['far_pts']:
                break
    far_pts = np.array(far_pts)
    print(f"far points: {far_pts.tolist()}", flush=True)

    n_part1 = 9 * cfg['n_per_combo']
    n_part2 = cfg['far_pts'] * cfg['n_per_combo']
    n_total = n_part1 + n_part2

    u_all = np.zeros((n_total, K, P))
    alpha_all = np.zeros(n_total)
    beta_all = np.zeros(n_total)
    w_all = np.zeros((n_total, 4))
    part_all = np.ones(n_total)  # 1=grid, 2=far

    # part 1: grid combos
    idx = 0
    for a in cfg['alpha_grid']:
        for b in cfg['beta_grid']:
            W = generate_w(rng, cfg['n_per_combo'])
            x = np.linspace(0, L, P)
            U0 = u_init_batch(x, W)
            for i in range(cfg['n_per_combo']):
                u = solve_pde(U0[i], a, b, P, K, T, L)
                u_all[idx] = u
                alpha_all[idx] = a; beta_all[idx] = b
                w_all[idx] = W[i]; part_all[idx] = 1
                idx += 1
            print(f"  part1 ({a:+d},{b:+d}) done [{idx}/{n_total}]", flush=True)

    # part 2: far points
    for fp_idx, (a, b) in enumerate(far_pts):
        W = generate_w(rng, cfg['n_per_combo'])
        x = np.linspace(0, L, P)
        U0 = u_init_batch(x, W)
        for i in range(cfg['n_per_combo']):
            u = solve_pde(U0[i], a, b, P, K, T, L)
            u_all[idx] = u
            alpha_all[idx] = a; beta_all[idx] = b
            w_all[idx] = W[i]; part_all[idx] = 2
            idx += 1
        print(f"  part2 far{fp_idx+1} ({a:+.3f},{b:+.3f}) done [{idx}/{n_total}]", flush=True)

    # 测试集不下采样
    scipy.io.savemat(out_path, {
        'u': u_all, 'alpha': alpha_all, 'beta': beta_all, 'w': w_all,
        'part': part_all, 'far_pts': far_pts,
        'grid_pts': grid,
    }, do_compression=True)
    print(f"saved -> {out_path}  shape={u_all.shape}", flush=True)

def verify(train_path, test_path):
    """验证数据集完整性"""
    tr = scipy.io.loadmat(train_path)
    te = scipy.io.loadmat(test_path)
    ok = True
    def check(cond, msg):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
        ok &= cond

    # 训练集
    u = np.asarray(tr['u'])
    check(u.shape == (900, 18, 41), f"train u shape {u.shape}")
    check(np.isfinite(u).all(), "train u finite")
    x41 = np.linspace(0, 2, 41)
    ic_err = np.abs(u[:5, 0, :] - u_init_batch(x41, np.asarray(tr['w'])[:5])).max()
    check(ic_err < 1e-4, f"train IC check max|diff|={ic_err:.2e}")
    check(np.allclose(u[:, :, 0], 1.0), "train BC x=0 all 1")
    check(np.allclose(u[:, :, -1], 1.0), "train BC x=2 all 1")

    # 测试集
    u_t = np.asarray(te['u'])
    check(u_t.shape == (650, 273, 161), f"test u shape {u_t.shape}")
    check(np.isfinite(u_t).all(), "test u finite")
    part = np.asarray(te['part']).ravel()
    check((part[:450] == 1).all() and (part[450:] == 2).all(), "test part ordering")
    check(np.allclose(u_t[:, :, 0], 1.0), "test BC x=0 all 1")
    far = np.asarray(te['far_pts'])
    grid = np.asarray(te['grid_pts'])
    dmin = np.min([np.linalg.norm(far[i] - grid, axis=1).min() for i in range(4)])
    check(dmin >= 0.5, f"far pts dist >= {dmin:.2f}")

    print(f"\n{'ALL PASS' if ok else 'SOME FAILED'}")
    return ok

# ============================================================ CLI ==

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['train', 'test', 'verify'], required=True)
    ap.add_argument('--out', type=str, default='data_train_poly.mat')
    ap.add_argument('--train', type=str, default='data_train_poly.mat')
    ap.add_argument('--test', type=str, default='data_test_poly.mat')
    args = ap.parse_args()

    if args.mode == 'train':
        generate_train(get_train_config(), args.out)
    elif args.mode == 'test':
        generate_test(get_test_config(), args.out)
    else:
        verify(args.train, args.test)

if __name__ == '__main__':
    main()
