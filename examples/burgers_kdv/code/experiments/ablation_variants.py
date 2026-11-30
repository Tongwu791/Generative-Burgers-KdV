"""
消融实验：把 teacher 的稀疏数据（26x26, t in [0,0.5]）加入训练，比较 5 种组合。
单一方程设定（eps=0.01, delta=1e-4 = 0.01^2），T_teacher=0.5, T_stud=1.0。

变体（VAR 环境变量）:
  1: 随机初始化(普通 DON) + data
  2: 随机初始化(普通 DON) + data + physics
  3: 聚类初始化(student-like) + data + physics（无 KD）
  4: 聚类初始化(student-like) + data + KD（无 physics）
  5: 聚类初始化 + data + physics + KD（完整）

损失口径:
  data    : 稀疏 26x26 场数据，MSE，权重 W_DATA=10
  ICS     : t=0 的 101 点，RMSE，权重 W_ICS=100（所有变体都含）
  physics : PDE 残差，域 [0,T_stud]x[0,1]，RMSE，权重 1（仅变体 2,3,5）
  KD      : teacher 输出（细网格 [0,0.5]），RMSE，权重 10（仅变体 4,5；先做 10k KD 预热）
只有 data（无 physics）时，data 域为 [0,T_teacher]；有 physics 时残差域为 [0,T_stud]。

训练: 40k 步（Adam 1e-3, exp decay 0.9/2000）；测试: 100 条测试初值时域
  [0,0.5] / [0.5,1] / [0,1] / [0,1.5] / [0,2] 的相对 L2。

用法: VAR=1 python ablation_variants.py
"""
import os, itertools, pickle, json
from functools import partial

VAR = int(os.environ.get('VAR', '1'))
GPU = os.environ.get('GPU', '0')
NITER = int(os.environ.get('NITER', '40000'))
WARMUP_KD = int(os.environ.get('WARMUP_KD', '10000'))
EVAL_EVERY = int(os.environ.get('EVAL_EVERY', '5000'))
T_STUD = float(os.environ.get('T_STUD', '1.0'))      # physics 残差域 [0, T_STUD]
RULE = os.environ.get('RULE', '')                    # 输出文件名后缀（区分不同 T_STUD 的运行）
EVAL_TS = [float(x) for x in os.environ.get('EVAL_TS', '0.5,1,1.5,2').split(',')]
COMBO = int(os.environ.get('COMBO', '1'))            # 网格参数组合 1..9
COMBOS = [(e, d) for e in [0.01, 0.02, 0.03] for d in [1e-4, 4e-4, 9e-4]]
EPS = float(os.environ.get('EPS_OVR', str(COMBOS[COMBO - 1][0])))
DLT = float(os.environ.get('DLT_OVR', str(COMBOS[COMBO - 1][1])))
USE_DATA = int(os.environ.get('USE_DATA', '1')) == 1  # off-grid 无 data
REF_FILE = os.environ.get('REF_FILE', '')             # 自定义测试参考解（off-grid）
os.environ['CUDA_VISIBLE_DEVICES'] = GPU

import numpy as onp
import scipy.io
import jax.numpy as np
from jax import random, grad, vmap, jit
from jax.example_libraries import optimizers
from torch.utils import data as tdata
from tqdm import trange

P, P_T = 101, 26
T_TEACH = 0.5
W_DATA, W_ICS, W_KD = 10.0, 100.0, 10.0
B_DATA, B_ICS, B_RES, P_RES, B_KD = 32, 5000, 20000, 2500, 32
N_TRAIN, N_TEST = 500, 100
FEPS_SCALE, FDLT_SCALE = 0.01, 1e-3
LAYERS = [3, 100, 100, 100, 100, 100, 100, 100]
F_LAYERS = [2] + LAYERS[1:]
B_LAYERS = [101] + LAYERS[1:]
COMPRESS = 50

RANDOM_INIT = VAR in (1, 2, 6)       # 普通 DON + 随机初始化
USE_PHYS = VAR in (2, 3, 5, 6)
USE_KD = VAR in (4, 5, 6)


# ---------------- 网络 ----------------
def plain_MLP(layers, activation=np.tanh, seed=12345):
    def xavier_init(key, d_in, d_out):
        g = 1. / np.sqrt((d_in + d_out) / 2.)
        return g * random.normal(key, (d_in, d_out)), np.zeros(d_out)
    def init(rng_key):
        key, *keys = random.split(rng_key, len(layers))
        return list(map(lambda k, di, do: xavier_init(k, di, do), keys, layers[:-1], layers[1:]))
    def apply(params, inputs):
        for W, b in params[:-1]:
            inputs = activation(np.dot(inputs, W) + b)
        W, b = params[-1]
        return np.dot(inputs, W) + b
    return init, apply


def modified_MLP(layers, activation=np.tanh, u1seed=12345, u2seed=54321):
    def xavier_init(key, d_in, d_out):
        g = 1. / np.sqrt((d_in + d_out) / 2.)
        return g * random.normal(key, (d_in, d_out)), np.zeros(d_out)
    def init(rng_key):
        U1, b1 = xavier_init(random.PRNGKey(u1seed), layers[0], layers[1])
        U2, b2 = xavier_init(random.PRNGKey(u2seed), layers[0], layers[1])
        key, *keys = random.split(rng_key, len(layers))
        return (list(map(lambda k, di, do: xavier_init(k, di, do),
                         keys, layers[:-1], layers[1:])), U1, b1, U2, b2)
    def apply(params, inputs):
        plist, U1, b1, U2, b2 = params
        U = activation(np.dot(inputs, U1) + b1)
        V = activation(np.dot(inputs, U2) + b2)
        for W, b in plist[:-1]:
            o = activation(np.dot(inputs, W) + b)
            inputs = np.multiply(o, U) + np.multiply(1 - o, V)
        W, b = plist[-1]
        return np.dot(inputs, W) + b
    return init, apply


def compress_layer(net_params, layer_idx, n_clusters):
    from sklearn.cluster import KMeans
    plist, U1, b1, U2, b2 = net_params
    w = onp.array(plist[layer_idx][0]); b = onp.array(plist[layer_idx][1])
    labels = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto').fit_predict(w.T)
    new_w = onp.zeros((w.shape[0], n_clusters)); new_b = onp.zeros(n_clusters)
    for c in range(n_clusters):
        m = labels == c
        new_w[:, c] = onp.mean(w[:, m], axis=1); new_b[c] = onp.mean(b[m])
    new_plist = list(plist); new_plist[layer_idx] = (np.array(new_w), np.array(new_b))
    if layer_idx + 1 < len(plist):
        w_next = onp.array(plist[layer_idx + 1][0]); b_next = plist[layer_idx + 1][1]
        new_w_next = onp.zeros((n_clusters, w_next.shape[1]))
        for c in range(n_clusters):
            new_w_next[c, :] = onp.sum(w_next[labels == c, :], axis=0)
        new_plist[layer_idx + 1] = (np.array(new_w_next), b_next)
    if layer_idx == 0:
        U1n = onp.zeros((onp.array(U1).shape[0], n_clusters)); U2n = onp.zeros_like(U1n)
        b1n = onp.zeros(n_clusters); b2n = onp.zeros(n_clusters)
        for c in range(n_clusters):
            m = labels == c
            U1n[:, c] = onp.mean(onp.array(U1)[:, m], axis=1)
            U2n[:, c] = onp.mean(onp.array(U2)[:, m], axis=1)
            b1n[c] = onp.mean(onp.array(b1)[m]); b2n[c] = onp.mean(onp.array(b2)[m])
        U1, b1, U2, b2 = np.array(U1n), np.array(b1n), np.array(U2n), np.array(b2n)
    return (new_plist, U1, b1, U2, b2)


def prune(bp, tp, n_clusters):
    for i in range(len(B_LAYERS) - 2):
        bp = compress_layer(bp, i, n_clusters)
        tp = compress_layer(tp, i, n_clusters)
    return bp, tp


def make_grid(tend, npts=P):
    t = onp.linspace(0, tend, npts); x = onp.linspace(0, 1, npts)
    Tg, Xg = onp.meshgrid(t, x)
    return np.array(onp.hstack([Tg.flatten()[:, None], Xg.flatten()[:, None]]))


def trunk_feat(t, x):
    return np.stack([t, np.sin(2 * np.pi * x), np.cos(2 * np.pi * x)], axis=-1)


class FullData(tdata.Dataset):
    def __init__(self, u, s, batch_size, seed=777):
        self.u, self.s = u, s
        self.N, self.bs = u.shape[0], batch_size
        self.rng = onp.random.RandomState(seed)
    def __getitem__(self, i):
        idx = self.rng.choice(self.N, self.bs, replace=True)
        return np.array(self.u[idx]), np.array(self.s[idx])


class PointData(tdata.Dataset):
    def __init__(self, u, y, s, batch_size, seed=6666):
        self.u, self.y, self.s = u, y, s
        self.N, self.bs = u.shape[0], batch_size
        self.rng = onp.random.RandomState(seed)
    def __getitem__(self, i):
        idx = self.rng.choice(self.N, self.bs, replace=True)
        return (np.array(self.u[idx]), np.array(self.y[idx])), np.array(self.s[idx])


def build_model():
    """返回 (forward, params0, feat_const)。"""
    if RANDOM_INIT:
        b_init, b_apply = plain_MLP(B_LAYERS, np.tanh)
        t_init, t_apply = plain_MLP(LAYERS, np.tanh)
        p0 = (b_init(random.PRNGKey(1243)), t_init(random.PRNGKey(2134)))
        feat_const = None
    else:
        teachers = pickle.load(open('teacher_extrap_params.pkl', 'rb'))
        fp, bp, tp = teachers['sparse_26']
        f_init, f_apply = modified_MLP(F_LAYERS, np.tanh, 11111, 22222)
        b_init, b_apply = modified_MLP(B_LAYERS, np.tanh)
        t_init, t_apply = modified_MLP(LAYERS, np.tanh, 33333, 44444)
        bp, tp = prune(bp, tp, COMPRESS)
        p0 = (bp, tp)
        f0 = np.array([EPS / FEPS_SCALE, DLT / FDLT_SCALE])[None, :]
        feat_const = f_apply(fp, f0)[0]        # (100,)，冻结

    def forward(params, u, t, x):
        bp, tp = params
        B = b_apply(bp, u)
        if feat_const is not None:
            B = B * feat_const
        Tt = t_apply(tp, trunk_feat(np.atleast_1d(t), np.atleast_1d(x)))
        return np.einsum('ac,bc->ab', B, Tt)

    return forward, b_apply, t_apply, p0, feat_const


forward, b_apply, t_apply, params0, feat_const = build_model()
opt_init, opt_update, get_params = optimizers.adam(
    optimizers.exponential_decay(1e-3, 2000, 0.9))
opt_state = opt_init(params0)
itcount = itertools.count()


def loss_data(params, u, s):
    y_data = y_data_all
    pred = forward(params, u, np.array(y_data[:, 0]), np.array(y_data[:, 1]))
    return np.mean((pred - s) ** 2)


def pred_ics(params, u, y):
    """按批次中每个 (u0, x) 对预测 t=0 值（与参考实现的 ICS 口径一致）。"""
    def one(uu, tt, xx):
        return forward(params, uu[None, :], tt, xx)[0, 0]
    return vmap(one, (0, 0, 0))(u, np.zeros_like(y[:, 0]), y[:, 1])


def loss_ics(params, u, y, s):
    return np.sqrt(np.mean((s.flatten() - pred_ics(params, u, y)) ** 2))


def residual(params, u, t, x):
    f = lambda tt, xx: forward(params, u[None, :], tt, xx)[0, 0]
    s = f(t, x)
    st = grad(f, 0)(t, x)
    sx = grad(f, 1)(t, x)
    sxx = grad(grad(f, 1), 1)(t, x)
    sxxx = grad(grad(grad(f, 1), 1), 1)(t, x)
    return st + s * sx - EPS * sxx + DLT * sxxx


def loss_res(params, u, y):
    pred = vmap(residual, (None, 0, 0, 0))(params, u, y[:, 0], y[:, 1])
    return np.sqrt(np.mean(pred ** 2))


def loss_kd(params, u, s):
    pred = forward(params, u, np.array(ys[:, 0]), np.array(ys[:, 1]))
    return np.sqrt(np.mean((pred - s) ** 2))


@jit
def kd_step(i, opt_state, batch):
    """KD-only 预热步（只拟合 teacher 输出）。"""
    p = get_params(opt_state)
    return opt_update(i, grad(lambda pp: loss_kd(pp, batch['u_kd'], batch['s_kd']))(p), opt_state)


@jit
def step(i, opt_state, batch, w_data):
    """混合训练步；USE_PHYS / USE_KD 为 Python 常量（trace 期分支）。"""
    p = get_params(opt_state)
    def total(pp):
        v = W_ICS * loss_ics(pp, batch['u_ics'], batch['y_ics'], batch['s_ics'])
        if USE_DATA:
            v = v + w_data * loss_data(pp, batch['u_data'], batch['s_data'])
        if USE_PHYS:
            v = v + loss_res(pp, batch['u_res'], batch['y_res'])
        if USE_KD:
            v = v + W_KD * loss_kd(pp, batch['u_kd'], batch['s_kd'])
        return v
    return opt_update(i, grad(total)(p), opt_state)


@jit
def predict_grid(params, U, YY):
    """U: (n,101) 初值；YY: (m,2) 坐标；返回 (n,m)。"""
    def one(uu):
        return vmap(lambda tt, xx: forward(params, uu[None, :], tt, xx)[0, 0],
                    (0, 0))(YY[:, 0], YY[:, 1])
    return vmap(one)(U)


if __name__ == '__main__':
    # ---------------- 数据 ----------------
    d = scipy.io.loadmat('TS_extrap_data_robust.mat')
    i0 = (COMBO - 1) * N_TRAIN
    u_train = onp.array(d['u_train'])[i0:i0 + N_TRAIN].astype(onp.float32)  # 该组合的 500 训练初值
    t_old = onp.linspace(0, T_TEACH, P); t_new = onp.linspace(0, T_TEACH, P_T)
    x_old = onp.linspace(0, 1, P);       x_new = onp.linspace(0, 1, P_T)
    u_tr26 = onp.empty((N_TRAIN, P_T, P_T), dtype=onp.float32)
    for i in range(N_TRAIN):
        tmp = onp.stack([onp.interp(t_new, t_old, u_train[i, :, j]) for j in range(P)], axis=1)
        u_tr26[i] = onp.stack([onp.interp(x_new, x_old, tmp[k, :]) for k in range(P_T)], axis=0)
    u0_tr = onp.stack([onp.interp(x_old, x_new, u_tr26[i, 0, :]) for i in range(N_TRAIN)]).astype(onp.float32)

    xgrid101 = onp.linspace(0, 1, P)
    y_data_all = make_grid(T_TEACH, P_T)                                  # 26x26 稀疏数据坐标
    s_data_all = np.array(onp.transpose(u_tr26, (0, 2, 1)).reshape(N_TRAIN, -1))
    ds_data = FullData(u0_tr, s_data_all, B_DATA)

    y_ics = onp.hstack([onp.zeros((N_TRAIN * P, 1)), onp.tile(xgrid101, N_TRAIN)[:, None]])
    u_ics = onp.repeat(u0_tr, P, axis=0)
    idx = onp.arange(N_TRAIN * P)
    s_ics = u0_tr[idx // P, idx % P][:, None]
    ds_ics = PointData(u_ics, y_ics, s_ics, B_ICS)

    rng = onp.random.RandomState(0)
    y_res = onp.hstack([rng.uniform(0, T_STUD, (N_TRAIN * P_RES, 1)),
                        rng.uniform(0, 1, (N_TRAIN * P_RES, 1))]).astype(onp.float32)
    u_res = onp.repeat(u0_tr, P_RES, axis=0)
    ds_res = PointData(u_res, y_res, onp.zeros((N_TRAIN * P_RES, 1), dtype=onp.float32), B_RES)

    ys = make_grid(T_TEACH, P)
    if USE_KD:
        teachers = pickle.load(open('teacher_extrap_params.pkl', 'rb'))
        fp, bp, tp = teachers['sparse_26']
        feat_apply = modified_MLP(F_LAYERS, np.tanh, 11111, 22222)[1]
        branch_apply = modified_MLP(B_LAYERS, np.tanh)[1]
        trunk_apply = modified_MLP(LAYERS, np.tanh, 33333, 44444)[1]
        f0 = np.array([[EPS / FEPS_SCALE, DLT / FDLT_SCALE]])
        Bk = branch_apply(bp, np.array(u0_tr)) * feat_apply(fp, f0)
        Tk = trunk_apply(tp, trunk_feat(np.array(ys[:, 0]), np.array(ys[:, 1])))
        s_kd_all = onp.array(np.einsum('ac,bc->ab', Bk, Tk))
        ds_kd = FullData(u0_tr, s_kd_all, B_KD)

    print(f'[VAR {VAR}] COMBO={COMBO} eps={EPS:g} delta={DLT:g} data={USE_DATA} '
          f'random_init={RANDOM_INIT} phys={USE_PHYS} kd={USE_KD} '
          f'T_TEACH={T_TEACH} T_STUD={T_STUD} NITER={NITER} '
          f'WARMUP_KD={WARMUP_KD if USE_KD else 0} RULE={RULE}', flush=True)

    # ---------------- 训练 ----------------
    hist = []
    if USE_KD and WARMUP_KD > 0:
        print(f'KD-only 预热 {WARMUP_KD} 步 ...', flush=True)
        for it in trange(WARMUP_KD):
            u_b, s_b = next(iter(ds_kd))
            opt_state = kd_step(next(itcount), opt_state, {'u_kd': u_b, 's_kd': s_b})

    print(f'训练 {NITER} 步 ...', flush=True)
    it_data, it_ics, it_res = iter(ds_data), iter(ds_ics), iter(ds_res)
    it_kd = iter(ds_kd) if USE_KD else None
    pbar = trange(NITER)
    for it in pbar:
        u_d, s_d = next(it_data)
        (u_i, y_i), s_i = next(it_ics)
        (u_r, y_r), _ = next(it_res)
        if USE_KD:
            u_k, s_k = next(it_kd)
        else:
            u_k, s_k = u_d[:1], s_d[:1]
        b = {'u_ics': u_i, 'y_ics': y_i, 's_ics': s_i, 'u_data': u_d, 's_data': s_d,
             'u_res': u_r, 'y_res': y_r, 'u_kd': u_k, 's_kd': s_k}
        opt_state = step(next(itcount), opt_state, b, W_DATA)
        if it % 100 == 0:
            p = get_params(opt_state)
            vals = {'ics': float(loss_ics(p, u_i, y_i, s_i))}
            if USE_DATA:
                vals['data'] = float(loss_data(p, u_d, s_d))
            if USE_PHYS:
                vals['res'] = float(loss_res(p, u_r, y_r))
            if USE_KD:
                vals['kd'] = float(loss_kd(p, u_k, s_k))
            hist.append((it, vals))
            pbar.set_postfix({k: f'{v:.4f}' for k, v in vals.items()})

    params = get_params(opt_state)
    with open(f'ablation_var{VAR}{RULE}_params.pkl', 'wb') as fh:
        pickle.dump(params, fh)
    with open(f'ablation_var{VAR}{RULE}_hist.json', 'w') as fh:
        json.dump(hist, fh)

    # ---------------- 多域评估 ----------------
    results = {}
    for T in EVAL_TS:
        if REF_FILE:
            rr = scipy.io.loadmat(REF_FILE)
            u_test = onp.array(rr['u_test'])[:N_TEST]
        else:
            rr = scipy.io.loadmat('TS_extrap_T%g_refs.mat' % T)
            u_test = onp.array(rr['u_test'])[(COMBO - 1) * N_TEST:COMBO * N_TEST]
        tvals = onp.linspace(0, T, P)
        Yg = make_grid(T)
        k = int(onp.sum(tvals <= T_TEACH + 1e-9))
        errs = []
        for i in range(N_TEST):
            U = np.array(u_test[i, 0, :])
            pred = onp.array(predict_grid(params, U[None, :], Yg))[0].reshape(P, P)
            ref = onp.array(u_test[i]).T
            errs.append((onp.linalg.norm(ref - pred) / onp.linalg.norm(ref),
                         onp.linalg.norm(ref[:, :k] - pred[:, :k]) / onp.linalg.norm(ref[:, :k])))
        errs = onp.array(errs)
        results[f'T{T:g}'] = {'overall': float(errs[:, 0].mean()),
                              't<=0.5': float(errs[:, 1].mean())}
        print(f'VAR{VAR} [{0:g},{T:g}]: overall={errs[:, 0].mean():.4f}  '
              f't<=0.5={errs[:, 1].mean():.4f}', flush=True)

    # [0.5,1] 段误差（用 T=1 的参考解；off-grid 时跳过）
    if 1.0 in EVAL_TS:
        rr = scipy.io.loadmat('TS_extrap_T1_refs.mat')
        u_test = onp.array(rr['u_test'])[(COMBO - 1) * N_TEST:COMBO * N_TEST]
        tvals = onp.linspace(0, 1.0, P); k = int(onp.sum(tvals <= T_TEACH + 1e-9))
        Yg = make_grid(1.0)
        seg = []
        for i in range(N_TEST):
            U = np.array(u_test[i, 0, :])
            pred = onp.array(predict_grid(params, U[None, :], Yg))[0].reshape(P, P)
            ref = onp.array(u_test[i]).T
            seg.append(onp.linalg.norm(ref[:, k:] - pred[:, k:]) / onp.linalg.norm(ref[:, k:]))
        results['seg_0.5_1'] = float(onp.mean(seg))
        print(f'VAR{VAR} [0.5,1] seg: {onp.mean(seg):.4f}', flush=True)
    results.update({'T_STUD': T_STUD, 'COMBO': COMBO, 'eps': EPS, 'delta': DLT,
                    'use_data': USE_DATA, 'var': VAR})
    with open(f'ablation_var{VAR}{RULE}_results.json', 'w') as fh:
        json.dump(results, fh, indent=1)
    print(f'VAR{VAR} done. results={results}', flush=True)
