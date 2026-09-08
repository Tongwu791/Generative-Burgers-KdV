"""
纯 PI 基线：与 benchmark student（压缩版 branch/trunk）同规模的 DeepONet，
随机初始化，仅用初值 + PDE 残差训练，固定算子 (eps=0.01, delta=1e-4 = 0.01^2)。

网络规模与 student_T*_sparse_26.pkl 一致：
  branch: modified-MLP [101, 50,50,50,50,50,50, 100]   (101 传感器 u0)
  trunk : modified-MLP [3,  50,50,50,50,50,50, 100]    (输入 [t, sin2pi x, cos2pi x])
激活 tanh；随机初始化（branch key 1243, trunk key 2134；U/V 种子同 student）。

损失（去掉 student mix 中的 KD 项，其余同口径，全部 RMSE）：
  total = W_ICS * RMSE_ics(t=0) + RMSE_res（残差域 [0,T]x[0,1]）
  W_ICS = 100, T = 2（可通过环境变量改）

训练初值：Burger.mat 第 1-500 行（组合 1 训练初值，与 benchmark 数据池一致）；
评估：TS_extrap_T{T}_refs.mat 前 100 条（Burger.mat 第 1001-1100 行）[0,T] 相对 L2。
记录：每 EVAL_EVERY 步存 (step, L2) 到 {OUT}_evals.npy，每 100 步记 loss 分量，
      并存 {OUT}_hist.npy、{OUT}_params.pkl、{OUT}_result.json。

用法（服务器 myjax 环境，与 Burger.mat / TS_extrap_T{T}_refs.mat 同目录）:
  python pi_single_operator.py
环境变量: GPU, T(默认2), NITER(默认40000), EVAL_EVERY(默认1000), W_ICS(默认100),
  B_ICS(默认5000), B_RES(默认20000), P_RES(默认2500), OUT(默认 pi_T2_single_operator)
"""
import os, sys, pickle, json, itertools
from functools import partial

GPU = os.environ.get('GPU', '2')
T = float(os.environ.get('T', '2'))
NITER = int(os.environ.get('NITER', '40000'))
EVAL_EVERY = int(os.environ.get('EVAL_EVERY', '1000'))
LOG_EVERY = int(os.environ.get('LOG_EVERY', '100'))  # loss 分量记录间隔（如 10）
W_ICS = float(os.environ.get('W_ICS', '100'))
B_ICS = int(os.environ.get('B_ICS', '5000'))
B_RES = int(os.environ.get('B_RES', '20000'))
P_RES = int(os.environ.get('P_RES', '2500'))
OUT = os.environ.get('OUT', 'pi_T2_single_operator')
EPS, DLT = 0.01, 1e-4
P = 101
N_TRAIN = 500          # Burger.mat 第 1-500 行（组合 1 训练初值）
TEST_START = 1000      # Burger.mat 第 1001-1100 行（测试初值，0 基 1000）
TEST_N = 100

os.environ['CUDA_VISIBLE_DEVICES'] = GPU
import numpy as onp
import scipy.io
import jax.numpy as np
from jax import random, grad, vmap, jit
from jax.example_libraries import optimizers
from torch.utils import data as tdata
from tqdm import trange

B_LAYERS = [101] + [50] * 6 + [100]      # 与压缩 student branch 一致
T_LAYERS = [3] + [50] * 6 + [100]        # 与压缩 student trunk 一致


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


class DataPool(tdata.Dataset):
    """按池随机采样（与 benchmark DataGen 一致：seed=6666）。"""
    def __init__(self, u, y, s, batch_size, seed=6666):
        self.u, self.y, self.s = u, y, s
        self.N = u.shape[0]
        self.bs = batch_size
        self.rng = onp.random.RandomState(seed)
    def __getitem__(self, i):
        idx = self.rng.choice(self.N, self.bs, replace=True)
        return (np.array(self.u[idx]), np.array(self.y[idx])), np.array(self.s[idx])


branch_init, branch_apply = modified_MLP(B_LAYERS, np.tanh)
trunk_init, trunk_apply = modified_MLP(T_LAYERS, np.tanh, 33333, 44444)
bp = branch_init(random.PRNGKey(1243))
tp = trunk_init(random.PRNGKey(2134))
params0 = (bp, tp)

opt_init, opt_update, get_params = optimizers.adam(
    optimizers.exponential_decay(1e-3, decay_steps=2000, decay_rate=0.9))
opt_state = opt_init(params0)
itcount = itertools.count()


def operator_net(params, u, t, x, cartesian=False):
    bparams, tparams = params
    y = np.stack([t, np.sin(2 * np.pi * x), np.cos(2 * np.pi * x)], axis=-1)
    B = branch_apply(bparams, u)
    Tr = trunk_apply(tparams, y)
    return np.einsum('ac,bc->ab', B, Tr) if cartesian else np.sum(B * Tr)


def residual_net(params, u, t, x):
    s = operator_net(params, u, t, x)
    st = grad(operator_net, 2)(params, u, t, x)
    sx = grad(operator_net, 3)(params, u, t, x)
    sxx = grad(grad(operator_net, 3), 3)(params, u, t, x)
    sxxx = grad(grad(grad(operator_net, 3), 3), 3)(params, u, t, x)
    return st + s * sx - EPS * sxx + DLT * sxxx


def loss_ics(params, batch):
    (u, y), s = batch
    pred = vmap(operator_net, (None, 0, 0, 0))(params, u, y[:, 0], y[:, 1])
    return np.sqrt(np.mean((s.flatten() - pred) ** 2))


def loss_res(params, batch):
    (u, y), _ = batch
    pred = vmap(residual_net, (None, 0, 0, 0))(params, u, y[:, 0], y[:, 1])
    return np.sqrt(np.mean(pred ** 2))


@jit
def step(i, opt_state, ics_b, res_b):
    params = get_params(opt_state)
    loss = lambda pp: W_ICS * loss_ics(pp, ics_b) + loss_res(pp, res_b)
    return opt_update(i, grad(loss)(params), opt_state)


# ---------------- 数据 ----------------
d = scipy.io.loadmat('Burger.mat')
ics = onp.array(d['input'], dtype=onp.float32)        # (1200, 101)
u0_train = ics[:N_TRAIN]
u0_test = ics[TEST_START:TEST_START + TEST_N]

xgrid = onp.linspace(0, 1, P)
# ICS：t=0、x=101 传感器点，s=u0（tile 对齐，与 mix 一致）
y_ics = onp.hstack([onp.zeros((N_TRAIN * P, 1)), onp.tile(xgrid, N_TRAIN)[:, None]])
u_ics = onp.repeat(u0_train, P, axis=0)
idx = onp.arange(N_TRAIN * P)
s_ics = u0_train[idx // P, idx % P][:, None]
ics_ds = DataPool(u_ics, y_ics, s_ics, B_ICS)

# 残差：每条初值在 [0,T]x[0,1] 内 P_RES 点（RandomState(0)，与 benchmark 一致）
rng = onp.random.RandomState(0)
tr = rng.uniform(0, T, (N_TRAIN, P_RES, 1)).astype(onp.float32)
xr = rng.uniform(0, 1, (N_TRAIN, P_RES, 1)).astype(onp.float32)
y_res = onp.hstack([tr, xr]).reshape(N_TRAIN * P_RES, 2)
u_res = onp.repeat(u0_train, P_RES, axis=0)
res_ds = DataPool(u_res, y_res, onp.zeros((N_TRAIN * P_RES, 1), dtype=onp.float32), B_RES)

# 评估网格 [0,T]x[0,1] 101x101
tvals = onp.linspace(0, T, P)
Tg, Xg = onp.meshgrid(tvals, xgrid)
Y_test = np.array(onp.hstack([Tg.flatten()[:, None], Xg.flatten()[:, None]]))
rr = scipy.io.loadmat(f'TS_extrap_T{T:g}_refs.mat')
ref = onp.array(rr['u_test'])[:TEST_N]               # (100, t, x), 组合 1


@jit
def predict(params, U, YY):
    return vmap(operator_net, (None, 0, 0, 0))(params, U, YY[:, 0], YY[:, 1])


def evaluate():
    params = get_params(opt_state)
    errs = []
    for i in range(TEST_N):
        U = np.tile(np.array(ref[i, 0, :]), (Y_test.shape[0], 1))
        pred = onp.array(predict(params, U, Y_test))
        s_test = ref[i].T.flatten()[:, None]
        errs.append(float(onp.linalg.norm(s_test - pred[:, None]) / onp.linalg.norm(s_test)))
    return float(onp.mean(errs))


hist_ics, hist_res, hist_steps = [], [], []
evals = []

print(f'[pi-single-operator] T={T} NITER={NITER} EVAL_EVERY={EVAL_EVERY} '
      f'W_ICS={W_ICS} B_ICS={B_ICS} B_RES={B_RES} P_RES={P_RES} OUT={OUT} '
      f'eps={EPS} delta={DLT} layers_branch={B_LAYERS} trunk={T_LAYERS}', flush=True)
print(f'[train] random init, 仅 PI (100*RMSE_ics + RMSE_res), 残差域 [0,{T:g}]', flush=True)

# 起点 L2（随机初始化）
evals.append((0, evaluate()))
onp.save(f'{OUT}_evals.npy', onp.array(evals))
print(f'iter 0: mean rel L2 = {evals[-1][1]:.5f}', flush=True)

ics_it, res_it = iter(ics_ds), iter(res_ds)
pbar = trange(NITER)
for it in pbar:
    ics_b, res_b = next(ics_it), next(res_it)
    opt_state = step(next(itcount), opt_state, ics_b, res_b)
    if it % LOG_EVERY == 0:
        params = get_params(opt_state)
        iv = float(loss_ics(params, ics_b))
        rv = float(loss_res(params, res_b))
        hist_ics.append(iv); hist_res.append(rv); hist_steps.append(it)
        pbar.set_postfix({'ics': f'{iv:.5f}', 'res': f'{rv:.5f}'})
    if (it + 1) % EVAL_EVERY == 0:
        e = evaluate()
        evals.append((it + 1, e))
        onp.save(f'{OUT}_evals.npy', onp.array(evals))
        onp.save(f'{OUT}_hist.npy', onp.array([hist_ics, hist_res]))
        with open(f'{OUT}_params.pkl', 'wb') as fh:
            pickle.dump(get_params(opt_state), fh)
        print(f'iter {it + 1}: mean rel L2 = {e:.5f}', flush=True)

params = get_params(opt_state)
with open(f'{OUT}_params.pkl', 'wb') as fh:
    pickle.dump(params, fh)
onp.save(f'{OUT}_hist.npy', onp.array([hist_ics, hist_res]))
onp.savez(f'{OUT}_loss.npz', steps=onp.array(hist_steps),
          ics=onp.array(hist_ics), res=onp.array(hist_res),
          total=100.0 * onp.array(hist_ics) + onp.array(hist_res))
final_l2 = evaluate()
res = {'T': T, 'niter': NITER, 'eps': EPS, 'delta': DLT, 'W_ICS': W_ICS,
       'branch_layers': B_LAYERS, 'trunk_layers': T_LAYERS,
       'init': 'random keys branch=1243 trunk=2134', 'final_l2': final_l2,
       'evals': evals, 'final_ics_rmse': hist_ics[-1], 'final_res_rmse': hist_res[-1]}
with open(f'{OUT}_result.json', 'w') as fh:
    json.dump(res, fh)
print(f'done {OUT}: final mean rel L2 = {final_l2:.5f}', flush=True)
