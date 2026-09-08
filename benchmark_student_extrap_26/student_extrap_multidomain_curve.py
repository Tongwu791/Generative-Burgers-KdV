"""student 多时间域外推（带训练过程 L2 曲线）：compress + KD-only 预热 + mix，残差域 [0,T]。

用法: python student_extrap_multidomain_curve.py <T> [full_101|sparse_26]
  T   : 目标外推时域（如 1.0 / 1.5 / 2.0 / 3.0），残差在 [0,T]×[0,1] 采样
  TAG : 使用的 teacher（默认 full_101；sparse_26 为稀疏 teacher）

Teacher 参数从 teacher_extrap_params.pkl 加载（缺失则重训）。
评估用 gen_extrap_refs.py 生成的 TS_extrap_T{T}_refs.mat。
训练过程中每 EVAL_EVERY 步在 MONITOR_N 个测试样本上评估一次相对 L2，
用于判断是否可以在更早的 epoch 停止；末尾再做完整 900 样本评估。
"""
import sys, os, itertools, pickle
from functools import partial
import numpy as onp
import scipy.io
import jax.numpy as np
from jax import random, grad, vmap, jit
from jax.example_libraries import optimizers
from torch.utils import data as tdata
from tqdm import trange

T = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
TAG = sys.argv[2] if len(sys.argv) > 2 else 'full_101'

T_TRAIN, P = 0.5, 101
P_T = 26
NITER_S = int(os.environ.get('NITER_S', '40000'))
WARMUP_KD = 10000
EVAL_EVERY = int(os.environ.get('EVAL_EVERY', '1000'))
LOG_EVERY = int(os.environ.get('LOG_EVERY', '1000'))
MONITOR_N = int(os.environ.get('MONITOR_N', '100'))
RUN_TAG = os.environ.get('RUN_TAG', '')          # 输出文件名后缀（防覆盖基准文件）
WKD_DECAY = float(os.environ.get('WKD_DECAY', '0'))  # >0: W_KD 在 mix 前 WKD_DECAY 步线性衰减到 0
COMPRESS = 50
W_KD, W_ICS = 10.0, 100.0
B_KD, B_ICS, B_RES, P_RES = 32, 5000, 20000, 2500
FEPS_SCALE, FDLT_SCALE = 0.01, 1e-3
LAYERS = [3, 100, 100, 100, 100, 100, 100, 100]
F_LAYERS = [2] + LAYERS[1:]
B_LAYERS = [101] + LAYERS[1:]
DATA = 'TS_extrap_data_robust.mat'


def modified_MLP(layers, activation=np.tanh, u1seed=12345, u2seed=54321):
    def xavier_init(key, d_in, d_out):
        g = 1./np.sqrt((d_in+d_out)/2.)
        return g*random.normal(key, (d_in, d_out)), np.zeros(d_out)
    def init(rng_key):
        U1, b1 = xavier_init(random.PRNGKey(u1seed), layers[0], layers[1])
        U2, b2 = xavier_init(random.PRNGKey(u2seed), layers[0], layers[1])
        def init_layer(key, d_in, d_out):
            k1, k2 = random.split(key)
            return xavier_init(k1, d_in, d_out)
        key, *keys = random.split(rng_key, len(layers))
        return (list(map(init_layer, keys, layers[:-1], layers[1:])), U1, b1, U2, b2)
    def apply(params, inputs):
        params, U1, b1, U2, b2 = params
        U = activation(np.dot(inputs, U1) + b1)
        V = activation(np.dot(inputs, U2) + b2)
        for W, b in params[:-1]:
            o = activation(np.dot(inputs, W) + b)
            inputs = np.multiply(o, U) + np.multiply(1 - o, V)
        W, b = params[-1]
        return np.dot(inputs, W) + b
    return init, apply


def compress_layer(net_params, layer_idx, n_clusters):
    from sklearn.cluster import KMeans
    plist, U1, b1, U2, b2 = net_params
    w = onp.array(plist[layer_idx][0]); b = onp.array(plist[layer_idx][1])
    labels = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto').fit_predict(w.T)
    new_w = onp.zeros((w.shape[0], n_clusters)); new_b = onp.zeros(n_clusters)
    for c in range(n_clusters):
        mask = labels == c
        new_w[:, c] = onp.mean(w[:, mask], axis=1); new_b[c] = onp.mean(b[mask])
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
            mask = labels == c
            U1n[:, c] = onp.mean(onp.array(U1)[:, mask], axis=1)
            U2n[:, c] = onp.mean(onp.array(U2)[:, mask], axis=1)
            b1n[c] = onp.mean(onp.array(b1)[mask]); b2n[c] = onp.mean(onp.array(b2)[mask])
        U1, b1, U2, b2 = np.array(U1n), np.array(b1n), np.array(U2n), np.array(b2n)
    return (new_plist, U1, b1, U2, b2)


def prune(bp, tp, n_clusters):
    for i in range(len(B_LAYERS) - 2):
        bp = compress_layer(bp, i, n_clusters)
        tp = compress_layer(tp, i, n_clusters)
    return bp, tp


class FullData(tdata.Dataset):
    def __init__(self, f, u, s, batch_size, seed=777):
        self.f, self.u, self.s = f, u, s
        self.N, self.bs = f.shape[0], batch_size
        self.rng = onp.random.RandomState(seed)
    def __getitem__(self, i):
        idx = self.rng.choice(self.N, self.bs, replace=True)
        return (np.array(self.f[idx]), np.array(self.u[idx])), np.array(self.s[idx])


class DataGen(tdata.Dataset):
    def __init__(self, f, u, y, s, batch_size, seed=6666):
        self.f, self.u, self.y, self.s = f, u, y, s
        self.N, self.bs = f.shape[0], batch_size
        self.rng = onp.random.RandomState(seed)
    def __getitem__(self, i):
        idx = self.rng.choice(self.N, self.bs, replace=True)
        return (np.array(self.f[idx]), np.array(self.u[idx]), np.array(self.y[idx])), np.array(self.s[idx])


def make_grid(tend, npts=P):
    t = onp.linspace(0, tend, npts); x = onp.linspace(0, 1, npts)
    T, X = onp.meshgrid(t, x)
    return np.array(onp.hstack([T.flatten()[:, None], X.flatten()[:, None]]))


class Teacher_model:
    def __init__(self):
        self.f_init, self.f_apply = modified_MLP(F_LAYERS, u1seed=11111, u2seed=22222)
        self.b_init, self.b_apply = modified_MLP(B_LAYERS)
        self.t_init, self.t_apply = modified_MLP(LAYERS, u1seed=33333, u2seed=44444)
        self.opt_init, self.opt_update, self.get_params = optimizers.adam(
            optimizers.exponential_decay(1e-3, 2000, 0.9))
    def operator_net(self, params, f, u, t, x, cartesian=False):
        fp, bp, tp = params
        y = np.stack([t, np.sin(2*np.pi*x), np.cos(2*np.pi*x)], axis=-1)
        B = self.b_apply(bp, u) * self.f_apply(fp, f)
        Tt = self.t_apply(tp, y)
        return np.einsum('ac,bc->ab', B, Tt) if cartesian else np.sum(B*Tt)


class Student_model:
    def __init__(self, feat_p, bp, tp):
        self.f_apply = modified_MLP(F_LAYERS, u1seed=11111, u2seed=22222)[1]
        self.fixed = feat_p
        self.b_apply = modified_MLP(B_LAYERS)[1]
        self.t_apply = modified_MLP(LAYERS, u1seed=33333, u2seed=44444)[1]
        bp, tp = prune(bp, tp, COMPRESS)
        self.opt_init, self.opt_update, self.get_params = optimizers.adam(
            optimizers.exponential_decay(1e-3, 2000, 0.9))
        self.opt_state, self.itercount = self.opt_init((bp, tp)), itertools.count()
    def operator_net(self, params, f, u, t, x, cartesian=False):
        bp, tp = params
        y = np.stack([t, np.sin(2*np.pi*x), np.cos(2*np.pi*x)], axis=-1)
        B = self.b_apply(bp, u) * self.f_apply(self.fixed, f)
        Tt = self.t_apply(tp, y)
        return np.einsum('ac,bc->ab', B, Tt) if cartesian else np.sum(B*Tt)
    def loss_kd(self, params, batch):
        (f, u), s = batch
        return np.sqrt(np.mean((self.operator_net(params, f, u, self.yf[:, 0], self.yf[:, 1], True) - s)**2))
    def loss_ics(self, params, batch):
        (f, u, y), s = batch
        pred = vmap(self.operator_net, (None, 0, 0, 0, 0))(params, f, u, y[:, 0], y[:, 1])
        return np.sqrt(np.mean((s.flatten() - pred)**2))
    def residual(self, params, f, u, t, x):
        eps, dlt = f[0]*FEPS_SCALE, f[1]*FDLT_SCALE
        s = self.operator_net(params, f, u, t, x)
        st = grad(self.operator_net, 3)(params, f, u, t, x)
        sx = grad(self.operator_net, 4)(params, f, u, t, x)
        sxx = grad(grad(self.operator_net, 4), 4)(params, f, u, t, x)
        sxxx = grad(grad(grad(self.operator_net, 4), 4), 4)(params, f, u, t, x)
        return st + s*sx - eps*sxx + dlt*sxxx
    def loss_res(self, params, batch):
        (f, u, y), _ = batch
        pred = vmap(self.residual, (None, 0, 0, 0, 0))(params, f, u, y[:, 0], y[:, 1])
        return np.sqrt(np.mean(pred**2))
    @partial(jit, static_argnums=(0,))
    def kd_step(self, i, opt_state, kd_batch):
        p = self.get_params(opt_state)
        return self.opt_update(i, grad(self.loss_kd)(p, kd_batch), opt_state)
    @partial(jit, static_argnums=(0,))
    def mix_step(self, i, opt_state, kd_b, ics_b, res_b, w_kd):
        p = self.get_params(opt_state)
        loss = lambda pp: w_kd*self.loss_kd(pp, kd_b) + W_ICS*self.loss_ics(pp, ics_b) + self.loss_res(pp, res_b)
        return self.opt_update(i, grad(loss)(p), opt_state)
    def kd_train(self, kd_ds, nIter):
        self.hist_warm = []
        for it in trange(nIter):
            b = next(iter(kd_ds))
            self.opt_state = self.kd_step(next(self.itercount), self.opt_state, b)
            if it % LOG_EVERY == 0:
                p = self.get_params(self.opt_state)
                kv = float(self.loss_kd(p, b))
                self.hist_warm.append((it, kv))
                if it % 1000 == 0:
                    print(f'warmup[{it}] kd={kv:.5f}', flush=True)
    def mix_train(self, kd_ds, ics_ds, res_ds, nIter, callback=None):
        self.hist_mix = []
        for it in trange(nIter):
            kd_b, ics_b, res_b = next(iter(kd_ds)), next(iter(ics_ds)), next(iter(res_ds))
            w_kd = float(W_KD)
            if WKD_DECAY > 0:
                w_kd = float(max(W_KD * (1.0 - it / WKD_DECAY), 0.0))
            self.opt_state = self.mix_step(next(self.itercount), self.opt_state,
                                           kd_b, ics_b, res_b, w_kd)
            if callback is not None and (it + 1) % EVAL_EVERY == 0:
                callback(it + 1, self.get_params(self.opt_state))
            if it % LOG_EVERY == 0:
                p = self.get_params(self.opt_state)
                kv = float(self.loss_kd(p, kd_b))
                iv = float(self.loss_ics(p, ics_b))
                rv = float(self.loss_res(p, res_b))
                self.hist_mix.append((it, kv, iv, rv))
                if it % 1000 == 0:
                    print(f'mix[{it}] kd={kv:.5f} ics={iv:.5f} res={rv:.5f}', flush=True)


def make_predict(apply):
    @jit
    def predict(params, F, U, Y):
        return vmap(apply, (None, 0, 0, 0, 0))(params, F, U, Y[:, 0], Y[:, 1])
    return predict


def eval_domain(apply, params, fea_test, u_test, y_grid, tvals):
    predict = make_predict(apply)
    k = int(onp.sum(tvals <= T_TRAIN + 1e-9))
    n = u_test.shape[0]
    err_full, err_lo, err_hi = [], [], []
    for i in range(n):
        U = np.tile(np.array(u_test[i, 0, :]), (y_grid.shape[0], 1))
        F = np.tile(np.array(fea_test[i]), (y_grid.shape[0], 1))
        pred = onp.array(predict(params, F, U, y_grid)).reshape(P, P)
        ref = onp.array(u_test[i]).T
        err_full.append(onp.linalg.norm(ref - pred) / onp.linalg.norm(ref))
        err_lo.append(onp.linalg.norm(ref[:, :k] - pred[:, :k]) / onp.linalg.norm(ref[:, :k]))
        err_hi.append(onp.linalg.norm(ref[:, k:] - pred[:, k:]) / onp.linalg.norm(ref[:, k:]))
    return onp.array(err_full), onp.array(err_lo), onp.array(err_hi)


# ---------------- 数据 ----------------
d = scipy.io.loadmat(DATA)
u_train = np.array(d['u_train']).astype(onp.float32)
fea_train = np.array(d['fea_train'], dtype=onp.float32) / np.array([FEPS_SCALE, FDLT_SCALE])
fea_test = np.array(d['fea_test'], dtype=onp.float32) / np.array([FEPS_SCALE, FDLT_SCALE])
y_s = make_grid(T_TRAIN)

if TAG == 'sparse_26':
    t_old = onp.linspace(0, T_TRAIN, P); t_new = onp.linspace(0, T_TRAIN, P_T)
    x_old = onp.linspace(0, 1, P);       x_new = onp.linspace(0, 1, P_T)
    u_tr_np = onp.array(u_train)
    u_tr26 = onp.empty((u_tr_np.shape[0], P_T, P_T), dtype=onp.float32)
    for i in range(u_tr_np.shape[0]):
        tmp = onp.stack([onp.interp(t_new, t_old, u_tr_np[i, :, j]) for j in range(P)], axis=1)
        u_tr26[i] = onp.stack([onp.interp(x_new, x_old, tmp[k, :]) for k in range(P_T)], axis=0)
    u0_tr = onp.stack([onp.interp(x_old, x_new, u_tr26[i, 0, :]) for i in range(u_tr26.shape[0])]).astype(onp.float32)
else:
    u0_tr = onp.array(u_train[:, 0, :])

# ---------------- teacher 参数 ----------------
if os.path.exists('teacher_extrap_params.pkl'):
    teachers = pickle.load(open('teacher_extrap_params.pkl', 'rb'))
    tparams = teachers[TAG]
    print(f'loaded teacher {TAG} from teacher_extrap_params.pkl', flush=True)
else:
    raise FileNotFoundError('teacher_extrap_params.pkl 不存在，请先运行 eval_teacher_extrap.py')

# ---------------- KD 目标（[0,0.5]）----------------
tm = Teacher_model()
kd_s = onp.array(tm.operator_net(tparams, fea_train, u0_tr, y_s[:, 0], y_s[:, 1], True))

# ---------------- student：压缩 + 预热 + mix（残差域 [0,T]）----------------
student = Student_model(tparams[0], tparams[1], tparams[2])
student.yf = y_s
kd_ds = FullData(fea_train, u0_tr, kd_s, B_KD)

n = u0_tr.shape[0]
idx = onp.arange(n*P)
fi = onp.repeat(onp.array(fea_train), P, axis=0)
ui = onp.repeat(onp.array(u0_tr), P, axis=0)
yi = onp.hstack([onp.zeros((n*P, 1)), onp.tile(onp.linspace(0, 1, P), n)[:, None]])
si = onp.array(u0_tr)[idx // P, idx % P][:, None]
ics_ds = DataGen(np.array(fi), np.array(ui), np.array(yi), np.array(si), B_ICS)

rng = onp.random.RandomState(0)
fr = onp.repeat(onp.array(fea_train), P_RES, axis=0)
ur = onp.repeat(onp.array(u0_tr), P_RES, axis=0)
yr = onp.hstack([rng.uniform(0, T, (n*P_RES, 1)), rng.uniform(0, 1, (n*P_RES, 1))])
res_ds = DataGen(np.array(fr), np.array(ur), np.array(yr), onp.zeros((n*P_RES, 1)), B_RES)

print(f'student({TAG}) KD-only 预热 {WARMUP_KD} 步 ...', flush=True)
print(f'[config] W_KD={W_KD} W_ICS={W_ICS} WKD_DECAY={WKD_DECAY} '
      f'EVAL_EVERY={EVAL_EVERY} LOG_EVERY={LOG_EVERY} RUN_TAG={RUN_TAG}', flush=True)
student.kd_train(kd_ds, WARMUP_KD)
print(f'student({TAG}) mix 训练 {NITER_S} 步，残差域 [0,{T}] ...', flush=True)

# ---------------- 训练过程 L2 曲线 ----------------
rr = scipy.io.loadmat(f'TS_extrap_T{T:g}_refs.mat')
u_test = onp.array(rr['u_test'])
tvals = onp.linspace(0, T, P)
y_grid = make_grid(T)
curve = []

def cb(step, params):
    ef, _, _ = eval_domain(student.operator_net, params, fea_test[:MONITOR_N],
                           u_test[:MONITOR_N], y_grid, tvals)
    l2 = float(ef.mean())
    curve.append((int(step), l2))
    print(f'curve[{int(step)}] l2={l2:.4f}', flush=True)

# 起点：预热结束（mix 第 0 步）
cb(0, student.get_params(student.opt_state))
student.mix_train(kd_ds, ics_ds, res_ds, NITER_S, callback=cb)

sparams = student.get_params(student.opt_state)
with open(f'student_T{T:g}_{TAG}{RUN_TAG}.pkl', 'wb') as fh:
    pickle.dump(sparams, fh)
steps = onp.array([c[0] for c in curve]); l2s = onp.array([c[1] for c in curve])
onp.savez(f'curve_T{T:g}_{TAG}{RUN_TAG}.npz', steps=steps, l2=l2s)
warm = onp.array(student.hist_warm) if getattr(student, 'hist_warm', None) else onp.zeros((0, 2))
mix = onp.array(student.hist_mix) if getattr(student, 'hist_mix', None) else onp.zeros((0, 4))
onp.savez(f'student_T{T:g}_{TAG}{RUN_TAG}_loss.npz', warmup=warm, mix=mix)
print(f'saved curve_T{T:g}_{TAG}{RUN_TAG}.npz + loss npz (warmup {warm.shape}, mix {mix.shape})',
      flush=True)

# ---------------- 评估 ----------------
ef, el, eh = eval_domain(student.operator_net, sparams, fea_test, u_test, y_grid, tvals)
print(f'student[{TAG}] on [0,{T:g}]: overall={ef.mean():.4f}  '
      f't<=0.5={el.mean():.4f}  t>0.5={eh.mean():.4f}  subset={ef[:100].mean():.4f}', flush=True)
