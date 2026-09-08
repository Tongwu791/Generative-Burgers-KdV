"""
teacher-student 时域外推（固定流程，无开关）——低分辨率 teacher 实验

唯一流程（与 train_teacher_student.py 中 WARMUP_KD + COMPRESS 的成功方案一致）:
  1) teacher: 数据驱动 (mse_train) 在 u_train (t in [0,0.5], 9 组合) 上训练算子 G(f,u0)->u(x,t)
     本实验将 teacher 训练数据的数值解分辨率从 101×101 降为 26×26（t、x 各 26 点插值采样），
     u_test 仍为 101×101（评估口径与完整分辨率实验一致）。
  2) student: 继承 teacher (冻结 feature 网), 用 compress_layer (KMeans) 把 branch/trunk 隐层宽度压到 50
  3) KD-only 预热 10000 步（拟合 teacher 在 [0,0.5] 的输出）
  4) mix 训练 40000 步 = 10*KD[0,0.5] + 100*ICS(t=0) + 1*残差（残差域 [0,1]）
  5) 评估: u_test (t in [0,1], 9 组合) 相对 L2（总体/分段），并单独报告 (eps=0.01, delta=1e-4) 子集

fea 约定与参考实现一致: 网络输入 f = [eps/0.01, delta/1e-3]（缩放），
残差中反缩放 eps = f[0]*0.01, delta = f[1]*1e-3。

数据: TS_extrap_data_robust.mat（u_train/u_test/fea_train/fea_test，MATLAB 生成）。
teacher 训练集 u_train 由 101×101 降采样为 26×26；初值 u0 由 26 点插值回 101 点送入 branch。
"""
import numpy as onp
import scipy.io
import itertools
from functools import partial
import jax.numpy as np
from jax import random, grad, vmap, jit
from jax.example_libraries import optimizers
from torch.utils import data as tdata
from tqdm import trange

T_TRAIN, T_TEST, P = 0.5, 1.0, 101
P_T = 26                                               # teacher 训练数据分辨率（t/x 各 P_T 点）
NITER_T, WARMUP_KD, NITER_S = 50000, 10000, 40000
COMPRESS = 50
W_KD, W_ICS = 10.0, 100.0
B_KD, B_ICS, B_RES, P_RES = 32, 5000, 20000, 2500
FEPS_SCALE, FDLT_SCALE = 0.01, 1e-3
LAYERS = [3, 100, 100, 100, 100, 100, 100, 100]
F_LAYERS = [2] + LAYERS[1:]                       # fea = [eps_norm, delta_norm]
B_LAYERS = [101] + LAYERS[1:]                     # 101 传感器（完整初值）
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
    """KMeans 压缩 modified-MLP 第 layer_idx 个隐层（神经元聚类合并），并同步 U/V 嵌入。"""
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
    """逐层压缩 branch/trunk 的隐层（输出层不压缩，与参考实现一致）。"""
    for i in range(len(B_LAYERS) - 2):
        bp = compress_layer(bp, i, n_clusters)
        tp = compress_layer(tp, i, n_clusters)
    return bp, tp


class DataGen(tdata.Dataset):
    def __init__(self, f, u, y, s, batch_size, seed=6666):
        self.f, self.u, self.y, self.s = f, u, y, s
        self.N, self.bs = f.shape[0], batch_size
        self.rng = onp.random.RandomState(seed)
    def __getitem__(self, i):
        idx = self.rng.choice(self.N, self.bs, replace=True)
        return (np.array(self.f[idx]), np.array(self.u[idx]), np.array(self.y[idx])), np.array(self.s[idx])


class FullData(tdata.Dataset):
    def __init__(self, f, u, s, batch_size):
        self.f, self.u, self.s = f, u, s
        self.N, self.bs = f.shape[0], batch_size
        self.rng = onp.random.RandomState(0)
    def __getitem__(self, i):
        idx = self.rng.choice(self.N, self.bs, replace=True)
        return (np.array(self.f[idx]), np.array(self.u[idx])), np.array(self.s[idx])


def make_grid(tend, npts=P):
    t = onp.linspace(0, tend, npts); x = onp.linspace(0, 1, npts)
    T, X = onp.meshgrid(t, x)
    return np.array(onp.hstack([T.flatten()[:, None], X.flatten()[:, None]]))


class Teacher_model:
    def __init__(self):
        self.f_init, self.f_apply = modified_MLP(F_LAYERS, u1seed=11111, u2seed=22222)
        self.b_init, self.b_apply = modified_MLP(B_LAYERS)
        self.t_init, self.t_apply = modified_MLP(LAYERS, u1seed=33333, u2seed=44444)
        params = (self.f_init(random.PRNGKey(1234)), self.b_init(random.PRNGKey(1243)),
                  self.t_init(random.PRNGKey(2134)))
        self.opt_init, self.opt_update, self.get_params = optimizers.adam(
            optimizers.exponential_decay(1e-3, 2000, 0.9))
        self.opt_state, self.itercount = self.opt_init(params), itertools.count()
    def operator_net(self, params, f, u, t, x, cartesian=False):
        fp, bp, tp = params
        y = np.stack([t, np.sin(2*np.pi*x), np.cos(2*np.pi*x)], axis=-1)
        B = self.b_apply(bp, u) * self.f_apply(fp, f)
        Tt = self.t_apply(tp, y)
        return np.einsum('ac,bc->ab', B, Tt) if cartesian else np.sum(B*Tt)
    def loss_data(self, params, batch, yf):
        (f, u), s = batch
        return np.mean((self.operator_net(params, f, u, yf[:, 0], yf[:, 1], True) - s)**2)
    @partial(jit, static_argnums=(0,))
    def step(self, i, opt_state, yf, batch):
        p = self.get_params(opt_state)
        return self.opt_update(i, grad(self.loss_data)(p, batch, yf), opt_state)
    def train(self, ds, yf, nIter):
        for it in trange(nIter):
            batch = next(iter(ds))
            self.opt_state = self.step(next(self.itercount), self.opt_state, yf, batch)


class Student_model:
    def __init__(self, teacher):
        fp, bp, tp = teacher.get_params(teacher.opt_state)
        self.f_apply, self.fixed = teacher.f_apply, fp
        self.b_apply = modified_MLP(B_LAYERS)[1]
        self.t_apply = modified_MLP(LAYERS, u1seed=33333, u2seed=44444)[1]
        bp, tp = prune(bp, tp, COMPRESS)          # compress_layer 压缩到宽 COMPRESS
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
    def mix_step(self, i, opt_state, kd_b, ics_b, res_b):
        p = self.get_params(opt_state)
        loss = lambda pp: W_KD*self.loss_kd(pp, kd_b) + W_ICS*self.loss_ics(pp, ics_b) + self.loss_res(pp, res_b)
        return self.opt_update(i, grad(loss)(p), opt_state)
    def kd_train(self, kd_ds, nIter):
        for it in trange(nIter):
            b = next(iter(kd_ds))
            self.opt_state = self.kd_step(next(self.itercount), self.opt_state, b)
            if it % 1000 == 0:
                p = self.get_params(self.opt_state)
                print(f'warmup[{it}] kd={float(self.loss_kd(p, b)):.5f}', flush=True)
    def mix_train(self, kd_ds, ics_ds, res_ds, nIter):
        for it in trange(nIter):
            kd_b, ics_b, res_b = next(iter(kd_ds)), next(iter(ics_ds)), next(iter(res_ds))
            self.opt_state = self.mix_step(next(self.itercount), self.opt_state, kd_b, ics_b, res_b)
            if it % 1000 == 0:
                p = self.get_params(self.opt_state)
                print(f'mix[{it}] kd={float(self.loss_kd(p, kd_b)):.5f} '
                      f'ics={float(self.loss_ics(p, ics_b)):.5f} '
                      f'res={float(self.loss_res(p, res_b)):.5f}', flush=True)


def make_predict(apply):
    @jit
    def predict(params, F, U, Y):
        return vmap(apply, (None, 0, 0, 0, 0))(params, F, U, Y[:, 0], Y[:, 1])
    return predict


def evaluate(apply, params, fea, u_ref, y_grid):
    """u_ref: (Nt, t, x)，fea: (Nt, 2) 已缩放；返回 [overall, t<=0.5, t>0.5] 的逐样本误差。"""
    predict = make_predict(apply)
    n = u_ref.shape[0]
    err_full, err_lo, err_hi = [], [], []
    for i in range(n):
        U = np.tile(np.array(u_ref[i, 0, :]), (y_grid.shape[0], 1))
        F = np.tile(np.array(fea[i]), (y_grid.shape[0], 1))
        pred = onp.array(predict(params, F, U, y_grid)).reshape(P, P)   # (x, t)
        ref = onp.array(u_ref[i]).T                                     # (x, t)
        err_full.append(onp.linalg.norm(ref - pred) / onp.linalg.norm(ref))
        err_lo.append(onp.linalg.norm(ref[:, :51] - pred[:, :51]) / onp.linalg.norm(ref[:, :51]))
        err_hi.append(onp.linalg.norm(ref[:, 51:] - pred[:, 51:]) / onp.linalg.norm(ref[:, 51:]))
    return onp.array(err_full), onp.array(err_lo), onp.array(err_hi)


def report(tag, ef, el, eh):
    print(f'{tag} on [0,1]: overall={ef.mean():.4f}  t<=0.5={el.mean():.4f}  t>0.5={eh.mean():.4f}')
    print(f'{tag} (eps=0.01,delta=1e-4): overall={ef[:100].mean():.4f}  '
          f't<=0.5={el[:100].mean():.4f}  t>0.5={eh[:100].mean():.4f}')


# ---------------- 数据 ----------------
d = scipy.io.loadmat(DATA)
u_train = np.array(d['u_train']).astype(onp.float32)      # (N, t, x), t in [0,0.5]
u_test = np.array(d['u_test']).astype(onp.float32)        # (Nt, t, x), t in [0,1]
fea_train = np.array(d['fea_train'], dtype=onp.float32) / np.array([FEPS_SCALE, FDLT_SCALE])
fea_test = np.array(d['fea_test'], dtype=onp.float32) / np.array([FEPS_SCALE, FDLT_SCALE])
u0_te = u_test[:, 0, :]

# ---- 将 teacher 训练解从 101×101 降采样到 P_T×P_T（t、x 各插值采样）----
t_old = onp.linspace(0, T_TRAIN, P); t_new = onp.linspace(0, T_TRAIN, P_T)
x_old = onp.linspace(0, 1, P);       x_new = onp.linspace(0, 1, P_T)
u_tr_np = onp.array(u_train)                              # (N, t, x)
u_tr26 = onp.empty((u_tr_np.shape[0], P_T, P_T), dtype=onp.float32)
for i in range(u_tr_np.shape[0]):
    tmp = onp.stack([onp.interp(t_new, t_old, u_tr_np[i, :, j]) for j in range(P)], axis=1)   # (P_T, P)
    u_tr26[i] = onp.stack([onp.interp(x_new, x_old, tmp[k, :]) for k in range(P_T)], axis=0)  # (P_T, P_T)

# 26 点初值插值回 101 点送入 branch（保持网络输入口径不变）
u0_tr26 = u_tr26[:, 0, :]                                 # (N, 26)
u0_tr = onp.stack([onp.interp(x_old, x_new, u0_tr26[i]) for i in range(u_tr26.shape[0])]).astype(onp.float32)

y_t, y_s, y_f = make_grid(T_TRAIN, P_T), make_grid(T_TRAIN), make_grid(T_TEST)
s_tr = np.transpose(np.array(u_tr26), (0, 2, 1)).reshape(u_tr26.shape[0], -1)   # (N, P_T*P_T)，x 主序
print(f'teacher 训练数据分辨率: {P_T}×{P_T}  (u_train {u_tr26.shape}, s_tr {s_tr.shape})')

# ---------------- 1) teacher（[0,0.5] 数据驱动） ----------------
teacher = Teacher_model()
print('train teacher on [0,0.5] ...')
teacher.train(FullData(fea_train, u0_tr, s_tr, B_KD), y_t, NITER_T)

# teacher 在 [0,1] 上的外推基线
tparams = teacher.get_params(teacher.opt_state)
ef, el, eh = evaluate(teacher.operator_net, tparams, fea_test, u_test, y_f)
report('teacher', ef, el, eh)

# ---------------- 2) student：压缩 + KD 数据 ----------------
student = Student_model(teacher)
student.yf = y_s                                       # KD 损失用短时网格 [0,0.5]
kd_s = onp.array(teacher.operator_net(tparams, fea_train, u0_tr, y_s[:, 0], y_s[:, 1], True))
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
yr = onp.hstack([rng.uniform(0, T_TEST, (n*P_RES, 1)), rng.uniform(0, 1, (n*P_RES, 1))])
res_ds = DataGen(np.array(fr), np.array(ur), np.array(yr), onp.zeros((n*P_RES, 1)), B_RES)

# ---------------- 3) KD-only 预热 ----------------
print(f'KD-only warmup {WARMUP_KD} steps ...')
student.kd_train(kd_ds, WARMUP_KD)

# ---------------- 4) mix 训练（[0,1]） ----------------
print('mix train on [0,1] ...')
student.mix_train(kd_ds, ics_ds, res_ds, NITER_S)

# ---------------- 5) 评估 ----------------
sparams = student.get_params(student.opt_state)
ef, el, eh = evaluate(student.operator_net, sparams, fea_test, u_test, y_f)
report('student', ef, el, eh)
