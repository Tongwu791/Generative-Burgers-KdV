"""plain-MLP 消融：teacher（[0,0.5] 数据驱动，101×101 与稀疏 26×26）多时域评估。
仅把 modified-MLP（双 U 门控）换成普通 MLP；初始化种子/分层拆分与 modified 一致，
使共享层初始权重完全相同，差异只来自门控结构。
输出 teacher_extrap_params_plain.pkl（供 plain student 使用）。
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

T_TRAIN, P = 0.5, 101
P_T = 26
NITER_T = 50000
B_KD = 32
FEPS_SCALE, FDLT_SCALE = 0.01, 1e-3
LAYERS = [3, 100, 100, 100, 100, 100, 100, 100]
F_LAYERS = [2] + LAYERS[1:]
B_LAYERS = [101] + LAYERS[1:]
DATA = 'TS_extrap_data_robust.mat'
T_LIST = [1.0, 1.5, 2.0, 3.0]
OUT_PKL = 'teacher_extrap_params_plain.pkl'


def plain_MLP(layers, activation=np.tanh, u1seed=0, u2seed=0):
    def xavier_init(key, d_in, d_out):
        g = 1./np.sqrt((d_in+d_out)/2.)
        return g*random.normal(key, (d_in, d_out)), np.zeros(d_out)
    def init(rng_key):
        def init_layer(key, d_in, d_out):
            k1, k2 = random.split(key)
            return xavier_init(k1, d_in, d_out)
        key, *keys = random.split(rng_key, len(layers))
        return list(map(init_layer, keys, layers[:-1], layers[1:]))
    def apply(params, inputs):
        for W, b in params[:-1]:
            inputs = activation(np.dot(inputs, W) + b)
        W, b = params[-1]
        return np.dot(inputs, W) + b
    return init, apply


class FullData(tdata.Dataset):
    def __init__(self, f, u, s, batch_size, seed=0):
        self.f, self.u, self.s = f, u, s
        self.N, self.bs = f.shape[0], batch_size
        self.rng = onp.random.RandomState(seed)
    def __getitem__(self, i):
        idx = self.rng.choice(self.N, self.bs, replace=True)
        return (np.array(self.f[idx]), np.array(self.u[idx])), np.array(self.s[idx])


def make_grid(tend, npts=P):
    t = onp.linspace(0, tend, npts); x = onp.linspace(0, 1, npts)
    T, X = onp.meshgrid(t, x)
    return np.array(onp.hstack([T.flatten()[:, None], X.flatten()[:, None]]))


class Teacher_model:
    def __init__(self):
        self.f_init, self.f_apply = plain_MLP(F_LAYERS)
        self.b_init, self.b_apply = plain_MLP(B_LAYERS)
        self.t_init, self.t_apply = plain_MLP(LAYERS)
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

t_old = onp.linspace(0, T_TRAIN, P); t_new = onp.linspace(0, T_TRAIN, P_T)
x_old = onp.linspace(0, 1, P);       x_new = onp.linspace(0, 1, P_T)
u_tr_np = onp.array(u_train)
u_tr26 = onp.empty((u_tr_np.shape[0], P_T, P_T), dtype=onp.float32)
for i in range(u_tr_np.shape[0]):
    tmp = onp.stack([onp.interp(t_new, t_old, u_tr_np[i, :, j]) for j in range(P)], axis=1)
    u_tr26[i] = onp.stack([onp.interp(x_new, x_old, tmp[k, :]) for k in range(P_T)], axis=0)
u0_sparse = onp.stack([onp.interp(x_old, x_new, u_tr26[i, 0, :]) for i in range(u_tr26.shape[0])]).astype(onp.float32)
y_t = make_grid(T_TRAIN, P_T)
s_sparse = np.transpose(np.array(u_tr26), (0, 2, 1)).reshape(u_tr26.shape[0], -1)

# ---------------- 训练两个 plain teacher ----------------
teachers = {}
print('train plain teacher (101×101) ...')
t_full = Teacher_model()
t_full.train(FullData(fea_train, u_train[:, 0, :],
                      np.transpose(u_train, (0, 2, 1)).reshape(u_train.shape[0], -1), B_KD), y_s, NITER_T)
teachers['full_101'] = t_full.get_params(t_full.opt_state)

print('train plain teacher (26×26) ...')
t_sparse = Teacher_model()
t_sparse.train(FullData(fea_train, u0_sparse, s_sparse, B_KD), y_t, NITER_T)
teachers['sparse_26'] = t_sparse.get_params(t_sparse.opt_state)

with open(OUT_PKL, 'wb') as fh:
    import pickle
    pickle.dump(teachers, fh)

# ---------------- 多时间域评估 ----------------
for tag, apply, params in [('plain-teacher(101×101)', t_full.operator_net, teachers['full_101']),
                           ('plain-teacher(26×26) ', t_sparse.operator_net, teachers['sparse_26'])]:
    print(f'\n=== {tag}，训练于 [0,0.5] ===')
    for T in T_LIST:
        rr = scipy.io.loadmat(f'TS_extrap_T{T:g}_refs.mat')
        u_test = onp.array(rr['u_test'])
        tvals = onp.linspace(0, T, P)
        ef, el, eh = eval_domain(apply, params, fea_test, u_test, make_grid(T), tvals)
        print(f'[0,{T:g}] | overall={ef.mean():.4f} t<=0.5={el.mean():.4f} '
              f't>0.5={eh.mean():.4f} subset={ef[:100].mean():.4f}', flush=True)
