"""
仿照 Diffusion_1.png：用 benchmark_student_extrap_26 的基线模型生成对比图
  teacher = teacher_extrap_params.pkl[sparse_26]（26×26 稀疏数据驱动，[0,0.5]）
  student = 环境变量指定的 student pkl（compress + KD 预热 + mix）

布局与 Diffusion_1.png 一致：2×3（左上 u_true、中上 u_teacher、右上 u_student、
左下留空、中下 u_true-u_teacher、右下 u_true-u_student），每个面板带 colorbar。

用法（服务器 myjax 环境，每次运行出一张图）:
  python plot_field_diffusion.py
可选环境变量: TEACHER_PKL(默认 teacher_extrap_params.pkl),
  STUDENT_PKL(默认 student_T2_sparse_26_mix5k.pkl), TAG(默认 sparse_26),
  DATA(默认 TS_extrap_T2_refs.mat, 参考解文件), T(默认 2, 时域长度),
  COMBO(默认 1), IC(默认 1), OUT(默认 field_T2_mix5k.png)
"""
import os
import pickle
import numpy as onp
import scipy.io
import jax.numpy as np
from jax import random, vmap, jit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P = 101
FEPS_SCALE, FDLT_SCALE = 0.01, 1e-3
LAYERS = [3, 100, 100, 100, 100, 100, 100, 100]
F_LAYERS = [2] + LAYERS[1:]
B_LAYERS = [101] + LAYERS[1:]

TEACHER_PKL = os.environ.get('TEACHER_PKL', 'teacher_extrap_params.pkl')
STUDENT_PKL = os.environ.get('STUDENT_PKL', 'student_T2_sparse_26_mix5k.pkl')
TAG = os.environ.get('TAG', 'sparse_26')
DATA = os.environ.get('DATA', 'TS_extrap_T2_refs.mat')
TDOM = float(os.environ.get('T', '2'))
COMBO = int(os.environ.get('COMBO', '1'))
IC = int(os.environ.get('IC', '1'))
OUT = os.environ.get('OUT', 'field_T2_mix5k.png')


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


feat_apply = modified_MLP(F_LAYERS, np.tanh, 11111, 22222)[1]
branch_apply = modified_MLP(B_LAYERS, np.tanh)[1]
trunk_apply = modified_MLP(LAYERS, np.tanh, 33333, 44444)[1]


def teacher_op(params, f, u, t, x, cartesian=False):
    fp, bp, tp = params
    y = np.stack([t, np.sin(2 * np.pi * x), np.cos(2 * np.pi * x)], axis=-1)
    B = branch_apply(bp, u) * feat_apply(fp, f)
    Tt = trunk_apply(tp, y)
    return np.einsum('ac,bc->ab', B, Tt) if cartesian else np.sum(B * Tt)


def student_op(fixed_feat, params, f, u, t, x, cartesian=False):
    bp, tp = params
    y = np.stack([t, np.sin(2 * np.pi * x), np.cos(2 * np.pi * x)], axis=-1)
    B = branch_apply(bp, u) * feat_apply(fixed_feat, f)
    Tt = trunk_apply(tp, y)
    return np.einsum('ac,bc->ab', B, Tt) if cartesian else np.sum(B * Tt)


@jit
def predict_teacher(params, F, U, Y):
    return vmap(teacher_op, (None, 0, 0, 0, 0))(params, F, U, Y[:, 0], Y[:, 1])


@jit
def predict_student(fixed, params, F, U, Y):
    return vmap(student_op, (None, None, 0, 0, 0, 0))(fixed, params, F, U, Y[:, 0], Y[:, 1])


def rel_l2(ref_xt, pred):
    return onp.linalg.norm(ref_xt - pred) / onp.linalg.norm(ref_xt)


def plot_one(fig, axes, ref_xt, tvals, pred_t, pred_s, f, u0, title_info, outfile):
    fig = axes.flat[0].figure
    err_t = onp.abs(ref_xt - pred_t)
    err_s = onp.abs(ref_xt - pred_s)
    rel_t = rel_l2(ref_xt, pred_t)
    rel_s = rel_l2(ref_xt, pred_s)
    nt = len(tvals)
    Tg, Xg = onp.meshgrid(tvals, onp.linspace(0, 1, P))
    panels = [
        (0, 0, ref_xt, 'u_true', 'viridis'),
        (0, 1, pred_t, 'u_teacher', 'viridis'),
        (0, 2, pred_s, 'u_student', 'viridis'),
        (1, 0, None, None, None),
        (1, 1, err_t, 'u_true $-$ u_teacher (rel=%.2f)' % rel_t, 'viridis'),
        (1, 2, err_s, 'u_true $-$ u_student (rel=%.2f)' % rel_s, 'viridis'),
    ]
    for rr, cc, arr, title, cmap in panels:
        ax = axes[rr, cc]
        if arr is None:
            ax.axis('off')
            continue
        im = ax.pcolormesh(Tg, Xg, arr, shading='auto', cmap=cmap)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel('t', fontsize=11)
        ax.set_ylabel('x', fontsize=11)
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(outfile, dpi=110)
    print(f'saved {outfile}: teacher relL2={rel_l2(ref_xt, pred_t):.4f}, '
          f'student relL2={rel_l2(ref_xt, pred_s):.4f} (nt={nt})')


# ---------------- 模型 ----------------
with open(TEACHER_PKL, 'rb') as fh:
    teachers = pickle.load(fh)
teacher_params = teachers[TAG]
fixed_feat = teacher_params[0]
with open(STUDENT_PKL, 'rb') as fh:
    student_params = pickle.load(fh)

# ---------------- 数据 ----------------
d = scipy.io.loadmat(DATA)
u_ref = onp.array(d['u_test'], dtype=onp.float32)           # (900, 101, 101), t in [0,T]
tvals = onp.squeeze(onp.array(d['tspan'])) if 'tspan' in d else onp.linspace(0, TDOM, P)
if tvals.size != P:
    tvals = onp.linspace(0, TDOM, P)
# fea 从训练数据文件读取（同一批测试初值/参数组合）
d0 = scipy.io.loadmat(os.environ.get('FEA_DATA', 'TS_extrap_data_robust.mat'))
fea_test = onp.array(d0['fea_test'], dtype=onp.float32)
fea_scaled = fea_test / onp.array([FEPS_SCALE, FDLT_SCALE], dtype=onp.float32)

r = (COMBO - 1) * 100 + (IC - 1)
EPS_OVR = os.environ.get('EPS_OVR', '')
DLT_OVR = os.environ.get('DLT_OVR', '')
if EPS_OVR and DLT_OVR:      # off-grid 参数
    f = onp.array([float(EPS_OVR) / FEPS_SCALE, float(DLT_OVR) / FDLT_SCALE],
                  dtype=onp.float32)
else:
    f = fea_scaled[r]
u0 = u_ref[r, 0, :]                                         # 初值
x_pts = onp.linspace(0, 1, P)
ref = u_ref[r].T                                            # (x, t)
Tg, Xg = onp.meshgrid(tvals, x_pts)
Y = np.array(onp.hstack([Tg.flatten()[:, None], Xg.flatten()[:, None]]))
F = np.tile(np.array(f), (Y.shape[0], 1))
U = np.tile(np.array(u0), (Y.shape[0], 1))
pred_t = onp.array(predict_teacher(teacher_params, F, U, Y)).reshape(P, P)
pred_s = onp.array(predict_student(fixed_feat, student_params, F, U, Y)).reshape(P, P)

fig, axes = plt.subplots(2, 3, figsize=(16, 11))
plot_one(fig, axes, ref, tvals, pred_t, pred_s, f, u0,
         f't $\\in$ (0, {TDOM:g})', OUT)
plt.close(fig)
