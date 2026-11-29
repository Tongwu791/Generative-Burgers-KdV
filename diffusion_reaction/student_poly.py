#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Five-arm student ablation on the polynomial-reaction dataset (follows the
teacher-student pipeline; new file, no existing code touched).

Cases (per dataset doc v4; teacher = teacher_poly, feature input (alpha,beta)):
  grid : (alpha,beta)=(-1,-1)   [block 0 of the 9-combo grid]
         L_data = data_train_poly block (100 ICs, 18x41 on [0,0.01]);
         eval   = data_test_poly part1 block 0 (50 new ICs, 273x161 on [0,0.02])
  far  : (alpha,beta)=far_pts[1] (loaded from the test file, dist~0.58)
         L_data = part2 block 1, FIRST 25 ICs cropped to 18x41 on [0,0.01];
         eval   = same block, LAST 25 ICs, full 273x161 on [0,0.02]

Arms (v2 baseline: tail-none students, unified lr 1e-3, 45,500 trainable
params; A1/A2 standard DON without the feature net, 50k steps; A3-A5
KMeans(100->50) init from teacher_poly + frozen (alpha,beta) feature gate,
5k steps):
  1 random  + data
  2 random  + data + physics     (physics collocation on [0,0.02])
  3 cluster + data + physics
  4 cluster + data + KD          (KD = teacher_poly labels on [0,0.01])
  5 cluster + data + physics + KD
PDE: u_t = u_xx - (alpha u^2 + beta u) + sin(x); residual target sin(x).

Usage: python experiments/poly_operator/student_poly.py --case grid --arm 5 \
          --seed 0 --gpu 0
"""
import argparse
import itertools
import json
import os
import pickle
import sys
import time
from functools import partial

import numpy as onp
import scipy.io
from sklearn.cluster import KMeans
from tqdm import trange

for _i, _a in enumerate(sys.argv):
    if _a == '--gpu' and _i + 1 < len(sys.argv):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', sys.argv[_i + 1])

import jax
import jax.numpy as np
from jax import random, grad, vmap, jit
from jax.example_libraries import optimizers
from jax.flatten_util import ravel_pytree
from torch.utils import data as torch_data

TAU = 0.01
T_STUD = 0.02
L_DOMAIN = 2.0
M_SENSORS = 41
K_TRAIN, P_TRAIN = 18, 41
N_KD = 250
P_RES = 100000
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PKL = os.path.join(OUT_DIR, 'teacher_poly_params.pkl')

STUDENT_BRANCH_LAYERS = [M_SENSORS, 50, 50, 50, 50, 50, 100, 100]
STUDENT_TRUNK_LAYERS = [2, 50, 50, 50, 50, 50, 50, 100]

ARM_PRESETS = {
    # standard five-arm ablation (v1-v5)
    1: dict(init='random',  feature='none',           w_data=10., w_kd=0.,  w_res=0., lr=1e-3, niter=50000),
    2: dict(init='random',  feature='none',           w_data=10., w_kd=0.,  w_res=1., lr=1e-3, niter=50000),
    3: dict(init='cluster', feature='frozen-teacher', w_data=10., w_kd=0.,  w_res=1., lr=1e-3, niter=5000),
    4: dict(init='cluster', feature='frozen-teacher', w_data=10., w_kd=10., w_res=0., lr=1e-3, niter=5000),
    5: dict(init='cluster', feature='frozen-teacher', w_data=10., w_kd=10., w_res=1., lr=1e-3, niter=5000),
    # far-parameter extrapolation suite (E1-E4): NO real solver data at the far
    # point -- supervision is teacher KD labels on [0,0.01] and/or physics on
    # [0,0.02] only; teacher itself was trained on the 9 grid params exclusively
    6: dict(init='cluster', feature='frozen-teacher', w_data=0.,  w_kd=10., w_res=1., lr=1e-3, niter=5000),  # E1 KD+Phys
    7: dict(init='cluster', feature='frozen-teacher', w_data=0.,  w_kd=0.,  w_res=1., lr=1e-3, niter=5000),  # E2 Phys
    8: dict(init='cluster', feature='frozen-teacher', w_data=0.,  w_kd=10., w_res=0., lr=1e-3, niter=5000),  # E3 KD
    9: dict(init='random',  feature='none',           w_data=0.,  w_kd=10., w_res=1., lr=1e-3, niter=5000),  # E4 KD+Phys random
}


def u_init(x, w):
    return (w[0] * np.sin(np.pi * x) + w[1] * np.sin(2 * np.pi * x)
            + w[2] * np.sin(4 * np.pi * x) + w[3] * np.sin(6 * np.pi * x) + 1.0)


def u0_calculator(w, m, L):
    x = np.linspace(0, L, m)
    return (w[0] * np.sin(np.pi * x) + w[1] * np.sin(2 * np.pi * x)
            + w[2] * np.sin(4 * np.pi * x) + w[3] * np.sin(6 * np.pi * x) + 1.0)


def MLP(layers, activation=np.tanh, tail_activation=False):
    def init(rng_key):
        def init_layer(key, d_in, d_out):
            glorot_stddev = 1. / np.sqrt((d_in + d_out) / 2.)
            W = glorot_stddev * random.normal(key, (d_in, d_out))
            b = np.zeros(d_out)
            return W, b
        key, *keys = random.split(rng_key, len(layers))
        return list(map(init_layer, keys, layers[:-1], layers[1:]))
    def apply(params, inputs):
        for W, b in params[:-1]:
            outputs = np.dot(inputs, W) + b
            inputs = activation(outputs)
        W, b = params[-1]
        outputs = np.dot(inputs, W) + b
        if tail_activation:
            outputs = activation(outputs)
        return outputs
    return init, apply


class DataGenerator(torch_data.Dataset):
    def __init__(self, ab, u, y, s, w, batch_size=64, rng_key=random.PRNGKey(6666)):
        self.ab, self.u, self.y, self.s, self.w = ab, u, y, s, w
        self.N = u.shape[0]
        self.batch_size = batch_size
        self.key = rng_key

    def __getitem__(self, index):
        self.key, subkey = random.split(self.key)
        return self.__data_generation(subkey)

    @partial(jit, static_argnums=(0,))
    def __data_generation(self, key):
        idx = random.choice(key, self.N, (self.batch_size,), replace=False)
        return (self.ab[idx, :], self.u[idx, :], self.y[idx, :], self.w[idx, :]), self.s[idx, :]


class TeacherPoly:
    def __init__(self, width=100):
        self.feature_init, self.feature_apply = MLP([2] + [width] * 7)
        self.branch_init, self.branch_apply = MLP([M_SENSORS] + [width] * 7)
        self.trunk_init, self.trunk_apply = MLP([2] + [width] * 7)
        params = (self.feature_init(random.PRNGKey(1234)),
                  self.branch_init(random.PRNGKey(1243)),
                  self.trunk_init(random.PRNGKey(2134)))
        self.opt_init, self.opt_update, self.get_params = optimizers.adam(1e-3)
        self.opt_state = self.opt_init(params)

    def operator_net(self, params, ab, u, t, x, w):
        feature_params, branch_params, trunk_params = params
        y = np.stack([t, x], axis=-1)
        I = self.feature_apply(feature_params, ab)
        B = self.branch_apply(branch_params, u) * I
        T = self.trunk_apply(trunk_params, y)
        return (1 - t / TAU) * u_init(x, w) + t / TAU + (t / TAU) * (x * (2 - x) / 4) * np.sum(B * T)


def compress_layer(params, layer_idx, n_clusters):
    w, b = params[layer_idx]
    w_np = onp.array(w)
    b_np = onp.array(b)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    labels = kmeans.fit_predict(w_np.T)
    new_w = onp.zeros((w_np.shape[0], n_clusters))
    new_b = onp.zeros(n_clusters)
    for c in range(n_clusters):
        mask = (labels == c)
        new_w[:, c] = onp.mean(w_np[:, mask], axis=1)
        new_b[c] = onp.mean(b_np[mask])
    new_params = list(params)
    new_params[layer_idx] = (np.array(new_w), np.array(new_b))
    if layer_idx + 1 < len(params):
        w_next, b_next = params[layer_idx + 1]
        w_next_np = onp.array(w_next)
        new_w_next = onp.zeros((n_clusters, w_next_np.shape[1]))
        for c in range(n_clusters):
            mask = (labels == c)
            new_w_next[c, :] = onp.sum(w_next_np[mask, :], axis=0)
        new_params[layer_idx + 1] = (np.array(new_w_next), b_next)
    return new_params


def kmeans_prune(params, n_clusters):
    branch_params, trunk_params = params
    for i in range(len(STUDENT_BRANCH_LAYERS) - 3):
        branch_params = compress_layer(branch_params, i, n_clusters)
    for i in range(len(STUDENT_TRUNK_LAYERS) - 2):
        trunk_params = compress_layer(trunk_params, i, n_clusters)
    return list(branch_params), list(trunk_params)


class StudentPoly:
    def __init__(self, teacher, alpha, beta, feature_mode, w_data=0., w_kd=0., w_res=0., lr=1e-3):
        self.w_data, self.w_kd, self.w_res = float(w_data), float(w_kd), float(w_res)
        self.teacher = teacher
        self.alpha, self.beta = float(alpha), float(beta)
        self.feature_mode = feature_mode
        self.branch_init, self.branch_apply = MLP(STUDENT_BRANCH_LAYERS)
        self.trunk_init, self.trunk_apply = MLP(STUDENT_TRUNK_LAYERS)
        self.opt_init, self.opt_update, self.get_params = optimizers.adam(
            optimizers.exponential_decay(lr, decay_steps=2000, decay_rate=0.9))
        self.itercount = itertools.count(start=0)
        self.loss_log = {'data': [], 'kd': [], 'res': []}

    def build_params(self, init_mode, seed, teacher_params, n_clusters=50):
        _, t_branch, t_trunk = teacher_params
        if init_mode == 'cluster':
            branch_params, trunk_params = kmeans_prune((t_branch, t_trunk), n_clusters)
        else:
            branch_params = self.branch_init(random.PRNGKey(seed * 1000 + 11))
            trunk_params = self.trunk_init(random.PRNGKey(seed * 1000 + 22))
        if self.feature_mode == 'frozen-teacher':
            self.fixed_params = teacher_params[0]
        self.opt_state = self.opt_init((branch_params, trunk_params))

    def n_trainable(self):
        return int(ravel_pytree(self.get_params(self.opt_state))[0].shape[0])

    def operator_net(self, params, ab, u, t, x, w):
        branch_params, trunk_params = params
        y = np.stack([t, x], axis=-1)
        if self.feature_mode == 'none':
            G = np.sum(self.branch_apply(branch_params, u) * self.trunk_apply(trunk_params, y))
        else:
            I = self.teacher.feature_apply(self.fixed_params, ab)
            G = np.sum(I * self.branch_apply(branch_params, u) * self.trunk_apply(trunk_params, y))
        return (1 - t / TAU) * u_init(x, w) + t / TAU + (t / TAU) * (x * (2 - x) / 4) * G

    def residual_net(self, params, ab, u, t, x, w):
        s = self.operator_net(params, ab, u, t, x, w)
        s_t = grad(self.operator_net, argnums=3)(params, ab, u, t, x, w)
        s_xx = grad(grad(self.operator_net, argnums=4), argnums=4)(params, ab, u, t, x, w)
        return s_t - s_xx + self.alpha * s ** 2 + self.beta * s   # target sin(x)

    def _rmse(self, pred, target):
        return np.sqrt(np.mean((target.flatten() - pred.flatten()) ** 2))

    def loss_data(self, params, batch):
        inputs, outputs = batch
        ab, u, y, w = inputs
        pred = vmap(self.operator_net, in_axes=(None, 0, 0, 0, 0, 0))(params, ab, u, y[:, 0], y[:, 1], w)
        return self._rmse(pred, outputs)

    def loss_res(self, params, batch):
        inputs, outputs = batch
        ab, u, y, w = inputs
        pred = vmap(self.residual_net, (None, 0, 0, 0, 0, 0))(params, ab, u, y[:, 0], y[:, 1], w)
        return self._rmse(pred, outputs)

    def loss_total(self, params, batches):
        loss = 0.0
        if self.w_data > 0:
            loss = loss + self.w_data * self.loss_data(params, batches['data'])
        if self.w_kd > 0:
            loss = loss + self.w_kd * self.loss_data(params, batches['kd'])
        if self.w_res > 0:
            loss = loss + self.w_res * self.loss_res(params, batches['res'])
        return loss

    @partial(jit, static_argnums=(0,))
    def step(self, i, opt_state, batches):
        params = self.get_params(opt_state)
        g = grad(self.loss_total)(params, batches)
        return self.opt_update(i, g, opt_state)

    def train(self, datasets, nIter):
        iters = {k: iter(v) for k, v in datasets.items()}
        t0 = time.time()
        for it in trange(nIter):
            batches = {k: next(iters[k]) for k in datasets}
            self.opt_state = self.step(next(self.itercount), self.opt_state, batches)
            if it % 100 == 0:
                params = self.get_params(self.opt_state)
                if self.w_data > 0:
                    self.loss_log['data'].append(float(self.loss_data(params, batches['data'])))
                if self.w_kd > 0:
                    self.loss_log['kd'].append(float(self.loss_data(params, batches['kd'])))
                if self.w_res > 0:
                    self.loss_log['res'].append(float(self.loss_res(params, batches['res'])))
        return time.time() - t0


def crop_rows(u_crop, w_blk, ab):
    """u_crop (N,18,41) on [0,0.01] -> rows; ab = (alpha,beta) shared."""
    N, K, P = u_crop.shape
    t18 = onp.linspace(0, TAU, K_TRAIN)
    x41 = onp.linspace(0, L_DOMAIN, P_TRAIN)
    TT, XX = onp.meshgrid(t18, x41)
    y_grid = onp.hstack([TT.flatten()[:, None], XX.flatten()[:, None]])
    n_rows = N * K * P
    ab_t = onp.tile(onp.array(ab, dtype=onp.float64)[None, :], (n_rows, 1))
    u0 = onp.tile(u_crop[:, 0:1, :], (1, K, P)).reshape(n_rows, M_SENSORS)
    y_t = onp.tile(y_grid[None, :, :], (N, 1, 1)).reshape(n_rows, 2)
    s_t = u_crop.transpose(0, 2, 1).reshape(n_rows)
    w_t = onp.tile(w_blk[:, None, :], (1, K * P, 1)).reshape(n_rows, 4)
    return (np.array(ab_t), np.array(u0), np.array(y_t), np.array(s_t)[:, None], np.array(w_t))


def crop_dense(u_dense):
    """(N,273,161) on [0,0.02] -> (N,18,41) on [0,0.01] (t idx 8k, x idx 4k)."""
    return u_dense[:, 8 * onp.arange(K_TRAIN)][:, :, ::4]


def build_kd_rows(teacher, t_params, ab):
    keys = random.split(random.PRNGKey(42), N_KD)
    t18 = onp.linspace(0, TAU, K_TRAIN)
    x41 = onp.linspace(0, L_DOMAIN, P_TRAIN)
    TT, XX = onp.meshgrid(t18, x41)
    y_grid = np.hstack([TT.flatten()[:, None], XX.flatten()[:, None]])
    ab_j = np.array(onp.array(ab, dtype=onp.float64))

    def one(key):
        w = 2 * random.uniform(key, (4,)) - 1
        u0 = u_init(x41, w)
        ab_t = np.tile(ab_j, (P_TRAIN * K_TRAIN, 1))
        u_t = np.tile(u0, (P_TRAIN * K_TRAIN, 1))
        w_t = np.tile(w, (P_TRAIN * K_TRAIN, 1))
        s = vmap(teacher.operator_net, in_axes=(None, 0, 0, 0, 0, 0))(
            t_params, ab_t, u_t, y_grid[:, 0], y_grid[:, 1], w_t)
        return ab_t, u_t, y_grid, s, w_t

    out = vmap(one)(keys)
    n_rows = N_KD * K_TRAIN * P_TRAIN
    return tuple(np.array(a).reshape(n_rows, -1) for a in out)


def build_res_rows(ab):
    subkeys = random.split(random.PRNGKey(0), 3)
    t_res = T_STUD * random.uniform(subkeys[0], (P_RES, 1))
    x_res = L_DOMAIN * random.uniform(subkeys[1], (P_RES, 1))
    w = 2 * random.uniform(subkeys[2], (P_RES, 4)) - 1
    u0 = vmap(u0_calculator, in_axes=(0, None, None))(w, M_SENSORS, L_DOMAIN)
    ab_t = np.array(onp.tile(onp.array(ab, dtype=onp.float64)[None, :], (P_RES, 1)))
    y = np.hstack([t_res, x_res])
    s = np.sin(x_res)
    return ab_t, u0, y, s, w


def evaluate(op_net, params, u_blk, w_blk, ab, k_split=136):
    K, P = u_blk.shape[1], u_blk.shape[2]
    t = np.linspace(0, T_STUD, K)
    x = np.linspace(0, L_DOMAIN, P)
    TT, XX = np.meshgrid(t, x)
    y_test = np.hstack([TT.flatten()[:, None], XX.flatten()[:, None]])
    ab_j = onp.array(ab, dtype=onp.float64)
    n = u_blk.shape[0]
    e_full = onp.zeros(n); e_in = onp.zeros(n); e_out = onp.zeros(n)
    for i in range(n):
        u0 = u_blk[i, 0, ::4]
        ab_t = np.array(onp.tile(ab_j[None, :], (P * K, 1)))
        u_t = np.array(onp.tile(onp.asarray(u0)[None, :], (P * K, 1)))
        w_t = np.array(onp.tile(onp.asarray(w_blk[i]), (P * K, 1)))
        pred = vmap(op_net, in_axes=(None, 0, 0, 0, 0, 0))(
            params, ab_t, u_t, y_test[:, 0], y_test[:, 1], w_t).reshape(P, K)
        ut = onp.asarray(u_blk[i]).T
        e_full[i] = onp.linalg.norm(ut - pred) / onp.linalg.norm(ut)
        e_in[i] = onp.linalg.norm(ut[:, :k_split + 1] - pred[:, :k_split + 1]) / onp.linalg.norm(ut[:, :k_split + 1])
        e_out[i] = onp.linalg.norm(ut[:, k_split + 1:] - pred[:, k_split + 1:]) / onp.linalg.norm(ut[:, k_split + 1:])
    return dict(in_domain=float(e_in.mean()), extrapolation=float(e_out.mean()), full=float(e_full.mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case', required=True,
                    help="grid|far (legacy: block 0 / far point 1) | g0..g8 (9 seen combos) "
                         "| f0..f3 (4 far points)")
    ap.add_argument('--arm', type=int, choices=[1, 2, 3, 4, 5, 6, 7, 8, 9], required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--niter', type=int, default=None)
    ap.add_argument('--phase-kd', type=int, default=0,
                    help='if >0 (KD arms only): first run this many steps of PURE KD '
                         'finetuning, then --niter steps of the arm normal training '
                         '(curriculum protocol: 5k + 5k = 10k total)')
    ap.add_argument('--tag', type=str, default='')
    args = ap.parse_args()

    preset = ARM_PRESETS[args.arm]
    lr = args.lr if args.lr is not None else preset['lr']
    niter = args.niter if args.niter is not None else preset['niter']
    feature_mode = preset['feature']
    init_mode = preset['init']
    print(f"devices: {jax.devices()}  case={args.case} arm={args.arm} seed={args.seed} lr={lr}", flush=True)

    teacher = TeacherPoly()
    with open(PKL, 'rb') as fh:
        t_params = pickle.load(fh)

    tr = scipy.io.loadmat('data_train_poly.mat')
    te = scipy.io.loadmat('data_test_poly.mat')
    u_te = onp.asarray(te['u'])
    w_te = onp.asarray(te['w'])
    far_pts = onp.asarray(te['far_pts'])
    grid_pts = onp.asarray(te['grid_pts'])

    if args.case == 'grid':
        grid_k, far_j = 0, None
    elif args.case == 'far':
        grid_k, far_j = None, 1
    elif args.case[0] == 'g' and args.case[1:].isdigit() and 0 <= int(args.case[1:]) <= 8:
        grid_k, far_j = int(args.case[1:]), None
    elif args.case[0] == 'f' and args.case[1:].isdigit() and 0 <= int(args.case[1:]) <= 3:
        grid_k, far_j = None, int(args.case[1:])
    else:
        ap.error("invalid --case (use grid|far|g0..g8|f0..f3)")

    if grid_k is not None:
        alpha, beta = float(grid_pts[grid_k][0]), float(grid_pts[grid_k][1])
        u_tr_blk = onp.asarray(tr['u'])[grid_k * 100:(grid_k + 1) * 100]   # (100,18,41)
        w_tr = onp.asarray(tr['w'])[grid_k * 100:(grid_k + 1) * 100]
        u_eval, w_eval = u_te[grid_k * 50:(grid_k + 1) * 50], w_te[grid_k * 50:(grid_k + 1) * 50]
        data_desc = f'grid#{grid_k} (a={alpha:+g},b={beta:+g}): 100 train ICs; eval 50 new ICs'
    else:
        alpha, beta = (float(far_pts[far_j][0]), float(far_pts[far_j][1]))
        blk = slice(450 + far_j * 50, 450 + (far_j + 1) * 50)
        u_far = u_te[blk]
        w_far = w_te[blk]
        u_tr_blk, w_tr = crop_dense(u_far[:25]), w_far[:25]                 # train on first 25
        u_eval, w_eval = u_far[25:], w_far[25:]                             # eval on last 25
        data_desc = (f'far#{far_j} ({alpha:+.3f},{beta:+.3f}): 25 train ICs (cropped); '
                     f'eval 25 held-out')
    ab = (alpha, beta)
    print(f"case={args.case} {data_desc}", flush=True)

    datasets = {}
    if preset['w_data'] > 0:
        ab_d, u_d, y_d, s_d, w_d = crop_rows(u_tr_blk, w_tr, ab)
        bs = min(20000, u_d.shape[0])            # small far-case dataset (<20k rows)
        datasets['data'] = DataGenerator(ab_d, u_d, y_d, s_d, w_d, bs,
                                         random.PRNGKey(6666 + args.seed))
    if preset['w_kd'] > 0:
        ab_k, u_k, y_k, s_k, w_k = build_kd_rows(teacher, t_params, ab)
        datasets['kd'] = DataGenerator(ab_k, u_k, y_k, s_k, w_k, 20000,
                                       random.PRNGKey(6666 + args.seed))
    if preset['w_res'] > 0:
        ab_r, u_r, y_r, s_r, w_r = build_res_rows(ab)
        datasets['res'] = DataGenerator(ab_r, u_r, y_r, s_r, w_r, 20000,
                                        random.PRNGKey(6666 + args.seed))

    student = StudentPoly(teacher, alpha, beta, feature_mode,
                          w_data=preset['w_data'], w_kd=preset['w_kd'], w_res=preset['w_res'], lr=lr)
    student.build_params(init_mode, args.seed, t_params)
    print(f"arm={args.arm} init={init_mode} feature={feature_mode} params={student.n_trainable()}", flush=True)

    zero_shot = None
    if init_mode == 'cluster':
        zero_shot = evaluate(student.operator_net, student.get_params(student.opt_state), u_eval, w_eval, ab)
        print(f"zero-shot: {zero_shot}", flush=True)

    secs = 0.0
    if args.phase_kd > 0:
        assert preset['w_kd'] > 0, "--phase-kd requires a KD arm"
        print(f"phase 1: {args.phase_kd} steps of pure KD finetuning", flush=True)
        saved = (student.w_data, student.w_res)
        student.w_data, student.w_res = 0.0, 0.0           # pure KD active
        secs += student.train({'kd': datasets['kd']}, args.phase_kd)
        student.w_data, student.w_res = saved              # restore arm weights
        print(f"phase 2: {niter} steps of the arm training ({init_mode}, w={preset['w_data']}/{preset['w_kd']}/{preset['w_res']})", flush=True)
    secs += student.train(datasets, niter)
    final = evaluate(student.operator_net, student.get_params(student.opt_state), u_eval, w_eval, ab)
    print(f"student err (held-out eval): {final}  ({secs:.0f}s)", flush=True)

    # data-less arms never touch far-point solver data -> all 50 ICs are valid eval
    final_all50 = None
    if preset['w_data'] == 0 and (args.case == 'far' or (args.case[0] == 'f' and args.case[1:].isdigit())):
        final_all50 = evaluate(student.operator_net, student.get_params(student.opt_state),
                               u_far, w_far, ab)
        print(f"student err (all 50 far ICs): {final_all50}", flush=True)

    tag = args.tag or f"poly_{args.case}_arm{args.arm}_seed{args.seed}"
    with open(os.path.join(OUT_DIR, f'student_{tag}.json'), 'w') as fh:
        json.dump(dict(case=args.case, alpha=alpha, beta=beta, arm=args.arm, seed=args.seed,
                       init=init_mode, feature=feature_mode, lr=lr, niter=niter,
                       phase_kd=args.phase_kd,
                       w_data=preset['w_data'], w_kd=preset['w_kd'], w_res=preset['w_res'],
                       data_desc=data_desc, n_trainable=student.n_trainable(),
                       train_seconds=secs, zero_shot=zero_shot, student=final,
                       student_all50=final_all50,
                       loss_log={k: v for k, v in student.loss_log.items() if v}), fh, indent=2)
    print(f"saved -> student_{tag}.json", flush=True)


if __name__ == '__main__':
    main()
