#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Polynomial-reaction teacher with (alpha, beta) feature input
(data_train_poly.mat / data_test_poly.mat; new experiment dir, no existing
pipeline code touched).

PDE (dataset doc v4): u_t = u_xx - (alpha u^2 + beta u) + sin(x), x in [0,2],
u(0,t)=u(2,t)=1, u0(x)=1+sum w_k sin(nu_k pi x), nu_k in {1,2,4,6}.

Architecture change vs teacher_model.ipynb: the feature net input is the
polynomial parameter vector (alpha, beta) in R^2 instead of the 41-sensor
reaction-term samples. Branch still takes u0 sensors (41), trunk (t,x);
same hard-constraint ansatz with tau=0.01; same training recipe
(Adam 1e-3 exp-decay 0.9/2000, 50k steps, batch 20k, RMSE).

Train: all 9 combos {-1,0,1}^2 x 100 ICs on [0,0.01] (18x41, 900 samples).
Eval (native 273x161 grid on [0,0.02], in/out split at t=0.01):
  part1 (9 seen combos, 50 new ICs each): in-domain sanity + TIME
       extrapolation to [0,0.02];
  part2 (4 far parameter points >=0.5 from the grid, 50 ICs each):
       PARAMETER OOD generalization.

Usage: python experiments/poly_operator/teacher_poly.py --mode train --gpu 0
       python experiments/poly_operator/teacher_poly.py --mode eval  --gpu 0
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
from tqdm import trange

for _i, _a in enumerate(sys.argv):
    if _a == '--gpu' and _i + 1 < len(sys.argv):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', sys.argv[_i + 1])

import jax
import jax.numpy as np
from jax import random, grad, vmap, jit
from jax.example_libraries import optimizers
from torch.utils import data as torch_data

TAU = 0.01
T_STUD = 0.02
L_DOMAIN = 2.0
M_SENSORS = 41
K_TRAIN, P_TRAIN = 18, 41
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PKL = os.path.join(OUT_DIR, 'teacher_poly_params.pkl')


def u_init(x, w):
    return (w[0] * np.sin(np.pi * x) + w[1] * np.sin(2 * np.pi * x)
            + w[2] * np.sin(4 * np.pi * x) + w[3] * np.sin(6 * np.pi * x) + 1.0)


def MLP(layers, activation=np.tanh):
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
        return np.dot(inputs, W) + b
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
    """teacher_model.ipynb architecture, feature input = (alpha, beta)."""

    def __init__(self, width=100):
        self.feature_init, self.feature_apply = MLP([2] + [width] * 7)
        self.branch_init, self.branch_apply = MLP([M_SENSORS] + [width] * 7)
        self.trunk_init, self.trunk_apply = MLP([2] + [width] * 7)
        params = (self.feature_init(random.PRNGKey(1234)),
                  self.branch_init(random.PRNGKey(1243)),
                  self.trunk_init(random.PRNGKey(2134)))
        self.opt_init, self.opt_update, self.get_params = optimizers.adam(
            optimizers.exponential_decay(1e-3, decay_steps=2000, decay_rate=0.9))
        self.opt_state = self.opt_init(params)
        self.itercount = itertools.count()
        self.loss_log = []

    def operator_net(self, params, ab, u, t, x, w):
        feature_params, branch_params, trunk_params = params
        y = np.stack([t, x], axis=-1)
        I = self.feature_apply(feature_params, ab)
        B = self.branch_apply(branch_params, u) * I
        T = self.trunk_apply(trunk_params, y)
        return (1 - t / TAU) * u_init(x, w) + t / TAU + (t / TAU) * (x * (2 - x) / 4) * np.sum(B * T)

    def loss(self, params, batch):
        inputs, outputs = batch
        ab, u, y, w = inputs
        pred = vmap(self.operator_net, in_axes=(None, 0, 0, 0, 0, 0))(params, ab, u, y[:, 0], y[:, 1], w)
        return np.sqrt(np.mean((outputs.flatten() - pred.flatten()) ** 2))

    @partial(jit, static_argnums=(0,))
    def step(self, i, opt_state, batch):
        params = self.get_params(opt_state)
        return self.opt_update(i, grad(self.loss)(params, batch), opt_state)

    def train(self, dataset, nIter):
        it = iter(dataset)
        t0 = time.time()
        for it_num in trange(nIter):
            batch = next(it)
            self.opt_state = self.step(next(self.itercount), self.opt_state, batch)
            if it_num % 100 == 0:
                self.loss_log.append(float(self.loss(self.get_params(self.opt_state), batch)))
        return time.time() - t0


def build_training(mat):
    u = onp.asarray(mat['u'])                       # (900,18,41)
    ab = onp.stack([onp.asarray(mat['alpha'])[:, 0], onp.asarray(mat['beta'])[:, 0]], axis=1)  # (900,2)
    w = onp.asarray(mat['w'])                       # (900,4)
    # IC sanity: u[:,0,:] must equal u_init(x41, w)
    x41 = onp.linspace(0, L_DOMAIN, P_TRAIN)
    ic_err = onp.abs(u[:5, 0, :] - onp.array([u_init(np.array(x41), np.array(wi)) for wi in w[:5]])).max()
    print(f"IC check (first 5 samples): max|diff| = {ic_err:.2e}", flush=True)
    assert ic_err < 1e-4, "initial condition does not match the parametric ansatz"

    t18 = onp.linspace(0, TAU, K_TRAIN)
    TT, XX = onp.meshgrid(t18, x41)
    y_grid = onp.hstack([TT.flatten()[:, None], XX.flatten()[:, None]])
    N, K, P = u.shape
    n_rows = N * K * P
    ab_t = onp.tile(ab[:, None, :], (1, K * P, 1)).reshape(n_rows, 2)
    u0 = onp.tile(u[:, 0:1, :], (1, K, P)).reshape(n_rows, M_SENSORS)
    y_t = onp.tile(y_grid[None, :, :], (N, 1, 1)).reshape(n_rows, 2)
    s_t = u.transpose(0, 2, 1).reshape(n_rows)
    w_t = onp.tile(w[:, None, :], (1, K * P, 1)).reshape(n_rows, 4)
    return (np.array(ab_t), np.array(u0), np.array(y_t), np.array(s_t)[:, None], np.array(w_t))


def evaluate(model, params, u_blk, ab_blk, w_blk, k_split=136):
    """u_blk (N,273,161) on [0,0.02]; per-sample in/out/full error arrays."""
    K, P = u_blk.shape[1], u_blk.shape[2]
    t = np.linspace(0, T_STUD, K)
    x = np.linspace(0, L_DOMAIN, P)
    TT, XX = np.meshgrid(t, x)
    y_test = np.hstack([TT.flatten()[:, None], XX.flatten()[:, None]])
    n = u_blk.shape[0]
    e_full = onp.zeros(n); e_in = onp.zeros(n); e_out = onp.zeros(n)
    for i in range(n):
        u0 = u_blk[i, 0, ::4]
        ab = onp.asarray(ab_blk[i], dtype=onp.float64)
        ab_t = np.array(onp.tile(ab[None, :], (P * K, 1)))
        u_t = np.array(onp.tile(onp.asarray(u0)[None, :], (P * K, 1)))
        w_t = np.array(onp.tile(onp.asarray(w_blk[i]), (P * K, 1)))
        pred = vmap(model.operator_net, in_axes=(None, 0, 0, 0, 0, 0))(
            params, ab_t, u_t, y_test[:, 0], y_test[:, 1], w_t).reshape(P, K)
        ut = onp.asarray(u_blk[i]).T
        e_full[i] = onp.linalg.norm(ut - pred) / onp.linalg.norm(ut)
        e_in[i] = onp.linalg.norm(ut[:, :k_split + 1] - pred[:, :k_split + 1]) / onp.linalg.norm(ut[:, :k_split + 1])
        e_out[i] = onp.linalg.norm(ut[:, k_split + 1:] - pred[:, k_split + 1:]) / onp.linalg.norm(ut[:, k_split + 1:])
    return e_in, e_out, e_full


def agg(e_in, e_out, e_full):
    return dict(in_domain=float(e_in.mean()), extrapolation=float(e_out.mean()), full=float(e_full.mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['train', 'eval'], required=True)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--steps', type=int, default=50000)
    args = ap.parse_args()
    print(f"devices: {jax.devices()}  mode={args.mode}", flush=True)

    if args.mode == 'train':
        mat = scipy.io.loadmat('data_train_poly.mat')
        ab, u, y, s, w = build_training(mat)
        print(f"train rows: {u.shape[0]} (9 combos x 100 ICs x 18x41)", flush=True)
        ds = DataGenerator(ab, u, y, s, w, batch_size=20000, rng_key=random.PRNGKey(6666))
        model = TeacherPoly()
        secs = model.train(ds, args.steps)
        with open(PKL, 'wb') as fh:
            pickle.dump(model.get_params(model.opt_state), fh)
        onp.save(os.path.join(OUT_DIR, 'teacher_poly_loss.npy'), onp.array(model.loss_log))
        print(f"final train RMSE: {model.loss_log[-1]:.6f}  ({secs:.0f}s, {args.steps} steps)", flush=True)
        print(f"saved -> {PKL}", flush=True)
        return

    with open(PKL, 'rb') as fh:
        params = pickle.load(fh)
    model = TeacherPoly()
    te = scipy.io.loadmat('data_test_poly.mat')
    u = onp.asarray(te['u'])                        # (650,273,161)
    alpha = onp.asarray(te['alpha'])[:, 0]
    beta = onp.asarray(te['beta'])[:, 0]
    w = onp.asarray(te['w'])
    part = onp.asarray(te['part'])[:, 0]
    far_pts = onp.asarray(te['far_pts'])
    grid_pts = onp.asarray(te['grid_pts'])
    assert (part[:450] == 1).all() and (part[450:] == 2).all(), "unexpected part ordering"

    results = {}
    print("=== part 1: seen (alpha,beta) combos, new ICs, [0,0.02] ===", flush=True)
    p1_arrays = []
    for j in range(9):
        blk = slice(j * 50, (j + 1) * 50)
        ab_blk = onp.stack([alpha[blk], beta[blk]], axis=1)
        e_in, e_out, e_full = evaluate(model, params, u[blk], ab_blk, w[blk])
        p1_arrays.append((e_in, e_out, e_full))
        a, b = grid_pts[j]
        r = agg(e_in, e_out, e_full)
        results[f'grid_a{a:+g}_b{b:+g}'] = r
        print(f"  (a={a:+g}, b={b:+g}): in={r['in_domain']:.4f} out={r['extrapolation']:.4f} full={r['full']:.4f}", flush=True)
    results['part1_pooled'] = agg(*[onp.concatenate([a[k] for a in p1_arrays]) for k in range(3)])
    print(f"  part1 pooled: {results['part1_pooled']}", flush=True)

    print("=== part 2: far (OOD) parameter points ===", flush=True)
    p2_arrays = []
    for j in range(4):
        blk = slice(450 + j * 50, 450 + (j + 1) * 50)
        ab_blk = onp.stack([alpha[blk], beta[blk]], axis=1)
        e_in, e_out, e_full = evaluate(model, params, u[blk], ab_blk, w[blk])
        p2_arrays.append((e_in, e_out, e_full))
        a, b = far_pts[j]
        dmin = onp.linalg.norm(far_pts[j] - grid_pts, axis=1).min()
        r = agg(e_in, e_out, e_full)
        results[f'far{j+1}_a{a:+.3f}_b{b:+.3f}_d{dmin:.2f}'] = r
        print(f"  (a={a:+.3f}, b={b:+.3f}) dist>={dmin:.2f}: in={r['in_domain']:.4f} out={r['extrapolation']:.4f} full={r['full']:.4f}", flush=True)
    results['part2_pooled'] = agg(*[onp.concatenate([a[k] for a in p2_arrays]) for k in range(3)])
    print(f"  part2 pooled: {results['part2_pooled']}", flush=True)

    with open(os.path.join(OUT_DIR, 'teacher_poly_results.json'), 'w') as fh:
        json.dump(dict(results=results,
                       far_pts=far_pts.tolist(), grid_pts=grid_pts.tolist(),
                       note='feature input = (alpha,beta); train on 9 combos [0,0.01]; '
                            'test native 273x161 on [0,0.02], in/out split at t=0.01'), fh, indent=2)
    print("saved -> teacher_poly_results.json", flush=True)


if __name__ == '__main__':
    main()
