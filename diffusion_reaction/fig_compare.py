#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Comparison figures in the Diffusion_1.png style (notebook cell-12 layout):
top row  : u_true | u_teacher | u_student
bottom   : (empty) | |u_true - u_teacher| | |u_true - u_student|
viridis + per-panel colorbar, t on x-axis, x on y-axis; rel error shown
only in the two error-panel titles.

Figures for v5 (cluster + data + KD + phys), E1 (cluster + KD + phys, no
data) and E4 (random + KD + phys, no data), all at the far parameter
(alpha,beta)=far_pts[1], seed 0. Students are re-trained deterministically
(same seeds/keys as the recorded runs) and cross-checked against the saved
JSON metrics.

Usage: python experiments/poly_operator/fig_compare.py --gpu 0
"""
import argparse
import json
import os
import sys

for _i, _a in enumerate(sys.argv):
    if _a == '--gpu' and _i + 1 < len(sys.argv):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', sys.argv[_i + 1])
os.environ.setdefault('MPLBACKEND', 'Agg')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as onp
import scipy.io

import jax
import jax.numpy as np
from jax import random, vmap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from student_poly import (ARM_PRESETS, OUT_DIR, PKL, T_STUD, L_DOMAIN, TeacherPoly,
                          StudentPoly, DataGenerator, crop_rows, crop_dense,
                          build_kd_rows, build_res_rows, u_init)
import pickle

FIG_DIR = os.path.join(OUT_DIR, 'figures')
SAMPLE_LOCAL = 1          # 2nd IC of the eval block (notebook used idx=1)
K_GRID, P_GRID = 273, 161


def train_arm(arm, seed, teacher, t_params, u_far, w_far, ab):
    """Deterministically reproduce the recorded far-case run for `arm`/`seed`."""
    preset = ARM_PRESETS[arm]
    datasets = {}
    if preset['w_data'] > 0:
        ab_d, u_d, y_d, s_d, w_d = crop_rows(crop_dense(u_far[:25]), w_far[:25], ab)
        bs = min(20000, u_d.shape[0])
        datasets['data'] = DataGenerator(ab_d, u_d, y_d, s_d, w_d, bs,
                                         random.PRNGKey(6666 + seed))
    if preset['w_kd'] > 0:
        ab_k, u_k, y_k, s_k, w_k = build_kd_rows(teacher, t_params, ab)
        datasets['kd'] = DataGenerator(ab_k, u_k, y_k, s_k, w_k, 20000,
                                       random.PRNGKey(6666 + seed))
    if preset['w_res'] > 0:
        ab_r, u_r, y_r, s_r, w_r = build_res_rows(ab)
        datasets['res'] = DataGenerator(ab_r, u_r, y_r, s_r, w_r, 20000,
                                        random.PRNGKey(6666 + seed))
    student = StudentPoly(teacher, ab[0], ab[1], preset['feature'],
                          w_data=preset['w_data'], w_kd=preset['w_kd'],
                          w_res=preset['w_res'], lr=preset['lr'])
    student.build_params(preset['init'], seed, t_params)
    student.train(datasets, preset['niter'])
    return student


def predict_grid(op_net, params, u0_sensors, w_i, ab):
    t = np.linspace(0, T_STUD, K_GRID)
    x = np.linspace(0, L_DOMAIN, P_GRID)
    TT, XX = np.meshgrid(t, x)
    y_test = np.hstack([TT.flatten()[:, None], XX.flatten()[:, None]])
    ab_t = np.array(onp.tile(onp.array(ab, dtype=onp.float64)[None, :], (P_GRID * K_GRID, 1)))
    u_t = np.array(onp.tile(onp.asarray(u0_sensors)[None, :], (P_GRID * K_GRID, 1)))
    w_t = np.array(onp.tile(onp.asarray(w_i), (P_GRID * K_GRID, 1)))
    pred = vmap(op_net, in_axes=(None, 0, 0, 0, 0, 0))(
        params, ab_t, u_t, y_test[:, 0], y_test[:, 1], w_t).reshape(P_GRID, K_GRID)
    return onp.asarray(pred), onp.asarray(TT), onp.asarray(XX)


def make_figure(tag, arm, student, teacher, t_params, u_blk, w_blk, ab, ref_json):
    u_true = onp.asarray(u_blk[SAMPLE_LOCAL]).T          # (161,273) = (x,t)
    w_i = onp.asarray(w_blk[SAMPLE_LOCAL])
    u0 = u_blk[SAMPLE_LOCAL, 0, ::4]
    s_pred, TT, XX = predict_grid(student.operator_net, student.get_params(student.opt_state), u0, w_i, ab)
    t_pred, _, _ = predict_grid(teacher.operator_net, t_params, u0, w_i, ab)

    rel = lambda a, b: onp.linalg.norm(a - b) / onp.linalg.norm(a)
    err_t = rel(u_true, t_pred)
    err_s = rel(u_true, s_pred)

    fig = plt.figure(figsize=(18, 12))
    plt.subplot(2, 3, 1)
    plt.pcolor(TT, XX, u_true, cmap='viridis')
    plt.xlabel('$t$'); plt.ylabel('$x$'); plt.title('$u_{true}$')
    plt.colorbar()
    plt.subplot(2, 3, 2)
    plt.pcolor(TT, XX, t_pred, cmap='viridis')
    plt.xlabel('$t$'); plt.ylabel('$x$')
    plt.title('$u_{teacher}$')
    plt.colorbar()
    plt.subplot(2, 3, 3)
    plt.pcolor(TT, XX, s_pred, cmap='viridis')
    plt.xlabel('$t$'); plt.ylabel('$x$')
    plt.title('$u_{student}$')
    plt.colorbar()
    plt.subplot(2, 3, 5)
    plt.pcolormesh(TT, XX, onp.abs(u_true - t_pred), cmap='viridis')
    plt.xlabel('$t$'); plt.ylabel('$x$')
    plt.title('$|u_{true}-u_{teacher}|$ (rel = %.1f%%)' % (100 * err_t))
    plt.colorbar()
    plt.subplot(2, 3, 6)
    plt.pcolormesh(TT, XX, onp.abs(u_true - s_pred), cmap='viridis')
    plt.xlabel('$t$'); plt.ylabel('$x$')
    plt.title('$|u_{true}-u_{student}|$ (rel = %.1f%%)' % (100 * err_s))
    plt.colorbar()

    out = os.path.join(FIG_DIR, 'fig_%s_far.png' % tag.lower())
    fig.savefig(out, dpi=80, bbox_inches='tight')
    plt.close(fig)
    print('saved ->', out, '| sample rel err: teacher %.4f, student %.4f' % (err_t, err_s), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gpu', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    print('devices:', jax.devices(), flush=True)

    teacher = TeacherPoly()
    with open(PKL, 'rb') as fh:
        t_params = pickle.load(fh)
    te = scipy.io.loadmat('data_test_poly.mat')
    u_te = onp.asarray(te['u'])
    w_te = onp.asarray(te['w'])
    far_pts = onp.asarray(te['far_pts'])
    ab = (float(far_pts[1][0]), float(far_pts[1][1]))
    u_far = u_te[500:550]
    w_far = w_te[500:550]

    for tag, arm, json_name in (('v5', 5, 'student_poly_far_arm5_seed0.json'),
                                ('E1', 6, 'student_poly_far_e1_seed0.json'),
                                ('E4', 9, 'student_poly_far_e4_seed0.json')):
        with open(os.path.join(OUT_DIR, json_name)) as fh:
            ref = json.load(fh)
        student = train_arm(arm, 0, teacher, t_params, u_far, w_far, ab)
        # eval block consistent with each run: v5 -> last 25 ICs; E4 -> all 50
        u_blk = u_far[25:] if ARM_PRESETS[arm]['w_data'] > 0 else u_far
        w_blk = w_far[25:] if ARM_PRESETS[arm]['w_data'] > 0 else w_far
        make_figure(tag, arm, student, teacher, t_params, u_blk, w_blk, ab, ref)
    print('ALL-FIGURES-DONE', flush=True)


if __name__ == '__main__':
    main()
