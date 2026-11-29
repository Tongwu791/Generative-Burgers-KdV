#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E2 comparison figure in the Diffusion_1.png style, with the student error
required to be BELOW 2%.

Configuration (deterministic reproduction of student_poly_S4_E2f2_seed0.json,
the best sub-2% cell of the RESULTS_5K_LR4 mixed protocol):
  E2 = cluster(KMeans 100->50 from teacher_poly) + frozen (alpha,beta) feature
       gate, NO real data, L = 10*L_KD([0,0.01]) + 1*L_phys([0,0.02]),
       5k steps, lr 1e-4, seed 0;
  far point #3 (index f2): (alpha,beta) = (+0.338, +0.440), run-level
  err_full = 0.0118 (eval on all 50 ICs of that point).

Figure layout (no suptitle; rel error only in the two error-panel titles):
  top row  : u_true | u_teacher | u_student
  bottom   : (empty) | |u_true-u_teacher| | |u_true-u_student|
The plotted IC is the MEDIAN-error sample among the 50 ICs (representative,
guaranteed < 2% given the run mean is 1.2%).

Usage: python experiments/poly_operator/fig_e2.py --gpu 0
"""
import argparse
import json
import os
import pickle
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
from student_poly import (OUT_DIR, PKL, T_STUD, L_DOMAIN, TeacherPoly, StudentPoly,
                          DataGenerator, build_kd_rows, build_res_rows)
from fig_compare import predict_grid, FIG_DIR

FAR_IDX = 2          # far point #3 (+0.338, +0.440)
LR, NITER, SEED = 1e-4, 5000, 0
REF_JSON = os.path.join(OUT_DIR, 'student_poly_S4_E2f2_seed0.json')


def train_e2(teacher, t_params, ab):
    datasets = {}
    ab_k, u_k, y_k, s_k, w_k = build_kd_rows(teacher, t_params, ab)
    datasets['kd'] = DataGenerator(ab_k, u_k, y_k, s_k, w_k, 20000,
                                   random.PRNGKey(6666 + SEED))
    ab_r, u_r, y_r, s_r, w_r = build_res_rows(ab)
    datasets['res'] = DataGenerator(ab_r, u_r, y_r, s_r, w_r, 20000,
                                    random.PRNGKey(6666 + SEED))
    student = StudentPoly(teacher, ab[0], ab[1], 'frozen-teacher',
                          w_data=0., w_kd=10., w_res=1., lr=LR)
    student.build_params('cluster', SEED, t_params)
    student.train(datasets, NITER)
    return student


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
    far_pts = onp.asarray(te['far_pts'])
    ab = (float(far_pts[FAR_IDX][0]), float(far_pts[FAR_IDX][1]))
    u_far = onp.asarray(te['u'])[450 + FAR_IDX * 50: 450 + (FAR_IDX + 1) * 50]
    w_far = onp.asarray(te['w'])[450 + FAR_IDX * 50: 450 + (FAR_IDX + 1) * 50]
    print(f'far point (+/-): ({ab[0]:+.3f}, {ab[1]:+.3f}), 50 ICs', flush=True)

    student = train_e2(teacher, t_params, ab)

    # per-sample rel errors over the 50 ICs (teacher + student), pick median sample
    rel_t = onp.zeros(50); rel_s = onp.zeros(50)
    K, P = u_far.shape[1], u_far.shape[2]
    t273 = np.linspace(0, T_STUD, K)
    x161 = np.linspace(0, L_DOMAIN, P)
    TT, XX = np.meshgrid(t273, x161)
    y_test = np.hstack([TT.flatten()[:, None], XX.flatten()[:, None]])
    preds_s = []; preds_t = []
    for i in range(50):
        u0 = u_far[i, 0, ::4]
        s_pred, _, _ = predict_grid(student.operator_net, student.get_params(student.opt_state), u0, w_far[i], ab)
        t_pred, _, _ = predict_grid(teacher.operator_net, t_params, u0, w_far[i], ab)
        preds_s.append(s_pred); preds_t.append(t_pred)
        ut = onp.asarray(u_far[i]).T
        rel_t[i] = onp.linalg.norm(ut - t_pred) / onp.linalg.norm(ut)
        rel_s[i] = onp.linalg.norm(ut - s_pred) / onp.linalg.norm(ut)
    med = int(onp.argsort(rel_s)[25])
    print('run check: mean rel_s = %.4f (JSON ref 0.0118) | median sample #%d rel_s = %.4f, rel_t = %.4f'
          % (rel_s.mean(), med, rel_s[med], rel_t[med]), flush=True)
    assert rel_s.mean() < 0.02 and rel_s[med] < 0.02, 'student error not below 2%'

    with open(REF_JSON) as fh:
        ref = json.load(fh)
    print('ref json full err:', ref['student_all50']['full'], '(reproduced: %.4f)' % rel_s.mean(), flush=True)

    u_true = onp.asarray(u_far[med]).T
    fig = plt.figure(figsize=(18, 12))
    plt.subplot(2, 3, 1)
    plt.pcolor(TT, XX, u_true, cmap='viridis')
    plt.xlabel('$t$'); plt.ylabel('$x$'); plt.title('$u_{true}$')
    plt.colorbar()
    plt.subplot(2, 3, 2)
    plt.pcolor(TT, XX, preds_t[med], cmap='viridis')
    plt.xlabel('$t$'); plt.ylabel('$x$'); plt.title('$u_{teacher}$')
    plt.colorbar()
    plt.subplot(2, 3, 3)
    plt.pcolor(TT, XX, preds_s[med], cmap='viridis')
    plt.xlabel('$t$'); plt.ylabel('$x$'); plt.title('$u_{student}$')
    plt.colorbar()
    plt.subplot(2, 3, 5)
    plt.pcolormesh(TT, XX, onp.abs(u_true - preds_t[med]), cmap='viridis')
    plt.xlabel('$t$'); plt.ylabel('$x$')
    plt.title('$|u_{true}-u_{teacher}|$ (rel = %.1f%%)' % (100 * rel_t[med]))
    plt.colorbar()
    plt.subplot(2, 3, 6)
    plt.pcolormesh(TT, XX, onp.abs(u_true - preds_s[med]), cmap='viridis')
    plt.xlabel('$t$'); plt.ylabel('$x$')
    plt.title('$|u_{true}-u_{student}|$ (rel = %.1f%%)' % (100 * rel_s[med]))
    plt.colorbar()

    out = os.path.join(FIG_DIR, 'fig_e2_far3_5klr4.png')
    fig.savefig(out, dpi=80, bbox_inches='tight')
    plt.close(fig)
    print('saved ->', out, flush=True)


if __name__ == '__main__':
    main()
