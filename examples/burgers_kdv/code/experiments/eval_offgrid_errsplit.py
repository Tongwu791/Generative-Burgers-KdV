"""从保存的 off-grid 模型参数重算 err_in (t<=0.5) / err_out (t>0.5) / err_overall ([0,2])。
用法: VAR=6 python eval_offgrid_errsplit_tmp.py   # E1（随机初始化，普通 DON）
      VAR=5 python eval_offgrid_errsplit_tmp.py   # E2（聚类初始化）
"""
import os, json, pickle
import numpy as onp
import scipy.io
import ablation_variants as A
from jax import vmap, jit

np = A.np
VAR = A.VAR
NAME = {6: 'E1 (random init)', 5: 'E2 (cluster init)'}[VAR]
OFFP = {1: (0.015, 2.5e-4), 2: (0.015, 6.5e-4),
        3: (0.025, 2.5e-4), 4: (0.025, 6.5e-4)}
T_END = 2.0
tvals = onp.linspace(0, T_END, A.P)
kcut = int(onp.sum(tvals <= 0.5 + 1e-9))
Yg = A.make_grid(T_END)

branch_apply = A.modified_MLP(A.B_LAYERS, np.tanh)[1]
trunk_apply = A.modified_MLP(A.LAYERS, np.tanh, 33333, 44444)[1]
teachers = pickle.load(open('teacher_extrap_params.pkl', 'rb'))
feat_apply = A.modified_MLP(A.F_LAYERS, np.tanh, 11111, 22222)[1]


def get_forward(eps, dlt):
    """E1: 普通 DON（A.forward）；E2: 聚类模型 + 该点 f 下的冻结 feature 常数。"""
    if A.RANDOM_INIT:
        return A.forward
    fc = feat_apply(teachers['sparse_26'][0],
                    np.array([[eps / A.FEPS_SCALE, dlt / A.FDLT_SCALE]]))[0]

    def fwd(params, u, t, x):
        bp, tp = params
        B = branch_apply(bp, u) * fc
        Tt = trunk_apply(tp, A.trunk_feat(np.atleast_1d(t), np.atleast_1d(x)))
        return np.einsum('ac,bc->ab', B, Tt)
    return fwd


def make_predict(fwd):
    @jit
    def pred(params, U, YY):
        def one(uu):
            return vmap(lambda tt, xx: fwd(params, uu[None, :], tt, xx)[0, 0],
                        (0, 0))(YY[:, 0], YY[:, 1])
        return vmap(one)(U)
    return pred


out = {}
alls, ins, outs = [], [], []
for k, (eps, dlt) in OFFP.items():
    with open('ablation_var%d_offp%d_T2_5k5k_params.pkl' % (VAR, k), 'rb') as fh:
        params = pickle.load(fh)
    predict = make_predict(get_forward(eps, dlt))
    ref = onp.array(scipy.io.loadmat('TS_offgrid_p%d_refs.mat' % k)['u_test'])
    e_in, e_out, e_all = [], [], []
    for i in range(ref.shape[0]):
        U = onp.array(ref[i, 0, :], dtype=onp.float32)
        pred = onp.array(predict(params, np.array(U)[None, :], Yg))[0].reshape(A.P, A.P)
        r = ref[i].T
        e_all.append(onp.linalg.norm(r - pred) / onp.linalg.norm(r))
        e_in.append(onp.linalg.norm(r[:, :kcut] - pred[:, :kcut]) / onp.linalg.norm(r[:, :kcut]))
        e_out.append(onp.linalg.norm(r[:, kcut:] - pred[:, kcut:]) / onp.linalg.norm(r[:, kcut:]))
    out['p%d' % k] = {'eps': eps, 'delta': dlt,
                      'err_in': float(onp.mean(e_in)),
                      'err_out': float(onp.mean(e_out)),
                      'err_overall': float(onp.mean(e_all))}
    alls.append(onp.mean(e_all)); ins.append(onp.mean(e_in)); outs.append(onp.mean(e_out))
    print('%s p%d (eps=%g, delta=%g): err_in=%.4f err_out=%.4f err_overall=%.4f' % (
        NAME, k, eps, dlt, out['p%d' % k]['err_in'], out['p%d' % k]['err_out'],
        out['p%d' % k]['err_overall']), flush=True)

out['mean'] = {'err_in': float(onp.mean(ins)), 'err_out': float(onp.mean(outs)),
               'err_overall': float(onp.mean(alls)),
               'err_in_std': float(onp.std(ins)), 'err_out_std': float(onp.std(outs)),
               'err_overall_std': float(onp.std(alls))}
print('%s MEAN: err_in=%.4f±%.4f err_out=%.4f±%.4f err_overall=%.4f±%.4f' % (
    NAME, out['mean']['err_in'], out['mean']['err_in_std'],
    out['mean']['err_out'], out['mean']['err_out_std'],
    out['mean']['err_overall'], out['mean']['err_overall_std']), flush=True)

with open('offgrid_errsplit_var%d.json' % VAR, 'w') as fh:
    json.dump(out, fh, indent=1)
print('saved offgrid_errsplit_var%d.json' % VAR)
