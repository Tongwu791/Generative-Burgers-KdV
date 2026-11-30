"""挑选代表性测试初值：使单样本相对 L2 接近对应实验的平均误差。
v7: combo 9 (eps=0.03, delta=9e-4)，目标 ~0.0730（九参数平均）
E2: off-grid p4 (0.025, 6.5e-4)，目标 ~0.0705（E2 平均）
"""
import os
import pickle
import numpy as onp
import scipy.io
import ablation_variants as A
from jax import vmap, jit

np = A.np
branch_apply = A.modified_MLP(A.B_LAYERS, np.tanh)[1]
trunk_apply = A.modified_MLP(A.LAYERS, np.tanh, 33333, 44444)[1]
teachers = pickle.load(open('teacher_extrap_params.pkl', 'rb'))
feat_apply = A.modified_MLP(A.F_LAYERS, np.tanh, 11111, 22222)[1]
Yg = A.make_grid(2.0)


def make_predict(eps, dlt):
    fc = feat_apply(teachers['sparse_26'][0],
                    np.array([[eps / A.FEPS_SCALE, dlt / A.FDLT_SCALE]]))[0]

    def fwd(params, u, t, x):
        bp, tp = params
        B = branch_apply(bp, u) * fc
        Tt = trunk_apply(tp, A.trunk_feat(np.atleast_1d(t), np.atleast_1d(x)))
        return np.einsum('ac,bc->ab', B, Tt)

    @jit
    def pred(params, U, YY):
        def one(uu):
            return vmap(lambda tt, xx: fwd(params, uu[None, :], tt, xx)[0, 0],
                        (0, 0))(YY[:, 0], YY[:, 1])
        return vmap(one)(U)
    return pred


def select(tag, params_file, ref_file, row0, eps, dlt, target):
    with open(params_file, 'rb') as fh:
        params = pickle.load(fh)
    predict = make_predict(eps, dlt)
    ref = onp.array(scipy.io.loadmat(ref_file)['u_test'])[row0:row0 + 100]
    errs = []
    for i in range(ref.shape[0]):
        U = onp.array(ref[i, 0, :], dtype=onp.float32)
        pred = onp.array(predict(params, np.array(U)[None, :], Yg))[0].reshape(A.P, A.P)
        r = ref[i].T
        errs.append(onp.linalg.norm(r - pred) / onp.linalg.norm(r))
    errs = onp.array(errs)
    best = int(onp.argmin(onp.abs(errs - target)))
    print('%s: mean=%.4f target=%.4f -> IC #%d (1-based) err=%.4f' % (
        tag, errs.mean(), target, best + 1, errs[best]))
    return best + 1


TARGET_V7 = float(os.environ.get('TARGET_V7', '0.0512'))
TARGET_E2 = float(os.environ.get('TARGET_E2', '0.0417'))
ic7 = select('v7 combo9 (0.03,9e-4)', 'ablation_var5_C9_T2_5k5k_params.pkl',
             'TS_extrap_T2_refs.mat', 800, 0.03, 9e-4, TARGET_V7)
ic2 = select('E2 offgrid p4 (0.025,6.5e-4)', 'ablation_var5_offp4_T2_5k5k_params.pkl',
             'TS_offgrid_p4_refs.mat', 0, 0.025, 6.5e-4, TARGET_E2)
print('RESULT v7_ic=%d  e2_ic=%d' % (ic7, ic2))
