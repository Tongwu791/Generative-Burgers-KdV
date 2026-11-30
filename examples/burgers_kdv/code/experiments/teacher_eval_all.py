"""teacher (sparse_26) 在 9 个网格组合与 4 个 off-grid 参数上的多域误差。"""
import os, pickle, json
import numpy as onp
import scipy.io
import jax.numpy as np
from jax import random, vmap, jit

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

FEPS, FDLT = 0.01, 1e-3
P = 101
LAYERS = [3, 100, 100, 100, 100, 100, 100, 100]
F_LAYERS = [2] + LAYERS[1:]
B_LAYERS = [101] + LAYERS[1:]
COMBOS = [(e, d) for e in [0.01, 0.02, 0.03] for d in [1e-4, 4e-4, 9e-4]]
OFFP = [(1, 0.015, 2.5e-4), (2, 0.015, 6.5e-4), (3, 0.025, 2.5e-4), (4, 0.025, 6.5e-4)]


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
teachers = pickle.load(open('teacher_extrap_params.pkl', 'rb'))
tp = teachers['sparse_26']


def tnet(params, f, u, t, x):
    fp, bp, trp = params
    y = np.stack([t, np.sin(2 * np.pi * x), np.cos(2 * np.pi * x)], axis=-1)
    B = branch_apply(bp, u) * feat_apply(fp, f)
    Tt = trunk_apply(trp, y)
    return np.sum(B * Tt)


@jit
def predict(params, F, U, Y):
    return vmap(tnet, (None, 0, 0, 0, 0))(params, F, U, Y[:, 0], Y[:, 1])


def eval_domains(refs, f):
    out = {}
    for T, u_test in refs:
        tvals = onp.linspace(0, T, P)
        Tg, Xg = onp.meshgrid(tvals, onp.linspace(0, 1, P))
        Y = np.array(onp.hstack([Tg.flatten()[:, None], Xg.flatten()[:, None]]))
        F = np.tile(np.array(f), (Y.shape[0], 1))
        errs = []
        seg = []
        for i in range(u_test.shape[0]):
            U = np.tile(np.array(u_test[i, 0, :]), (Y.shape[0], 1))
            pred = onp.array(predict(tp, F, U, Y)).reshape(P, P)
            ref = u_test[i].T
            errs.append(onp.linalg.norm(ref - pred) / onp.linalg.norm(ref))
            if abs(T - 1.0) < 1e-9:
                k = int(onp.sum(tvals <= 0.5 + 1e-9))
                seg.append(onp.linalg.norm(ref[:, k:] - pred[:, k:]) / onp.linalg.norm(ref[:, k:]))
        out[('T%g' % T)] = float(onp.mean(errs))
        if seg:
            out['seg_0.5_1'] = float(onp.mean(seg))
    return out


res = {'grid': {}, 'offgrid': {}}
for c, (e, d) in enumerate(COMBOS, start=1):
    refs = []
    for T in [0.5, 1.0, 1.5, 2.0]:
        u = onp.array(scipy.io.loadmat('TS_extrap_T%g_refs.mat' % T)['u_test'])
        refs.append((T, u[(c - 1) * 100:c * 100]))
    res['grid'][str(c)] = eval_domains(refs, [e / FEPS, d / FDLT])
    print('grid combo', c, res['grid'][str(c)], flush=True)

for k, e, d in OFFP:
    u = onp.array(scipy.io.loadmat('TS_offgrid_p%d_refs.mat' % k)['u_test'])
    res['offgrid'][str(k)] = eval_domains([(2.0, u)], [e / FEPS, d / FDLT])
    print('offgrid p%d' % k, res['offgrid'][str(k)], flush=True)

json.dump(res, open('teacher_eval_all.json', 'w'), indent=1)
print('saved teacher_eval_all.json')
