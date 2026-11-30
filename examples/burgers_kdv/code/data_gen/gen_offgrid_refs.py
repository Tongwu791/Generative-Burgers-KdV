"""生成 off-grid 参数点的测试参考解（伪谱 + IF-RK4，与 gen_extrap_refs.py 同方案）。

4 个参数点取 9 个网格点在 (eps, delta) 平面上的 4 个单元中心（离网格点最远）:
  (0.015, 2.5e-4), (0.015, 6.5e-4), (0.025, 2.5e-4), (0.025, 6.5e-4)
每个参数点用 Burger.mat 第 1001-1100 行（100 条测试初值），保存 [0,2] 上的 101x101 解。
"""
import numpy as np, time, scipy.io, os
from multiprocessing import Pool

N_GRID = 256
DT = 5e-5
NSAVE = 101
T_END = float(os.environ.get('T_END', '2.0'))
POINTS = [(0.015, 2.5e-4), (0.015, 6.5e-4), (0.025, 2.5e-4), (0.025, 6.5e-4)]

x_inc = np.linspace(0, 1, 101)
x_solve = np.linspace(0, 1, N_GRID, endpoint=False)
kk = 2*np.pi*np.fft.fftfreq(N_GRID, d=1/N_GRID)
Nk = N_GRID//3


def solve_one(args):
    eps, dlt, u0_101 = args
    u0i = np.interp(x_solve, x_inc, u0_101)
    uh = np.fft.fft(u0i)
    L = -eps*kk**2 + 1j*dlt*kk**3
    E = np.exp(L*DT); Eh = np.exp(L*DT/2)
    def nl(v):
        vc = v.copy(); vc[Nk:N_GRID-Nk] = 0
        u = np.fft.ifft(vc).real
        return -0.5j*kk*np.fft.fft(u*u)
    tgrid = np.linspace(0, T_END, NSAVE)
    saves = np.zeros((NSAVE, 101)); saves[0] = u0_101.copy()
    ti = 0.0; nxt = 1
    while ti <= T_END + 1e-10:
        if nxt < NSAVE and ti >= tgrid[nxt] - DT/2:
            saves[nxt] = np.interp(x_inc, x_solve, np.fft.ifft(uh).real)
            nxt += 1
        k1 = nl(uh); k2 = nl(uh + 0.5*DT*k1); k3 = nl(uh + 0.5*DT*k2)
        k4 = nl(E*uh + DT*Eh*k3)
        uh = E*uh + (DT/6)*(E*k1 + 2*Eh*(k2+k3) + k4)
        ti += DT
    if nxt == NSAVE - 1:
        saves[NSAVE-1] = np.interp(x_inc, x_solve, np.fft.ifft(uh).real)
    return saves


if __name__ == '__main__':
    d = scipy.io.loadmat('Burger.mat')
    ics = np.array(d['input'])
    test_ics = ics[1000:1100]
    tspan = np.linspace(0, T_END, NSAVE)[:, None]
    for k, (eps, dlt) in enumerate(POINTS, start=1):
        tasks = [(eps, dlt, test_ics[i]) for i in range(len(test_ics))]
        t0 = time.time()
        with Pool(16) as p:
            res = p.map(solve_one, tasks)
        u_test = np.stack(res).astype(np.float32)
        scipy.io.savemat('TS_offgrid_p%d_refs.mat' % k,
                         {'u_test': u_test, 'tspan': tspan,
                          'T': np.array([[T_END]]),
                          'eps': np.array([[eps]]), 'delta': np.array([[dlt]])})
        print('p%d eps=%g delta=%g: %s in %.0fs' % (k, eps, dlt, u_test.shape, time.time()-t0),
              flush=True)
