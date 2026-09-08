"""生成 teacher 时间外推评估所需的扩展参考解。
与训练数据生成器 (gen_TS_extrap_data.m / Burgers_KdV.m) 同方案：
傅里叶伪谱 + IF-RK4，N_GRID=256, DT=5e-5, 2/3 去混淆，输出 101×101。
对 T in [1.0, 1.5, 2.0, 3.0] 各生成 9 组合 × 100 测试初值 (Burger.mat 第 1001-1100 行)，
保存为 TS_extrap_T{t}_refs.mat，含 u_test (900, 101, 101) 与 tspan (101, 1)。
"""
import numpy as np, time, scipy.io, os
from multiprocessing import Pool

N_GRID = 256
DT = 5e-5
NSAVE = 101
T_LIST = [float(x) for x in os.environ.get('T_LIST', '1.0,1.5,2.0,3.0').split(',')]
x_inc = np.linspace(0, 1, 101)
x_solve = np.linspace(0, 1, N_GRID, endpoint=False)
kk = 2*np.pi*np.fft.fftfreq(N_GRID, d=1/N_GRID)
Nk = N_GRID//3


def solve_one(args):
    eps, dlt, u0_101, T = args
    u0i = np.interp(x_solve, x_inc, u0_101)
    uh = np.fft.fft(u0i)
    L = -eps*kk**2 + 1j*dlt*kk**3
    E = np.exp(L*DT); Eh = np.exp(L*DT/2)
    def nl(v):
        vc = v.copy(); vc[Nk:N_GRID-Nk] = 0
        u = np.fft.ifft(vc).real
        return -0.5j*kk*np.fft.fft(u*u)
    tgrid = np.linspace(0, T, NSAVE)
    saves = np.zeros((NSAVE, 101)); saves[0] = u0_101.copy()
    ti = 0.0; nxt = 1
    while ti <= T + 1e-10:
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
    combos = [(e, dlt) for e in [0.01, 0.02, 0.03] for dlt in [1e-4, 4e-4, 9e-4]]

    for T in T_LIST:
        tasks = [(e, dlt, test_ics[i], T) for e, dlt in combos for i in range(100)]
        t0 = time.time()
        with Pool(16) as p:
            res = p.map(solve_one, tasks)
        u_test = np.stack(res).astype(np.float32)          # (900, t, x)
        tspan = np.linspace(0, T, NSAVE)[:, None]
        scipy.io.savemat(f'TS_extrap_T{T:g}_refs.mat',
                         {'u_test': u_test, 'tspan': tspan, 'T': np.array([[T]])})
        print(f'T={T}: done in {time.time()-t0:.0f}s, u_test {u_test.shape}', flush=True)
