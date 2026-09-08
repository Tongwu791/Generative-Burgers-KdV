import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

Ts = [1.0, 1.5, 2.0, 3.0]
fig, ax = plt.subplots(figsize=(8, 5))
for T in Ts:
    tag = 'T1' if T == 1.0 else f'T{T:g}'
    d = np.load(f'curve_{tag}_sparse_26.npz')
    ax.plot(d['steps'] / 1000, d['l2'], marker='o', ms=3, lw=1.5, label=f'[0,{T:g}]')
ax.set_xlabel('mix training steps (x1000)')
ax.set_ylabel('relative L2 (first 100 test samples, combo 0.01/1e-4)')
ax.set_title('student(sparse 26x26) L2 vs training steps (KD warmup 10k + mix 40k)')
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig('student_L2_curves.png', dpi=150)
print('saved student_L2_curves.png')
