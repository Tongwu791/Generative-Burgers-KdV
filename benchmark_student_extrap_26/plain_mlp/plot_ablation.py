import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

Ts = [1.0, 1.5, 2.0, 3.0]
teach_mod = [0.0455, 0.1437, 0.2728, 0.5732]
teach_plain = [0.0461, 0.0872, 0.1261, 0.1944]
stud_mod = [0.0317, 0.0487, 0.0635, 0.0909]
stud_plain = [0.0554, 0.0786, 0.0984, 0.1292]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
for ax, y1, y2, title in [(axes[0], teach_mod, teach_plain, 'teacher (sparse 26x26, data-driven)'),
                          (axes[1], stud_mod, stud_plain, 'student (compress + KD warmup + mix)')]:
    ax.plot(Ts, y1, 'o-', lw=1.8, label='modified-MLP (baseline)')
    ax.plot(Ts, y2, 's--', lw=1.8, label='plain MLP')
    for T, a, b in zip(Ts, y1, y2):
        ax.annotate(f'{a:.3f}', (T, a), textcoords='offset points', xytext=(0, 7), fontsize=8, ha='center')
        ax.annotate(f'{b:.3f}', (T, b), textcoords='offset points', xytext=(0, -13), fontsize=8, ha='center')
    ax.set_xlabel('extrapolation domain [0,T]')
    ax.set_ylabel('relative L2 (overall)')
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.suptitle('modified-MLP vs plain MLP (sparse 26x26 benchmark)')
fig.tight_layout()
fig.savefig('ablation_mlp_compare.png', dpi=150)
print('saved ablation_mlp_compare.png')
