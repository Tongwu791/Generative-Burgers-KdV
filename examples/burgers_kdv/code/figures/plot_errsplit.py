"""E1/E2 off-grid 分段误差图：err_in / err_out / err_overall（读 results/ 或当前目录）。"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load(name):
    for p in (name, os.path.join('results', name)):
        if os.path.exists(p):
            return json.load(open(p)), os.path.dirname(p)
    raise FileNotFoundError(name)


e1, outdir = load('offgrid_errsplit_var6.json')
e2, _ = load('offgrid_errsplit_var5.json')
pts = ['p1', 'p2', 'p3', 'p4']
x = np.arange(len(pts)); w = 0.26

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, data, name in [(axes[0], e1, 'E1 (random init)'),
                       (axes[1], e2, 'E2 (cluster init)')]:
    ax.bar(x - w, [data[p]['err_in'] for p in pts], w, label='err_in (t<0.5)')
    ax.bar(x, [data[p]['err_out'] for p in pts], w, label='err_out (t>0.5)')
    ax.bar(x + w, [data[p]['err_overall'] for p in pts], w, label='err_overall')
    ax.set_xticks(x); ax.set_xticklabels(pts)
    ax.set_ylabel('relative L2 on [0,2]'); ax.set_title(name)
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='y')
fig.tight_layout()
fig.savefig(os.path.join(outdir, 'offgrid_err_split.png'), dpi=140)
print('saved', os.path.join(outdir, 'offgrid_err_split.png'))
