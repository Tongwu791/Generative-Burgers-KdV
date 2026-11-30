"""汇总：完整流程 (VAR=5) 在 physics 域 [0,1]/[0,1.5]/[0,2] 下的九参数均值。"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DOM = ['T0.5', 'seg_0.5_1', 'T1', 'T1.5', 'T2']
LBL = ['[0,0.5]', '[0.5,1]', '[0,1]', '[0,1.5]', '[0,2]']
CFG = [('v5', '_T1_5k5k'), ('v6', '_T15_5k5k'), ('v7', '_T2_5k5k')]

summ = {}
for name, tag in CFG:
    per = {d: [] for d in DOM}
    miss = 0
    for c in range(1, 10):
        f = 'ablation_var5_C%d%s_results.json' % (c, tag)
        if not os.path.exists(f):
            miss += 1; continue
        r = json.load(open(f))
        for d in DOM:
            if d == 'seg_0.5_1':
                per[d].append(r['seg_0.5_1'])
            else:
                per[d].append(r[d]['overall'])
    summ[name] = {d: {'mean': float(np.mean(per[d])), 'std': float(np.std(per[d])),
                      'n': len(per[d])} for d in DOM}
    print('%s (%s, %d/9):' % (name, tag, 9 - miss),
          ' '.join('%s=%.4f±%.4f' % (l, np.mean(per[d]), np.std(per[d])) for d, l in zip(DOM, LBL)))

json.dump(summ, open('physrange_summary.json', 'w'), indent=1)

fig, ax = plt.subplots(figsize=(9, 5.2))
x = np.arange(len(DOM))
for name, lab in [('v5', 'Phys [0,1]'), ('v6', 'Phys [0,1.5]'), ('v7', 'Phys [0,2] (E1)')]:
    ax.plot(x, [summ[name][d]['mean'] for d in DOM], 'o-', lw=1.8, ms=6, label=lab)
    ax.errorbar(x, [summ[name][d]['mean'] for d in DOM],
                yerr=[summ[name][d]['std'] for d in DOM], fmt='none', capsize=3, alpha=0.5)
ax.set_xticks(x); ax.set_xticklabels(LBL)
ax.set_xlabel('test domain'); ax.set_ylabel('relative L2 (mean over 9 params)')
ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig('physrange_ablation.png', dpi=140)
print('saved physrange_ablation.png & physrange_summary.json')
