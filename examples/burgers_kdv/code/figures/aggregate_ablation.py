"""汇总：9 组合平均与 off-grid 结果（表格 JSON + 图）。"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DOM = ['T0.5', 'seg_0.5_1', 'T1', 'T1.5', 'T2']
LBL = ['[0,0.5]', '[0.5,1]', '[0,1]', '[0,1.5]', '[0,2]']
VARNAME = {1: 'rand+data', 2: 'rand+data+phys', 3: 'cluster+data+phys',
           4: 'cluster+data+KD', 5: 'cluster+data+phys+KD (full)',
           6: 'rand+data+phys+KD (offgrid only)'}


def budget_tag(var):
    return '5k5k' if var in (4, 5, 6) else '10k'


summary = {'grid': {}, 'offgrid': {}, 'teacher_grid': {}, 'teacher_offgrid': {}}

for var in range(1, 6):
    per = {d: [] for d in DOM}
    ok = 0
    for c in range(1, 10):
        f = 'ablation_var%d_C%d_T2_%s_results.json' % (var, c, budget_tag(var))
        if not os.path.exists(f):
            print('missing', f)
            continue
        r = json.load(open(f))
        ok += 1
        for d in DOM:
            if d in r:
                per[d].append(r[d]['overall'] if isinstance(r[d], dict) else r[d])
            elif d == 'seg_0.5_1' and 'seg_0.5_1' in r:
                per[d].append(r['seg_0.5_1'])
    summary['grid'][str(var)] = {
        d: {'mean': float(np.mean(per[d])), 'std': float(np.std(per[d])), 'n': len(per[d])}
        for d in DOM}
    print('VAR%d (%d/9):' % (var, ok),
          ' '.join('%s=%.4f±%.4f' % (l, np.mean(per[d]), np.std(per[d])) for d, l in zip(DOM, LBL)))

for var in (5, 6):
    vals = []
    per_point = {}
    for k in range(1, 5):
        f = 'ablation_var%d_offp%d_T2_5k5k_results.json' % (var, k)
        if not os.path.exists(f):
            print('missing', f); continue
        r = json.load(open(f))
        per_point[str(k)] = r['T2']['overall']
        vals.append(r['T2']['overall'])
    summary['offgrid'][str(var)] = {
        'per_point': per_point,
        'mean': float(np.mean(vals)), 'std': float(np.std(vals))}
    print('offgrid VAR%d: %s mean=%.4f±%.4f' % (
        var, {k: round(v, 4) for k, v in per_point.items()}, np.mean(vals), np.std(vals)))

te = json.load(open('teacher_eval_all.json'))
for d in DOM:
    vals = [te['grid'][str(c)][d] for c in range(1, 10)]
    summary['teacher_grid'][d] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals))}
print('teacher grid:', {d: round(summary['teacher_grid'][d]['mean'], 4) for d in DOM})
vals = [te['offgrid'][str(k)]['T2'] for k in range(1, 5)]
summary['teacher_offgrid']['T2'] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals)),
                                    'per_point': {str(k): te['offgrid'][str(k)]['T2'] for k in range(1, 5)}}
print('teacher offgrid T2:', round(np.mean(vals), 4))
json.dump(summary, open('ablation_summary_all.json', 'w'), indent=1)

# ---- 图 1：9 组合平均 ----
fig, ax = plt.subplots(figsize=(11, 5.5))
m = np.arange(len(DOM)); w = 0.16
rows = [('teacher', [summary['teacher_grid'][d]['mean'] for d in DOM])] + \
       [('v%d %s' % (v, VARNAME[v]), [summary['grid'][str(v)][d]['mean'] for d in DOM]) for v in range(1, 6)]
for k, (name, vals) in enumerate(rows):
    ax.bar(m + (k - 2.5) * w, vals, w, label=name, edgecolor='k', lw=0.4)
ax.set_xticks(m); ax.set_xticklabels(LBL); ax.set_ylabel('relative L2 (mean over 9 combos)')
ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3, axis='y')
fig.tight_layout(); fig.savefig('grid9_avg.png', dpi=135); plt.close(fig)

# ---- 图 2：off-grid ----
fig, ax = plt.subplots(figsize=(8.5, 5))
x = np.arange(1, 5); w = 0.26
ax.bar(x - w, [summary['offgrid']['6']['per_point'][str(k)] for k in x], w,
       label='E1 (random init, off-grid)', edgecolor='k', lw=0.4)
ax.bar(x, [summary['offgrid']['5']['per_point'][str(k)] for k in x], w,
       label='E2 (cluster init, off-grid)', edgecolor='k', lw=0.4)
ax.bar(x + w, [summary['teacher_offgrid']['T2']['per_point'][str(k)] for k in x], w,
       label='teacher', edgecolor='k', lw=0.4)
ax.set_xticks(x)
ax.set_xticklabels(['p1 (0.015,2.5e-4)', 'p2 (0.015,6.5e-4)', 'p3 (0.025,2.5e-4)', 'p4 (0.025,6.5e-4)'],
                   fontsize=8)
ax.set_ylabel('relative L2 on [0,2]'); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='y')
fig.tight_layout(); fig.savefig('offgrid_results.png', dpi=135); plt.close(fig)
print('saved grid9_avg.png & offgrid_results.png')
