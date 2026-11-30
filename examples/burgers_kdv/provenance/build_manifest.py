"""汇总每次 run 的 config 为 run_manifest.json。"""
import glob
import json
import os

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
runs = {}
for f in sorted(glob.glob(os.path.join(E, 'results', 'runs', '*', 'config.json'))):
    cfg = json.load(open(f))
    runs[cfg['run_id']] = cfg

out = {
    'n_runs': len(runs),
    'runs': runs,
    'figure_provenance': 'see configs/plots.json',
    'data_checksums': 'see provenance/checksums_data.txt',
}
with open(os.path.join(E, 'provenance', 'run_manifest.json'), 'w') as fh:
    json.dump(out, fh, indent=1, ensure_ascii=False)
print('runs:', len(runs))
