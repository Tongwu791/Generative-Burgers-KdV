#!/bin/bash
cd /tmp/pidon_repro/repro_burgers_kdv
PY=/home/wutong/.conda/envs/myjax/bin/python

$PY aggregate_ablation.py > logs/aggregate_ablation.log 2>&1
VAR=6 $PY eval_offgrid_errsplit.py > logs/errsplit_E1.log 2>&1
VAR=5 $PY eval_offgrid_errsplit.py > logs/errsplit_E2.log 2>&1
$PY plot_errsplit.py > logs/plot_errsplit.log 2>&1

TARGET_V7=$($PY - <<'PY'
import json
print('%.4f' % json.load(open('ablation_summary_all.json'))['grid']['5']['T2']['mean'])
PY
)
TARGET_E2=$($PY - <<'PY'
import json
print('%.4f' % json.load(open('ablation_summary_all.json'))['offgrid']['5']['mean'])
PY
)
TARGET_V7=$TARGET_V7 TARGET_E2=$TARGET_E2 $PY select_representative_ic.py > logs/select_ic.log 2>&1
cat logs/select_ic.log

IC7=$(grep -o 'v7_ic=[0-9]*' logs/select_ic.log | cut -d= -f2)
IC2=$(grep -o 'e2_ic=[0-9]*' logs/select_ic.log | cut -d= -f2)

TEACHER_PKL=teacher_extrap_params.pkl STUDENT_PKL=ablation_var5_C9_T2_5k5k_params.pkl \
  DATA=TS_extrap_T2_refs.mat T=2 COMBO=9 IC=$IC7 OUT=v7_combo9_field.png \
  $PY plot_field_diffusion.py > logs/v7_field.log 2>&1
TEACHER_PKL=teacher_extrap_params.pkl STUDENT_PKL=ablation_var5_offp4_T2_5k5k_params.pkl \
  DATA=TS_offgrid_p4_refs.mat T=2 EPS_OVR=0.025 DLT_OVR=6.5e-4 COMBO=1 IC=$IC2 \
  OUT=E2_offgrid_p4_field.png $PY plot_field_diffusion.py > logs/e2_field.log 2>&1

cp -f *.png figures/
cp -f *.json aggregates/ 2>/dev/null || true
echo POSTPROCESS_DONE
