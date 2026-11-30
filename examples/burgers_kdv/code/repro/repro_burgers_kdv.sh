#!/bin/bash
# 完整复现 Burgers-KdV 消融示例：
#   Phase A1: 重新生成 T=0.5/1/1.5/2/3 参考解与 4 个 off-grid 参考解
#   Phase A2: 重新训练 sparse/full teacher
#   Phase B : 71 个消融/外推训练（每 run 保存 config 与日志）
#   Phase C : 汇总 JSON、误差图与代表样本场图
SRC=/tmp/pidon_repro
R=$SRC/repro_burgers_kdv
PY=/home/wutong/.conda/envs/myjax/bin/python

mkdir -p $R/data $R/configs $R/logs $R/runs $R/aggregates $R/figures
cd $R
for f in Burger.mat TS_extrap_data_robust.mat; do ln -sfn $SRC/$f $R/$f; done
cp -f $SRC/ablation_variants.py $SRC/gen_extrap_refs.py $SRC/gen_offgrid_refs.py \
      $SRC/eval_teacher_extrap.py $SRC/aggregate_ablation.py $SRC/aggregate_physrange.py \
      $SRC/eval_offgrid_errsplit.py $SRC/plot_errsplit.py $SRC/plot_field_diffusion.py \
      $SRC/teacher_eval_all.py $SRC/select_representative_ic.py $R/

echo "=== Phase A1: references ==="
T_LIST=0.5,1.0,1.5,2.0,3.0 $PY gen_extrap_refs.py > $R/logs/gen_extrap_refs.log 2>&1
$PY gen_offgrid_refs.py > $R/logs/gen_offgrid_refs.log 2>&1
sha256sum TS_extrap_T*_refs.mat TS_offgrid_p*_refs.mat Burger.mat TS_extrap_data_robust.mat \
  > $R/data/checksums_repro.txt
sha256sum $SRC/TS_extrap_T*_refs.mat $SRC/TS_offgrid_p*_refs.mat $SRC/Burger.mat \
          $SRC/TS_extrap_data_robust.mat > $R/data/checksums_original.txt

echo "=== Phase A2: teachers ==="
$PY eval_teacher_extrap.py > $R/logs/eval_teacher_extrap.log 2>&1

echo "=== Phase B: 71 runs ==="
TASKS=$R/configs/tasks.txt
: > "$TASKS"
mkcfg() {  # id VAR COMBO TS NIT WAR TAG EXTRA_JSON EXTRA_ENV
  local id=$1 VAR=$2 COMBO=$3 TS=$4 NIT=$5 WAR=$6 TAG=$7 EXTRA=$8 EXTRA_ENV=$9
  cat > "$R/configs/$id.json" <<EOF
{"run_id":"$id","script":"ablation_variants.py","env":{"VAR":$VAR,"COMBO":$COMBO,"T_STUD":$TS,"NITER":$NIT,"WARMUP_KD":$WAR,"RULE":"$TAG"$EXTRA}}
EOF
  echo "env XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 VAR=$VAR COMBO=$COMBO T_STUD=$TS RULE=$TAG NITER=$NIT WARMUP_KD=$WAR $EXTRA_ENV $PY ablation_variants.py > $R/logs/$id.log 2>&1" >> "$TASKS"
}

for VAR in 1 2 3 4 5; do
  for C in 1 2 3 4 5 6 7 8 9; do
    if [ "$VAR" -eq 4 ] || [ "$VAR" -eq 5 ]; then
      NIT=5000; WAR=5000; TAG="_C${C}_T2_5k5k"
    else
      NIT=10000; WAR=0; TAG="_C${C}_T2_10k"
    fi
    mkcfg "var${VAR}${TAG}" $VAR $C 2 $NIT $WAR "$TAG" ""
  done
done
for TS in 1 1.5; do
  if [ "$TS" = "1" ]; then S="_T1_5k5k"; else S="_T15_5k5k"; fi
  for C in 1 2 3 4 5 6 7 8 9; do
    TAG="_C${C}${S}"
    mkcfg "var5${TAG}" 5 $C $TS 5000 5000 "$TAG" ""
  done
done
for spec in "1 0.015 2.5e-4" "2 0.015 6.5e-4" "3 0.025 2.5e-4" "4 0.025 6.5e-4"; do
  set -- $spec; K=$1; E=$2; D=$3
  for VAR in 5 6; do
    TAG="_offp${K}_T2_5k5k"
    mkcfg "var${VAR}${TAG}" $VAR 1 2 5000 5000 "$TAG" \
      ",\"EPS_OVR\":$E,\"DLT_OVR\":$D,\"USE_DATA\":0,\"EVAL_TS\":\"2\",\"REF_FILE\":\"TS_offgrid_p${K}_refs.mat\"" \
      "EPS_OVR=$E DLT_OVR=$D USE_DATA=0 EVAL_TS=2 REF_FILE=TS_offgrid_p${K}_refs.mat"
  done
done

echo "total tasks: $(wc -l < "$TASKS")"
i=0; running=0
while read -r cmd; do
  gpu=$((i % 4))
  eval "$(echo "$cmd" | sed "s|^env |env GPU=$gpu |")" &
  running=$((running+1)); i=$((i+1))
  if [ "$running" -ge 12 ]; then wait -n; running=$((running-1)); fi
done < "$TASKS"
wait

echo "=== Phase C: aggregates & figures ==="
$PY teacher_eval_all.py > $R/logs/teacher_eval_all.log 2>&1
$PY aggregate_ablation.py > $R/logs/aggregate_ablation.log 2>&1
$PY aggregate_physrange.py > $R/logs/aggregate_physrange.log 2>&1
VAR=6 $PY eval_offgrid_errsplit.py > $R/logs/errsplit_E1.log 2>&1
VAR=5 $PY eval_offgrid_errsplit.py > $R/logs/errsplit_E2.log 2>&1
$PY plot_errsplit.py > $R/logs/plot_errsplit.log 2>&1

# 代表样本与场图
TARGET_V7=$($PY - <<'PY'
import json
s=json.load(open('ablation_summary_all.json')); print('%.4f'%s['grid']['5']['T2']['mean'])
PY
)
TARGET_E2=$($PY - <<'PY'
import json
s=json.load(open('ablation_summary_all.json')); print('%.4f'%s['offgrid']['5']['mean'])
PY
)
TARGET_V7=$TARGET_V7 TARGET_E2=$TARGET_E2 $PY select_representative_ic.py > $R/logs/select_ic.log 2>&1
ICS=$(grep -o 'RESULT v7_ic=[0-9]*  e2_ic=[0-9]*' $R/logs/select_ic.log)
IC7=$(echo "$ICS" | sed 's/.*v7_ic=\([0-9]*\).*/\1/')
IC2=$(echo "$ICS" | sed 's/.*e2_ic=\([0-9]*\).*/\1/')

TEACHER_PKL=teacher_extrap_params.pkl STUDENT_PKL=ablation_var5_C9_T2_5k5k_params.pkl \
  DATA=TS_extrap_T2_refs.mat T=2 COMBO=9 IC=$IC7 OUT=v7_combo9_field.png \
  $PY plot_field_diffusion.py > $R/logs/v7_field.log 2>&1
TEACHER_PKL=teacher_extrap_params.pkl STUDENT_PKL=ablation_var5_offp4_T2_5k5k_params.pkl \
  DATA=TS_offgrid_p4_refs.mat T=2 EPS_OVR=0.025 DLT_OVR=6.5e-4 COMBO=1 IC=$IC2 \
  OUT=E2_offgrid_p4_field.png $PY plot_field_diffusion.py > $R/logs/e2_field.log 2>&1

# 归档文件
cp -f $R/*.png $R/figures/
cp -f $R/*.json $R/aggregates/ 2>/dev/null || true
cp -f $R/*.npz $R/aggregates/ 2>/dev/null || true
for f in $R/ablation_var*_results.json; do
  id=$(basename "$f" _results.json)
  mkdir -p $R/runs/$id
  cp -f "$f" $R/runs/$id/results.json
  cp -f "$R/${id}.log" $R/runs/$id/log.txt 2>/dev/null || true
  cp -f "$R/${id}_params.pkl" $R/runs/$id/params.pkl 2>/dev/null || true
done
echo ALL_DONE
