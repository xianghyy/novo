#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=GPU-801bb49d-96ae-cb81-7708-d976ca54f459,GPU-b6874b00-17df-0430-8643-7c2f6a0ac5f1
export OMP_NUM_THREADS=4
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

PY="/data1/xiahy/anaconda3/envs/instanovo/bin/python"
TORCHRUN="/data1/xiahy/anaconda3/envs/instanovo/bin/torchrun"
SAVE_DIR="/data1/xiahy/InstaNovo/hcfm_fm_study/checkpoints/sym_dual_spec_1dec_v2phys_np200_fp16_full"
EVAL_DIR="/data1/xiahy/InstaNovo/hcfm_fm_study/results/sym1dec_v2phys_np200_fp16_full"
RES_DIR="/data1/xiahy/InstaNovo/hcfm_fm_study/results"
HCFM_TEST="/data1/xiahy/InstaNovo/hcfm_fm_study/data/hcfm_pept811_test_20k.parquet"
NINE="/data1/xiahy/InstaNovo/InstaNovo-PepPr/data/nine_species/nine_locked_10k.parquet"
EVAL_SCRIPT="/data1/xiahy/InstaNovo/hcfm_fm_study/scripts/eval_sym_dual_spec_v2_phys.py"
MKB_RESUME_SH="/data1/xiahy/InstaNovo/hcfm_fm_study/checkpoints/sym_dual_spec_1dec_v1fix_mkb_np200_250k/run_resume_fp16_bs64.sh"

mkdir -p "${SAVE_DIR}" "${EVAL_DIR}"
cd /data1/xiahy/InstaNovo

echo "[$(date)] === [1/3] HCFM np200 SymDualSpecV2Phys FULL FP16+GradScaler (matched to hcfm_fp16_full, bs=64x1x2=128, 18k steps, seed=303) ==="
$TORCHRUN \
  --standalone \
  --nproc_per_node=2 \
  /data1/xiahy/InstaNovo/hcfm_fm_study/scripts/train_sym_dual_spec_v2_phys_fast.py \
  --decoder_mode shared \
  --save_dir "${SAVE_DIR}" \
  --n_peaks 200 \
  --training_steps 18000 \
  --warmup_steps 900 \
  --freeze_encoder_steps 900 \
  --encoder_lr_scale 0.15 \
  --batch_size 32 \
  --grad_accum 2 \
  --lr 1e-4 \
  --weight_decay 0.01 \
  --ema_decay 0.999 \
  --ctc_lambda 0.1 \
  --precision fp16 \
  --fused_adamw \
  --no_grad_ckpt \
  --trim_micro_pad \
  --val_interval 1000 \
  --val_max_batches 240 \
  --log_interval 100 \
  --num_workers 6 \
  --seed 303 \
  --save_step_ckpts \
  2>&1 | tee "${SAVE_DIR}/train.log"

echo "[$(date)] === [2/3] POST-TRAIN PARALLEL EVAL (HCFM 20k + ALL 9 species x 10k, beam=5) ==="
CKPT="${SAVE_DIR}/model_best_ema.ckpt"
(
  export CUDA_VISIBLE_DEVICES=GPU-801bb49d-96ae-cb81-7708-d976ca54f459
  $PY -u $EVAL_SCRIPT --mode decode --dataset hcfm --input_parquet $HCFM_TEST \
    --ckpt $CKPT --start 0 --end 10000 --batch_size 64 --n_peaks 200 \
    --tag "v2phys_hcfm_s0" --out_parquet "${EVAL_DIR}/hcfm_s0.parquet"
  for SP in bacillus_subtilis saccharomyces_cerevisiae vigna_mungo apis_mellifera methanosarcina_mazei; do
    $PY -u $EVAL_SCRIPT --mode decode --dataset nine --input_parquet $NINE --species "${SP}" \
      --ckpt $CKPT --batch_size 64 --n_peaks 200 --tag "v2phys_${SP}" \
      --out_parquet "${EVAL_DIR}/${SP}_preds.parquet"
    $PY -u $EVAL_SCRIPT --mode score --score_files "${EVAL_DIR}/${SP}_preds.parquet" \
      --out_json "${RES_DIR}/hcfm_v2phys_np200_${SP}_eval.json"
  done
) > "${EVAL_DIR}/eval_gpu1.log" 2>&1 &
PID0=$!
(
  export CUDA_VISIBLE_DEVICES=GPU-b6874b00-17df-0430-8643-7c2f6a0ac5f1
  $PY -u $EVAL_SCRIPT --mode decode --dataset hcfm --input_parquet $HCFM_TEST \
    --ckpt $CKPT --start 10000 --end 20000 --batch_size 64 --n_peaks 200 \
    --tag "v2phys_hcfm_s1" --out_parquet "${EVAL_DIR}/hcfm_s1.parquet"
  for SP in h_sapiens solanum_lycopersicum candidatus_endoloripes mus_musculus; do
    $PY -u $EVAL_SCRIPT --mode decode --dataset nine --input_parquet $NINE --species "${SP}" \
      --ckpt $CKPT --batch_size 64 --n_peaks 200 --tag "v2phys_${SP}" \
      --out_parquet "${EVAL_DIR}/${SP}_preds.parquet"
    $PY -u $EVAL_SCRIPT --mode score --score_files "${EVAL_DIR}/${SP}_preds.parquet" \
      --out_json "${RES_DIR}/hcfm_v2phys_np200_${SP}_eval.json"
  done
) > "${EVAL_DIR}/eval_gpu2.log" 2>&1 &
PID1=$!
wait $PID0
wait $PID1

$PY -u $EVAL_SCRIPT --mode score \
  --score_files "${EVAL_DIR}/hcfm_s0.parquet" "${EVAL_DIR}/hcfm_s1.parquet" \
  --out_json "${RES_DIR}/hcfm_v2phys_np200_hcfm20k_eval.json"

echo "[$(date)] === [2/3] V2PHYS HCFM NP200 FULL TRAIN + 10-BENCH EVAL DONE ==="

echo "[$(date)] === [3/3] AUTO-RESUMING mkb_np200_250k FROM SAVED step=140000 CHECKPOINT ==="
exec bash "${MKB_RESUME_SH}"
