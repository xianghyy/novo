#!/usr/bin/env bash
set -euo pipefail
GPU_ID="$1"
ABL_NAME="$2"
EXTRA_FLAG="$3"

SAVE_DIR="/data1/xiahy/InstaNovo/hcfm_fm_study/checkpoints/abl_${ABL_NAME}"
EVAL_DIR="/data1/xiahy/InstaNovo/hcfm_fm_study/results/abl_${ABL_NAME}"
RES_DIR="/data1/xiahy/InstaNovo/hcfm_fm_study/results"
NINE="/data1/xiahy/InstaNovo/InstaNovo-PepPr/data/nine_species/nine_locked_10k.parquet"
HCFM="/data1/xiahy/InstaNovo/hcfm_fm_study/data/hcfm_pept811_test_20k.parquet"
PY="/data1/xiahy/anaconda3/envs/instanovo/bin/python"
EVAL_SCRIPT="/data1/xiahy/InstaNovo/hcfm_fm_study/scripts/eval_sym_dual_spec_v1fix.py"
mkdir -p "${SAVE_DIR}" "${EVAL_DIR}"
cd /data1/xiahy/InstaNovo

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export OMP_NUM_THREADS=4
export WANDB_MODE=offline

echo "[$(date)] === [GPU${GPU_ID}] Train abl_${ABL_NAME} (${EXTRA_FLAG}, n_peaks=200, eff_bs=128) ==="
$PY -u /data1/xiahy/InstaNovo/hcfm_fm_study/scripts/train_sym_dual_spec_v1fix.py \
  --decoder_mode shared \
  --save_dir "${SAVE_DIR}" \
  --n_peaks 200 \
  --training_steps 18000 \
  --warmup_steps 900 \
  --freeze_encoder_steps 900 \
  --encoder_lr_scale 0.15 \
  --batch_size 16 \
  --grad_accum 8 \
  --lr 1e-4 \
  --weight_decay 0.01 \
  --ema_decay 0.999 \
  --ctc_lambda 0.1 \
  --swap_weight 0.0 \
  --val_interval 2000 \
  --val_max_batches 240 \
  --log_interval 100 \
  --num_workers 4 \
  --seed 303 \
  --precision tf32 \
  ${EXTRA_FLAG} \
  2>&1 | tee "${SAVE_DIR}/train.log"

CKPT="${SAVE_DIR}/model_best_ema.ckpt"
echo "[$(date)] === [GPU${GPU_ID}] Eval abl_${ABL_NAME} (BS 10k, HS 10k, HCFM 20k) ==="
$PY -u $EVAL_SCRIPT --mode decode --dataset nine --input_parquet $NINE --species bacillus_subtilis \
  --ckpt $CKPT --batch_size 64 --n_peaks 200 --tag "abl_${ABL_NAME}_bs" --out_parquet "${EVAL_DIR}/bs_preds.parquet"
$PY -u $EVAL_SCRIPT --mode score --score_files "${EVAL_DIR}/bs_preds.parquet" --out_json "${RES_DIR}/abl_${ABL_NAME}_bs_eval.json"

$PY -u $EVAL_SCRIPT --mode decode --dataset nine --input_parquet $NINE --species h_sapiens \
  --ckpt $CKPT --batch_size 64 --n_peaks 200 --tag "abl_${ABL_NAME}_hs" --out_parquet "${EVAL_DIR}/hs_preds.parquet"
$PY -u $EVAL_SCRIPT --mode score --score_files "${EVAL_DIR}/hs_preds.parquet" --out_json "${RES_DIR}/abl_${ABL_NAME}_hs_eval.json"

$PY -u $EVAL_SCRIPT --mode decode --dataset hcfm --input_parquet $HCFM \
  --ckpt $CKPT --start 0 --end 20000 --batch_size 64 --n_peaks 200 --tag "abl_${ABL_NAME}_hcfm" --out_parquet "${EVAL_DIR}/hcfm_preds.parquet"
$PY -u $EVAL_SCRIPT --mode score --score_files "${EVAL_DIR}/hcfm_preds.parquet" --out_json "${RES_DIR}/abl_${ABL_NAME}_hcfm_eval.json"

echo "[$(date)] === [GPU${GPU_ID}] abl_${ABL_NAME} ALL DONE ==="
