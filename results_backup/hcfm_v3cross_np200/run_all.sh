#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=GPU-801bb49d-96ae-cb81-7708-d976ca54f459,GPU-b6874b00-17df-0430-8643-7c2f6a0ac5f1
export OMP_NUM_THREADS=4
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

PY="/data1/xiahy/anaconda3/envs/instanovo/bin/python"
TORCHRUN="/data1/xiahy/anaconda3/envs/instanovo/bin/torchrun"
SAVE_DIR="/data1/xiahy/InstaNovo/hcfm_fm_study/checkpoints/sym_dual_spec_1dec_v3cross_np200_fp16_full"
EVAL_DIR="/data1/xiahy/InstaNovo/hcfm_fm_study/results/sym1dec_v3cross_np200_fp16_full"
RES_DIR="/data1/xiahy/InstaNovo/hcfm_fm_study/results"
HCFM_TEST="/data1/xiahy/InstaNovo/hcfm_fm_study/data/hcfm_pept811_test_20k.parquet"
NINE="/data1/xiahy/InstaNovo/InstaNovo-PepPr/data/nine_species/nine_locked_10k.parquet"
EVAL_SCRIPT="/data1/xiahy/InstaNovo/hcfm_fm_study/scripts/eval_sym_dual_spec_v3_cross.py"

mkdir -p "${SAVE_DIR}" "${EVAL_DIR}"
cd /data1/xiahy/InstaNovo

echo "[$(date)] === [1/2] HCFM np200 SymDualSpecV3CrossFast (240.17M, 6Lx768 detached NAR concat 9/9, ctc_lambda=0.5, open_dual, FP16+GradScaler, bs=32x2x2=128, 18k steps, seed=303) ==="
$TORCHRUN \
  --standalone \
  --nproc_per_node=2 \
  /data1/xiahy/InstaNovo/hcfm_fm_study/scripts/train_sym_dual_spec_v3_cross_fast.py \
  --decoder_mode shared \
  --save_dir "${SAVE_DIR}" \
  --n_peaks 200 \
  --nar_canvas_layers 6 \
  --nar_dim 768 \
  --nar_n_head 12 \
  --nar_dim_ff 2048 \
  --training_steps 18000 \
  --warmup_steps 900 \
  --freeze_encoder_steps 900 \
  --encoder_lr_scale 0.15 \
  --batch_size 32 \
  --grad_accum 2 \
  --lr 1e-4 \
  --weight_decay 0.01 \
  --ema_decay 0.999 \
  --ctc_lambda 0.5 \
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

echo "[$(date)] === [2/2] POST-TRAIN PARALLEL EVAL (HCFM 20k + ALL 9 species x 10k, beam=5) ==="
CKPT="${SAVE_DIR}/model_best_ema.ckpt"
(
  export CUDA_VISIBLE_DEVICES=GPU-801bb49d-96ae-cb81-7708-d976ca54f459
  $PY -u $EVAL_SCRIPT --mode decode --dataset hcfm --input_parquet $HCFM_TEST \
    --ckpt $CKPT --start 0 --end 10000 --batch_size 64 --n_peaks 200 \
    --branch_mode best_end_per_beam --tag "v3cross_hcfm_s0" --out_parquet "${EVAL_DIR}/hcfm_s0.parquet"
  for SP in bacillus_subtilis saccharomyces_cerevisiae vigna_mungo apis_mellifera methanosarcina_mazei; do
    $PY -u $EVAL_SCRIPT --mode decode --dataset nine --input_parquet $NINE --species "${SP}" \
      --ckpt $CKPT --batch_size 64 --n_peaks 200 --branch_mode best_end_per_beam \
      --tag "v3cross_${SP}" --out_parquet "${EVAL_DIR}/${SP}_preds.parquet"
    $PY -u $EVAL_SCRIPT --mode score --score_files "${EVAL_DIR}/${SP}_preds.parquet" \
      --out_json "${RES_DIR}/hcfm_v3cross_np200_${SP}_eval.json"
  done
  # Quick fair dual vs single-end comparison on BS 10k (c_only, n_only)
  for BM in c_only n_only; do
    $PY -u $EVAL_SCRIPT --mode decode --dataset nine --input_parquet $NINE --species bacillus_subtilis \
      --ckpt $CKPT --batch_size 64 --n_peaks 200 --branch_mode "${BM}" \
      --tag "v3cross_bs_${BM}" --out_parquet "${EVAL_DIR}/bs_${BM}_preds.parquet"
    $PY -u $EVAL_SCRIPT --mode score --score_files "${EVAL_DIR}/bs_${BM}_preds.parquet" \
      --out_json "${RES_DIR}/hcfm_v3cross_np200_bs_${BM}_eval.json"
  done
) > "${EVAL_DIR}/eval_gpu1.log" 2>&1 &
PID0=$!
(
  export CUDA_VISIBLE_DEVICES=GPU-b6874b00-17df-0430-8643-7c2f6a0ac5f1
  $PY -u $EVAL_SCRIPT --mode decode --dataset hcfm --input_parquet $HCFM_TEST \
    --ckpt $CKPT --start 10000 --end 20000 --batch_size 64 --n_peaks 200 \
    --branch_mode best_end_per_beam --tag "v3cross_hcfm_s1" --out_parquet "${EVAL_DIR}/hcfm_s1.parquet"
  for SP in h_sapiens solanum_lycopersicum candidatus_endoloripes mus_musculus; do
    $PY -u $EVAL_SCRIPT --mode decode --dataset nine --input_parquet $NINE --species "${SP}" \
      --ckpt $CKPT --batch_size 64 --n_peaks 200 --branch_mode best_end_per_beam \
      --tag "v3cross_${SP}" --out_parquet "${EVAL_DIR}/${SP}_preds.parquet"
    $PY -u $EVAL_SCRIPT --mode score --score_files "${EVAL_DIR}/${SP}_preds.parquet" \
      --out_json "${RES_DIR}/hcfm_v3cross_np200_${SP}_eval.json"
  done
  # Quick fair dual vs single-end comparison on HS 10k (c_only, n_only)
  for BM in c_only n_only; do
    $PY -u $EVAL_SCRIPT --mode decode --dataset nine --input_parquet $NINE --species h_sapiens \
      --ckpt $CKPT --batch_size 64 --n_peaks 200 --branch_mode "${BM}" \
      --tag "v3cross_hs_${BM}" --out_parquet "${EVAL_DIR}/hs_${BM}_preds.parquet"
    $PY -u $EVAL_SCRIPT --mode score --score_files "${EVAL_DIR}/hs_${BM}_preds.parquet" \
      --out_json "${RES_DIR}/hcfm_v3cross_np200_hs_${BM}_eval.json"
  done
) > "${EVAL_DIR}/eval_gpu2.log" 2>&1 &
PID1=$!
wait $PID0
wait $PID1

$PY -u $EVAL_SCRIPT --mode score \
  --score_files "${EVAL_DIR}/hcfm_s0.parquet" "${EVAL_DIR}/hcfm_s1.parquet" \
  --out_json "${RES_DIR}/hcfm_v3cross_np200_hcfm20k_eval.json"

echo "[$(date)] === ALL V3CROSS HCFM NP200 PIPELINE DONE ==="
