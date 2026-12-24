# novo — SymDualSpec-1Dec (`v1fix`)

Gate-free, LoRA-free, single-stage **symmetric bidirectional de novo peptide sequencing** model (`SymDualSpec-1Dec`, ~214.04M params) built on top of the pretrained `InstaNovo-FM` 12L spectrum encoder.

## Architecture Overview

- **Encoder**: 12L `InstaNovo-FM` encoder (`instanovo-fm-v0.1.0.ckpt`, 87.39M params; frozen during warmup, then unfrozen at `0.15x` LR).
- **Physical Spectrum Refiner**: 2L gate-free refiner (`PhysSpectrumRefiner`) with root-relative intensity, `2+` neutral-mass coordinates, and pairwise `Δm/z` attention biases.
- **Global Bidirectional NAR Canvas**: 4L Pre-LN CTC-supervised canvas (`PreLNCompactCTCNARCanvas`, `d=512`, `40` slots, `tgt_mask=None`) providing global bidirectional context `h_nar`.
- **Shared Symmetric 9L Causal Decoder**: Single 9L Pre-LN decoder (`d=768`, `ff=3072`) shared between C→N and N→C streams with `direction_embed`, independent C/N I/O heads, and 2L `LightNARXAttnBlock` cross-attending to `h_nar`.
- **Meeting Coordinator + Physical Kernel**: Compact 384-d `CompactSharedLatentCoordinator` fusing `[C_anchor, N_anchor, Δm, 40×h_nar]` with spectrum memory, plus `ContinuousSpectralKernelHead` (1+/2+ direct & complement fragment scoring).
- **Loss (`v1fix`)**: Canonical hybrid CTC-Attention convex combination `(1 - λ) * (ce_cp + ce_np + ce_cd + ce_nd) + λ * ctc_loss` (`λ = 0.1`), with Bug 1/2/3 fixes (`PROTON_MASS` subtraction, N-term mod exclusion from pseudo-`b1` scoring, `phys_kernel` applied consistently in `score_pure_directions`, fixed `CTCLoss` reduction, frozen `pad_token` & `peak_encoder.freqs`).

## Repository Layout

### Core (`v1fix`)
- `scripts/sym_dual_spec_v1fix_model.py` — `SymDualSpec` model definition
- `scripts/train_sym_dual_spec_v1fix.py` — Single-stage DDP trainer (`TF32` / `BF16`, EMA, warmup freeze→unfreeze)
- `scripts/eval_sym_dual_spec_v1fix.py` — Decoding & bidirectional rescoring evaluation (`HCFM 20k` / Nine-Species)

### Fast Exact-Math Variant (Tier 1)
- `scripts/sym_dual_spec_v1fix_fast_model.py` — Mathematically equivalent speedup (deduplicated meeting `kv_proj`, GPU-vectorized triangle schedule / reverse / EOS, optional `2B` merged C+N decoder pass)
- `scripts/train_sym_dual_spec_v1fix_fast.py` — Fast trainer (`_foreach` EMA, intra-step sorted microbatching, optional fused AdamW)
- `scripts/verify_fast_equiv.py` — CPU numerical equivalence test (`SymDualSpec` vs `SymDualSpecFast`)

### Inference & Supporting Import Closure
- `scripts/dual_stream_knapsack_beam_search.py` — Dual-stream Knapsack beam search decoder (`best_end_per_beam`, `c_only`, `n_only`, `alt`, `joint`)
- `scripts/eval_dual_stream_v5.py`, `scripts/evaluate_all.py` — Metrics & sequence normalization utilities
- `scripts/fm_in12_dual_stream_v2_model.py`, `v3_model.py`, `v5_model.py` — Shared building blocks (`PhysSpectrumRefiner`, `CompactSharedLatentCoordinator`, `LightNARXAttnBlock`, `ContinuousSpectralKernelHead`, `sample_uniform_triangle_schedule`)
- `scripts/fm_in12_esm35m_model.py`, `fm_in12_nar_latent_model.py`, `fm_primenovo_model.py`, `esm2_ptm_bridge.py`, `pepbert_peptide_encoder.py`, `train_fm_in12_dual_stream_v2.py` — Transitive module dependencies
- `scripts/run_single_ablation.sh` — Single-ablation runner script

## External Dependencies

This repository contains **only the `v1fix` code** (no weights, datasets, checkpoints, or logs). Running training/evaluation expects a parent workspace containing:
- `instanovo` (v1.2.0) and `instanovo-fm` (`instanovo-fm/src`)
- Pretrained FM checkpoint: `weight/fm/instanovo-fm-v0.1.0.ckpt`
- Knapsack chart: `knapsack_fm_v0.1.0/`
- Training/validation/test parquet datasets (e.g., HCFM, MassiveKB, Nine-Species)

## Key Commands

```bash
# 2-GPU DDP training (TF32, eff_bs=128)
torchrun --standalone --nproc_per_node=2 scripts/train_sym_dual_spec_v1fix.py \
  --decoder_mode shared \
  --train_glob "/path/to/train-*.parquet" \
  --val_path "/path/to/val.parquet" \
  --save_dir "/path/to/ckpt_dir" \
  --n_peaks 400 \
  --training_steps 18000 \
  --warmup_steps 900 \
  --freeze_encoder_steps 900 \
  --encoder_lr_scale 0.15 \
  --batch_size 16 --grad_accum 4 \
  --lr 1e-4 --ctc_lambda 0.1 --precision tf32

# Evaluation (decode + bidir rescore)
python scripts/eval_sym_dual_spec_v1fix.py \
  --mode decode --dataset nine \
  --input_parquet "/path/to/nine_locked_10k.parquet" \
  --species bacillus_subtilis \
  --ckpt "/path/to/model_best_ema.ckpt" \
  --batch_size 64 --n_peaks 400 \
  --out_parquet "/path/to/bs_preds.parquet"
```

## Notes

- Update `ROOT` paths if placing `scripts/` directly under a different directory depth (scripts assume `Path(__file__).resolve().parents[2]` is the workspace root containing `instanovo/`, `instanovo-fm/`, `weight/`, and `knapsack_fm_v0.1.0/`).
- No credentials, datasets, or model weights are included in this repository.
