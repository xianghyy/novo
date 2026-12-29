"""Exact-Math Accelerated Trainer for SymDualSpec-1Dec v1fix.

Strictly preserves model architecture, TF32/FP32 precision boundaries, RandomSampler i.i.d.
cross-step distribution, effective batch size, LR schedule, CTC lambda, and checkpoint format
(100% compatible with train_sym_dual_spec_v1fix.py and eval_sym_dual_spec_v1fix.py).

Lossless speedups:
  1. Uses SymDualSpecFast (16x KV-redundant elimination in meeting, GPU-vectorized triangle
     sampling/reverse/EOS, merged 2B shared 9L decoder pass, optional --no_grad_ckpt).
  2. Vectorized foreach ModelEMA.update() skipping frozen parameters (0 per-param Python loop).
  3. Eliminates ~350 per-step .pow(2).sum().item() host syncs & redundant L2 norm passes;
     computes split gn_e/gn_d via torch._foreach_norm ONLY on log_interval steps.
  4. Optional --intra_step_sort: keeps RandomSampler untouched, sorts ONLY the grad_accum*bs
     samples within a single optimizer step by real peak count, trims each microbatch to its
     actual max_Lp and max_L, and weights each microbatch loss by EXACT global valid-token sums
     (zero cross-step bucket correlation, zero length-bias!).
  5. Optional --fused_adamw (pure CUDA kernel fusion, mathematically identical).
  6. Optional --trim_micro_pad (trim each microbatch to its actual max_Lp/max_L even without sorting).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import wandb
from datasets import load_dataset
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "instanovo-fm" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from instanovo.utils.residues import ResidueSet
from instanovo_fm.downstream.de_novo_sequencing.data import DownstreamDeNovoDataProcessor
from sym_dual_spec_v3_fast_model import SymDualSpecV3Fast
from train_fm_in12_dual_stream_v2 import build_collate_fn
from train_sym_dual_spec_v1fix import get_cosine_lr_mult


@torch.no_grad()
def evaluate_validation_amp(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: int = 120,
    amp_dtype: Optional[torch.dtype] = None,
    eval_mode: str = "val",
) -> Dict[str, Any]:
    """Dtype-safe validation loop (supports TF32/FP32, FP16, and BF16)."""
    was_training = model.training
    model.eval()
    ce_cp = ce_np = ce_cd = ce_nd = ctc_sum = 0.0
    ok_cp = ok_np = ok_cd = ok_nd = tot_p = tot_d = n_batches = 0

    for batch in val_loader:
        if batch is None:
            continue
        if n_batches >= max_batches:
            break
        sp = batch["spectra"].to(device, non_blocking=True)
        pr = batch["precursors"].to(device, non_blocking=True)
        sm = batch["spectra_mask"].to(device, non_blocking=True)
        pep = batch["peptides"].to(device, non_blocking=True)
        tl = batch["target_lengths"].to(device, non_blocking=True)

        val_amp = (
            torch.amp.autocast("cuda", dtype=amp_dtype)
            if (amp_dtype is not None and device.type == "cuda")
            else torch.amp.autocast("cuda", enabled=False)
        )
        with val_amp:
            out = model(sp, pr, sm, pep, tl, eval_mode=eval_mode)
        with torch.amp.autocast("cuda", enabled=False):
            ctc_val = model.compute_ctc_loss(out["nar_ctc_logits"], out["peptides_fwd"], tl)

        ctc_sum += float(ctc_val.item())
        lcp, lnp = out["logits_c_pure"].float(), out["logits_n_pure"].float()
        lcd, lnd = out["logits_c_dual"].float(), out["logits_n_dual"].float()
        tcp, tnp = out["targets_c_pure"], out["targets_n_pure"]
        tcd, tnd = out["targets_c_dual"], out["targets_n_dual"]

        vp = tcp != 0
        vpn = tnp != 0
        vd = tcd != 0
        ce_cp += float(F.cross_entropy(lcp[vp], tcp[vp]).item())
        ce_np += float(F.cross_entropy(lnp[vpn], tnp[vpn]).item())
        ce_cd += float(F.cross_entropy(lcd[vd], tcd[vd]).item())
        ce_nd += float(F.cross_entropy(lnd[vd], tnd[vd]).item())
        ok_cp += int((lcp[vp].argmax(-1) == tcp[vp]).sum().item())
        ok_np += int((lnp[vpn].argmax(-1) == tnp[vpn]).sum().item())
        ok_cd += int((lcd[vd].argmax(-1) == tcd[vd]).sum().item())
        ok_nd += int((lnd[vd].argmax(-1) == tnd[vd]).sum().item())
        tot_p += int(vp.sum().item())
        tot_d += int(vd.sum().item())
        n_batches += 1

    if was_training:
        model.train()
    nb = max(1, n_batches)
    tp = max(1, tot_p)
    td = max(1, tot_d)
    ce_cd_m = ce_cd / nb
    ce_nd_m = ce_nd / nb
    return {
        "val_loss": 0.5 * (ce_cd_m + ce_nd_m),
        "val_ce_c_pure": ce_cp / nb,
        "val_ce_n_pure": ce_np / nb,
        "val_ce_c_dual": ce_cd_m,
        "val_ce_n_dual": ce_nd_m,
        "val_ctc": ctc_sum / nb,
        "val_tok_c_pure": ok_cp / tp,
        "val_tok_n_pure": ok_np / tp,
        "val_tok_c_dual": ok_cd / td,
        "val_tok_n_dual": ok_nd / td,
        "val_n_batches": n_batches,
    }


class FastModelEMA:
    """Vectorized FP32 EMA using torch._foreach_* and skipping frozen params."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            k: p.detach().float().clone()
            for k, p in model.named_parameters()
            if p.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        shadows, params = [], []
        for k, p in model.named_parameters():
            if p.requires_grad and k in self.shadow:
                shadows.append(self.shadow[k])
                params.append(p.detach())
        if not shadows:
            return
        # Exact same FP32 update as original: shadow = d * shadow + (1-d) * p.float()
        torch._foreach_mul_(shadows, d)
        if all(p.dtype == torch.float32 for p in params):
            torch._foreach_add_(shadows, params, alpha=1.0 - d)
        else:
            torch._foreach_add_(shadows, [p.float() for p in params], alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: torch.nn.Module) -> Dict[str, torch.Tensor]:
        backup: Dict[str, torch.Tensor] = {}
        for k, p in model.named_parameters():
            if k in self.shadow:
                backup[k] = p.detach().clone()
                p.copy_(self.shadow[k].to(dtype=p.dtype, device=p.device))
        return backup

    @torch.no_grad()
    def restore(self, model: torch.nn.Module, backup: Dict[str, torch.Tensor]) -> None:
        for k, p in model.named_parameters():
            if k in backup:
                p.copy_(backup[k])


def _trim_batch_tensors(
    sp: torch.Tensor, pr: torch.Tensor, sm: torch.Tensor, pep: torch.Tensor, tl: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact lossless trim of trailing padding to actual batch max peaks & max peptide len."""
    real_p = (~sm.bool()).sum(dim=1)
    max_p = max(1, int(real_p.max().item()))
    if max_p < sp.shape[1]:
        sp = sp[:, :max_p, :].contiguous()
        sm = sm[:, :max_p].contiguous()
    max_l = max(1, int(tl.max().item()))
    if max_l < pep.shape[1]:
        pep = pep[:, :max_l].contiguous()
    return sp, pr, sm, pep, tl


def _pad_and_cat_dim1(tensors: List[torch.Tensor], pad_value: Any) -> torch.Tensor:
    max_len = max(t.shape[1] for t in tensors)
    padded = []
    for t in tensors:
        diff = max_len - t.shape[1]
        if diff > 0:
            if t.ndim == 3:
                t = F.pad(t, (0, 0, 0, diff), value=pad_value)
            else:
                t = F.pad(t, (0, diff), value=pad_value)
        padded.append(t)
    return torch.cat(padded, dim=0)


def _split_intra_step_sorted(
    step_batches: List[Dict[str, torch.Tensor]], micro_bs: int
) -> List[Dict[str, torch.Tensor]]:
    """Sort ONLY the current optimizer step's i.i.d. samples by real peak count, then trim each microbatch."""
    sp = _pad_and_cat_dim1([b["spectra"] for b in step_batches], pad_value=0.0)
    pr = torch.cat([b["precursors"] for b in step_batches], dim=0)
    sm = _pad_and_cat_dim1([b["spectra_mask"] for b in step_batches], pad_value=True)
    pep = _pad_and_cat_dim1([b["peptides"] for b in step_batches], pad_value=0)
    tl = torch.cat([b["target_lengths"] for b in step_batches], dim=0)

    real_p = (~sm.bool()).sum(dim=1)
    order = torch.argsort(real_p, stable=True)
    sp, pr, sm, pep, tl = sp[order], pr[order], sm[order], pep[order], tl[order]

    total = sp.shape[0]
    out: List[Dict[str, torch.Tensor]] = []
    for s in range(0, total, micro_bs):
        e = min(total, s + micro_bs)
        sp_m, pr_m, sm_m, pep_m, tl_m = _trim_batch_tensors(sp[s:e], pr[s:e], sm[s:e], pep[s:e], tl[s:e])
        out.append({
            "spectra": sp_m,
            "precursors": pr_m,
            "spectra_mask": sm_m,
            "peptides": pep_m,
            "target_lengths": tl_m,
        })
    return out


def _compute_step_token_counts(
    micros: List[Dict[str, torch.Tensor]], max_nar_len: int
) -> Tuple[float, float, float]:
    """Compute exact step-level valid pure token count, dual token count (max 16), and CTC sample count."""
    tot_vp = 0.0
    tot_vd = 0.0
    tot_ctc = 0.0
    for m in micros:
        tl = m["target_lengths"].long()
        tot_vp += float((tl + 1).sum().item())
        L_max = int(m["peptides"].shape[1])
        T_eff = min(L_max + 1, 16)
        tot_vd += float((tl > 0).sum().item() * T_eff)
        tot_ctc += float(((tl > 0) & (tl <= max_nar_len)).sum().item())
    return max(1.0, tot_vp), max(1.0, tot_vd), max(1.0, tot_ctc)


def _split_grad_norms_foreach(model: torch.nn.Module) -> Tuple[float, float]:
    """Fast GPU foreach split L2 grad norms (called ONLY on log_interval steps)."""
    eg, dg = [], []
    for name, p in model.named_parameters():
        if p.grad is not None:
            (eg if name.startswith("spec_encoder.") else dg).append(p.grad.detach())
    gn_e = float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(eg, 2.0))).item()) if eg else 0.0
    gn_d = float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(dg, 2.0))).item()) if dg else 0.0
    return gn_e, gn_d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoder_mode", choices=["shared", "dual"], required=True)
    ap.add_argument("--train_glob", default=str(ROOT / "data/test/hcfm_human_peptide811/train-*.parquet"))
    ap.add_argument("--val_path", default=str(ROOT / "data/test/hcfm_human_peptide811/val-00000.parquet"))
    ap.add_argument("--fm_ckpt", default=str(ROOT / "weight/fm/instanovo-fm-v0.1.0.ckpt"))
    ap.add_argument("--resume_ckpt", default=None)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--training_steps", type=int, default=24000)
    ap.add_argument("--warmup_steps", type=int, default=1200)
    ap.add_argument("--freeze_encoder_steps", type=int, default=1200)
    ap.add_argument("--freeze_encoder", action="store_true")
    ap.add_argument("--encoder_lr_scale", type=float, default=0.1)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--ctc_lambda", type=float, default=0.1)
    ap.add_argument("--n_peaks", type=int, default=400)
    ap.add_argument("--val_interval", type=int, default=2000)
    ap.add_argument("--val_max_batches", type=int, default=120)
    ap.add_argument("--log_interval", type=int, default=100)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--precision", choices=["tf32", "bf16", "fp16"], default="tf32")
    ap.add_argument("--encoder_fp32", action="store_true", help="Force spec_encoder._encoder to FP32/TF32 even under --precision fp16/bf16 (default: encoder uses AMP matching InstaNovo-FM)")
    ap.add_argument("--no_nar", action="store_true")
    ap.add_argument("--no_phys_refiner", action="store_true")
    ap.add_argument("--no_coord", action="store_true")
    ap.add_argument("--no_phys_kernel", action="store_true")
    ap.add_argument("--n_nar_layers", type=int, default=6)
    ap.add_argument("--nar_canvas_layers", type=int, default=6)
    ap.add_argument("--nar_dim", type=int, default=768)
    ap.add_argument("--nar_n_head", type=int, default=12)
    ap.add_argument("--nar_dim_ff", type=int, default=2048)
    ap.add_argument("--no_detach_nar", action="store_true")
    ap.add_argument("--full_dual_schedule", action="store_true")
    # Exact-math acceleration switches (all mathematically equivalent)
    ap.add_argument("--no_grad_ckpt", action="store_true", help="Disable redundant checkpointing (saves ~4% FLOPs, uses more VRAM)")
    ap.add_argument("--no_merge_cn", action="store_true", help="Disable 2B merged C+N shared decoder pass")
    ap.add_argument("--intra_step_sort", action="store_true", help="Sort ONLY within each optimizer step by n_peaks + trim + unbiased token-sum loss")
    ap.add_argument("--trim_micro_pad", action="store_true", help="Trim trailing pad per microbatch without sorting")
    ap.add_argument("--fused_adamw", action="store_true", help="Use torch.optim.AdamW(fused=True)")
    ap.add_argument("--smoke_steps", type=int, default=0)
    ap.add_argument("--save_step_ckpts", action="store_true")
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    save_dir = Path(args.save_dir)
    if is_main:
        save_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    fm_meta = torch.load(args.fm_ckpt, map_location="cpu", weights_only=False)
    residue_set = ResidueSet(residue_masses=fm_meta["residues"], residue_remapping={"I": "L"})

    if args.precision == "tf32":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        amp_dtype: Optional[torch.dtype] = None
        encoder_amp = False
    elif args.precision == "fp16":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        amp_dtype = torch.float16
        encoder_amp = not args.encoder_fp32
    else:
        amp_dtype = torch.bfloat16
        encoder_amp = not args.encoder_fp32
    use_fp16_scaler = (args.precision == "fp16") and torch.cuda.is_available()

    raw_model = SymDualSpecV3Fast(
        residue_set=residue_set,
        fm_ckpt=args.fm_ckpt,
        decoder_mode=args.decoder_mode,
        n_nar_layers=args.n_nar_layers,
        nar_canvas_layers=args.nar_canvas_layers,
        nar_dim=args.nar_dim,
        nar_n_head=args.nar_n_head,
        nar_dim_ff=args.nar_dim_ff,
        detach_nar_to_ar=(not args.no_detach_nar),
        open_dual_only=(not args.full_dual_schedule),
        use_bf16=(amp_dtype == torch.bfloat16),
        amp_dtype=amp_dtype,
        encoder_amp=encoder_amp,
        ctc_lambda=args.ctc_lambda,
        use_nar=(not args.no_nar),
        use_phys_refiner=(not args.no_phys_refiner),
        use_coord=(not args.no_coord),
        use_phys_kernel=(not args.no_phys_kernel),
        use_grad_ckpt=(not args.no_grad_ckpt),
        merge_cn_decoder=(not args.no_merge_cn),
    ).to(device)

    processor = DownstreamDeNovoDataProcessor(
        residue_set=residue_set,
        n_peaks=args.n_peaks,
        min_mz=50.0,
        max_mz=2500.0,
        min_intensity=1e-6,
        remove_precursor_tol=2.0,
        use_spectrum_utils=False,
        normalize_mz=True,
        peak_ordering="sorted",
        annotated=True,
        return_str=False,
        reverse_peptide=True,
        add_eos=False,
    )

    if is_main:
        total_p = sum(p.numel() for p in raw_model.parameters()) / 1e6
        enc_p = sum(p.numel() for p in raw_model.spec_encoder.parameters()) / 1e6
        dec_p = total_p - enc_p
        n_gates = sum(1 for n, _ in raw_model.named_parameters() if "gate" in n.lower())
        assert n_gates == 0, f"Found gate params: {n_gates}"
        if args.smoke_steps == 0:
            wandb.init(
                project="hcfm_fm_study",
                name=f"sym_dual_spec_v3_fast_{args.decoder_mode}_{save_dir.name}",
                config=vars(args),
                mode=os.environ.get("WANDB_MODE", "offline"),
            )
        print(
            f"SymDualSpecV3Fast[{args.decoder_mode}] nar={args.nar_canvas_layers}Lx{args.nar_dim} xattn={args.n_nar_layers} detach={not args.no_detach_nar} open_dual={not args.full_dual_schedule} ready (world_size={world_size}, bs={args.batch_size}x{args.grad_accum}, "
            f"eff_bs={args.batch_size*args.grad_accum*world_size}, precision={args.precision}, enc_amp={encoder_amp}, "
            f"grad_ckpt={not args.no_grad_ckpt}, merge_cn={raw_model.merge_cn_decoder}, "
            f"intra_sort={args.intra_step_sort}, fused={args.fused_adamw}, "
            f"freeze_enc={args.freeze_encoder}, freeze_enc_steps={args.freeze_encoder_steps}): "
            f"{total_p:.2f}M total ({enc_p:.2f}M enc + {dec_p:.2f}M rest)",
            flush=True,
        )

    train_files = sorted(glob.glob(args.train_glob))
    train_ds = load_dataset("parquet", data_files=train_files, split="train")
    val_ds = load_dataset("parquet", data_files=args.val_path, split="train")
    collate_fn = build_collate_fn(processor, max_pep_len=40)

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
        if is_ddp
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        drop_last=True,
        pin_memory=True,
        prefetch_factor=4 if args.num_workers > 0 else None,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(args.batch_size, 64),
        shuffle=False,
        num_workers=min(args.num_workers, 4),
        collate_fn=collate_fn,
        pin_memory=True,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=(args.num_workers > 0),
    )

    main_decay, main_nodecay, enc_decay, enc_nodecay = [], [], [], []
    for name, p in raw_model.named_parameters():
        is_enc = name.startswith("spec_encoder.")
        no_wd = (p.ndim <= 1) or name.endswith(".bias") or ("norm" in name.lower()) or ("log_sigma" in name) or ("w_c" in name) or ("w_n" in name)
        if is_enc:
            if name in ("spec_encoder.pad_token", "spec_encoder.peak_encoder.freqs"):
                continue
            (enc_nodecay if no_wd else enc_decay).append(p)
        else:
            (main_nodecay if no_wd else main_decay).append(p)

    param_groups = [
        {"name": "main_decay", "params": main_decay, "lr": args.lr, "base_lr": args.lr, "weight_decay": args.weight_decay},
        {"name": "main_nodecay", "params": main_nodecay, "lr": args.lr, "base_lr": args.lr, "weight_decay": 0.0},
    ]
    if not args.freeze_encoder:
        enc_lr = args.lr * args.encoder_lr_scale
        param_groups.extend([
            {"name": "enc_decay", "params": enc_decay, "lr": 0.0, "base_lr": enc_lr, "weight_decay": 0.0, "target_wd": args.weight_decay},
            {"name": "enc_nodecay", "params": enc_nodecay, "lr": 0.0, "base_lr": enc_lr, "weight_decay": 0.0, "target_wd": 0.0},
        ])
    adamw_kwargs: Dict[str, Any] = {"betas": (0.9, 0.98), "eps": 1e-8}
    if args.fused_adamw:
        adamw_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(param_groups, **adamw_kwargs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)
    ema = FastModelEMA(raw_model, decay=args.ema_decay)

    global_step = 0
    n_amp_skips = 0
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []
    if args.resume_ckpt:
        rckpt = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(rckpt["model"], strict=True)
        if "optimizer" in rckpt:
            optimizer.load_state_dict(rckpt["optimizer"])
            if args.fused_adamw and device.type == "cuda":
                for pg in optimizer.param_groups:
                    pg["fused"] = True
                    pg["foreach"] = None
                for st in optimizer.state.values():
                    if "step" in st and torch.is_tensor(st["step"]) and st["step"].device != device:
                        st["step"] = st["step"].to(device)
        if use_fp16_scaler and "scaler" in rckpt:
            scaler.load_state_dict(rckpt["scaler"])
        if "ema" in rckpt:
            for k, v in rckpt["ema"].items():
                if k in ema.shadow:
                    ema.shadow[k].copy_(v.to(ema.shadow[k].device))
            ema.updates = int(rckpt.get("ema_updates", 0))
        global_step = int(rckpt.get("step", 0))
        hist_path = save_dir / "history.json"
        if hist_path.exists():
            history = json.loads(hist_path.read_text())
            if history:
                best_val_loss = min(float(h["val_loss"]) for h in history if "val_loss" in h)
        if not args.freeze_encoder and global_step >= args.freeze_encoder_steps:
            raw_model.set_encoder_trainable(True)
            for pg in optimizer.param_groups:
                if pg["name"].startswith("enc_"):
                    pg["weight_decay"] = pg["target_wd"]
        if is_main:
            print(f"[RESUME] Loaded {args.resume_ckpt} at step={global_step}, best_val={best_val_loss:.5f}, enc_train={raw_model.encoder_trainable}", flush=True)

    if is_ddp:
        dist.barrier()
        ddp_model: Any = DDP(
            raw_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
    else:
        ddp_model = raw_model

    t_log = time.time()
    acc: Dict[str, float] = {}
    n_acc = 0
    accum = max(1, args.grad_accum)
    optimizer.zero_grad(set_to_none=True)

    epoch = 0
    target_steps = args.smoke_steps if args.smoke_steps > 0 else args.training_steps
    pending_batches: List[Dict[str, torch.Tensor]] = []

    while global_step < target_steps:
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        epoch += 1
        for batch in train_loader:
            if batch is None:
                continue
            pending_batches.append(batch)
            if len(pending_batches) < accum:
                continue

            # Automatic warmup freeze -> unfreeze transition at freeze_encoder_steps
            if (not args.freeze_encoder) and (not raw_model.encoder_trainable) and (global_step >= args.freeze_encoder_steps):
                raw_model.set_encoder_trainable(True)
                for pg in optimizer.param_groups:
                    if pg["name"].startswith("enc_"):
                        pg["weight_decay"] = pg["target_wd"]
                if is_ddp:
                    dist.barrier()
                    del ddp_model
                    ddp_model = DDP(
                        raw_model,
                        device_ids=[local_rank],
                        output_device=local_rank,
                        find_unused_parameters=False,
                    )
                    dist.barrier()
                if is_main:
                    print(f"[UNFREEZE] Encoder unfrozen at step={global_step} (lr_scale={args.encoder_lr_scale}, ddp_rebuilt={is_ddp})", flush=True)

            if args.intra_step_sort:
                micros = _split_intra_step_sorted(pending_batches, args.batch_size)
                # Use exact global token counts so sorted microbatches are 100% unbiased vs single bs=accum*bs batch
                tot_vp, tot_vd, tot_ctc = _compute_step_token_counts(micros, raw_model.max_nar_len)
            else:
                micros = pending_batches
                tot_vp = tot_vd = tot_ctc = 0.0
            pending_batches = []

            ddp_model.train()
            n_m = len(micros)
            for mi, mb in enumerate(micros):
                sp, pr, sm, pep, tl = mb["spectra"], mb["precursors"], mb["spectra_mask"], mb["peptides"], mb["target_lengths"]
                if (not args.intra_step_sort) and args.trim_micro_pad:
                    sp, pr, sm, pep, tl = _trim_batch_tensors(sp, pr, sm, pep, tl)
                sp = sp.to(device, non_blocking=True)
                pr = pr.to(device, non_blocking=True)
                sm = sm.to(device, non_blocking=True)
                pep = pep.to(device, non_blocking=True)
                tl = tl.to(device, non_blocking=True)

                sync_now = (mi == n_m - 1)
                ctx = ddp_model.no_sync() if (is_ddp and not sync_now) else nullcontext()
                with ctx:
                    amp_ctx = (
                        torch.amp.autocast("cuda", dtype=amp_dtype)
                        if (amp_dtype is not None and device.type == "cuda")
                        else torch.amp.autocast("cuda", enabled=False)
                    )
                    with amp_ctx:
                        out = ddp_model(sp, pr, sm, pep, tl)
                        if args.intra_step_sort:
                            sums, st = raw_model.compute_loss_sum(out, target_lengths=tl)
                            lam = raw_model.ctc_lambda
                            loss = (1.0 - lam) * ((sums[0] + sums[1]) / tot_vp + (sums[2] + sums[3]) / tot_vd) + lam * (sums[4] / tot_ctc)
                            scaler.scale(loss).backward()
                            stats = {
                                "cp": st["cp_sum"] / max(1.0, st["n_vp"]),
                                "np": st["np_sum"] / max(1.0, st["n_vpn"]),
                                "cd": st["cd_sum"] / max(1.0, st["n_vd"]),
                                "nd": st["nd_sum"] / max(1.0, st["n_vd"]),
                                "ctc": st["ctc_sum"] / max(1.0, st["n_ctc"]),
                            }
                        else:
                            loss, stats = raw_model.compute_loss(out, precursors=pr, target_lengths=tl, swap_weight=0.0)
                            scaler.scale(loss / n_m).backward()

                for ks, vs in stats.items():
                    acc[ks] = acc.get(ks, 0.0) + float(vs)
                n_acc += 1

            lr_mult = get_cosine_lr_mult(global_step, args.training_steps, args.warmup_steps, min_ratio=0.1)
            enc_ramp = min(1.0, float(global_step - args.freeze_encoder_steps + 1) / 500.0) if (raw_model.encoder_trainable and not args.freeze_encoder) else 0.0
            enc_ramp = max(0.0, enc_ramp)
            for pg in optimizer.param_groups:
                if pg["name"].startswith("enc_"):
                    pg["lr"] = pg["base_lr"] * lr_mult * enc_ramp if raw_model.encoder_trainable else 0.0
                else:
                    pg["lr"] = pg["base_lr"] * lr_mult

            # Canonical InstaNovo-FM / PyTorch AMP: unscale BEFORE diagnostics & global clip(1.0)
            if use_fp16_scaler:
                scaler.unscale_(optimizer)

            # Only compute split gn_e/gn_d diagnostics on log_interval steps (eliminates ~350 syncs/step!)
            need_log = is_main and ((global_step + 1) % args.log_interval == 0 or (global_step + 1) == target_steps)
            gn_e = gn_d = 0.0
            if need_log:
                gn_e, gn_d = _split_grad_norms_foreach(raw_model)

            gn = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())
            if use_fp16_scaler:
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                scale_after = scaler.get_scale()
                did_step = (scale_after >= scale_before) and math.isfinite(gn)
                if not did_step:
                    n_amp_skips += 1
                    if is_main and (n_amp_skips <= 10 or n_amp_skips % 50 == 0):
                        print(
                            f"[AMP-SKIP] step={global_step} gn={gn} scale={scale_before:.1f}->{scale_after:.1f} "
                            f"(total_skips={n_amp_skips})",
                            flush=True,
                        )
                    optimizer.zero_grad(set_to_none=True)
                    continue
            else:
                if not math.isfinite(gn):
                    if is_main:
                        print(f"[WARN] Non-finite grad norm at step={global_step}; skipping update", flush=True)
                    optimizer.zero_grad(set_to_none=True)
                    continue
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            ema.update(raw_model)
            global_step += 1

            if is_main and (global_step % args.log_interval == 0 or global_step == target_steps):
                dt = max(1e-6, time.time() - t_log)
                peak_mib = torch.cuda.max_memory_allocated(device) // (1024 * 1024) if torch.cuda.is_available() else 0
                d = max(1, n_acc)
                d_step = max(1, args.log_interval if global_step % args.log_interval == 0 else (global_step % args.log_interval))
                msg = " ".join(f"{k}={acc[k]/d:.4f}" for k in sorted(acc.keys()))
                enc_lr_now = next((pg["lr"] for pg in optimizer.param_groups if pg["name"] == "enc_decay"), 0.0)
                amp_info = f" scale={scaler.get_scale():.0f} skip={n_amp_skips}" if use_fp16_scaler else ""
                print(
                    f"[{args.decoder_mode}] step={global_step}/{target_steps} ep={epoch} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} enc_lr={enc_lr_now:.2e} "
                    f"{msg} gn={gn:.4f} gn_d={gn_d:.4f} gn_e={gn_e:.4f}{amp_info} ({d_step/dt:.2f} steps/s, peak={peak_mib}MiB)",
                    flush=True,
                )
                if args.smoke_steps == 0:
                    log_d = {f"train/{k}": acc[k] / d for k in acc}
                    log_d.update({"train/gn": gn, "train/gn_d": gn_d, "train/gn_e": gn_e})
                    if use_fp16_scaler:
                        log_d.update({"train/amp_scale": scaler.get_scale(), "train/amp_skips": n_amp_skips})
                    wandb.log(log_d, step=global_step)
                acc = {}
                n_acc = 0
                t_log = time.time()

            if args.smoke_steps == 0 and (global_step % args.val_interval == 0 or global_step == target_steps):
                if is_ddp:
                    dist.barrier()
                if is_main:
                    backup = ema.apply_to(raw_model)
                    val_stats = evaluate_validation_amp(raw_model, val_loader, device, max_batches=args.val_max_batches, amp_dtype=amp_dtype, eval_mode="val")
                    alt_stats = evaluate_validation_amp(raw_model, val_loader, device, max_batches=min(args.val_max_batches, 64), amp_dtype=amp_dtype, eval_mode="alt")
                    if raw_model.use_nar:
                        nar_dz = {}
                        try:
                            was_tr_probe = raw_model.training
                            raw_model.eval()
                            with torch.no_grad():
                                tot_z = [0.0, 0.0, 0.0, 0.0]
                                tot_nz = 0
                                for vb in val_loader:
                                    if vb is None:
                                        continue
                                    if tot_nz >= 16:
                                        break
                                    v_sp = vb["spectra"].to(device, non_blocking=True)
                                    v_pr = vb["precursors"].to(device, non_blocking=True)
                                    v_sm = vb["spectra_mask"].to(device, non_blocking=True)
                                    v_pe = vb["peptides"].to(device, non_blocking=True)
                                    v_tl = vb["target_lengths"].to(device, non_blocking=True)
                                    v_pr[:, 1] = v_pr[:, 1].clamp(1.0, 10.0)
                                    ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if (amp_dtype is not None and device.type == "cuda") else nullcontext()
                                    with ctx:
                                        v_mem = raw_model.encode_memories(v_sp, v_pr, v_sm)
                                        v_pf = raw_model.reverse_sequences(v_pe, v_tl)
                                        v_mem0 = dict(v_mem); v_mem0["h_nar"] = torch.zeros_like(v_mem["h_nar"])
                                        def _ce4(mm):
                                            hc, hn = raw_model._run_shared_cn_merged(mm, v_pe, v_pf, v_pr) if raw_model.merge_cn_decoder else (
                                                raw_model.forward_stream_states("c", mm["x_c_mem"], mm["x_mask"], mm["h_nar"], mm["nar_mask"], v_pe, v_pr, add_bos=True),
                                                raw_model.forward_stream_states("n", mm["x_n_mem"], mm["x_mask"], mm["h_nar"], mm["nar_mask"], v_pf, v_pr, add_bos=True),
                                            )
                                            lcp, lnp = raw_model._apply_phys_kernel_fp32(raw_model.c_head(hc), raw_model.n_head(hn),
                                                F.pad(torch.cumsum(raw_model.res_masses[v_pe], dim=1), (1, 0), value=0.0)[:, :hc.shape[1]],
                                                F.pad(torch.cumsum(raw_model.res_masses[v_pf], dim=1), (1, 0), value=0.0)[:, :hn.shape[1]], v_pr, mm)
                                            ec = torch.zeros((v_pe.shape[0], 1), dtype=v_pe.dtype, device=device)
                                            tcp = torch.cat([v_pe, ec], dim=1); tnp = torch.cat([v_pf, ec], dim=1)
                                            pe_pos = v_tl.long().unsqueeze(1).clamp(min=0, max=tcp.shape[1]-1)
                                            ev = torch.full_like(pe_pos, raw_model.eos_idx, dtype=v_pe.dtype)
                                            tcp.scatter_(1, pe_pos, ev); tnp.scatter_(1, pe_pos, ev)
                                            from sym_dual_spec_v3_fast_model import sample_open_dual_schedule_gpu
                                            sc = sample_open_dual_schedule_gpu(v_pf, v_tl, v_pr, raw_model.res_masses, raw_model.eos_idx, max_states=16, eval_mode="alt")
                                            bi = torch.arange(v_pe.shape[0], device=device).unsqueeze(1).expand(v_pe.shape[0], sc["idx_c"].shape[1])
                                            lcd, lnd = raw_model._run_meeting_fast(hc[bi, sc["idx_c"]], hn[bi, sc["idx_n"]], sc["delta_m"], sc["mass_c"], sc["mass_n"], v_pr, mm)
                                            vp_, vpn_, vd_ = tcp != 0, tnp != 0, sc["target_c"] != 0
                                            return [
                                                float(F.cross_entropy(lcp.float()[vp_], tcp[vp_]).item()) if vp_.any() else 0.0,
                                                float(F.cross_entropy(lnp.float()[vpn_], tnp[vpn_]).item()) if vpn_.any() else 0.0,
                                                float(F.cross_entropy(lcd.float()[vd_], sc["target_c"][vd_]).item()) if vd_.any() else 0.0,
                                                float(F.cross_entropy(lnd.float()[vd_], sc["target_n"][vd_]).item()) if vd_.any() else 0.0,
                                            ]
                                        c1 = _ce4(v_mem); c0 = _ce4(v_mem0)
                                    for j in range(4): tot_z[j] += (c0[j] - c1[j])
                                    tot_nz += 1
                                if tot_nz > 0:
                                    for j, nm_k in enumerate(("cp", "np", "cd", "nd")):
                                        val_stats[f"nar_dz_{nm_k}"] = tot_z[j] / tot_nz
                            if was_tr_probe:
                                raw_model.train()
                        except Exception as ex:
                            print(f"[WARN] nar_zero probe skipped: {ex}", flush=True)
                    val_stats["step"] = global_step
                    val_stats["epoch"] = epoch
                    val_stats["enc_trainable"] = int(raw_model.encoder_trainable)
                    for ak, av in alt_stats.items():
                        if ak.startswith("val_"):
                            val_stats["alt_" + ak[4:]] = av
                    history.append(val_stats)
                    (save_dir / "history.json").write_text(json.dumps(history, indent=2))
                    ema_ckpt_obj = {
                        "step": global_step,
                        "decoder_mode": args.decoder_mode,
                        "model": {k: v.cpu() for k, v in raw_model.state_dict().items()},
                        "val_stats": val_stats,
                        "args": vars(args),
                    }
                    if val_stats["val_loss"] < best_val_loss:
                        best_val_loss = val_stats["val_loss"]
                        torch.save(ema_ckpt_obj, save_dir / "model_best_ema.ckpt")
                    if args.save_step_ckpts:
                        torch.save(ema_ckpt_obj, save_dir / f"model_ema_step{global_step}.ckpt")
                    ema.restore(raw_model, backup)

                    raw_ckpt_obj = {
                        "step": global_step,
                        "decoder_mode": args.decoder_mode,
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "ema": {k: v.cpu() for k, v in ema.shadow.items()},
                        "ema_updates": ema.updates,
                        "val_stats": val_stats,
                        "args": vars(args),
                    }
                    if use_fp16_scaler:
                        raw_ckpt_obj["scaler"] = scaler.state_dict()
                    torch.save(raw_ckpt_obj, save_dir / "model_last.ckpt")

                    pk_w = {}
                    if raw_model.use_phys_kernel and raw_model.phys_kernel is not None:
                        pk_w = {
                            "wc": [round(float(x), 3) for x in raw_model.phys_kernel.w_c.detach().cpu()],
                            "wn": [round(float(x), 3) for x in raw_model.phys_kernel.w_n.detach().cpu()],
                        }
                    v_str = " ".join(f"{k}={v:.4f}" for k, v in val_stats.items() if isinstance(v, float) and not k.startswith("alt_"))
                    a_str = f"alt_loss={alt_stats['val_loss']:.4f} alt_cd={alt_stats['val_ce_c_dual']:.4f} alt_nd={alt_stats['val_ce_n_dual']:.4f} alt_cp={alt_stats['val_ce_c_pure']:.4f} alt_np={alt_stats['val_ce_n_pure']:.4f}"
                    print(f"[VAL-EMA {args.decoder_mode} step={global_step}] {v_str} best={best_val_loss:.5f} lam={args.ctc_lambda} pk={pk_w} | {a_str}", flush=True)
                    wandb.log({f"val/{k}": v for k, v in val_stats.items() if isinstance(v, (int, float))}, step=global_step)
                if is_ddp:
                    dist.barrier()

            if global_step >= target_steps:
                break

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
