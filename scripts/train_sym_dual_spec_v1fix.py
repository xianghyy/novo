"""Single-Stage Trainer for SymDualSpec (1-Dec shared vs 2-Dec dual).

Key features:
  - Loads ONLY weight/fm/instanovo-fm-v0.1.0.ckpt (12L InstaNovo-FM Encoder).
  - Encoder freeze schedule: frozen for first warmup_steps (5% default), then unfrozen at 0.1x LR
    (or permanently frozen with --freeze_encoder). Zero AdamW weight decay drift while frozen.
  - Pre-LN AdamW (lr=3e-4, betas=(0.9, 0.98), wd=0.01, clip=1.0), Cosine Decay to 0.1x.
  - 5-way homoscedastic uncertainty weighting + optional zero-param SwapBT in final 1/3.
  - GPU FP32 EMA (decay=0.999 with warmup ramp) for validation & model_best.ckpt.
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
from typing import Any, Dict, List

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

from sym_dual_spec_v1fix_model import SymDualSpec
from train_fm_in12_dual_stream_v2 import build_collate_fn
from instanovo.utils.residues import ResidueSet
from instanovo_fm.downstream.de_novo_sequencing.data import DownstreamDeNovoDataProcessor


class ModelEMA:
    """Lightweight FP32 EMA tracking all floating-point parameters (zero CPU overhead)."""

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
        for k, p in model.named_parameters():
            if k in self.shadow:
                if p.requires_grad:
                    self.shadow[k].mul_(d).add_(p.detach().float(), alpha=1.0 - d)
                else:
                    # Keep frozen weights exact (no unnecessary decay)
                    self.shadow[k].copy_(p.detach().float())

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


def get_cosine_lr_mult(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_validation(
    model: SymDualSpec,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: int = 120,
    use_bf16: bool = False,
    eval_mode: str = "val",
) -> Dict[str, Any]:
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

        val_amp = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.amp.autocast("cuda", enabled=False)
        with val_amp:
            out = model(sp, pr, sm, pep, tl, eval_mode=eval_mode)
            ctc_val = model.compute_ctc_loss(out["nar_ctc_logits"], out["peptides_fwd"], tl)

        ctc_sum += float(ctc_val.item())
        lcp, lnp = out["logits_c_pure"].float(), out["logits_n_pure"].float()
        lcd, lnd = out["logits_c_dual"].float(), out["logits_n_dual"].float()
        tcp, tnp = out["targets_c_pure"], out["targets_n_pure"]
        tcd, tnd = out["targets_c_dual"], out["targets_n_dual"]

        vc, vn, vd = (tcp != 0), (tnp != 0), (tcd != 0)
        ce_cp += float(F.cross_entropy(lcp[vc], tcp[vc], reduction="sum").item())
        ce_np += float(F.cross_entropy(lnp[vn], tnp[vn], reduction="sum").item())
        ce_cd += float(F.cross_entropy(lcd[vd], tcd[vd], reduction="sum").item())
        ce_nd += float(F.cross_entropy(lnd[vd], tnd[vd], reduction="sum").item())

        ok_cp += int((lcp[vc].argmax(-1) == tcp[vc]).sum().item())
        ok_np += int((lnp[vn].argmax(-1) == tnp[vn]).sum().item())
        ok_cd += int((lcd[vd].argmax(-1) == tcd[vd]).sum().item())
        ok_nd += int((lnd[vd].argmax(-1) == tnd[vd]).sum().item())
        tot_p += int(vc.sum().item())
        tot_d += int(vd.sum().item())
        n_batches += 1

    if was_training:
        model.train()

    v_cp = ce_cp / max(1, tot_p)
    v_np = ce_np / max(1, tot_p)
    v_cd = ce_cd / max(1, tot_d)
    v_nd = ce_nd / max(1, tot_d)
    v_ctc = ctc_sum / max(1, n_batches)
    return {
        "val_loss": 0.5 * (v_cd + v_nd),
        "val_ce_c_pure": v_cp,
        "val_ce_n_pure": v_np,
        "val_ce_c_dual": v_cd,
        "val_ce_n_dual": v_nd,
        "val_ctc": v_ctc,
        "val_tok_c_pure": ok_cp / max(1, tot_p),
        "val_tok_n_pure": ok_np / max(1, tot_p),
        "val_tok_c_dual": ok_cd / max(1, tot_d),
        "val_tok_n_dual": ok_nd / max(1, tot_d),
        "val_n_batches": n_batches,
    }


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
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--swap_weight", type=float, default=0.0)
    ap.add_argument("--swap_start_step", type=int, default=14000)
    ap.add_argument("--ctc_lambda", type=float, default=0.1)
    ap.add_argument("--n_peaks", type=int, default=400)
    ap.add_argument("--no_nar", action="store_true")
    ap.add_argument("--no_phys_refiner", action="store_true")
    ap.add_argument("--no_coord", action="store_true")
    ap.add_argument("--no_phys_kernel", action="store_true")
    ap.add_argument("--val_interval", type=int, default=2000)
    ap.add_argument("--val_max_batches", type=int, default=120)
    ap.add_argument("--log_interval", type=int, default=100)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--precision", choices=["tf32", "bf16"], default="tf32")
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
        use_bf16 = False
    else:
        use_bf16 = True

    raw_model = SymDualSpec(
        residue_set=residue_set,
        fm_ckpt=args.fm_ckpt,
        decoder_mode=args.decoder_mode,
        use_bf16=use_bf16,
        ctc_lambda=args.ctc_lambda,
        use_nar=(not args.no_nar),
        use_phys_refiner=(not args.no_phys_refiner),
        use_coord=(not args.no_coord),
        use_phys_kernel=(not args.no_phys_kernel),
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
                name=f"sym_dual_spec_{args.decoder_mode}_{save_dir.name}",
                config=vars(args),
                mode=os.environ.get("WANDB_MODE", "offline"),
            )
        print(
            f"SymDualSpec[{args.decoder_mode}] ready (world_size={world_size}, bs={args.batch_size}x{args.grad_accum}, "
            f"eff_bs={args.batch_size*args.grad_accum*world_size}, gates={n_gates}, "
            f"freeze_enc={args.freeze_encoder}, freeze_enc_steps={args.freeze_encoder_steps}, "
            f"enc_lr_scale={args.encoder_lr_scale}): "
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

    # Separate parameter groups: main (decay/no_decay) + encoder (wd=0 while frozen, enc_lr_scale lr after unfreeze)
    main_decay, main_nodecay, enc_decay, enc_nodecay = [], [], [], []
    for name, p in raw_model.named_parameters():
        is_enc = name.startswith("spec_encoder.")
        no_wd = (p.ndim <= 1) or name.endswith(".bias") or ("norm" in name.lower()) or ("log_sigma" in name) or ("w_c" in name) or ("w_n" in name)
        if is_enc:
            # Skip permanently frozen pad_token and peak_encoder.freqs from trainable encoder groups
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
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)

    ema = ModelEMA(raw_model, decay=args.ema_decay)

    global_step = 0
    micro_step = 0
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []
    if args.resume_ckpt:
        rckpt = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(rckpt["model"], strict=True)
        if "optimizer" in rckpt:
            optimizer.load_state_dict(rckpt["optimizer"])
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

    # Initially encoder frozen -> find_unused_parameters=True only if DDP + unfrozen transitions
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
    while global_step < target_steps:
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        epoch += 1
        for batch in train_loader:
            if batch is None:
                continue
            # Automatic warmup freeze -> unfreeze transition at freeze_encoder_steps
            if (not args.freeze_encoder) and (not raw_model.encoder_trainable) and (global_step >= args.freeze_encoder_steps):
                raw_model.set_encoder_trainable(True)
                for pg in optimizer.param_groups:
                    if pg["name"].startswith("enc_"):
                        pg["weight_decay"] = pg["target_wd"]
                # CRITICAL for 2-GPU DDP: rebuild DDP wrapper so newly unfrozen encoder params join reducer buckets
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

            ddp_model.train()
            sp = batch["spectra"].to(device, non_blocking=True)
            pr = batch["precursors"].to(device, non_blocking=True)
            sm = batch["spectra_mask"].to(device, non_blocking=True)
            pep = batch["peptides"].to(device, non_blocking=True)
            tl = batch["target_lengths"].to(device, non_blocking=True)

            cur_swap_w = args.swap_weight if (args.swap_weight > 0.0 and global_step >= args.swap_start_step) else 0.0
            sync_now = ((micro_step + 1) % accum) == 0
            ctx = ddp_model.no_sync() if (is_ddp and not sync_now) else nullcontext()
            with ctx:
                amp_ctx = (
                    torch.amp.autocast("cuda", dtype=torch.bfloat16)
                    if args.precision == "bf16"
                    else torch.amp.autocast("cuda", enabled=False)
                )
                with amp_ctx:
                    out = ddp_model(sp, pr, sm, pep, tl)
                    loss, stats = raw_model.compute_loss(out, precursors=pr, target_lengths=tl, swap_weight=cur_swap_w)
                    (loss / accum).backward()

            for ks, vs in stats.items():
                acc[ks] = acc.get(ks, 0.0) + float(vs)
            n_acc += 1
            micro_step += 1
            if not sync_now:
                continue

            lr_mult = get_cosine_lr_mult(global_step, args.training_steps, args.warmup_steps, min_ratio=0.1)
            enc_ramp = min(1.0, float(global_step - args.freeze_encoder_steps + 1) / 500.0) if (raw_model.encoder_trainable and not args.freeze_encoder) else 0.0
            enc_ramp = max(0.0, enc_ramp)
            for pg in optimizer.param_groups:
                if pg["name"].startswith("enc_"):
                    pg["lr"] = pg["base_lr"] * lr_mult * enc_ramp if raw_model.encoder_trainable else 0.0
                else:
                    pg["lr"] = pg["base_lr"] * lr_mult

            # Exact same global clip(1.0) as v1, plus diagnostic split norms gn_e / gn_d
            gn_e_sq = 0.0
            gn_d_sq = 0.0
            for n_p, p_t in raw_model.named_parameters():
                if p_t.grad is not None:
                    g_val = float(p_t.grad.detach().float().pow(2).sum().item())
                    if n_p.startswith("spec_encoder."):
                        gn_e_sq += g_val
                    else:
                        gn_d_sq += g_val
            gn_e = gn_e_sq ** 0.5
            gn_d = gn_d_sq ** 0.5
            gn = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())
            if not math.isfinite(gn):
                if is_main:
                    print(f"[WARN] Non-finite grad norm at step={global_step} (gn_e={gn_e:.4f}, gn_d={gn_d:.4f}); skipping update", flush=True)
                optimizer.zero_grad(set_to_none=True)
                continue
            acc["gn"] = acc.get("gn", 0.0) + gn
            acc["gn_e"] = acc.get("gn_e", 0.0) + gn_e
            acc["gn_d"] = acc.get("gn_d", 0.0) + gn_d
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            ema.update(raw_model)
            global_step += 1

            if is_main and (global_step % args.log_interval == 0 or global_step == target_steps):
                dt = max(1e-6, time.time() - t_log)
                peak_mib = torch.cuda.max_memory_allocated(device) // (1024 * 1024) if torch.cuda.is_available() else 0
                d = max(1, n_acc)
                d_step = max(1, args.log_interval if global_step % args.log_interval == 0 else (global_step % args.log_interval))
                msg = " ".join(f"{k}={acc[k]/(d_step if k in ('gn','gn_e','gn_d') else d):.4f}" for k in sorted(acc.keys()))
                enc_lr_now = next((pg["lr"] for pg in optimizer.param_groups if pg["name"] == "enc_decay"), 0.0)
                print(
                    f"[{args.decoder_mode}] step={global_step}/{target_steps} ep={epoch} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} enc_lr={enc_lr_now:.2e} "
                    f"{msg} ({d_step/dt:.2f} steps/s, peak={peak_mib}MiB)",
                    flush=True,
                )
                if args.smoke_steps == 0:
                    wandb.log({f"train/{k}": acc[k] / (d_step if k in ("gn", "gn_e", "gn_d") else d) for k in acc}, step=global_step)
                acc = {}
                n_acc = 0
                t_log = time.time()

            if args.smoke_steps == 0 and (global_step % args.val_interval == 0 or global_step == target_steps):
                if is_ddp:
                    dist.barrier()
                if is_main:
                    # Validate with EMA weights on BOTH val (matches v1) and alt (deterministic) for apples-to-apples tracking
                    backup = ema.apply_to(raw_model)
                    val_stats = evaluate_validation(raw_model, val_loader, device, max_batches=args.val_max_batches, use_bf16=use_bf16, eval_mode="val")
                    alt_stats = evaluate_validation(raw_model, val_loader, device, max_batches=min(args.val_max_batches, 64), use_bf16=use_bf16, eval_mode="alt")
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

                    # Save raw training state for exact resume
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
                    torch.save(raw_ckpt_obj, save_dir / "model_last.ckpt")

                    pk_w = (
                        {
                            "wc": [round(float(x), 3) for x in raw_model.phys_kernel.w_c.detach().cpu()],
                            "wn": [round(float(x), 3) for x in raw_model.phys_kernel.w_n.detach().cpu()],
                        }
                        if raw_model.phys_kernel is not None
                        else {}
                    )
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
