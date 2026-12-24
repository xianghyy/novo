"""DDP Training & Evaluation for Gate-Free Dual-Stream v2 (N-Stream + C-Stream + Joint Meeting)."""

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
import pandas as pd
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

from dual_stream_knapsack_beam_search import DualStreamKnapsackBeamSearchDecoder
from evaluate_all import eval_predictions, parse_unimod_tokens
from fm_in12_dual_stream_v2_model import FMIn12DualStreamV2
from instanovo.inference.knapsack import Knapsack
from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet
from instanovo_fm.downstream.de_novo_sequencing.data import DownstreamDeNovoDataProcessor


def get_cosine_warmup_hold_lr(step: int, total_steps: int, warmup_steps: int, hold_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    if step < warmup_steps + hold_steps:
        return 1.0
    decay_steps = max(1, total_steps - warmup_steps - hold_steps)
    progress = min(1.0, float(step - warmup_steps - hold_steps) / float(decay_steps))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_collate_fn(processor: DownstreamDeNovoDataProcessor, max_pep_len: int = 40):
    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any] | None:
        valid_rows = [r for r in batch if r.get("sequence") is not None]
        if not valid_rows:
            return None
        processed = [processor.process_row(dict(r)) for r in valid_rows]
        collated = processor.collate_fn(processed)
        spectra = collated["spectra"]
        precursors = collated["precursors"]
        spectra_mask = collated["spectra_mask"]
        peptides = collated["peptides"]
        target_lengths = (peptides != 0).sum(dim=1)
        keep = (target_lengths > 0) & (target_lengths <= max_pep_len)
        if keep.sum().item() == 0:
            return None
        if keep.sum().item() < len(valid_rows):
            spectra = spectra[keep]
            precursors = precursors[keep]
            spectra_mask = spectra_mask[keep]
            peptides = peptides[keep]
            target_lengths = target_lengths[keep]
        return {
            "spectra": spectra,
            "precursors": precursors,
            "spectra_mask": spectra_mask,
            "peptides": peptides,
            "target_lengths": target_lengths,
        }

    return collate_fn


@torch.no_grad()
def evaluate_validation(
    model: FMIn12DualStreamV2,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: int = 120,
) -> Dict[str, Any]:
    model.eval()
    ce_cp, ce_np, ce_cd, ce_nd = 0.0, 0.0, 0.0, 0.0
    ok_cp, ok_np, ok_cd, ok_nd, tot_p, tot_d = 0, 0, 0, 0, 0, 0
    n_batches = 0

    for b_idx, batch in enumerate(val_loader):
        if batch is None or b_idx >= max_batches:
            break
        sp = batch["spectra"].to(device, non_blocking=True)
        pr = batch["precursors"].to(device, non_blocking=True)
        sm = batch["spectra_mask"].to(device, non_blocking=True)
        pep = batch["peptides"].to(device, non_blocking=True)
        tl = batch["target_lengths"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_train(sp, pr, sm, pep, tl, eval_mode="alt")
            lcp = out["logits_c_pure"].float()
            lnp = out["logits_n_pure"].float()
            lcd = out["logits_c_dual"].float()
            lnd = out["logits_n_dual"].float()

        tcp, tnp = out["targets_c_pure"], out["targets_n_pure"]
        tcd, tnd = out["targets_c_dual"], out["targets_n_dual"]
        vp = tcp != 0
        vd = tcd != 0

        ce_cp += float(F.cross_entropy(lcp[vp], tcp[vp], reduction="sum").item())
        ce_np += float(F.cross_entropy(lnp[vp], tnp[vp], reduction="sum").item())
        ce_cd += float(F.cross_entropy(lcd[vd], tcd[vd], reduction="sum").item())
        ce_nd += float(F.cross_entropy(lnd[vd], tnd[vd], reduction="sum").item())

        ok_cp += int((lcp[vp].argmax(-1) == tcp[vp]).sum().item())
        ok_np += int((lnp[vp].argmax(-1) == tnp[vp]).sum().item())
        ok_cd += int((lcd[vd].argmax(-1) == tcd[vd]).sum().item())
        ok_nd += int((lnd[vd].argmax(-1) == tnd[vd]).sum().item())
        tot_p += int(vp.sum().item())
        tot_d += int(vd.sum().item())
        n_batches += 1

    v_cp = ce_cp / max(1, tot_p)
    v_np = ce_np / max(1, tot_p)
    v_cd = ce_cd / max(1, tot_d)
    v_nd = ce_nd / max(1, tot_d)
    return {
        "val_loss": 0.5 * (v_cd + v_nd),
        "val_ce_c_pure": v_cp,
        "val_ce_n_pure": v_np,
        "val_ce_c_dual": v_cd,
        "val_ce_n_dual": v_nd,
        "val_tok_c_pure": ok_cp / max(1, tot_p),
        "val_tok_n_pure": ok_np / max(1, tot_p),
        "val_tok_c_dual": ok_cd / max(1, tot_d),
        "val_tok_n_dual": ok_nd / max(1, tot_d),
        "val_n_batches": n_batches,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_glob", default=str(ROOT / "data/test/hcfm_human_peptide811/train-*.parquet"))
    ap.add_argument("--val_path", default=str(ROOT / "data/test/hcfm_human_peptide811/val-00000.parquet"))
    ap.add_argument("--fm_ckpt", default=str(ROOT / "weight/fm/instanovo-fm-v0.1.0.ckpt"))
    ap.add_argument("--nar_latent_ckpt", default=str(ROOT / "hcfm_fm_study/checkpoints/fm_in12_nar_latent/model_best.ckpt"))
    ap.add_argument("--resume_ckpt", default=None)
    ap.add_argument("--save_dir", default=str(ROOT / "hcfm_fm_study/checkpoints/fm_in12_dual_stream_v2"))
    ap.add_argument("--training_steps", type=int, default=16000)
    ap.add_argument("--warmup_steps", type=int, default=800)
    ap.add_argument("--hold_steps", type=int, default=800)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--c_lr", type=float, default=5e-6)
    ap.add_argument("--n_lr", type=float, default=5e-5)
    ap.add_argument("--meet_lr", type=float, default=1e-4)
    ap.add_argument("--val_interval", type=int, default=2000)
    ap.add_argument("--log_interval", type=int, default=200)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--smoke_steps", type=int, default=0)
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

    raw_model = FMIn12DualStreamV2(
        residue_set=residue_set,
        nar_latent_ckpt=None if args.resume_ckpt else args.nar_latent_ckpt,
    ).to(device)

    processor = DownstreamDeNovoDataProcessor(
        residue_set=residue_set,
        n_peaks=200,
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
        train_p = sum(p.numel() for p in raw_model.parameters() if p.requires_grad) / 1e6
        n_gates = sum(1 for n, _ in raw_model.named_parameters() if "gate" in n)
        wandb.init(
            project="hcfm_fm_study",
            name="fm_in12_dual_stream_v2_nogate",
            config=vars(args),
            mode=os.environ.get("WANDB_MODE", "offline"),
        )
        print(
            f"FMIn12DualStreamV2 ready (world_size={world_size}, bs={args.batch_size}/gpu, gates={n_gates}): "
            f"{total_p:.2f}M total, {train_p:.2f}M trainable",
            flush=True,
        )

    train_files = sorted(glob.glob(args.train_glob))
    train_ds = load_dataset("parquet", data_files=train_files, split="train")
    val_ds = load_dataset("parquet", data_files=args.val_path, split="train")

    collate_fn = build_collate_fn(processor, max_pep_len=40)
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if is_ddp else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        drop_last=True,
        pin_memory=True,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True)

    c_params = [p for p in raw_model.c_stream.parameters() if p.requires_grad]
    n_params = [p for p in raw_model.n_stream.parameters() if p.requires_grad] + list(raw_model.comp_mass_proj.parameters())
    meet_params = list(raw_model.meeting.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": c_params, "lr": args.c_lr, "base_lr": args.c_lr, "weight_decay": 1e-4},
            {"params": n_params, "lr": args.n_lr, "base_lr": args.n_lr, "weight_decay": 1e-4},
            {"params": meet_params, "lr": args.meet_lr, "base_lr": args.meet_lr, "weight_decay": 1e-4},
        ]
    )

    global_step = 0
    micro_step = 0
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []
    if args.resume_ckpt:
        rckpt = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(rckpt["model"], strict=True)
        if "optimizer" in rckpt:
            optimizer.load_state_dict(rckpt["optimizer"])
        global_step = int(rckpt.get("step", 0))
        hist_path = save_dir / "history.json"
        if hist_path.exists():
            history = json.loads(hist_path.read_text())
            if history:
                best_val_loss = min(float(h["val_loss"]) for h in history if "val_loss" in h)
        if is_main:
            print(f"[RESUME] Loaded {args.resume_ckpt} at step={global_step}", flush=True)

    if is_ddp:
        dist.barrier()
        ddp_model: Any = DDP(raw_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    else:
        ddp_model = raw_model

    t_log = time.time()
    a_cp, a_np, a_cd, a_nd, n_acc = 0.0, 0.0, 0.0, 0.0, 0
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
            ddp_model.train()
            spectra = batch["spectra"].to(device, non_blocking=True)
            precursors = batch["precursors"].to(device, non_blocking=True)
            spectra_mask = batch["spectra_mask"].to(device, non_blocking=True)
            peptides = batch["peptides"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device, non_blocking=True)

            sync_now = ((micro_step + 1) % accum) == 0
            ctx = ddp_model.no_sync() if (is_ddp and not sync_now) else nullcontext()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = ddp_model(spectra, precursors, spectra_mask, peptides, target_lengths) if is_ddp else raw_model.forward_train(
                        spectra, precursors, spectra_mask, peptides, target_lengths
                    )
                    l_cp = F.cross_entropy(out["logits_c_pure"].float().reshape(-1, raw_model.vocab_size), out["targets_c_pure"].reshape(-1), ignore_index=0)
                    l_np = F.cross_entropy(out["logits_n_pure"].float().reshape(-1, raw_model.vocab_size), out["targets_n_pure"].reshape(-1), ignore_index=0)
                    l_cd = F.cross_entropy(out["logits_c_dual"].float().reshape(-1, raw_model.vocab_size), out["targets_c_dual"].reshape(-1), ignore_index=0)
                    l_nd = F.cross_entropy(out["logits_n_dual"].float().reshape(-1, raw_model.vocab_size), out["targets_n_dual"].reshape(-1), ignore_index=0)
                    loss = 0.25 * (l_cp + l_np) + 0.50 * (l_cd + l_nd)
                (loss / accum).backward()

            micro_step += 1
            a_cp += float(l_cp.item())
            a_np += float(l_np.item())
            a_cd += float(l_cd.item())
            a_nd += float(l_nd.item())
            n_acc += 1

            if micro_step % accum != 0:
                continue

            lr_mult = get_cosine_warmup_hold_lr(global_step, args.training_steps, args.warmup_steps, args.hold_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = pg["base_lr"] * lr_mult
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 5.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if args.smoke_steps > 0 and global_step >= args.smoke_steps:
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                print(
                    f"[SMOKE OK rank={rank}] step={global_step}, cp={a_cp/n_acc:.4f}, np={a_np/n_acc:.4f}, "
                    f"cd={a_cd/n_acc:.4f}, nd={a_nd/n_acc:.4f}, peak_vram={peak_mb:.1f} MiB",
                    flush=True,
                )
                if is_main:
                    wandb.finish()
                if is_ddp:
                    dist.barrier()
                    dist.destroy_process_group()
                return

            if global_step % args.log_interval == 0:
                if is_main:
                    dt = time.time() - t_log
                    print(
                        f"step={global_step}/{args.training_steps} lr={args.meet_lr*lr_mult:.2e} "
                        f"cp={a_cp/n_acc:.4f} np={a_np/n_acc:.4f} cd={a_cd/n_acc:.4f} nd={a_nd/n_acc:.4f} "
                        f"({args.log_interval/dt:.2f} steps/s)",
                        flush=True,
                    )
                a_cp = a_np = a_cd = a_nd = 0.0
                n_acc = 0
                t_log = time.time()

            if global_step % args.val_interval == 0 or global_step == args.training_steps:
                if is_main:
                    vm = evaluate_validation(raw_model, val_loader, device, max_batches=120)
                    vm["step"] = global_step
                    history.append(vm)
                    print(f"[VAL step={global_step}] {json.dumps(vm)}", flush=True)
                    torch.save({"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(), "step": global_step}, save_dir / "model_latest.ckpt")
                    if vm["val_loss"] < best_val_loss:
                        best_val_loss = vm["val_loss"]
                        torch.save({"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(), "step": global_step}, save_dir / "model_best.ckpt")
                        print(f"  -> Saved new best checkpoint (val_loss={best_val_loss:.4f})", flush=True)
                    (save_dir / "history.json").write_text(json.dumps(history, indent=2))
                if is_ddp:
                    dist.barrier()

            if global_step >= target_steps:
                break

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()
    if is_main:
        wandb.finish()


if __name__ == "__main__":
    main()
