"""Evaluation for SymDualSpecV3 with zero-parameter entropy_dual and equal-budget union support.

Supports branch_mode in:
  - best_end_per_beam : original max(log p) end selection
  - entropy_dual      : min conditional entropy -H(p_filt) end selection (0 params)
  - c_only            : pure C->N direction
  - n_only            : pure N->C direction
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "instanovo-fm" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dual_stream_knapsack_beam_search import DualStreamKnapsackBeamSearchDecoder
from eval_dual_stream_v5 import norm_seq, score_files
from instanovo.constants import CARBON_MASS_DELTA, H2O_MASS, PrecursorDimension
from instanovo.inference.knapsack import Knapsack
from instanovo.utils.residues import ResidueSet
from instanovo_fm.downstream.de_novo_sequencing.data import DownstreamDeNovoDataProcessor
from sym_dual_spec_v3_model import SymDualSpecV3


def _neg_entropy(lp_filt: torch.Tensor) -> torch.Tensor:
    """Negative Shannon entropy -H(p_filt) over finite knapsack-valid tokens (higher = more certain).

    Single valid token -> 0.0 (deterministic forced move). No valid token -> -1e6.
    """
    valid = torch.isfinite(lp_filt)
    n_val = valid.sum(dim=-1)
    out = torch.full((lp_filt.shape[0],), -1e6, device=lp_filt.device, dtype=lp_filt.dtype)
    ok = n_val > 0
    if ok.any():
        sub = lp_filt[ok]
        lse = torch.logsumexp(sub, dim=-1, keepdim=True)
        logp = sub - lse
        v_ok = valid[ok]
        p = torch.where(v_ok, logp.exp(), torch.zeros_like(logp))
        lp_s = torch.where(v_ok, logp, torch.zeros_like(logp))
        out[ok] = (p * lp_s).sum(dim=-1)
    return out


class V3DualStreamDecoder(DualStreamKnapsackBeamSearchDecoder):
    """Extends DualStreamKnapsackBeamSearchDecoder with zero-param entropy_dual (no changes to base file)."""

    @torch.no_grad()
    def decode(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        beam_size: int = 5,
        max_length: int = 42,
        mass_tolerance: float = 5e-5,
        max_isotope: int = 1,
        return_beam: bool = True,
        branch_mode: str = "best_end_per_beam",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if branch_mode != "entropy_dual":
            return super().decode(
                spectra, precursors, beam_size=beam_size, max_length=max_length,
                mass_tolerance=mass_tolerance, max_isotope=max_isotope,
                return_beam=return_beam, branch_mode=branch_mode, **kwargs,
            )

        batch_size = spectra.shape[0]
        eff_bs = batch_size * beam_size
        device = spectra.device
        V = self.vocab_size

        res_masses_f64 = self.residue_masses.to(device)
        p_safe = precursors.clone()
        p_safe[:, 1] = p_safe[:, 1].clamp(1.0, 10.0)

        mem_raw, lp_c0, lp_n0 = self.model.init_dual(spectra, p_safe)
        mem_exp = {
            k: v.repeat_interleave(beam_size, dim=0) if isinstance(v, torch.Tensor) else v
            for k, v in mem_raw.items()
        }
        prec_exp = p_safe.repeat_interleave(beam_size, dim=0)
        prec_mass = prec_exp[:, PrecursorDimension.PRECURSOR_MASS.value].to(self.float_dtype)
        target_mass = prec_mass - H2O_MASS
        mass_tol_delta = (mass_tolerance * 10**6) * prec_mass * 1e-6

        mass_n = torch.zeros((eff_bs,), dtype=self.float_dtype, device=device)
        mass_c = torch.zeros((eff_bs,), dtype=self.float_dtype, device=device)
        len_n = torch.zeros((eff_bs,), dtype=torch.long, device=device)
        len_c = torch.zeros((eff_bs,), dtype=torch.long, device=device)
        log_probs = torch.zeros((eff_bs,), dtype=torch.float32, device=device)
        dead_beams = torch.zeros((eff_bs,), dtype=torch.bool, device=device)

        beam_seq_n: List[List[int]] = [[] for _ in range(eff_bs)]
        beam_seq_c: List[List[int]] = [[] for _ in range(eff_bs)]
        beam_tok_lps: List[List[float]] = [[] for _ in range(eff_bs)]
        completed_map: List[Dict[str, Dict[str, Any]]] = [{} for _ in range(batch_size)]

        term_idx = self.terminal_residue_indices.to(device)
        supp_idx = self.suppressed_residue_indices.to(device)
        term_mask_v = torch.zeros((V,), dtype=torch.bool, device=device)
        if term_idx.numel() > 0:
            term_mask_v[term_idx] = True

        for step in range(max_length):
            if dead_beams.all():
                break
            all_done = True
            for b in range(batch_size):
                valid_hits = [v["prediction_log_probability"] for v in completed_map[b].values() if v["meets_precursor"]]
                if len(valid_hits) < beam_size:
                    all_done = False
                    break
                valid_hits.sort(reverse=True)
                kth_score = valid_hits[beam_size - 1]
                active_slice = ~dead_beams[b * beam_size : (b + 1) * beam_size]
                if active_slice.any():
                    if float(log_probs[b * beam_size : (b + 1) * beam_size][active_slice].max().item()) > kth_score:
                        all_done = False
                        break
            if all_done:
                break

            remaining_mass = target_mass - (mass_n + mass_c)
            if step == 0:
                lp_c = lp_c0.repeat_interleave(beam_size, dim=0)
                lp_n = lp_n0.repeat_interleave(beam_size, dim=0)
            else:
                max_c = int(len_c.max().item())
                max_n = int(len_n.max().item())
                y_c = torch.zeros((eff_bs, max_c), dtype=torch.long, device=device) if max_c > 0 else None
                y_n = torch.zeros((eff_bs, max_n), dtype=torch.long, device=device) if max_n > 0 else None
                for bi in range(eff_bs):
                    if beam_seq_c[bi]:
                        y_c[bi, : len(beam_seq_c[bi])] = torch.tensor(beam_seq_c[bi], dtype=torch.long, device=device)
                    if beam_seq_n[bi]:
                        y_n[bi, : len(beam_seq_n[bi])] = torch.tensor(beam_seq_n[bi], dtype=torch.long, device=device)
                lp_c, lp_n = self.model.score_dual_step(
                    y_c, len_c, y_n, len_n, remaining_mass, prec_exp, mem_exp, mass_c=mass_c, mass_n=mass_n
                )

            meets_prec = torch.zeros((eff_bs,), dtype=torch.bool, device=device)
            adj_remaining = remaining_mass.clone()
            for j in range(0, max_isotope + 1):
                iso = CARBON_MASS_DELTA * j
                hit = ((remaining_mass - iso) < mass_tol_delta) & ((remaining_mass - iso) > -mass_tol_delta)
                meets_prec = meets_prec | hit
                if hit.any() and j > 0:
                    adj_remaining[hit] = remaining_mass[hit] - iso

            valid_base = self._valid_branch_mask(adj_remaining, mass_tol_delta, len_n == 0, max_isotope)
            lp_c_filt = lp_c.clone()
            lp_n_filt = lp_n.clone()
            lp_c_filt[~valid_base] = -float("inf")
            lp_n_filt[~valid_base] = -float("inf")
            for mat in (lp_c_filt, lp_n_filt):
                mat[:, self.pad_idx] = -float("inf")
                mat[:, self.sos_idx] = -float("inf")
                mat[:, self.eos_idx] = -float("inf")
                if supp_idx.numel() > 0:
                    mat[:, supp_idx] = -float("inf")
            if self.disable_terminal_residues_anywhere and term_idx.numel() > 0:
                lp_c_filt[:, term_idx] = -float("inf")
                has_n = len_n > 0
                if has_n.any():
                    lp_n_filt[has_n[:, None] & term_mask_v[None, :]] = -float("inf")

            active_meet = meets_prec & (~dead_beams)
            if active_meet.any():
                for bi in active_meet.nonzero(as_tuple=False).squeeze(-1).tolist():
                    sp_idx = bi // beam_size
                    full_ids = beam_seq_n[bi] + list(reversed(beam_seq_c[bi]))
                    seq_toks = [self.model.residue_set.index_to_residue[x] for x in full_ids]
                    seq_str = "".join(seq_toks)
                    score_val = float(log_probs[bi].item())
                    if seq_str:
                        prev_rec = completed_map[sp_idx].get(seq_str)
                        if prev_rec is None or score_val > prev_rec["prediction_log_probability"]:
                            completed_map[sp_idx][seq_str] = {
                                "predictions": seq_toks,
                                "mass_error": float(adj_remaining[bi].item()),
                                "meets_precursor": True,
                                "prediction_log_probability": score_val,
                                "prediction_token_log_probabilities": list(beam_tok_lps[bi]),
                            }
                lp_c_filt[active_meet, :] = -float("inf")
                lp_n_filt[active_meet, :] = -float("inf")
            if dead_beams.any():
                lp_c_filt[dead_beams, :] = -float("inf")
                lp_n_filt[dead_beams, :] = -float("inf")

            # Parameter-free minimum conditional entropy end selection
            ent_c = _neg_entropy(lp_c_filt)
            ent_n = _neg_entropy(lp_n_filt)
            choose_n = ent_n > ent_c
            lp_c_filt[choose_n, :] = -float("inf")
            lp_n_filt[~choose_n, :] = -float("inf")

            joint_lp = torch.cat([lp_c_filt, lp_n_filt], dim=-1)
            cand_scores = (log_probs[:, None] + joint_lp).view(batch_size, beam_size, 2 * V)
            if step == 0 and beam_size > 1:
                cand_scores[:, 1:, :] = -float("inf")
            flat_scores = cand_scores.view(batch_size, beam_size * 2 * V)
            top_pool = min(beam_size * 12, beam_size * 2 * V)
            pool_vals, pool_idxs = flat_scores.topk(top_pool, dim=-1)

            chosen_parent: List[int] = []
            chosen_is_n: List[bool] = []
            chosen_tok: List[int] = []
            chosen_step_lp: List[float] = []
            chosen_dead: List[bool] = []
            new_seq_n: List[List[int]] = []
            new_seq_c: List[List[int]] = []
            new_tok_lps: List[List[float]] = []

            for b in range(batch_size):
                dedup_seen: set[Tuple[Tuple[int, ...], Tuple[int, ...]]] = set()
                picked = 0
                for val, idx in zip(pool_vals[b].tolist(), pool_idxs[b].tolist()):
                    if val == -float("inf"):
                        break
                    local_beam = idx // (2 * V)
                    action = idx % (2 * V)
                    is_n = action >= V
                    tok = action - V if is_n else action
                    p_idx = b * beam_size + local_beam
                    sn = list(beam_seq_n[p_idx])
                    sc = list(beam_seq_c[p_idx])
                    if is_n:
                        sn.append(tok)
                    else:
                        sc.append(tok)
                    sk = (tuple(sn), tuple(sc))
                    if sk in dedup_seen:
                        continue
                    dedup_seen.add(sk)
                    step_lp = float(joint_lp[p_idx, action].item())
                    chosen_parent.append(p_idx)
                    chosen_is_n.append(is_n)
                    chosen_tok.append(tok)
                    chosen_step_lp.append(step_lp)
                    chosen_dead.append(False)
                    new_seq_n.append(sn)
                    new_seq_c.append(sc)
                    new_tok_lps.append(list(beam_tok_lps[p_idx]) + [step_lp])
                    picked += 1
                    if picked == beam_size:
                        break
                while picked < beam_size:
                    p_idx = b * beam_size
                    chosen_parent.append(p_idx)
                    chosen_is_n.append(False)
                    chosen_tok.append(self.pad_idx)
                    chosen_step_lp.append(0.0)
                    chosen_dead.append(True)
                    new_seq_n.append(list(beam_seq_n[p_idx]))
                    new_seq_c.append(list(beam_seq_c[p_idx]))
                    new_tok_lps.append(list(beam_tok_lps[p_idx]))
                    picked += 1

            parent_t = torch.tensor(chosen_parent, dtype=torch.long, device=device)
            tok_t = torch.tensor(chosen_tok, dtype=torch.long, device=device)
            is_n_t = torch.tensor(chosen_is_n, dtype=torch.bool, device=device)
            step_lp_t = torch.tensor(chosen_step_lp, dtype=torch.float32, device=device)
            dead_beams = torch.tensor(chosen_dead, dtype=torch.bool, device=device)

            mass_n = mass_n[parent_t]
            mass_c = mass_c[parent_t]
            len_n = len_n[parent_t]
            len_c = len_c[parent_t]
            log_probs = log_probs[parent_t]

            is_res = ~dead_beams
            tok_mass = torch.where(is_res, res_masses_f64[tok_t], torch.zeros_like(mass_n))
            mass_n = torch.where(is_n_t, mass_n + tok_mass, mass_n)
            mass_c = torch.where(~is_n_t, mass_c + tok_mass, mass_c)
            len_n = len_n + (is_res & is_n_t).long()
            len_c = len_c + (is_res & (~is_n_t)).long()
            log_probs = log_probs + torch.where(is_res, step_lp_t, torch.zeros_like(step_lp_t))
            beam_seq_n = new_seq_n
            beam_seq_c = new_seq_c
            beam_tok_lps = new_tok_lps

        remaining_mass = target_mass - (mass_n + mass_c)
        for bi in range(eff_bs):
            if dead_beams[bi]:
                continue
            sp_idx = bi // beam_size
            rem = float(remaining_mass[bi].item())
            meets = any(abs(rem - CARBON_MASS_DELTA * j) < float(mass_tol_delta[bi].item()) for j in range(max_isotope + 1))
            if not meets and not self.keep_invalid_mass_sequences:
                continue
            full_ids = beam_seq_n[bi] + list(reversed(beam_seq_c[bi]))
            seq_toks = [self.model.residue_set.index_to_residue[x] for x in full_ids]
            seq_str = "".join(seq_toks)
            score_val = float(log_probs[bi].item())
            if seq_str:
                prev_rec = completed_map[sp_idx].get(seq_str)
                if (
                    prev_rec is None
                    or (meets and not prev_rec["meets_precursor"])
                    or (meets == prev_rec["meets_precursor"] and score_val > prev_rec["prediction_log_probability"])
                ):
                    completed_map[sp_idx][seq_str] = {
                        "predictions": seq_toks,
                        "mass_error": rem,
                        "meets_precursor": meets,
                        "prediction_log_probability": score_val,
                        "prediction_token_log_probabilities": list(beam_tok_lps[bi]),
                    }

        default_beam = {
            "predictions": [],
            "mass_error": -float("inf"),
            "meets_precursor": False,
            "prediction_log_probability": -float("inf"),
            "prediction_token_log_probabilities": [],
        }
        result: Dict[str, Any] = {
            "predictions": [],
            "prediction_log_probability": [],
            "prediction_token_log_probabilities": [],
        }
        if return_beam:
            for k in range(beam_size):
                result[f"predictions_beam_{k}"] = []
                result[f"predictions_log_probability_beam_{k}"] = []
                result[f"predictions_token_log_probabilities_beam_{k}"] = []
        for b in range(batch_size):
            beams = list(completed_map[b].values())
            beams.sort(key=lambda x: (x["meets_precursor"], x["prediction_log_probability"]), reverse=True)
            top_b = beams[:beam_size]
            while len(top_b) < beam_size:
                top_b.append(dict(default_beam))
            result["predictions"].append(top_b[0]["predictions"])
            result["prediction_log_probability"].append(top_b[0]["prediction_log_probability"])
            result["prediction_token_log_probabilities"].append(top_b[0]["prediction_token_log_probabilities"])
            if return_beam:
                for k in range(beam_size):
                    result[f"predictions_beam_{k}"].append("".join(top_b[k]["predictions"]))
                    result[f"predictions_log_probability_beam_{k}"].append(top_b[k]["prediction_log_probability"])
                    result[f"predictions_token_log_probabilities_beam_{k}"].append(top_b[k]["prediction_token_log_probabilities"])
        return result


@torch.no_grad()
def decode_shard(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    fm_meta = torch.load(ROOT / "weight/fm/instanovo-fm-v0.1.0.ckpt", map_location="cpu", weights_only=False)
    rs = ResidueSet(residue_masses=fm_meta["residues"], residue_remapping={"I": "L"})

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cargs = ckpt.get("args", {})
    dec_mode = ckpt.get("decoder_mode") or cargs.get("decoder_mode", "shared")
    model = SymDualSpecV3(
        residue_set=rs,
        fm_ckpt=None,
        decoder_mode=dec_mode,
        n_nar_layers=int(cargs.get("n_nar_layers", 6)),
        nar_canvas_layers=int(cargs.get("nar_canvas_layers", 6)),
        nar_dim=int(cargs.get("nar_dim", 768)),
        nar_n_head=int(cargs.get("nar_n_head", 12)),
        nar_dim_ff=int(cargs.get("nar_dim_ff", 2048)),
        detach_nar_to_ar=(not bool(cargs.get("no_detach_nar", False))),
        open_dual_only=(not bool(cargs.get("full_dual_schedule", False))),
        use_nar=(not bool(cargs.get("no_nar", False))),
        use_phys_refiner=(not bool(cargs.get("no_phys_refiner", False))),
        use_coord=(not bool(cargs.get("no_coord", False))),
        use_phys_kernel=(not bool(cargs.get("no_phys_kernel", False))),
    ).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    if args.disable_phys_kernel:
        model.use_phys_kernel = False
    print(
        f"[EVAL] Loaded SymDualSpecV3[{dec_mode}] from {args.ckpt} (step={ckpt.get('step')}, "
        f"nar={model.use_nar}, nar_L={model.nar_canvas_layers}, nar_d={model.nar_dim}, "
        f"n_nar_xattn={model.n_nar_layers}, detach={model.detach_nar_to_ar}, "
        f"open_dual={model.open_dual_only}, branch={args.branch_mode})",
        flush=True,
    )

    kn = Knapsack.from_file(str(ROOT / "knapsack_fm_v0.1.0"))
    dec = V3DualStreamDecoder(model, kn)

    proc = DownstreamDeNovoDataProcessor(
        residue_set=rs,
        n_peaks=args.n_peaks,
        min_mz=50.0,
        max_mz=2500.0,
        min_intensity=1e-6,
        remove_precursor_tol=2.0,
        use_spectrum_utils=False,
        normalize_mz=True,
        peak_ordering="sorted",
        annotated=False,
        return_str=False,
        reverse_peptide=True,
        add_eos=False,
    )

    if args.dataset == "hcfm":
        ds = load_dataset("parquet", data_files=args.input_parquet, split="train")
        total_n = len(ds)
        start = args.start if args.start >= 0 else 0
        end = args.end if args.end > 0 else total_n
        ds = ds.select(range(start, end))
        indices = list(range(start, end))
        truths = [ds[i]["sequence"] for i in range(len(ds))]
        loader = DataLoader(
            ds, batch_size=args.batch_size, shuffle=False, num_workers=4,
            collate_fn=lambda b: proc.collate_fn([proc.process_row(dict(r)) for r in b]),
        )
    else:
        tbl = pq.read_table(args.input_parquet)
        tbl = tbl.filter(pc.equal(tbl["species"], args.species))
        raw = [{**r, "orig_idx": idx, "norm_sequence": norm_seq(r["sequence"])} for idx, r in enumerate(tbl.to_pylist())]
        indices = [r["orig_idx"] for r in raw]
        truths = [r["norm_sequence"] for r in raw]

        class _DS(torch.utils.data.Dataset):
            def __len__(self): return len(raw)
            def __getitem__(self, i):
                r = raw[i]
                return proc.process_row({
                    "mz_array": r["mz_array"], "intensity_array": r["intensity_array"],
                    "precursor_mz": float(r["precursor_mz"]), "precursor_charge": int(r["precursor_charge"]),
                    "sequence": r["norm_sequence"],
                })

        loader = DataLoader(_DS(), batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=proc.collate_fn)

    rows_out: List[Dict[str, Any]] = []
    t0 = time.time()
    ptr = 0
    for b_idx, batch in enumerate(loader):
        sp = batch["spectra"].to(device, non_blocking=True)
        pr = batch["precursors"].to(device, non_blocking=True)
        p_safe = pr.clone()
        p_safe[:, 1] = p_safe[:, 1].clamp(1.0, 10.0)
        res = dec.decode(
            sp, p_safe, beam_size=5, max_length=42, mass_tolerance=50e-6, max_isotope=1,
            return_beam=True, branch_mode=args.branch_mode,
        )
        B = sp.shape[0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mem = model.encode_memories(sp, p_safe, None)
        sc_grid, sn_grid = [[] for _ in range(B)], [[] for _ in range(B)]
        for k in range(5):
            sk = [res[f"predictions_beam_{k}"][bi] for bi in range(B)]
            sc_k, sn_k = model.score_pure_directions(sk, p_safe, mem)
            for bi in range(B):
                sc_grid[bi].append(sc_k[bi])
                sn_grid[bi].append(sn_k[bi])

        for bi in range(B):
            bs = [res[f"predictions_beam_{k}"][bi] for k in range(5)]
            blps = [float(res[f"predictions_log_probability_beam_{k}"][bi]) for k in range(5)]
            bidir = [0.5 * (sc_grid[bi][k] + sn_grid[bi][k]) if bs[k] else -1e9 for k in range(5)]
            pure_c = [sc_grid[bi][k] if bs[k] else -1e9 for k in range(5)]
            pure_n = [sn_grid[bi][k] if bs[k] else -1e9 for k in range(5)]
            best_bidir = max(range(5), key=lambda k: bidir[k])
            best_purec = max(range(5), key=lambda k: pure_c[k])
            rec: Dict[str, Any] = {
                "orig_idx": indices[ptr],
                "truth": truths[ptr],
                "charge": int(round(float(p_safe[bi, 1].item()))),
                "precursor_mz": float(p_safe[bi, 2].item()),
                "pred_beam0": bs[0],
                "lp_beam0": blps[0],
                "pred_bidir": bs[best_bidir],
                "lp_bidir": bidir[best_bidir],
                "pred_purec": bs[best_purec],
                "lp_purec": pure_c[best_purec],
            }
            for k in range(5):
                rec[f"beam_{k}"] = bs[k]
                rec[f"beam_lp_{k}"] = blps[k]
                rec[f"beam_bidir_{k}"] = bidir[k]
            rows_out.append(rec)
            ptr += 1

        if (b_idx + 1) % 30 == 0 or ptr == len(truths):
            dt = time.time() - t0
            print(f"[{args.tag}] {ptr}/{len(truths)} ({ptr/max(dt,1e-6):.2f} spec/s)", flush=True)

    out_p = Path(args.out_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows_out), out_p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["decode", "score"], required=True)
    ap.add_argument("--dataset", choices=["hcfm", "nine"], default="hcfm")
    ap.add_argument("--input_parquet", type=str, default="")
    ap.add_argument("--species", type=str, default="")
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--start", type=int, default=-1)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--n_peaks", type=int, default=200)
    ap.add_argument("--branch_mode", type=str, default="best_end_per_beam")
    ap.add_argument("--disable_phys_kernel", action="store_true")
    ap.add_argument("--tag", type=str, default="v3")
    ap.add_argument("--out_parquet", type=str, default="")
    ap.add_argument("--score_files", nargs="+", default=[])
    ap.add_argument("--out_json", type=str, default="")
    args = ap.parse_args()
    if args.mode == "decode":
        decode_shard(args)
    else:
        score_files(args.score_files, args.out_json)


if __name__ == "__main__":
    main()
