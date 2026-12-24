"""Adaptive Knapsack Beam Search Decoder for Gate-Free Dual-Stream v2."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

from fm_in12_dual_stream_v2_model import FMIn12DualStreamV2
from instanovo.constants import CARBON_MASS_DELTA, H2O_MASS, PrecursorDimension
from instanovo.inference.knapsack import Knapsack


class DualStreamKnapsackBeamSearchDecoder:
    """Knapsack beam search over pure decoupled C-Stream and N-Stream."""

    def __init__(
        self,
        model: FMIn12DualStreamV2,
        knapsack: Knapsack,
        suppressed_residues: Optional[List[str]] = None,
        disable_terminal_residues_anywhere: bool = True,
        keep_invalid_mass_sequences: bool = True,
        float_dtype: torch.dtype = torch.float64,
        knapsack_isotope_aware: bool = False,
    ) -> None:
        self.model = model
        self.knapsack = knapsack
        self.chart = torch.tensor(self.knapsack.chart)
        self.mass_scale = knapsack.mass_scale
        self.disable_terminal_residues_anywhere = disable_terminal_residues_anywhere
        self.keep_invalid_mass_sequences = keep_invalid_mass_sequences
        self.float_dtype = float_dtype
        self.knapsack_isotope_aware = knapsack_isotope_aware

        rs = model.residue_set
        self.vocab_size = len(rs)
        self.pad_idx = int(rs.PAD_INDEX)
        self.sos_idx = int(rs.SOS_INDEX)
        self.eos_idx = int(rs.EOS_INDEX)

        self.residue_masses = torch.zeros((self.vocab_size,), dtype=self.float_dtype)
        terminal_idx: List[int] = []
        suppressed_idx: List[int] = []
        neg_offsets: List[float] = [0.0]
        suppressed = list(suppressed_residues or [])

        for i, residue in enumerate(rs.vocab):
            if residue in rs.special_tokens:
                continue
            self.residue_masses[i] = rs.get_mass(residue)
            if not residue[0].isalpha():
                terminal_idx.append(i)
            if self.residue_masses[i] < 0:
                neg_offsets.append(float(self.residue_masses[i]))
            if residue in suppressed:
                suppressed_idx.append(i)

        self.terminal_residue_indices = torch.tensor(terminal_idx, dtype=torch.long)
        self.suppressed_residue_indices = torch.tensor(suppressed_idx, dtype=torch.long)
        self.residue_target_offsets = torch.tensor(neg_offsets, dtype=self.float_dtype)

    def _filter_knapsack(self, remaining_mass: torch.Tensor, mass_target_delta: torch.Tensor) -> torch.Tensor:
        self.chart = self.chart.to(remaining_mass.device)
        vocab_size = self.chart.shape[1]
        lower_bound = ((remaining_mass - mass_target_delta).unsqueeze(1) * self.mass_scale).round().long().clamp(min=0)
        upper_bound = (
            ((remaining_mass + mass_target_delta).unsqueeze(1) * self.mass_scale)
            .round()
            .long()
            .clamp(min=0, max=self.chart.shape[0] - 1)
        )
        max_span = int((upper_bound - lower_bound + 1).max().item())
        if max_span <= 0:
            return torch.zeros((remaining_mass.shape[0], vocab_size), dtype=torch.bool, device=remaining_mass.device)
        span_indices = torch.arange(max_span, device=remaining_mass.device).view(1, 1, -1)
        mass_indices = (lower_bound.unsqueeze(-1) + span_indices).clamp(0, self.chart.shape[0] - 1)
        span_lengths = (upper_bound - lower_bound + 1).unsqueeze(-1)
        span_mask = (span_indices - lower_bound.unsqueeze(-1)) < span_lengths
        chart_vals = self.chart[mass_indices, torch.arange(vocab_size, device=remaining_mass.device).view(1, -1, 1)]
        return (chart_vals & span_mask).any(dim=-1)

    def _valid_branch_mask(
        self,
        remaining_mass: torch.Tensor,
        mass_target_delta: torch.Tensor,
        allow_neg_offset: torch.Tensor,
        max_isotope: int,
    ) -> torch.Tensor:
        eff_bs = remaining_mass.shape[0]
        device = remaining_mass.device
        rm_exp = remaining_mass[:, None].expand(eff_bs, self.vocab_size)
        tol_exp = mass_target_delta[:, None].expand(eff_bs, self.vocab_size)
        res_delta = self.residue_masses.to(device).expand(eff_bs, self.vocab_size)

        valid_mass = (rm_exp - res_delta) > -tol_exp
        for offset in self.residue_target_offsets.tolist():
            for j in range(0, max_isotope + 1):
                iso = CARBON_MASS_DELTA * j
                hit = ((rm_exp - res_delta) < (tol_exp + iso + offset)) & ((rm_exp - res_delta) > (-tol_exp + iso + offset))
                if offset < 0:
                    hit = hit & allow_neg_offset[:, None]
                valid_mass = valid_mass | hit

        if not self.knapsack_isotope_aware:
            return valid_mass & self._filter_knapsack(remaining_mass, mass_target_delta)
        knap_ok = self._filter_knapsack(remaining_mass, mass_target_delta)
        for j in range(1, max_isotope + 1):
            knap_ok = knap_ok | self._filter_knapsack(
                (remaining_mass - CARBON_MASS_DELTA * j).clamp(min=0.0), mass_target_delta
            )
        return valid_mass & knap_ok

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
        batch_size = spectra.shape[0]
        eff_bs = batch_size * beam_size
        device = spectra.device
        V = self.vocab_size

        res_masses_f64 = self.residue_masses.to(device)
        p_safe = precursors.clone()
        p_safe[:, 1] = p_safe[:, 1].clamp(1.0, 10.0)

        mem_raw, lp_c0, lp_n0 = self.model.init_dual(spectra, p_safe)
        is_dict_mem = isinstance(mem_raw, dict)
        if is_dict_mem:
            mem_exp = {
                k: v.repeat_interleave(beam_size, dim=0) if isinstance(v, torch.Tensor) else v
                for k, v in mem_raw.items()
            }
        else:
            x_c_mem, x_n_mem, x_mask, h_nar, nar_mask = mem_raw
            xc_exp = x_c_mem.repeat_interleave(beam_size, dim=0)
            xn_exp = x_n_mem.repeat_interleave(beam_size, dim=0)
            xm_exp = x_mask.repeat_interleave(beam_size, dim=0)
            hn_exp = h_nar.repeat_interleave(beam_size, dim=0)
            nm_exp = nar_mask.repeat_interleave(beam_size, dim=0)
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
                    max_act = float(log_probs[b * beam_size : (b + 1) * beam_size][active_slice].max().item())
                    if max_act > kth_score:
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
                if is_dict_mem:
                    lp_c, lp_n = self.model.score_dual_step(
                        y_c, len_c, y_n, len_n, remaining_mass, prec_exp, mem_exp, mass_c=mass_c, mass_n=mass_n
                    )
                else:
                    lp_c, lp_n = self.model.score_dual_step(
                        y_c, len_c, y_n, len_n, remaining_mass, prec_exp, xc_exp, xn_exp, xm_exp, hn_exp, nm_exp
                    )

            meets_prec = torch.zeros((eff_bs,), dtype=torch.bool, device=device)
            adj_remaining = remaining_mass.clone()
            for j in range(0, max_isotope + 1):
                iso = CARBON_MASS_DELTA * j
                hit = ((remaining_mass - iso) < mass_tol_delta) & ((remaining_mass - iso) > -mass_tol_delta)
                meets_prec = meets_prec | hit
                if hit.any() and j > 0:
                    adj_remaining[hit] = remaining_mass[hit] - iso

            allow_neg_n = len_n == 0
            valid_base = self._valid_branch_mask(adj_remaining, mass_tol_delta, allow_neg_n, max_isotope)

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

            if branch_mode == "best_end_per_beam":
                max_c = lp_c_filt.max(dim=-1).values
                max_n = lp_n_filt.max(dim=-1).values
                choose_n = max_n > max_c
                lp_c_filt[choose_n, :] = -float("inf")
                lp_n_filt[~choose_n, :] = -float("inf")
            elif branch_mode == "alt":
                if step % 2 == 0:
                    has_c = lp_c_filt.max(dim=-1).values > -float("inf")
                    lp_n_filt[has_c, :] = -float("inf")
                else:
                    has_n = lp_n_filt.max(dim=-1).values > -float("inf")
                    lp_c_filt[has_n, :] = -float("inf")
            elif branch_mode == "c_only":
                lp_n_filt[:, :] = -float("inf")
            elif branch_mode == "n_only":
                lp_c_filt[:, :] = -float("inf")
            elif branch_mode == "joint":
                pass
            else:
                raise ValueError(f"Unknown branch_mode: {branch_mode}")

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

                    state_key = (tuple(sn), tuple(sc))
                    if state_key in dedup_seen:
                        continue
                    dedup_seen.add(state_key)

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
