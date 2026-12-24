"""Strict CPU numerical equivalence test: SymDualSpec (orig) vs SymDualSpecFast."""

import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "instanovo-fm" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from instanovo.utils.residues import ResidueSet
from sym_dual_spec_v1fix_model import SymDualSpec
from sym_dual_spec_v1fix_fast_model import SymDualSpecFast, sample_uniform_triangle_schedule_gpu
from fm_in12_dual_stream_v3_model import sample_uniform_triangle_schedule
from train_sym_dual_spec_v1fix_fast import FastModelEMA, _split_intra_step_sorted


def main() -> None:
    torch.manual_seed(0)
    fm_meta = torch.load(ROOT / "weight/fm/instanovo-fm-v0.1.0.ckpt", map_location="cpu", weights_only=False)
    rs = ResidueSet(residue_masses=fm_meta["residues"], residue_remapping={"I": "L"})

    # 1. Exact state_dict parity (dropout=0 for deterministic forward/backward diff)
    m_ref = SymDualSpec(residue_set=rs, fm_ckpt=None, decoder_mode="shared", dropout=0.0, use_bf16=False)
    m_fast = SymDualSpecFast(
        residue_set=rs, fm_ckpt=None, decoder_mode="shared", dropout=0.0, use_bf16=False,
        use_grad_ckpt=False, merge_cn_decoder=True,
    )
    sd_ref = m_ref.state_dict()
    sd_fast = m_fast.state_dict()
    assert list(sd_ref.keys()) == list(sd_fast.keys()), "state_dict keys mismatch!"
    m_fast.load_state_dict(sd_ref, strict=True)
    m_ref.set_encoder_trainable(True)
    m_fast.set_encoder_trainable(True)
    m_ref.train()
    m_fast.train()
    print(f"[PASS 1] state_dict exact match: {len(sd_ref)} tensors")

    # 2. Synthetic batch with mixed lengths & peak padding
    B, Lp, Lpep = 4, 60, 14
    sp = torch.rand(B, Lp, 2)
    sp[:, :, 0] = sp[:, :, 0] * 0.8 + 0.05
    sm = torch.zeros(B, Lp, dtype=torch.bool)
    real_p = [25, 40, 55, 60]
    for b, rp in enumerate(real_p):
        if rp < Lp:
            sp[b, rp:, :] = 0.0
            sm[b, rp:] = True
    pr = torch.tensor([[1200.0, 2.0, 600.5], [950.0, 2.0, 475.5], [1500.0, 3.0, 500.5], [1100.0, 2.0, 550.5]])
    pep = torch.zeros(B, Lpep, dtype=torch.long)
    tl = torch.tensor([8, 11, 14, 6], dtype=torch.long)
    for b, L in enumerate(tl.tolist()):
        pep[b, :L] = torch.randint(4, len(rs) - 1, (L,))

    # 3. Deterministic alt forward + backward equivalence (covers refiner, NAR, merged 2B dec, fast meeting, phys_kernel)
    out_r = m_ref(sp, pr, sm, pep, tl, eval_mode="alt")
    out_f = m_fast(sp, pr, sm, pep, tl, eval_mode="alt")
    loss_r, st_r = m_ref.compute_loss(out_r, precursors=pr, target_lengths=tl, swap_weight=0.0)
    loss_f, st_f = m_fast.compute_loss(out_f, precursors=pr, target_lengths=tl, swap_weight=0.0)

    for k in ("logits_c_pure", "logits_n_pure", "logits_c_dual", "logits_n_dual", "nar_ctc_logits", "peptides_fwd"):
        diff = (out_r[k].float() - out_f[k].float()).abs().max().item()
        assert diff < 1e-4, f"{k} max diff too large: {diff}"
        print(f"  [fwd] {k:16s} max_abs_diff={diff:.2e}")
    print(f"  [loss] ref={loss_r.item():.6f} fast={loss_f.item():.6f} diff={abs(loss_r.item()-loss_f.item()):.2e}")

    loss_r.backward()
    loss_f.backward()
    max_gd = 0.0
    worst_name = ""
    for (n, pr_t), (_, pf_t) in zip(m_ref.named_parameters(), m_fast.named_parameters()):
        if pr_t.grad is None and pf_t.grad is None:
            continue
        assert (pr_t.grad is not None) and (pf_t.grad is not None), f"grad presence mismatch on {n}"
        gd = (pr_t.grad - pf_t.grad).abs().max().item()
        if gd > max_gd:
            max_gd = gd
            worst_name = n
    assert max_gd < 1e-4, f"grad max diff too large: {max_gd} on {worst_name}"
    print(f"[PASS 2] Backward exact match across all trainable params: max_grad_diff={max_gd:.2e} ({worst_name})")

    # 4. GPU-vectorized triangle schedule statistical & validity check
    pep_fwd = m_fast.reverse_sequences(pep, tl)
    sc = sample_uniform_triangle_schedule_gpu(pep_fwd, tl, pr, m_fast.res_masses, m_fast.eos_idx, max_states=16)
    assert sc["idx_c"].shape == (B, 16)
    for b in range(B):
        assert sc["idx_c"][b, 0].item() == 0 and sc["idx_n"][b, 0].item() == 0
        assert ((sc["idx_c"][b] + sc["idx_n"][b]) <= tl[b]).all()
    print("[PASS 3] Vectorized triangle schedule invariants verified (step-0=0,0; i+j<=L)")

    # 5. FastModelEMA parity test
    ema_r = FastModelEMA(m_ref, decay=0.999)
    # Compare against scalar reference
    ref_shadow = {k: p.detach().float().clone() for k, p in m_ref.named_parameters() if p.is_floating_point()}
    m_ref.set_encoder_trainable(False)
    ema_r.update(m_ref)
    d = min(0.999, 2.0 / 11.0)
    max_ed = 0.0
    for k, p in m_ref.named_parameters():
        if p.requires_grad and k in ref_shadow:
            ref_shadow[k].mul_(d).add_(p.detach().float(), alpha=1.0 - d)
        max_ed = max(max_ed, (ema_r.shadow[k] - ref_shadow[k]).abs().max().item())
    assert max_ed < 1e-6, f"EMA diff={max_ed}"
    print(f"[PASS 4] FastModelEMA exact parity: max_diff={max_ed:.2e}")

    # 6. intra_step_sort preservation check
    b1 = {"spectra": sp[:2], "precursors": pr[:2], "spectra_mask": sm[:2], "peptides": pep[:2], "target_lengths": tl[:2]}
    b2 = {"spectra": sp[2:], "precursors": pr[2:], "spectra_mask": sm[2:], "peptides": pep[2:], "target_lengths": tl[2:]}
    ms = _split_intra_step_sorted([b1, b2], micro_bs=2)
    assert ms[0]["spectra"].shape[1] == 40 and ms[1]["spectra"].shape[1] == 60
    assert sorted(torch.cat([m["target_lengths"] for m in ms]).tolist()) == sorted(tl.tolist())
    print(f"[PASS 5] intra_step_sort lossless trim verified: micro Lp={[m['spectra'].shape[1] for m in ms]}, L={[m['peptides'].shape[1] for m in ms]}")
    print("ALL EQUIVALENCE TESTS PASSED!")


if __name__ == "__main__":
    main()
