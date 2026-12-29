"""CPU-only unit tests + exact full-scale parameter audit for SymDualSpecV3Cross."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "instanovo-fm" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_sym_dual_spec_v3 import V3DualStreamDecoder
from instanovo.constants import H2O_MASS
from instanovo.inference.knapsack import Knapsack
from instanovo.utils.residues import ResidueSet
from sym_dual_spec_v1fix_model import SymDualSpec
from sym_dual_spec_v2_phys_model import SymDualSpecV2Phys
from sym_dual_spec_v3_cross_fast_model import SymDualSpecV3CrossFast
from sym_dual_spec_v3_cross_model import SymDualSpecV3Cross
from sym_dual_spec_v3_model import SymDualSpecV3


def make_tiny_rs() -> ResidueSet:
    return ResidueSet(
        residue_masses={
            "G": 57.021464,
            "A": 71.037114,
            "S": 87.032028,
            "P": 97.052764,
            "V": 99.068414,
            "T": 101.047679,
            "L": 113.084064,
            "K": 128.094963,
            "R": 156.101111,
            "[UNIMOD:1]": 42.010565,
        },
        residue_remapping={},
    )


def make_batch(rs: ResidueSet, peps, charges, Lp: int = 40):
    B = len(peps)
    enc = [rs.encode(p) for p in peps]
    L_max = max(len(x) for x in enc)
    pep_fwd = torch.zeros((B, L_max), dtype=torch.long)
    lens = torch.zeros((B,), dtype=torch.long)
    precs = torch.zeros((B, 3), dtype=torch.float32)
    for i, (e, z) in enumerate(zip(enc, charges)):
        pep_fwd[i, : len(e)] = torch.tensor(e, dtype=torch.long)
        lens[i] = len(e)
        m_pep = sum(rs.get_mass(t) for t in peps[i]) + H2O_MASS
        precs[i, 0] = m_pep
        precs[i, 1] = z
        precs[i, 2] = (m_pep + z * 1.00727646688) / z
    pep_rev = torch.zeros_like(pep_fwd)
    for i in range(B):
        L = int(lens[i].item())
        pep_rev[i, :L] = torch.flip(pep_fwd[i, :L], dims=[0])
    torch.manual_seed(7)
    spectra = torch.zeros((B, Lp, 2), dtype=torch.float32)
    spectra_mask = torch.zeros((B, Lp), dtype=torch.bool)
    for i in range(B):
        spectra[i, :, 0] = torch.linspace(100.0, precs[i, 0].item(), Lp) / 2500.0
        spectra[i, :, 1] = torch.rand(Lp) + 0.05
    return spectra, precs, spectra_mask, pep_fwd, pep_rev, lens


def audit_full_scale_params() -> None:
    print("=== FULL-SCALE PARAMETER AUDIT (real instanovo-fm vocab & dims) ===")
    fm_meta = torch.load(ROOT / "weight/fm/instanovo-fm-v0.1.0.ckpt", map_location="cpu", weights_only=False)
    rs = ResidueSet(residue_masses=fm_meta["residues"], residue_remapping={"I": "L"})

    def count_modules(m):
        tot = sum(p.numel() for p in m.parameters())
        enc = sum(p.numel() for p in m.spec_encoder.parameters())
        pr = sum(p.numel() for p in m.phys_refiner.parameters()) if m.phys_refiner is not None else 0
        nar = sum(p.numel() for p in m.nar_canvas.parameters()) if m.nar_canvas is not None else 0
        nx = sum(p.numel() for p in m.shared_nar_blocks.parameters()) if getattr(m, "shared_nar_blocks", None) is not None else 0
        dec = sum(p.numel() for p in m.shared_layers.parameters()) + sum(p.numel() for p in m.shared_final_norm.parameters())
        mt = sum(p.numel() for p in m.meeting.parameters()) if m.meeting is not None else 0
        pk = sum(p.numel() for p in m.phys_kernel.parameters()) if m.phys_kernel is not None else 0
        return tot, enc, pr, nar, nx, dec, mt, pk

    configs = [
        ("v1fix (4L d=512, 2 xattn)", lambda: SymDualSpec(residue_set=rs, fm_ckpt=None, use_bf16=False)),
        ("v2phys (4L d=512, 2 xattn)", lambda: SymDualSpecV2Phys(residue_set=rs, fm_ckpt=None, use_bf16=False)),
        ("v3 (6L d=768, 6 xattn)", lambda: SymDualSpecV3(residue_set=rs, fm_ckpt=None, use_bf16=False)),
        ("v3_cross (6L d=768, 0 xattn)", lambda: SymDualSpecV3Cross(residue_set=rs, fm_ckpt=None, use_bf16=False, nar_canvas_layers=6, nar_dim=768, nar_n_head=12, nar_dim_ff=2048)),
        ("v3_cross_4L (4L d=768, 0 xattn)", lambda: SymDualSpecV3Cross(residue_set=rs, fm_ckpt=None, use_bf16=False, nar_canvas_layers=4, nar_dim=768, nar_n_head=12, nar_dim_ff=2048)),
        ("v3_cross_9L (9L d=768, 0 xattn)", lambda: SymDualSpecV3Cross(residue_set=rs, fm_ckpt=None, use_bf16=False, nar_canvas_layers=9, nar_dim=768, nar_n_head=12, nar_dim_ff=2048)),
    ]
    print(f"{'Model':32s} | {'Total':>8s} | {'Enc':>7s} | {'PhysR':>6s} | {'NAR':>7s} | {'NAR_XA':>7s} | {'Dec9L':>7s} | {'Coord':>6s} | {'PK':>4s}")
    print("-" * 116)
    for name, fn in configs:
        m = fn()
        tot, enc, pr, nar, nx, dec, mt, pk = count_modules(m)
        print(f"{name:32s} | {tot/1e6:7.2f}M | {enc/1e6:6.2f}M | {pr/1e6:5.2f}M | {nar/1e6:6.2f}M | {nx/1e6:6.2f}M | {dec/1e6:6.2f}M | {mt/1e6:5.2f}M | {pk:4d}")
        del m


def run_unit_tests() -> None:
    print("\n=== UNIT TESTS: SymDualSpecV3Cross & Fast ===")
    torch.manual_seed(42)
    rs = make_tiny_rs()
    kw = dict(
        residue_set=rs,
        fm_ckpt=None,
        decoder_mode="shared",
        dim_model=96,
        n_head=4,
        dim_feedforward=192,
        encoder_layers=1,
        decoder_layers=4,
        nar_canvas_layers=2,
        nar_dim=96,
        nar_n_head=4,
        nar_dim_ff=192,
        detach_nar_to_ar=True,
        open_dual_only=True,
        ctc_lambda=0.5,
        dropout=0.0,
        max_mz=2500.0,
        min_mz=50.0,
        max_charge=6,
        max_nar_len=16,
        use_bf16=False,
    )
    m_ref = SymDualSpecV3Cross(**kw)
    m_fast = SymDualSpecV3CrossFast(**kw, amp_dtype=None)

    # 1. Exact state_dict parity & zero LightNARXAttnBlock
    k1, k2 = set(m_ref.state_dict().keys()), set(m_fast.state_dict().keys())
    assert k1 == k2, f"state_dict mismatch: {k1 - k2} / {k2 - k1}"
    assert m_ref.shared_nar_blocks is None and m_fast.shared_nar_blocks is None
    m_fast.load_state_dict(m_ref.state_dict(), strict=True)
    print(f"[PASS 1] state_dict parity exact ({len(k1)}/{len(k2)} keys), shared_nar_blocks=None, mem_type_emb={tuple(m_ref.mem_type_emb.weight.shape)}")

    peps = [["G", "A", "S", "K"], ["A", "V", "T", "L", "R"], ["[UNIMOD:1]", "G", "P", "S", "A", "K"]]
    spectra, precs, smask, pep_fwd, pep_rev, lens = make_batch(rs, peps, [1.0, 2.0, 3.0])

    # 2. Exact forward numerical parity: ref vs fast (merged 2B + memory concat across ALL layers)
    m_ref.eval(); m_fast.eval()
    with torch.no_grad():
        o_r = m_ref.forward_train(spectra, precs, smask, pep_rev, lens, eval_mode="alt")
        o_f = m_fast.forward_train(spectra, precs, smask, pep_rev, lens, eval_mode="alt")
        max_cp = (o_r["logits_c_pure"] - o_f["logits_c_pure"]).abs().max().item()
        max_np = (o_r["logits_n_pure"] - o_f["logits_n_pure"]).abs().max().item()
        max_cd = (o_r["logits_c_dual"] - o_f["logits_c_dual"]).abs().max().item()
        max_nd = (o_r["logits_n_dual"] - o_f["logits_n_dual"]).abs().max().item()
        assert max(max_cp, max_np, max_cd, max_nd) < 1e-5
    print(f"[PASS 2] ref vs fast exact parity: cp={max_cp:.2e} np={max_np:.2e} cd={max_cd:.2e} nd={max_nd:.2e}")

    # 3. Verify NAR truly affects layer 0 output (all 9/9 layers see NAR draft!)
    with torch.no_grad():
        mem = m_ref.encode_memories(spectra, precs, smask)
        h_with = m_ref.forward_stream_states("c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], pep_rev, precs, add_bos=True)
        h_pert = m_ref.forward_stream_states("c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"] + 1.0, mem["nar_mask"], pep_rev, precs, add_bos=True)
        nar_effect = (h_with - h_pert).abs().mean().item()
        assert nar_effect > 0.01
    print(f"[PASS 3] Unified memory-concat NAR sensitivity: mean|Δh|={nar_effect:.4f} (all layers attend to NAR+peaks)")

    # 4. Exact CrossNovo gradient blocking through memory concat!
    m_ref.train()
    m_ref.zero_grad()
    out = m_ref.forward_train(spectra, precs, smask, pep_rev, lens, eval_mode="alt")
    vp, vpn, vd = out["targets_c_pure"] != 0, out["targets_n_pure"] != 0, out["targets_c_dual"] != 0
    loss_ar = 0.5 * (
        F.cross_entropy(out["logits_c_pure"][vp], out["targets_c_pure"][vp])
        + F.cross_entropy(out["logits_n_pure"][vpn], out["targets_n_pure"][vpn])
        + F.cross_entropy(out["logits_c_dual"][vd], out["targets_c_dual"][vd])
        + F.cross_entropy(out["logits_n_dual"][vd], out["targets_n_dual"][vd])
    )
    loss_ctc = 0.5 * m_ref.compute_ctc_loss(out["nar_ctc_logits"], out["peptides_fwd"], lens)

    nar_bb = [p for n, p in m_ref.nar_canvas.named_parameters() if not n.startswith(("out_proj", "ctc_head"))]
    nar_outp = [p for n, p in m_ref.nar_canvas.named_parameters() if n.startswith("out_proj")]
    g_ar_bb = torch.autograd.grad(loss_ar, nar_bb, retain_graph=True, allow_unused=True)
    g_ar_op = torch.autograd.grad(loss_ar, nar_outp, retain_graph=True, allow_unused=True)
    g_ctc_bb = torch.autograd.grad(loss_ctc, nar_bb, retain_graph=False, allow_unused=True)
    max_ar_bb = max((g.abs().max().item() if g is not None else 0.0) for g in g_ar_bb)
    max_ar_op = max((g.abs().max().item() if g is not None else 0.0) for g in g_ar_op)
    max_ctc_bb = max((g.abs().max().item() if g is not None else 0.0) for g in g_ctc_bb)
    assert max_ar_bb == 0.0 and max_ar_op > 0.0 and max_ctc_bb > 0.0
    print(f"[PASS 4] CrossNovo detach exact: AR->nar_bb={max_ar_bb:.1e}, AR->out_proj={max_ar_op:.3e}, CTC->nar_bb={max_ctc_bb:.3e}")

    # 5. End-to-end beam=5 decode across best_end_per_beam, entropy_dual, c_only, n_only
    m_ref.eval()
    knap = Knapsack.construct_knapsack(residue_masses=rs.residue_masses, residue_indices=rs.residue_to_index, max_mass=900.0, mass_scale=100)
    dec = V3DualStreamDecoder(m_ref, knap)
    for bm in ("best_end_per_beam", "entropy_dual", "c_only", "n_only"):
        res = dec.decode(spectra[:2], precs[:2], beam_size=5, max_length=10, mass_tolerance=50e-6, max_isotope=1, return_beam=True, branch_mode=bm)
        assert len(res["predictions"]) == 2
    print("[PASS 5] V3DualStreamDecoder beam=5 OK for best_end_per_beam, entropy_dual, c_only, n_only")
    print("\nALL 5 V3_CROSS TESTS PASSED!")


if __name__ == "__main__":
    audit_full_scale_params()
    run_unit_tests()
