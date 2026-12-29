"""CPU-only unit tests for SymDualSpecV2Phys (does not touch running GPUs)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "instanovo-fm" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dual_stream_knapsack_beam_search import DualStreamKnapsackBeamSearchDecoder
from instanovo.constants import H2O_MASS
from instanovo.inference.knapsack import Knapsack
from instanovo.utils.residues import ResidueSet
from sym_dual_spec_v1fix_model import SymDualSpec
from sym_dual_spec_v2_phys_model import (
    ChargeAwareExpandedSpectralKernelHead,
    SymDualSpecV2Phys,
)


def make_tiny_residue_set() -> ResidueSet:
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
            "[UNIMOD:1]": 42.010565,  # N-term Acetylation (must be excluded from valid_aa_mask)
        },
        residue_remapping={},
    )


def make_dummy_batch(rs: ResidueSet, B: int = 3, Lp: int = 40, device: str = "cpu"):
    # Three test peptides of different lengths and charges: z=1, z=2, z=3
    peps = [["G", "A", "S", "K"], ["A", "V", "T", "L", "R"], ["[UNIMOD:1]", "G", "P", "S", "A", "K"]]
    peps = peps[:B]
    charges = [1.0, 2.0, 3.0][:B]
    enc = [rs.encode(p) for p in peps]
    L_max = max(len(x) for x in enc)
    pep_fwd = torch.zeros((B, L_max), dtype=torch.long, device=device)
    lens = torch.zeros((B,), dtype=torch.long, device=device)
    precs = torch.zeros((B, 3), dtype=torch.float32, device=device)
    for i, (e, z) in enumerate(zip(enc, charges)):
        pep_fwd[i, : len(e)] = torch.tensor(e, dtype=torch.long, device=device)
        lens[i] = len(e)
        m_pep = sum(rs.get_mass(t) for t in peps[i]) + H2O_MASS
        precs[i, 0] = m_pep
        precs[i, 1] = z
        precs[i, 2] = (m_pep + z * 1.00727646688) / z
    # Reverse to match SymDualSpec forward_train input convention
    pep_rev = torch.zeros_like(pep_fwd)
    for i in range(B):
        L = int(lens[i].item())
        pep_rev[i, :L] = torch.flip(pep_fwd[i, :L], dims=[0])

    # Synthetic spectra with peak m/z normalized by 2500.0 (all >= 50 Da)
    spectra = torch.zeros((B, Lp, 2), dtype=torch.float32, device=device)
    spectra_mask = torch.ones((B, Lp), dtype=torch.bool, device=device)
    torch.manual_seed(0)
    for i in range(B):
        mzs = torch.linspace(100.0, precs[i, 0].item(), Lp) / 2500.0
        ints = torch.rand(Lp) + 0.05
        spectra[i, :, 0] = mzs
        spectra[i, :, 1] = ints
        spectra_mask[i, :] = False
    return spectra, precs, spectra_mask, pep_fwd, pep_rev, lens, ["".join(p) for p in peps]


def main() -> None:
    torch.manual_seed(42)
    device = "cpu"
    rs = make_tiny_residue_set()
    common = dict(
        residue_set=rs,
        fm_ckpt=None,
        decoder_mode="shared",
        dim_model=96,
        n_head=4,
        dim_feedforward=192,
        encoder_layers=1,
        decoder_layers=2,
        n_nar_layers=1,
        dropout=0.0,
        max_mz=2500.0,
        min_mz=50.0,
        max_charge=6,
        max_nar_len=16,
        use_bf16=False,
    )
    m_v1 = SymDualSpec(**common).to(device)
    m_v2 = SymDualSpecV2Phys(**common).to(device)

    p_v1 = sum(p.numel() for p in m_v1.parameters())
    p_v2 = sum(p.numel() for p in m_v2.parameters())
    assert not hasattr(m_v2.meeting, "joint_head_c"), "joint_head_c should be removed"
    assert not hasattr(m_v2.meeting, "joint_head_n"), "joint_head_n should be removed"
    print(f"[PASS 1] Params: v1fix={p_v1:,}, v2phys={p_v2:,}, delta={p_v2 - p_v1:+,} (joint_heads removed, +16 pk scalars)")

    # 2. Valid AA mask excludes N-term mod [UNIMOD:1]
    ntm_idx = rs.residue_to_index["[UNIMOD:1]"]
    assert m_v2.valid_aa_mask[ntm_idx].item() == 0.0
    assert m_v2.valid_aa_mask[rs.residue_to_index["A"]].item() == 1.0
    print(f"[PASS 2] valid_aa_mask excludes [UNIMOD:1] (idx={ntm_idx}), includes standard AAs")

    # 3. Exact zero-init parity: logits_dual == logits_pure at step 0
    spectra, precs, spectra_mask, pep_fwd, pep_rev, lens, seq_strs = make_dummy_batch(rs, B=3, Lp=40, device=device)
    m_v2.eval()
    with torch.no_grad():
        mem = m_v2.encode_memories(spectra, precs, spectra_mask)
        h_c_all = m_v2.forward_stream_states("c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], pep_rev, precs, add_bos=True)
        h_n_all = m_v2.forward_stream_states("n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], pep_fwd, precs, add_bos=True)
        dm = (precs[:, 0:1] - H2O_MASS).expand(3, 2)
        z = torch.zeros_like(dm)
        lc_d, ln_d = m_v2._run_meeting(h_c_all[:, :2], h_n_all[:, :2], dm, z, z, precs, mem)
        lc_p = m_v2.c_head(h_c_all[:, :2])
        ln_p = m_v2.n_head(h_n_all[:, :2])
        lc_p, ln_p = m_v2._apply_phys_kernel(lc_p, ln_p, z, z, precs, mem)
        diff_c = (lc_d - lc_p).abs().max().item()
        diff_n = (ln_d - ln_p).abs().max().item()
        assert diff_c == 0.0 and diff_n == 0.0, f"Expected exact 0.0 diff, got {diff_c}, {diff_n}"
    print(f"[PASS 3] Zero-init residual parity: max|dual - pure| = ({diff_c:.1e}, {diff_n:.1e})")

    # 4. Exact charge conservation in ChargeAwareExpandedSpectralKernelHead
    pk: ChargeAwareExpandedSpectralKernelHead = m_v2.phys_kernel
    with torch.no_grad():
        logits0 = torch.zeros((3, 2, len(rs)))
        mc0 = torch.zeros((3, 2))
        mn0 = torch.zeros((3, 2))
        # Set ONLY 2+ and 3+ weights nonzero
        pk.w_c.zero_()
        pk.w_n.zero_()
        base_c, base_n = pk(logits0, logits0, mc0, mn0, precs[:, 0], precs[:, 1], mem["mz_da"], mem["r_k"], mem["pad_mask"])

        # Enable ONLY 2+ channels (idx 1, 6)
        pk.w_c[1] = 1.0
        pk.w_c[6] = 1.0
        pk.w_n[1] = 1.0
        pk.w_n[6] = 1.0
        o2_c, o2_n = pk(logits0, logits0, mc0, mn0, precs[:, 0], precs[:, 1], mem["mz_da"], mem["r_k"], mem["pad_mask"])
        assert (o2_c[0] - base_c[0]).abs().max().item() == 0.0, "z=1 must not activate 2+ C channels"
        assert (o2_n[0] - base_n[0]).abs().max().item() == 0.0, "z=1 must not activate 2+ N channels"
        assert (o2_c[1] - base_c[1]).abs().max().item() > 0.0, "z=2 should activate 2+ C channels"
        assert (o2_c[2] - base_c[2]).abs().max().item() > 0.0, "z=3 should activate 2+ C channels"

        # Enable ONLY 3+ channels (idx 2, 7)
        pk.w_c.zero_()
        pk.w_n.zero_()
        pk.w_c[2] = 1.0
        pk.w_c[7] = 1.0
        pk.w_n[2] = 1.0
        pk.w_n[7] = 1.0
        o3_c, o3_n = pk(logits0, logits0, mc0, mn0, precs[:, 0], precs[:, 1], mem["mz_da"], mem["r_k"], mem["pad_mask"])
        assert (o3_c[0] - base_c[0]).abs().max().item() == 0.0, "z=1 must not activate 3+ C channels"
        assert (o3_c[1] - base_c[1]).abs().max().item() == 0.0, "z=2 must not activate 3+ C channels"
        assert (o3_n[1] - base_n[1]).abs().max().item() == 0.0, "z=2 must not activate 3+ N channels"
        assert (o3_c[2] - base_c[2]).abs().max().item() > 0.0, "z=3 should activate 3+ C channels"
        assert (o3_n[2] - base_n[2]).abs().max().item() > 0.0, "z=3 should activate 3+ N channels"

        # Verify N-term mod token receives exact 0.0 physics score shift
        assert o2_c[:, :, ntm_idx].abs().max().item() == 0.0
        assert o3_n[:, :, ntm_idx].abs().max().item() == 0.0
        # Test train/eval unified physics consistency on pure head
        pk.w_c.fill_(0.2)
        pk.w_n.fill_(0.15)
        out_eval = m_v2.forward_train(spectra, precs, spectra_mask, pep_rev, lens, eval_mode="c_only")
        sc_p, sn_p = m_v2.score_pure_directions(seq_strs, precs, out_eval["mem"])
        lp_c_tr = F.log_softmax(out_eval["logits_c_pure"].float(), dim=-1)
        lp_n_tr = F.log_softmax(out_eval["logits_n_pure"].float(), dim=-1)
        max_sc_diff = 0.0
        for b in range(3):
            L = int(lens[b].item())
            tc = pep_rev[b, :L]
            tn = pep_fwd[b, :L]
            s_c = sum(lp_c_tr[b, t, tc[t]].item() for t in range(L))
            s_n = sum(lp_n_tr[b, t, tn[t]].item() for t in range(L))
            max_sc_diff = max(max_sc_diff, abs(s_c - sc_p[b]), abs(s_n - sn_p[b]))
        assert max_sc_diff < 1e-4, f"Train/eval pure mismatch: {max_sc_diff}"
    print(f"[PASS 4] Charge conservation (z=1/2/3), valid_ion/NTM=0, train/eval pure parity (max_diff={max_sc_diff:.2e})")

    # 5. Gradient flow verification (step 1: res_c/n & w_c/n; step 2: coordinator layers)
    with torch.no_grad():
        pk.w_c.zero_()
        pk.w_n.zero_()
    m_v2.train()
    opt = torch.optim.AdamW([p for p in m_v2.parameters() if p.requires_grad], lr=1e-2)
    out1 = m_v2.forward_train(spectra, precs, spectra_mask, pep_rev, lens)
    loss1, stats1 = m_v2.compute_loss(out1, precursors=precs, target_lengths=lens, swap_weight=0.0)
    assert torch.isfinite(loss1), f"Non-finite loss1: {loss1}"
    loss1.backward()
    rc_g1 = m_v2.meeting.res_c.weight.grad.abs().max().item()
    rn_g1 = m_v2.meeting.res_n.weight.grad.abs().max().item()
    wc_g1 = m_v2.phys_kernel.w_c.grad.abs().max().item()
    wn_g1 = m_v2.phys_kernel.w_n.grad.abs().max().item()
    assert rc_g1 > 0 and rn_g1 > 0, f"res_c/n should get grad on step 1: {rc_g1}, {rn_g1}"
    assert wc_g1 > 0 and wn_g1 > 0, f"pk w_c/n should get grad on step 1: {wc_g1}, {wn_g1}"
    opt.step()
    opt.zero_grad()

    out2 = m_v2.forward_train(spectra, precs, spectra_mask, pep_rev, lens)
    loss2, _ = m_v2.compute_loss(out2, precursors=precs, target_lengths=lens, swap_weight=0.0)
    loss2.backward()
    coord_g2 = m_v2.meeting.layers[0].norm_sa.weight.grad.abs().max().item()
    assert coord_g2 > 0, f"Coordinator inner layers should get grad on step 2: {coord_g2}"
    print(f"[PASS 5] Grads finite: loss1={loss1.item():.4f} (ctc={stats1['ctc']:.4f}), step1 res=({rc_g1:.3e},{rn_g1:.3e}) pk=({wc_g1:.3e},{wn_g1:.3e}), step2 coord={coord_g2:.3e}")

    # 6. End-to-end beam=5 DualStreamKnapsackBeamSearchDecoder check (CPU)
    m_v2.eval()
    knap = Knapsack.construct_knapsack(
        residue_masses=rs.residue_masses,
        residue_indices=rs.residue_to_index,
        max_mass=900.0,
        mass_scale=100,
    )
    dec = DualStreamKnapsackBeamSearchDecoder(m_v2, knap)
    res = dec.decode(
        spectra[:2],
        precs[:2],
        beam_size=5,
        max_length=10,
        mass_tolerance=50e-6,
        max_isotope=1,
        return_beam=True,
        branch_mode="best_end_per_beam",
    )
    assert len(res["predictions"]) == 2
    assert all(f"predictions_beam_{k}" in res for k in range(5))
    print(f"[PASS 6] beam=5 decode OK: beam0={[res['predictions_beam_0'][i] for i in range(2)]}")
    print("\nALL 6 UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
