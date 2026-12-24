"""Gate-Free First-Principles Dual-Stream (N-Stream + C-Stream + Joint Meeting Head) Model."""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from fm_in12_esm35m_model import FourierMassEncoder
from fm_in12_nar_latent_model import MAX_NAR_LEN, FMIn12NARLatent
from instanovo.constants import H2O_MASS
from instanovo.utils.residues import ResidueSet


class UngatedNARXAttnBlock(nn.Module):
    """Standard gate-free Pre-LN cross-attention + FFN block reading continuous NAR hidden states."""

    def __init__(self, dim_model: int = 768, n_head: int = 12, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim_model)
        self.norm_kv = nn.LayerNorm(dim_model)
        self.xattn = nn.MultiheadAttention(dim_model, n_head, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dim_model)
        self.ffn = nn.Sequential(
            nn.Linear(dim_model, dim_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_model * 2, dim_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        h: torch.Tensor,
        nar_mem: torch.Tensor,
        nar_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.norm_q(h)
        kv = self.norm_kv(nar_mem)
        attn_out, _ = self.xattn(q, kv, kv, key_padding_mask=nar_mask, need_weights=False)
        h = h + attn_out
        h = h + self.ffn(self.norm_ffn(h))
        return h

    @classmethod
    def from_gated_block(cls, gated_blk: nn.Module, dim_model: int = 768, n_head: int = 12, dropout: float = 0.1) -> "UngatedNARXAttnBlock":
        """Convert a warmstarted ZeroGatedESMXAttnBlock into a gate-free block by folding tanh(gate) into linear weights."""
        blk = cls(dim_model=dim_model, n_head=n_head, dropout=dropout)
        blk.norm_q.load_state_dict(gated_blk.norm_q.state_dict())
        blk.norm_kv.load_state_dict(gated_blk.norm_kv.state_dict())
        blk.xattn.load_state_dict(gated_blk.xattn.state_dict())
        blk.norm_ffn.load_state_dict(gated_blk.norm_ffn.state_dict())
        blk.ffn.load_state_dict(gated_blk.ffn.state_dict())
        ga = float(torch.tanh(gated_blk.gate_attn).item())
        gf = float(torch.tanh(gated_blk.gate_ffn).item())
        with torch.no_grad():
            blk.xattn.out_proj.weight.mul_(ga)
            if blk.xattn.out_proj.bias is not None:
                blk.xattn.out_proj.bias.mul_(ga)
            blk.ffn[3].weight.mul_(gf)
            if blk.ffn[3].bias is not None:
                blk.ffn[3].bias.mul_(gf)
        return blk


class StreamDecoder(nn.Module):
    """Pure single-direction AR transformer decoder (C->N or N->C) with continuous mass & NAR cross-attention."""

    def __init__(
        self,
        vocab_size: int,
        sos_idx: int,
        pad_idx: int,
        res_masses: torch.Tensor,
        dim_model: int = 768,
        n_head: int = 12,
        dim_feedforward: int = 3072,
        decoder_layers: int = 9,
        n_nar_layers: int = 3,
        dropout: float = 0.1,
        max_charge: int = 10,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.sos_idx = sos_idx
        self.pad_idx = pad_idx
        self.decoder_layers = decoder_layers
        self.n_nar_layers = n_nar_layers
        self.register_buffer("res_masses", res_masses.clone(), persistent=False)

        self.aa_embed = nn.Embedding(vocab_size, dim_model, padding_idx=0)
        self.aa_pos_embed = None  # Set from base PositionalEncoding or created
        self.charge_encoder = nn.Embedding(max_charge, dim_model)
        self.mass_enc = FourierMassEncoder(dim_model=128)
        self.mass_proj = nn.Linear(256, dim_model)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=dim_model, nhead=n_head, dim_feedforward=dim_feedforward, batch_first=True, dropout=dropout
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=decoder_layers)
        self.nar_blocks = nn.ModuleList(
            [UngatedNARXAttnBlock(dim_model=dim_model, n_head=n_head, dropout=dropout) for _ in range(n_nar_layers)]
        )
        self.head = nn.Linear(dim_model, vocab_size)

    @staticmethod
    def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        return ~torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))

    def forward_states(
        self,
        spec_mem: torch.Tensor,
        spec_mask: torch.Tensor,
        nar_mem: torch.Tensor,
        nar_mask: torch.Tensor,
        y: Optional[torch.Tensor],
        p: torch.Tensor,
        prec_mass_encoder: nn.Module,
        aa_pos_embed: nn.Module,
        add_bos: bool = True,
    ) -> torch.Tensor:
        masses = prec_mass_encoder.encode_mass(p[:, None, [0]])
        chg_idx = (p[:, 1].long() - 1).clamp(min=0, max=self.charge_encoder.num_embeddings - 1)
        charges = self.charge_encoder(chg_idx)
        prec_tok = masses + charges[:, None, :]
        x_full = torch.cat([prec_tok, spec_mem], dim=1)
        prec_mask = torch.zeros((spec_mask.shape[0], 1), dtype=torch.bool, device=spec_mask.device)
        x_mask_full = torch.cat([prec_mask, spec_mask], dim=1)

        if y is None:
            y = torch.full((x_full.shape[0], 1), self.sos_idx, dtype=torch.long, device=x_full.device)
        elif add_bos:
            bos = torch.full((y.shape[0], 1), self.sos_idx, dtype=y.dtype, device=y.device)
            y = torch.cat([bos, y], dim=1)

        y_mask = y == self.pad_idx
        y_emb = self.aa_embed(y)

        step_m = self.res_masses[y]
        prefix_m = torch.cumsum(step_m, dim=1)
        target_m = (p[:, 0:1].float() - H2O_MASS).clamp(min=0.0)
        residual_m = (target_m - prefix_m).clamp(min=0.0)
        mass_feats = torch.cat(
            [self.mass_enc(prefix_m.unsqueeze(-1)), self.mass_enc(residual_m.unsqueeze(-1))], dim=-1
        )
        y_emb = y_emb + self.mass_proj(mass_feats)
        y_emb = aa_pos_embed(y_emb)

        c_mask = self._causal_mask(y_emb.shape[1], y_emb.device)
        h = y_emb
        start_nar = self.decoder_layers - self.n_nar_layers
        for li, layer in enumerate(self.decoder.layers):
            h = layer(h, x_full, tgt_mask=c_mask, tgt_key_padding_mask=y_mask, memory_key_padding_mask=x_mask_full)
            if nar_mem is not None and li >= start_nar:
                h = self.nar_blocks[li - start_nar](h, nar_mem, nar_mask)
        if self.decoder.norm is not None:
            h = self.decoder.norm(h)
        return h


class JointMeetingModule(nn.Module):
    """Gate-free joint bidirectional meeting head combining clean C-stream, N-stream, and remaining mass."""

    def __init__(self, vocab_size: int, dim_model: int = 768, dropout: float = 0.1) -> None:
        super().__init__()
        self.rem_mass_enc = FourierMassEncoder(dim_model=128)
        self.rem_proj = nn.Sequential(
            nn.Linear(128, dim_model),
            nn.GELU(),
            nn.Linear(dim_model, dim_model),
        )
        self.norm_c = nn.LayerNorm(dim_model)
        self.norm_n = nn.LayerNorm(dim_model)
        self.fuse_c = nn.Sequential(
            nn.Linear(dim_model * 3, dim_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_model * 2, dim_model),
        )
        self.fuse_n = nn.Sequential(
            nn.Linear(dim_model * 3, dim_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_model * 2, dim_model),
        )
        # Zero-init final linear layers so step-0 starts identically on pretrained pure stream heads (no gates)
        nn.init.zeros_(self.fuse_c[-1].weight)
        nn.init.zeros_(self.fuse_c[-1].bias)
        nn.init.zeros_(self.fuse_n[-1].weight)
        nn.init.zeros_(self.fuse_n[-1].bias)

        self.joint_head_c = nn.Linear(dim_model, vocab_size)
        self.joint_head_n = nn.Linear(dim_model, vocab_size)

    def forward(
        self, h_c: torch.Tensor, h_n: torch.Tensor, delta_m: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        e_rem = self.rem_proj(self.rem_mass_enc(delta_m.unsqueeze(-1)))
        nc = self.norm_c(h_c)
        nn_ = self.norm_n(h_n)
        u_c = h_c + self.fuse_c(torch.cat([nc, nn_, e_rem], dim=-1))
        u_n = h_n + self.fuse_n(torch.cat([nn_, nc, e_rem], dim=-1))
        return self.joint_head_c(u_c), self.joint_head_n(u_n)


def sample_dual_stream_schedule(
    peptides_fwd: torch.Tensor,
    target_lengths: torch.Tensor,
    precursors: torch.Tensor,
    res_masses: torch.Tensor,
    eos_idx: int,
    eval_mode: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """Sample valid (i_t, j_t) steps along dual-end trajectories for gathering from pure H_N and H_C."""
    B, L_max = peptides_fwd.shape
    device = peptides_fwd.device
    T = L_max + 1

    idx_c = torch.zeros((B, T), dtype=torch.long, device=device)
    idx_n = torch.zeros((B, T), dtype=torch.long, device=device)
    delta_m = torch.zeros((B, T), dtype=torch.float32, device=device)
    target_c = torch.zeros((B, T), dtype=torch.long, device=device)
    target_n = torch.zeros((B, T), dtype=torch.long, device=device)

    target_m_all = (precursors[:, 0].float() - H2O_MASS).clamp(min=0.0)
    pep_cpu = peptides_fwd.detach().cpu().tolist()
    len_cpu = target_lengths.detach().cpu().tolist()
    mass_table = res_masses.detach().cpu().tolist()
    tm_cpu = target_m_all.detach().cpu().tolist()

    for b in range(B):
        L = int(len_cpu[b])
        if L <= 0:
            continue
        seq = pep_cpu[b][:L]
        tm = float(tm_cpu[b])

        if eval_mode is not None:
            mode = eval_mode
        else:
            r = float(torch.rand(1).item())
            if r < 0.45:
                mode = "random"
            elif r < 0.75:
                mode = "alt"
            elif r < 0.90:
                mode = "c_only"
            else:
                mode = "n_only"

        start_c = (b % 2 == 0) if eval_mode == "alt" else (float(torch.rand(1).item()) < 0.5)
        i, j = 0, 0
        mn, mc = 0.0, 0.0

        # t = 0..L: record state (i, j) before taking step t
        for t in range(L + 1):
            idx_n[b, t] = i
            idx_c[b, t] = j
            delta_m[b, t] = max(0.0, tm - (mn + mc))
            if i + j < L:
                target_c[b, t] = seq[L - 1 - j]
                target_n[b, t] = seq[i]
            else:
                target_c[b, t] = eos_idx
                target_n[b, t] = eos_idx

            if t == L:
                break
            if mode == "c_only":
                take_c = True
            elif mode == "n_only":
                take_c = False
            elif mode == "alt":
                take_c = (t % 2 == 0) if start_c else (t % 2 == 1)
            else:
                take_c = float(torch.rand(1).item()) < 0.5

            if take_c:
                tok = seq[L - 1 - j]
                j += 1
                mc += float(mass_table[tok])
            else:
                tok = seq[i]
                i += 1
                mn += float(mass_table[tok])

    return {
        "idx_c": idx_c,
        "idx_n": idx_n,
        "delta_m": delta_m,
        "target_c": target_c,
        "target_n": target_n,
    }


class FMIn12DualStreamV2(nn.Module):
    """Gate-free dual-stream bidirectional AR architecture with physical b/y complement memory."""

    def __init__(
        self,
        residue_set: ResidueSet,
        nar_latent_ckpt: Optional[str] = None,
        dim_model: int = 768,
        n_head: int = 12,
        dim_feedforward: int = 3072,
        encoder_layers: int = 12,
        decoder_layers: int = 9,
        n_nar_layers: int = 3,
        dropout: float = 0.1,
        max_mz: float = 2500.0,
        min_mz: float = 50.0,
        max_charge: int = 10,
        max_nar_len: int = MAX_NAR_LEN,
    ) -> None:
        super().__init__()
        self._residue_set = residue_set
        self.dim_model = dim_model
        self.max_mz = max_mz
        self.max_nar_len = max_nar_len
        self.vocab_size = len(residue_set)
        self.sos_idx = int(residue_set.SOS_INDEX)
        self.eos_idx = int(residue_set.EOS_INDEX)
        self.pad_idx = int(residue_set.PAD_INDEX)

        # Temporary loader for warmstarting FM encoder, NAR drafter, and C->N decoder cleanly
        src = FMIn12NARLatent(
            residue_set=residue_set,
            foundation_checkpoint=None,
            ar_warmstart_ckpt=None,
            nar_ckpt=None,
            unfreeze_esm_layers=0,
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            n_nar_gated_layers=n_nar_layers,
            dropout=dropout,
            max_mz=max_mz,
            min_mz=min_mz,
            max_charge=max_charge,
            max_nar_len=max_nar_len,
        )
        if nar_latent_ckpt:
            sd = torch.load(nar_latent_ckpt, map_location="cpu", weights_only=False)
            state = sd["model"] if "model" in sd else sd["state_dict"]
            src.load_state_dict(state, strict=True)

        # 1. Shared frozen FM Spectrum Encoder + spec_pool/spec_to_mem + NAR Drafter + nar_proj
        self.spec_encoder = src.base
        # Strip base decoder parts from spec_encoder so we don't duplicate weights
        self.aa_pos_embed = copy.deepcopy(src.base.aa_pos_embed)
        for attr in ("decoder", "head", "aa_embed", "charge_encoder", "aa_pos_embed"):
            if hasattr(self.spec_encoder, attr):
                delattr(self.spec_encoder, attr)

        self.spec_pool = src.spec_pool
        self.spec_to_mem = src.spec_to_mem
        self.nar_drafter = src.nar_drafter
        self.nar_proj = src.nar_proj
        self.register_buffer("res_masses", src.res_masses.clone(), persistent=False)

        # Freeze shared spectrum & NAR encoders completely to preserve cross-species foundation
        for mod in (self.spec_encoder, self.spec_pool, self.spec_to_mem, self.nar_drafter, self.nar_proj):
            for p in mod.parameters():
                p.requires_grad = False
            mod.eval()

        # 2. Pure C-Stream (warmstarted from src, gate-free UngatedNARXAttnBlock)
        self.c_stream = StreamDecoder(
            vocab_size=self.vocab_size,
            sos_idx=self.sos_idx,
            pad_idx=self.pad_idx,
            res_masses=self.res_masses,
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            decoder_layers=decoder_layers,
            n_nar_layers=n_nar_layers,
            dropout=dropout,
            max_charge=max_charge,
        )
        # Copy warmstarted C->N weights if nar_latent_ckpt was provided (also fine without ckpt for strict=True loading)
        if nar_latent_ckpt:
            sd_full = torch.load(nar_latent_ckpt, map_location="cpu", weights_only=False)
            st = sd_full["model"] if "model" in sd_full else sd_full["state_dict"]
            self.c_stream.aa_embed.load_state_dict({k.replace("base.aa_embed.", ""): v for k, v in st.items() if k.startswith("base.aa_embed.")})
            self.c_stream.charge_encoder.load_state_dict({k.replace("base.charge_encoder.", ""): v for k, v in st.items() if k.startswith("base.charge_encoder.")})
            self.c_stream.decoder.load_state_dict({k.replace("base.decoder.", ""): v for k, v in st.items() if k.startswith("base.decoder.")})
            self.c_stream.head.load_state_dict({k.replace("base.head.", ""): v for k, v in st.items() if k.startswith("base.head.")})
            self.c_stream.mass_enc.load_state_dict(src.mass_enc.state_dict())
            self.c_stream.mass_proj.load_state_dict(src.mass_proj.state_dict())
            for idx, blk in enumerate(src.nar_blocks):
                self.c_stream.nar_blocks[idx] = UngatedNARXAttnBlock.from_gated_block(
                    blk, dim_model=dim_model, n_head=n_head, dropout=dropout
                )

        # 3. Dedicated N-Stream (cloned from C-Stream to start on valid peptide manifold, completely independent params!)
        self.n_stream = copy.deepcopy(self.c_stream)

        # Physical complement-mass peak encoder for N-Stream (encodes M_prec - peak_mz in Daltons)
        self.comp_mass_enc = FourierMassEncoder(dim_model=128)
        self.comp_mass_proj = nn.Linear(128, dim_model)
        nn.init.zeros_(self.comp_mass_proj.weight)
        nn.init.zeros_(self.comp_mass_proj.bias)

        # 4. Gate-free Joint Meeting Head
        self.meeting = JointMeetingModule(vocab_size=self.vocab_size, dim_model=dim_model, dropout=dropout)
        if nar_latent_ckpt:
            self.meeting.joint_head_c.load_state_dict(self.c_stream.head.state_dict())
            self.meeting.joint_head_n.load_state_dict(self.n_stream.head.state_dict())

    @property
    def residue_set(self) -> ResidueSet:
        return self._residue_set

    def get_residue_masses(self, mass_scale: int) -> torch.Tensor:
        return self.spec_encoder.get_residue_masses(mass_scale)

    def get_eos_index(self) -> int:
        return self.eos_idx

    def get_empty_index(self) -> int:
        return self.pad_idx

    def decode(self, sequence: torch.Tensor) -> List[str]:
        return self.spec_encoder.decode(sequence)

    @staticmethod
    def _reverse_valid_tokens(tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        B, _ = tokens.shape
        out = torch.zeros_like(tokens)
        for b in range(B):
            n = int(lengths[b].item())
            if n > 0:
                out[b, :n] = torch.flip(tokens[b, :n], dims=[0])
        return out

    @staticmethod
    def _make_targets_with_eos(peptides: torch.Tensor, target_lengths: torch.Tensor, eos_idx: int) -> torch.Tensor:
        B, L = peptides.shape
        out = torch.zeros((B, L + 1), dtype=torch.long, device=peptides.device)
        out[:, :L] = peptides
        out[torch.arange(B, device=peptides.device), target_lengths] = eos_idx
        return out

    @torch.no_grad()
    def encode_memories(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self.spec_encoder.eval()
        self.spec_pool.eval()
        self.spec_to_mem.eval()
        self.nar_drafter.eval()
        self.nar_proj.eval()

        x, x_mask = self.spec_encoder._encoder(spectra, precursors, spectra_mask)
        z_spec = self.spec_pool(x, x_mask)
        sem_tok = self.spec_to_mem(z_spec).unsqueeze(1)
        x_c_mem = torch.cat([sem_tok, x], dim=1)
        sem_mask = torch.zeros((x_mask.shape[0], 1), dtype=torch.bool, device=x_mask.device)
        x_mask_aug = torch.cat([sem_mask, x_mask], dim=1)

        enc_out, enc_mask = self.nar_drafter.fm_encoder._encoder(spectra, precursors, spectra_mask)
        memory = self.nar_drafter.bridge(enc_out)
        dec = self.nar_drafter.ctc_decoder
        masses = dec.mass_encoder(precursors[:, None, [0]].float())
        charge_idx = (precursors[:, 1].long() - 1).clamp(min=0, max=dec.charge_encoder.num_embeddings - 1)
        charges = dec.charge_encoder(charge_idx)
        prec_emb = masses + charges[:, None, :]
        h = dec.pos_encoder(prec_emb.repeat(1, dec.max_pep_len, 1))
        for mod in dec.layers:
            h = mod(h, memory, tgt_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=enc_mask)
        h_nar = self.nar_proj(h)
        nar_mask = torch.zeros((h_nar.shape[0], h_nar.shape[1]), dtype=torch.bool, device=h_nar.device)

        # Complementary mass values for peak positions (2 pre-tokens [sem, latent] + n_peaks)
        mz_da = spectra[..., 0:1].float() * self.max_mz  # (B, n_peaks, 1)
        comp_da = (precursors[:, 0:1].unsqueeze(1).float() - mz_da).clamp(min=0.0)
        return x_c_mem, x_mask_aug, h_nar, nar_mask, comp_da

    def attach_n_complement(self, x_c_mem: torch.Tensor, comp_da: torch.Tensor) -> torch.Tensor:
        """Add physical complement-mass features onto peak slots of spectrum memory for N-Stream."""
        n_peaks = comp_da.shape[1]
        n_prefix = x_c_mem.shape[1] - n_peaks
        comp_feats = self.comp_mass_proj(self.comp_mass_enc(comp_da))
        if n_prefix > 0:
            pad_pref = torch.zeros((x_c_mem.shape[0], n_prefix, x_c_mem.shape[2]), dtype=comp_feats.dtype, device=x_c_mem.device)
            comp_feats = torch.cat([pad_pref, comp_feats], dim=1)
        return x_c_mem + comp_feats

    def forward_train(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: torch.Tensor,
        peptides_rev: torch.Tensor,
        target_lengths: torch.Tensor,
        eval_mode: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        x_c_mem, x_mask, h_nar, nar_mask, comp_da = self.encode_memories(spectra, precursors, spectra_mask)
        x_n_mem = self.attach_n_complement(x_c_mem, comp_da)

        peptides_fwd = self._reverse_valid_tokens(peptides_rev, target_lengths)
        targets_c_pure = self._make_targets_with_eos(peptides_rev, target_lengths, self.eos_idx)
        targets_n_pure = self._make_targets_with_eos(peptides_fwd, target_lengths, self.eos_idx)

        # 1. Pure contiguous C-Stream pass (length L+1)
        h_c_all = self.c_stream.forward_states(
            x_c_mem, x_mask, h_nar, nar_mask, peptides_rev, precursors, self.spec_encoder.peak_encoder, self.aa_pos_embed, add_bos=True
        )
        logits_c_pure = self.c_stream.head(h_c_all)

        # 2. Pure contiguous N-Stream pass (length L+1)
        h_n_all = self.n_stream.forward_states(
            x_n_mem, x_mask, h_nar, nar_mask, peptides_fwd, precursors, self.spec_encoder.peak_encoder, self.aa_pos_embed, add_bos=True
        )
        logits_n_pure = self.n_stream.head(h_n_all)

        # 3. O(1) Causal gather along dual-end meeting schedule -> Gate-Free Joint Meeting Head
        sched = sample_dual_stream_schedule(
            peptides_fwd, target_lengths, precursors, self.res_masses, self.eos_idx, eval_mode=eval_mode
        )
        B, T, D = h_c_all.shape[0], sched["idx_c"].shape[1], h_c_all.shape[2]
        h_c_t = torch.gather(h_c_all, 1, sched["idx_c"].unsqueeze(-1).expand(B, T, D))
        h_n_t = torch.gather(h_n_all, 1, sched["idx_n"].unsqueeze(-1).expand(B, T, D))
        logits_c_dual, logits_n_dual = self.meeting(h_c_t, h_n_t, sched["delta_m"])

        return {
            "logits_c_pure": logits_c_pure,
            "logits_n_pure": logits_n_pure,
            "targets_c_pure": targets_c_pure,
            "targets_n_pure": targets_n_pure,
            "logits_c_dual": logits_c_dual,
            "logits_n_dual": logits_n_dual,
            "targets_c_dual": sched["target_c"],
            "targets_n_dual": sched["target_n"],
        }

    def forward(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: torch.Tensor,
        peptides_rev: torch.Tensor,
        target_lengths: torch.Tensor,
        eval_mode: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.forward_train(spectra, precursors, spectra_mask, peptides_rev, target_lengths, eval_mode=eval_mode)

    @torch.no_grad()
    def init_dual(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_c_mem, x_mask, h_nar, nar_mask, comp_da = self.encode_memories(spectra, precursors, spectra_mask)
            x_n_mem = self.attach_n_complement(x_c_mem, comp_da)

            h_c0 = self.c_stream.forward_states(
                x_c_mem, x_mask, h_nar, nar_mask, None, precursors, self.spec_encoder.peak_encoder, self.aa_pos_embed, add_bos=False
            )[:, -1:, :]
            h_n0 = self.n_stream.forward_states(
                x_n_mem, x_mask, h_nar, nar_mask, None, precursors, self.spec_encoder.peak_encoder, self.aa_pos_embed, add_bos=False
            )[:, -1:, :]
            dm0 = (precursors[:, 0:1].float() - H2O_MASS).clamp(min=0.0)
            lc, ln = self.meeting(h_c0, h_n0, dm0)
        return (
            (x_c_mem, x_n_mem, x_mask, h_nar, nar_mask),
            torch.log_softmax(lc[:, 0, :].float(), dim=-1),
            torch.log_softmax(ln[:, 0, :].float(), dim=-1),
        )

    @torch.no_grad()
    def score_dual_step(
        self,
        y_c: Optional[torch.Tensor],
        len_c: torch.Tensor,
        y_n: Optional[torch.Tensor],
        len_n: torch.Tensor,
        delta_m: torch.Tensor,
        precursors: torch.Tensor,
        x_c_mem: torch.Tensor,
        x_n_mem: torch.Tensor,
        x_mask: torch.Tensor,
        h_nar: torch.Tensor,
        nar_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x_c_mem.shape[0]
        b_idx = torch.arange(B, device=x_c_mem.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_c_all = self.c_stream.forward_states(
                x_c_mem, x_mask, h_nar, nar_mask, y_c, precursors, self.spec_encoder.peak_encoder, self.aa_pos_embed, add_bos=(y_c is not None)
            )
            h_n_all = self.n_stream.forward_states(
                x_n_mem, x_mask, h_nar, nar_mask, y_n, precursors, self.spec_encoder.peak_encoder, self.aa_pos_embed, add_bos=(y_n is not None)
            )
            h_c_cur = h_c_all[b_idx, len_c].unsqueeze(1)
            h_n_cur = h_n_all[b_idx, len_n].unsqueeze(1)
            lc, ln = self.meeting(h_c_cur, h_n_cur, delta_m.float().clamp(min=0.0).unsqueeze(1))
        return torch.log_softmax(lc[:, 0, :].float(), dim=-1), torch.log_softmax(ln[:, 0, :].float(), dim=-1)

    @torch.no_grad()
    def score_pure_directions(
        self,
        seqs_str: List[str],
        precursors: torch.Tensor,
        x_c_mem: torch.Tensor,
        x_n_mem: torch.Tensor,
        x_mask: torch.Tensor,
        h_nar: torch.Tensor,
        nar_mask: torch.Tensor,
    ) -> Tuple[List[float], List[float]]:
        """Score complete candidate sequences cleanly via pure C-Stream (C->N) and pure N-Stream (N->C)."""
        B = len(seqs_str)
        device = x_c_mem.device
        encoded = [self.residue_set.encode(self.residue_set.tokenize(s)) if s else [self.eos_idx] for s in seqs_str]
        L_max = max(len(x) for x in encoded)
        pep_fwd = torch.zeros((B, L_max), dtype=torch.long, device=device)
        lens = torch.zeros((B,), dtype=torch.long, device=device)
        for i, e in enumerate(encoded):
            pep_fwd[i, : len(e)] = torch.tensor(e, device=device)
            lens[i] = len(e)
        pep_rev = self._reverse_valid_tokens(pep_fwd, lens)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_c = self.c_stream.forward_states(
                x_c_mem, x_mask, h_nar, nar_mask, pep_rev, precursors, self.spec_encoder.peak_encoder, self.aa_pos_embed, add_bos=True
            )
            h_n = self.n_stream.forward_states(
                x_n_mem, x_mask, h_nar, nar_mask, pep_fwd, precursors, self.spec_encoder.peak_encoder, self.aa_pos_embed, add_bos=True
            )
            lp_c = torch.log_softmax(self.c_stream.head(h_c).float(), dim=-1)
            lp_n = torch.log_softmax(self.n_stream.head(h_n).float(), dim=-1)

        tc = self._make_targets_with_eos(pep_rev, lens, self.eos_idx)
        tn = self._make_targets_with_eos(pep_fwd, lens, self.eos_idx)
        mc = (tc != 0) & (tc != self.eos_idx)
        mn = (tn != 0) & (tn != self.eos_idx)
        sc = (torch.gather(lp_c, -1, tc.unsqueeze(-1)).squeeze(-1) * mc).sum(dim=1).cpu().tolist()
        sn = (torch.gather(lp_n, -1, tn.unsqueeze(-1)).squeeze(-1) * mn).sum(dim=1).cpu().tolist()
        return [float(x) if s else -1e9 for x, s in zip(sc, seqs_str)], [float(x) if s else -1e9 for x, s in zip(sn, seqs_str)]
