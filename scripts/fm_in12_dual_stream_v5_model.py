"""Gate-Free Parameter-Lean CTC-Supervised Two-Stage Dual-Stream v5 (FMIn12DualStreamV5).

First-principles fixes over v4 / v4.1:
  1. True Frozen 9L C-Stream Backbone: fm_in12_orig 9L decoder base (85.07M), c_aa_embed,
     c_charge_encoder, c_head, and c_norms are 100% frozen (lr=0, requires_grad=False),
     preserving baseline cross-species generalization (87.1% / 54.8% / 39.6%) against cold-start drift.
  2. Asymmetric Directional LoRA (0 gates): N-stream receives rank=96 capacity across all 9
     decoder layers (capturing ~88% of W_N - W_C singular spectrum), while C-stream uses rank=32
     residual adaptation only in Stage B.
  3. Direct CTC-Supervised Compact 4L NAR Canvas (d=512, ff=1536, ~14.6M):
     Fed directly from x_phys (no duplicate 87M FM encoder) and supervised by a tiny 0.02M
     linear CTC head so Z_NAR learns explicit 40-slot residue alignments.
  4. Compact SharedLatentCoordinator (d_coord=384, n_layers=2, ~5.8M):
     Projects [C, N, Δm, Z_NAR(40)] + spectrum memory to 384-d for 2-layer intensity-biased
     coordination (cutting coord VRAM & latency >2x) + fixed ContinuousSpectralKernelHead (Bug 1 & 2 fixed).
  5. Clean Two-Stage Curriculum:
     - Stage A: Train N-stream + PhysRefiner + Compact NAR-CTC cleanly (C-stream & coordinator untouched).
     - Stage B: Joint coordination (unlock C-LoRA, c_nar_blocks, SharedLatentCoordinator, phys_kernel + SwapBT).
"""

from __future__ import annotations

import copy
import math
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fm_in12_dual_stream_v3_model import (
    PROTON_MASS,
    ContinuousSpectralKernelHead,
    PhysSpectrumRefiner,
    SharedCoordLayer,
    sample_uniform_triangle_schedule,
)
from fm_in12_dual_stream_v2_model import UngatedNARXAttnBlock
from fm_in12_esm35m_model import FourierMassEncoder
from fm_primenovo_model import PrecursorMassEncoder, SinusoidalPositionalEncoder
from instanovo.constants import H2O_MASS
from instanovo.utils.residues import ResidueSet
from instanovo_fm.downstream.de_novo_sequencing.model import DownstreamDeNovo

MAX_NAR_LEN = 40


class AsymmetricLoRALinear(nn.Module):
    """Frozen-base shared Linear with independent asymmetric-rank C/N LoRA adapters (0 gates)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        rank_c: int = 32,
        rank_n: int = 96,
        alpha_c: float = 32.0,
        alpha_n: float = 96.0,
    ) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.scale_c = float(alpha_c) / float(max(1, rank_c))
        self.scale_n = float(alpha_n) / float(max(1, rank_n))

        self.lora_a_c = nn.Parameter(torch.empty(rank_c, in_features))
        self.lora_b_c = nn.Parameter(torch.zeros(out_features, rank_c))
        self.lora_a_n = nn.Parameter(torch.empty(rank_n, in_features))
        self.lora_b_n = nn.Parameter(torch.zeros(out_features, rank_n))
        nn.init.kaiming_uniform_(self.lora_a_c, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_a_n, a=math.sqrt(5))

    def forward(self, x: torch.Tensor, direction: str, use_lora: bool = True) -> torch.Tensor:
        out = self.base(x)
        if not use_lora:
            return out
        if direction == "c":
            a, b, sc = self.lora_a_c, self.lora_b_c, self.scale_c
        elif direction == "n":
            a, b, sc = self.lora_a_n, self.lora_b_n, self.scale_n
        else:
            raise ValueError(f"Unknown direction: {direction}")
        return out + sc * F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))


class AsymmetricLoRAMHA(nn.Module):
    """MultiheadAttention backed by AsymmetricLoRALinear projections and PyTorch SDPA."""

    def __init__(
        self,
        dim_model: int = 768,
        n_head: int = 12,
        dropout: float = 0.1,
        rank_c: int = 32,
        rank_n: int = 96,
    ) -> None:
        super().__init__()
        self.dim_model = dim_model
        self.n_head = n_head
        self.head_dim = dim_model // n_head
        self.dropout_p = float(dropout)
        self.q_proj = AsymmetricLoRALinear(dim_model, dim_model, bias=True, rank_c=rank_c, rank_n=rank_n)
        self.k_proj = AsymmetricLoRALinear(dim_model, dim_model, bias=True, rank_c=rank_c, rank_n=rank_n)
        self.v_proj = AsymmetricLoRALinear(dim_model, dim_model, bias=True, rank_c=rank_c, rank_n=rank_n)
        self.out_proj = AsymmetricLoRALinear(dim_model, dim_model, bias=True, rank_c=rank_c, rank_n=rank_n)

    def load_from_mha_(self, mha: nn.MultiheadAttention) -> None:
        D = self.dim_model
        with torch.no_grad():
            self.q_proj.base.weight.copy_(mha.in_proj_weight[0:D])
            self.k_proj.base.weight.copy_(mha.in_proj_weight[D : 2 * D])
            self.v_proj.base.weight.copy_(mha.in_proj_weight[2 * D : 3 * D])
            if mha.in_proj_bias is not None:
                self.q_proj.base.bias.copy_(mha.in_proj_bias[0:D])
                self.k_proj.base.bias.copy_(mha.in_proj_bias[D : 2 * D])
                self.v_proj.base.bias.copy_(mha.in_proj_bias[2 * D : 3 * D])
            self.out_proj.base.weight.copy_(mha.out_proj.weight)
            if mha.out_proj.bias is not None:
                self.out_proj.base.bias.copy_(mha.out_proj.bias)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        direction: str,
        causal: bool = False,
        key_padding_mask: Optional[torch.Tensor] = None,
        use_lora: bool = True,
    ) -> torch.Tensor:
        B, Lq, D = query.shape
        Lk = key.shape[1]
        q = self.q_proj(query, direction, use_lora=use_lora).view(B, Lq, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(key, direction, use_lora=use_lora).view(B, Lk, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(value, direction, use_lora=use_lora).view(B, Lk, self.n_head, self.head_dim).transpose(1, 2)

        attn_mask = None
        if causal or key_padding_mask is not None:
            keep = torch.ones((B, 1, Lq, Lk), dtype=torch.bool, device=query.device)
            if causal:
                keep = keep & torch.tril(torch.ones((Lq, Lk), dtype=torch.bool, device=query.device)).view(1, 1, Lq, Lk)
            if key_padding_mask is not None:
                keep = keep & (~key_padding_mask).view(B, 1, 1, Lk)
            empty_row = ~keep.any(dim=-1, keepdim=True)
            if empty_row.any():
                first_col = torch.zeros_like(keep)
                first_col[..., 0] = True
                keep = keep | (empty_row & first_col)
            attn_mask = torch.zeros((B, 1, Lq, Lk), dtype=q.dtype, device=query.device).masked_fill(~keep, float("-inf"))

        dp = self.dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, Lq, D)
        return self.out_proj(out, direction, use_lora=use_lora)


class AsymLoRADecoderLayer(nn.Module):
    """Post-LN 9L decoder layer matching DownstreamDeNovo with frozen base and asymmetric C/N LoRA."""

    def __init__(
        self,
        dim_model: int = 768,
        n_head: int = 12,
        dim_feedforward: int = 3072,
        dropout: float = 0.1,
        rank_c: int = 32,
        rank_n: int = 96,
    ) -> None:
        super().__init__()
        self.self_attn = AsymmetricLoRAMHA(dim_model=dim_model, n_head=n_head, dropout=dropout, rank_c=rank_c, rank_n=rank_n)
        self.multihead_attn = AsymmetricLoRAMHA(dim_model=dim_model, n_head=n_head, dropout=dropout, rank_c=rank_c, rank_n=rank_n)
        self.linear1 = AsymmetricLoRALinear(dim_model, dim_feedforward, bias=True, rank_c=rank_c, rank_n=rank_n)
        self.linear2 = AsymmetricLoRALinear(dim_feedforward, dim_model, bias=True, rank_c=rank_c, rank_n=rank_n)

        self.norm1_c = nn.LayerNorm(dim_model)
        self.norm2_c = nn.LayerNorm(dim_model)
        self.norm3_c = nn.LayerNorm(dim_model)
        self.norm1_n = nn.LayerNorm(dim_model)
        self.norm2_n = nn.LayerNorm(dim_model)
        self.norm3_n = nn.LayerNorm(dim_model)

        self.dropout_ffn = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def load_from_decoder_layer_(self, src: nn.TransformerDecoderLayer) -> None:
        self.self_attn.load_from_mha_(src.self_attn)
        self.multihead_attn.load_from_mha_(src.multihead_attn)
        with torch.no_grad():
            self.linear1.base.weight.copy_(src.linear1.weight)
            self.linear1.base.bias.copy_(src.linear1.bias)
            self.linear2.base.weight.copy_(src.linear2.weight)
            self.linear2.base.bias.copy_(src.linear2.bias)
        for n_c, n_n, n_s in (
            (self.norm1_c, self.norm1_n, src.norm1),
            (self.norm2_c, self.norm2_n, src.norm2),
            (self.norm3_c, self.norm3_n, src.norm3),
        ):
            n_c.load_state_dict(n_s.state_dict())
            n_n.load_state_dict(n_s.state_dict())

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        direction: str,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        use_lora: bool = True,
    ) -> torch.Tensor:
        if direction == "c":
            norm1, norm2, norm3 = self.norm1_c, self.norm2_c, self.norm3_c
        else:
            norm1, norm2, norm3 = self.norm1_n, self.norm2_n, self.norm3_n

        sa = self.self_attn(tgt, tgt, tgt, direction=direction, causal=True, key_padding_mask=tgt_key_padding_mask, use_lora=use_lora)
        x = norm1(tgt + self.dropout1(sa))
        ca = self.multihead_attn(x, memory, memory, direction=direction, causal=False, key_padding_mask=memory_key_padding_mask, use_lora=use_lora)
        x = norm2(x + self.dropout2(ca))
        ff = self.linear2(self.dropout_ffn(F.relu(self.linear1(x, direction, use_lora=use_lora))), direction, use_lora=use_lora)
        x = norm3(x + self.dropout3(ff))
        return x


class CompactCTCNARCanvas(nn.Module):
    """Lightweight 4L d=512 bidirectional NAR canvas with direct 0.02M CTC head."""

    def __init__(
        self,
        vocab_size: int,
        dim_spec: int = 768,
        dim_nar: int = 512,
        n_head: int = 8,
        dim_ff: int = 1536,
        n_layers: int = 4,
        max_nar_len: int = MAX_NAR_LEN,
        max_charge: int = 10,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_nar_len = max_nar_len
        self.in_proj = nn.Sequential(
            nn.LayerNorm(dim_spec),
            nn.Linear(dim_spec, dim_nar),
            nn.GELU(),
            nn.Linear(dim_nar, dim_nar),
        )
        self.mass_encoder = PrecursorMassEncoder(dim_nar)
        self.charge_encoder = nn.Embedding(max_charge, dim_nar)
        self.pos_encoder = SinusoidalPositionalEncoder(dim_nar, max_len=max_nar_len + 4)
        layer = nn.TransformerDecoderLayer(
            d_model=dim_nar, nhead=n_head, dim_feedforward=dim_ff, batch_first=True, dropout=dropout
        )
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])
        self.ctc_head = nn.Linear(dim_nar, vocab_size)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(dim_nar),
            nn.Linear(dim_nar, dim_spec),
            nn.GELU(),
            nn.Linear(dim_spec, dim_spec),
        )

    def forward(
        self, x_phys: torch.Tensor, x_mask: torch.Tensor, precursors: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mem = self.in_proj(x_phys)
        masses = self.mass_encoder(precursors[:, None, [0]].float())
        chg_idx = (precursors[:, 1].long() - 1).clamp(min=0, max=self.charge_encoder.num_embeddings - 1)
        charges = self.charge_encoder(chg_idx)
        prec_emb = masses + charges[:, None, :]
        h = self.pos_encoder(prec_emb.repeat(1, self.max_nar_len, 1))
        for mod in self.layers:
            h = mod(h, mem, tgt_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=x_mask)
        ctc_logits = self.ctc_head(h)
        h_nar = self.out_proj(h)
        return h_nar, ctc_logits


class CompactSharedLatentCoordinator(nn.Module):
    """Gate-free 384-d SharedLatentCoordinator (~5.8M, >2x faster and leaner than 768-d)."""

    def __init__(
        self,
        vocab_size: int,
        dim_model: int = 768,
        dim_coord: int = 384,
        n_head: int = 8,
        dim_ff: int = 1024,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.proj_c = nn.Linear(dim_model, dim_coord)
        self.proj_n = nn.Linear(dim_model, dim_coord)
        self.proj_nar = nn.Linear(dim_model, dim_coord)
        self.proj_spec = nn.Linear(dim_model, dim_coord)

        self.rem_mass_enc = FourierMassEncoder(dim_model=128)
        self.rem_proj = nn.Sequential(
            nn.Linear(128, dim_coord),
            nn.GELU(),
            nn.Linear(dim_coord, dim_coord),
        )
        self.role_emb = nn.Embedding(4, dim_coord)
        self.layers = nn.ModuleList(
            [SharedCoordLayer(dim_model=dim_coord, n_head=n_head, dim_ff=dim_ff, dropout=dropout) for _ in range(n_layers)]
        )
        self.res_c = nn.Linear(dim_coord, dim_model)
        self.res_n = nn.Linear(dim_coord, dim_model)
        nn.init.normal_(self.res_c.weight, std=1e-3)
        nn.init.zeros_(self.res_c.bias)
        nn.init.normal_(self.res_n.weight, std=1e-3)
        nn.init.zeros_(self.res_n.bias)

        self.joint_head_c = nn.Linear(dim_model, vocab_size)
        self.joint_head_n = nn.Linear(dim_model, vocab_size)

    def forward(
        self,
        h_c: torch.Tensor,
        h_n: torch.Tensor,
        delta_m: torch.Tensor,
        h_nar: torch.Tensor,
        spec_mem: torch.Tensor,
        spec_mask: torch.Tensor,
        log_r_mem: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = h_c.shape
        N = B * T
        K_nar = h_nar.shape[1]
        Dc = self.proj_c.out_features

        e_rem = self.rem_proj(self.rem_mass_enc(delta_m.unsqueeze(-1)).to(self.rem_proj[0].weight.dtype)).to(h_c.dtype)
        c_tok = self.proj_c(h_c).reshape(N, 1, Dc) + self.role_emb.weight[0].view(1, 1, Dc).to(h_c.dtype)
        n_tok = self.proj_n(h_n).reshape(N, 1, Dc) + self.role_emb.weight[1].view(1, 1, Dc).to(h_c.dtype)
        m_tok = e_rem.reshape(N, 1, Dc) + self.role_emb.weight[2].view(1, 1, Dc).to(h_c.dtype)
        nar_c = self.proj_nar(h_nar)
        nar_tok = (
            nar_c.unsqueeze(1).expand(B, T, K_nar, Dc).reshape(N, K_nar, Dc)
            + self.role_emb.weight[3].view(1, 1, Dc).to(h_c.dtype)
        )
        tokens = torch.cat([c_tok, n_tok, m_tok, nar_tok], dim=1)

        Lp = spec_mem.shape[1]
        sm_c = self.proj_spec(spec_mem)
        sm_exp = sm_c.unsqueeze(1).expand(B, T, Lp, Dc).reshape(N, Lp, Dc)
        msk_exp = spec_mask.unsqueeze(1).expand(B, T, Lp).reshape(N, Lp)
        lr_exp = log_r_mem.unsqueeze(1).expand(B, T, Lp).reshape(N, Lp)

        for layer in self.layers:
            if self.training and torch.is_grad_enabled():
                tokens = checkpoint(layer, tokens, sm_exp, msk_exp, lr_exp, use_reentrant=False)
            else:
                tokens = layer(tokens, sm_exp, msk_exp, lr_exp)

        u_c = h_c + self.res_c(tokens[:, 0, :].view(B, T, Dc))
        u_n = h_n + self.res_n(tokens[:, 1, :].view(B, T, Dc))
        return self.joint_head_c(u_c), self.joint_head_n(u_n)


class LightNARXAttnBlock(nn.Module):
    """Gate-free Pre-LN NAR XAttn + FFN block with configurable FFN width and safe near-zero init."""

    def __init__(self, dim_model: int = 768, n_head: int = 12, dim_ff: int = 768, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim_model)
        self.norm_kv = nn.LayerNorm(dim_model)
        self.xattn = nn.MultiheadAttention(dim_model, n_head, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dim_model)
        self.ffn = nn.Sequential(
            nn.Linear(dim_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, dim_model),
            nn.Dropout(dropout),
        )
        nn.init.normal_(self.xattn.out_proj.weight, std=1e-3)
        nn.init.zeros_(self.xattn.out_proj.bias)
        nn.init.normal_(self.ffn[3].weight, std=1e-3)
        nn.init.zeros_(self.ffn[3].bias)

    def forward(self, h: torch.Tensor, nar_mem: torch.Tensor, nar_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        q = self.norm_q(h)
        kv = self.norm_kv(nar_mem)
        attn_out, _ = self.xattn(q, kv, kv, key_padding_mask=nar_mask, need_weights=False)
        h = h + attn_out
        h = h + self.ffn(self.norm_ffn(h))
        return h


class FMIn12DualStreamV5(nn.Module):
    """Gate-Free CTC-Supervised Two-Stage Dual-Stream v5 (~230M total, ~58M trainable, 0 gates)."""

    def __init__(
        self,
        residue_set: ResidueSet,
        ar_orig_ckpt: Optional[str] = None,
        dim_model: int = 768,
        n_head: int = 12,
        dim_feedforward: int = 3072,
        encoder_layers: int = 12,
        decoder_layers: int = 9,
        n_nar_layers: int = 2,
        rank_c: int = 32,
        rank_n: int = 96,
        dropout: float = 0.1,
        max_mz: float = 2500.0,
        min_mz: float = 50.0,
        max_charge: int = 10,
        max_nar_len: int = MAX_NAR_LEN,
        use_bf16: bool = True,
    ) -> None:
        super().__init__()
        self._residue_set = residue_set
        self.dim_model = dim_model
        self.decoder_layers = decoder_layers
        self.n_nar_layers = n_nar_layers
        self.max_mz = max_mz
        self.min_mz = min_mz
        self.max_nar_len = max_nar_len
        self.vocab_size = len(residue_set)
        self.sos_idx = int(residue_set.SOS_INDEX)
        self.eos_idx = int(residue_set.EOS_INDEX)
        self.pad_idx = int(residue_set.PAD_INDEX)
        self.use_bf16 = use_bf16
        self.stage = "B"

        res_masses = torch.zeros((self.vocab_size,), dtype=torch.float32)
        for idx, tok in enumerate(residue_set.vocab):
            if tok not in residue_set.special_tokens:
                res_masses[idx] = float(residue_set.residue_masses.get(tok, 0.0))
        self.register_buffer("res_masses", res_masses, persistent=False)

        valid_aa = torch.zeros((self.vocab_size,), dtype=torch.float32)
        for idx, tok in enumerate(residue_set.vocab):
            if tok not in residue_set.special_tokens and tok[0].isalpha() and res_masses[idx] > 0:
                valid_aa[idx] = 1.0
        self.register_buffer("valid_aa_mask", valid_aa, persistent=False)

        fm_cfg = {
            "peak_encoder": {
                "type": "multiscale",
                "config": {
                    "dropout": dropout,
                    "num_freqs": 192,
                    "strategy": "voronov_et_al",
                    "trainable_fourier": True,
                },
            },
            "architecture": {
                "positional_encoding": {"type": "none", "config": {}},
                "relative_bias": {"type": "none", "config": {}},
                "attention": {"backend": "flash", "config": {"verbose": False}},
            },
            "ion_ladder": {"enabled": False},
            "meta_token": {"enabled": False},
        }
        src_ar = DownstreamDeNovo(
            residue_set=residue_set,
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            dropout=dropout,
            use_flash_attention=False,
            conv_peak_encoder=False,
            peak_encoder_type="multiscale",
            max_mz=max_mz,
            min_mz=min_mz,
            max_charge=max_charge,
            use_meta_token=False,
            cfg=fm_cfg,
        )
        if ar_orig_ckpt:
            sd_ar = torch.load(ar_orig_ckpt, map_location="cpu", weights_only=False)
            st_ar = sd_ar["state_dict"] if "state_dict" in sd_ar else sd_ar.get("model", sd_ar)
            src_ar.load_state_dict(st_ar, strict=True)

        # 1. Single Frozen 12L LCFM Spectrum Encoder
        self.aa_pos_embed = copy.deepcopy(src_ar.aa_pos_embed)
        src_decoder = copy.deepcopy(src_ar.decoder)
        src_aa_embed = copy.deepcopy(src_ar.aa_embed)
        src_charge = copy.deepcopy(src_ar.charge_encoder)
        src_head = copy.deepcopy(src_ar.head)
        self.spec_encoder = src_ar
        for attr in ("decoder", "head", "aa_embed", "charge_encoder", "aa_pos_embed"):
            if hasattr(self.spec_encoder, attr):
                delattr(self.spec_encoder, attr)
        for p in self.spec_encoder.parameters():
            p.requires_grad = False
        self.spec_encoder.eval()

        # 2. First-Principles Physical Spectrum Refiner + zero-init C-stream residual adapter
        self.phys_refiner = PhysSpectrumRefiner(dim_model=dim_model, n_head=n_head, n_layers=2, dropout=dropout)
        self.c_phys_res = nn.Linear(dim_model, dim_model)
        nn.init.zeros_(self.c_phys_res.weight)
        nn.init.zeros_(self.c_phys_res.bias)

        # 3. Direct CTC-Supervised Compact 4L NAR Canvas (d=512, ff=1536)
        self.nar_canvas = CompactCTCNARCanvas(
            vocab_size=self.vocab_size,
            dim_spec=dim_model,
            dim_nar=512,
            n_head=8,
            dim_ff=1536,
            n_layers=4,
            max_nar_len=max_nar_len,
            max_charge=max_charge,
            dropout=dropout,
        )

        # 4. N-stream aligned physical complement embeddings
        self.comp_mass_enc = FourierMassEncoder(dim_model=128)
        self.comp_mass_proj = nn.Linear(128, dim_model)
        self.comp_2p_proj = nn.Linear(128, dim_model)
        nn.init.normal_(self.comp_mass_proj.weight, std=1e-3)
        nn.init.zeros_(self.comp_mass_proj.bias)
        nn.init.normal_(self.comp_2p_proj.weight, std=1e-3)
        nn.init.zeros_(self.comp_2p_proj.bias)

        # 5. True-Frozen 9L Backbone + Independent C/N Embeddings, Mass Encoders, Heads & NAR Blocks
        self.c_aa_embed = copy.deepcopy(src_aa_embed)
        self.c_charge_encoder = copy.deepcopy(src_charge)
        self.c_head = copy.deepcopy(src_head)
        self.c_mass_enc = FourierMassEncoder(dim_model=128)
        self.c_mass_proj = nn.Linear(256, dim_model)
        nn.init.normal_(self.c_mass_proj.weight, std=1e-3)
        nn.init.zeros_(self.c_mass_proj.bias)

        self.n_aa_embed = copy.deepcopy(src_aa_embed)
        self.n_charge_encoder = copy.deepcopy(src_charge)
        self.n_head = copy.deepcopy(src_head)
        self.n_mass_enc = FourierMassEncoder(dim_model=128)
        self.n_mass_proj = nn.Linear(256, dim_model)

        self.layers = nn.ModuleList(
            [
                AsymLoRADecoderLayer(
                    dim_model=dim_model,
                    n_head=n_head,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    rank_c=rank_c,
                    rank_n=rank_n,
                )
                for _ in range(decoder_layers)
            ]
        )
        for dst_i in range(decoder_layers):
            self.layers[dst_i].load_from_decoder_layer_(src_decoder.layers[dst_i])

        # Permanently freeze pretrained 9L C-stream backbone + norms + embeds/head
        for p in self.c_aa_embed.parameters():
            p.requires_grad = False
        for p in self.c_charge_encoder.parameters():
            p.requires_grad = False
        for p in self.c_head.parameters():
            p.requires_grad = False
        for layer in self.layers:
            for pname, p in layer.named_parameters():
                if ".base." in pname or pname.startswith(("norm1_c.", "norm2_c.", "norm3_c.")):
                    p.requires_grad = False

        self.c_nar_blocks = nn.ModuleList(
            [LightNARXAttnBlock(dim_model=dim_model, n_head=n_head, dim_ff=768, dropout=dropout) for _ in range(n_nar_layers)]
        )
        self.n_nar_blocks = nn.ModuleList(
            [LightNARXAttnBlock(dim_model=dim_model, n_head=n_head, dim_ff=768, dropout=dropout) for _ in range(n_nar_layers)]
        )

        # 6. Compact 384-d SharedLatentCoordinator + Fixed ContinuousSpectralKernelHead
        self.meeting = CompactSharedLatentCoordinator(
            vocab_size=self.vocab_size, dim_model=dim_model, dim_coord=384, n_head=8, dim_ff=1024, n_layers=2, dropout=dropout
        )
        self.meeting.joint_head_c.load_state_dict(self.c_head.state_dict())
        self.meeting.joint_head_n.load_state_dict(self.n_head.state_dict())

        self.phys_kernel = ContinuousSpectralKernelHead(
            res_masses=self.res_masses, vocab_size=self.vocab_size, valid_aa_mask=self.valid_aa_mask
        )

        # Homoscedastic uncertainty weights for [c_pure, n_pure, c_dual, n_dual]
        self.loss_log_vars = nn.Parameter(torch.zeros(4))
        self.set_stage("B")

    @property
    def residue_set(self) -> ResidueSet:
        return self._residue_set

    def set_stage(self, stage: str) -> None:
        """Configure trainable parameter groups cleanly for Stage A (N+NAR warmup) vs Stage B (Joint)."""
        stage = stage.upper()
        if stage not in ("A", "B"):
            raise ValueError(f"Unsupported stage={stage}")
        self.stage = stage

        # C-stream LoRA, C-phys residual, C-mass, C-NAR blocks, Coordinator, PhysKernel, loss_log_vars ONLY train in Stage B
        stage_b_modules = (
            self.c_phys_res,
            self.c_mass_proj,
            self.c_nar_blocks,
            self.meeting,
            self.phys_kernel,
        )
        for mod in stage_b_modules:
            for p in mod.parameters():
                p.requires_grad = (stage == "B")
        self.loss_log_vars.requires_grad = (stage == "B")
        for layer in self.layers:
            for pname, p in layer.named_parameters():
                if "_c" in pname and not pname.startswith("norm"):
                    p.requires_grad = (stage == "B")

    def reverse_sequences(self, peptides: torch.Tensor, target_lengths: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(peptides)
        for b in range(peptides.shape[0]):
            L = int(target_lengths[b].item())
            if L > 0:
                out[b, :L] = torch.flip(peptides[b, :L], dims=[0])
        return out

    def _extract_peak_physics(
        self, spectra: torch.Tensor, precursors: torch.Tensor, spectra_mask: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mz_norm = spectra[:, :, 0].float()
        mz_da = (mz_norm * self.max_mz).clamp(min=0.0)
        inten = spectra[:, :, 1].float().clamp(min=0.0)
        pad_mask = (mz_norm == 0) if spectra_mask is None else (spectra_mask.bool() | (mz_norm == 0))
        inten = inten.masked_fill(pad_mask, 0.0)
        max_i = inten.amax(dim=1, keepdim=True).clamp(min=1e-12)
        rel = (inten / max_i).clamp(min=0.0)
        r_k = torch.sqrt(rel).masked_fill(pad_mask, 0.0)
        log_r = torch.log(1e-3 + r_k).masked_fill(pad_mask, 0.0)
        return mz_da, r_k, log_r, pad_mask

    def attach_n_complement(self, x_c_mem: torch.Tensor, comp_1p_da: torch.Tensor, comp_2p_da: torch.Tensor) -> torch.Tensor:
        n_peaks = comp_1p_da.shape[1]
        n_prefix = x_c_mem.shape[1] - n_peaks
        c1 = self.comp_mass_proj(self.comp_mass_enc(comp_1p_da).to(self.comp_mass_proj.weight.dtype))
        c2 = self.comp_2p_proj(self.comp_mass_enc(comp_2p_da).to(self.comp_2p_proj.weight.dtype))
        comp_feats = c1 + c2
        if n_prefix > 0:
            pad_pref = torch.zeros((x_c_mem.shape[0], n_prefix, x_c_mem.shape[2]), dtype=comp_feats.dtype, device=x_c_mem.device)
            comp_feats = torch.cat([pad_pref, comp_feats], dim=1)
        return x_c_mem + comp_feats.to(x_c_mem.dtype)

    def encode_memories(
        self, spectra: torch.Tensor, precursors: torch.Tensor, spectra_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        self.spec_encoder.eval()
        mz_da, r_k, log_r, pad_mask = self._extract_peak_physics(spectra, precursors, spectra_mask)
        with torch.no_grad():
            x_lcfm, x_mask = self.spec_encoder._encoder(spectra, precursors, spectra_mask)

        x_phys = self.phys_refiner(x_lcfm, x_mask, mz_da, r_k, log_r)
        x_c_mem = x_lcfm + self.c_phys_res((x_phys - x_lcfm).to(self.c_phys_res.weight.dtype)).to(x_lcfm.dtype)
        n_pref = x_phys.shape[1] - mz_da.shape[1]
        log_r_aug = F.pad(log_r, (n_pref, 0), value=0.0)

        h_nar, nar_ctc_logits = self.nar_canvas(x_phys, x_mask, precursors)
        nar_mask = torch.zeros((h_nar.shape[0], h_nar.shape[1]), dtype=torch.bool, device=h_nar.device)

        n1_da = (mz_da - PROTON_MASS).clamp(min=0.0)
        comp_1p_da = (precursors[:, 0:1].float() - n1_da).clamp(min=0.0).unsqueeze(-1)
        n2_da = 2.0 * n1_da
        comp_2p_da = (precursors[:, 0:1].float() - n2_da).clamp(min=0.0).unsqueeze(-1)
        x_n_mem = self.attach_n_complement(x_phys, comp_1p_da, comp_2p_da)

        return {
            "x_c_mem": x_c_mem,
            "x_phys": x_phys,
            "x_n_mem": x_n_mem,
            "x_mask": x_mask,
            "h_nar": h_nar,
            "nar_ctc_logits": nar_ctc_logits,
            "nar_mask": nar_mask,
            "mz_da": mz_da,
            "r_k": r_k,
            "pad_mask": pad_mask,
            "log_r_aug": log_r_aug,
        }

    def encode_spectrum(
        self, spectra: torch.Tensor, precursors: torch.Tensor, spectra_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        return self.encode_memories(spectra, precursors, spectra_mask)

    def forward_stream_states(
        self,
        direction: str,
        spec_mem: torch.Tensor,
        spec_mask: torch.Tensor,
        nar_mem: torch.Tensor,
        nar_mask: torch.Tensor,
        y: Optional[torch.Tensor],
        p: torch.Tensor,
        add_bos: bool = True,
        use_c_nar: bool = True,
    ) -> torch.Tensor:
        if direction == "c":
            aa_emb_mod, chg_enc, mass_enc, mass_proj, nar_blocks = (
                self.c_aa_embed,
                self.c_charge_encoder,
                self.c_mass_enc,
                self.c_mass_proj,
                self.c_nar_blocks,
            )
        elif direction == "n":
            aa_emb_mod, chg_enc, mass_enc, mass_proj, nar_blocks = (
                self.n_aa_embed,
                self.n_charge_encoder,
                self.n_mass_enc,
                self.n_mass_proj,
                self.n_nar_blocks,
            )
        else:
            raise ValueError(f"Unknown direction: {direction}")

        masses = self.spec_encoder.peak_encoder.encode_mass(p[:, None, [0]])
        chg_idx = (p[:, 1].long() - 1).clamp(min=0, max=chg_enc.num_embeddings - 1)
        charges = chg_enc(chg_idx)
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
        y_emb = aa_emb_mod(y)
        if direction == "n" or use_c_nar:
            step_m = self.res_masses[y]
            prefix_m = torch.cumsum(step_m, dim=1)
            target_m = (p[:, 0:1].float() - H2O_MASS).clamp(min=0.0)
            residual_m = (target_m - prefix_m).clamp(min=0.0)
            mass_feats = torch.cat(
                [mass_enc(prefix_m.unsqueeze(-1)), mass_enc(residual_m.unsqueeze(-1))], dim=-1
            ).to(mass_proj.weight.dtype)
            y_emb = y_emb + mass_proj(mass_feats).to(y_emb.dtype)
        y_emb = self.aa_pos_embed(y_emb)

        h = y_emb
        start_nar = self.decoder_layers - self.n_nar_layers
        use_lora = (direction == "n") or use_c_nar
        for li, layer in enumerate(self.layers):
            h = layer(
                h,
                x_full,
                direction=direction,
                tgt_key_padding_mask=y_mask,
                memory_key_padding_mask=x_mask_full,
                use_lora=use_lora,
            )
            if nar_mem is not None and li >= start_nar and (direction == "n" or use_c_nar):
                h = nar_blocks[li - start_nar](h, nar_mem, nar_mask)
        return h

    def _run_meeting(
        self,
        h_c: torch.Tensor,
        h_n: torch.Tensor,
        delta_m: torch.Tensor,
        mass_c: torch.Tensor,
        mass_n: torch.Tensor,
        precursors: torch.Tensor,
        mem: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits_c, logits_n = self.meeting(
            h_c, h_n, delta_m, mem["h_nar"], mem["x_phys"], mem["x_mask"], mem["log_r_aug"]
        )
        logits_c, logits_n = self.phys_kernel(
            logits_c, logits_n, mass_c, mass_n, precursors[:, 0], mem["mz_da"], mem["r_k"], mem["pad_mask"]
        )
        return logits_c, logits_n

    def forward_train(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: torch.Tensor,
        peptides_rev: torch.Tensor,
        target_lengths: torch.Tensor,
        eval_mode: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        mem = self.encode_memories(spectra, precursors, spectra_mask)
        peptides_fwd = self.reverse_sequences(peptides_rev, target_lengths)
        B = peptides_rev.shape[0]
        eos_col = torch.zeros((B, 1), dtype=peptides_rev.dtype, device=peptides_rev.device)

        h_n_all = self.forward_stream_states(
            "n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], peptides_fwd, precursors, add_bos=True
        )
        logits_n_pure = self.n_head(h_n_all)
        targets_n_pure = torch.cat([peptides_fwd, eos_col], dim=1)
        for b in range(B):
            L = int(target_lengths[b].item())
            if L < targets_n_pure.shape[1]:
                targets_n_pure[b, L] = self.eos_idx

        out: Dict[str, torch.Tensor] = {
            "mem": mem,
            "peptides_fwd": peptides_fwd,
            "target_lengths": target_lengths,
            "nar_ctc_logits": mem["nar_ctc_logits"],
            "logits_n_pure": logits_n_pure,
            "targets_n_pure": targets_n_pure,
        }
        if self.stage == "A":
            return out

        h_c_all = self.forward_stream_states(
            "c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], peptides_rev, precursors, add_bos=True, use_c_nar=True
        )
        logits_c_pure = self.c_head(h_c_all)
        targets_c_pure = torch.cat([peptides_rev, eos_col], dim=1)
        for b in range(B):
            L = int(target_lengths[b].item())
            if L < targets_c_pure.shape[1]:
                targets_c_pure[b, L] = self.eos_idx

        max_states = 16 if eval_mode is None else None
        sched = sample_uniform_triangle_schedule(
            peptides_fwd=peptides_fwd,
            target_lengths=target_lengths,
            precursors=precursors,
            res_masses=self.res_masses,
            eos_idx=self.eos_idx,
            max_states=max_states,
            eval_mode=eval_mode,
        )
        T = sched["idx_c"].shape[1]
        b_idx = torch.arange(B, device=peptides_rev.device).unsqueeze(1).expand(B, T)
        h_c_sel = h_c_all[b_idx, sched["idx_c"]]
        h_n_sel = h_n_all[b_idx, sched["idx_n"]]

        logits_c_dual, logits_n_dual = self._run_meeting(
            h_c_sel, h_n_sel, sched["delta_m"], sched["mass_c"], sched["mass_n"], precursors, mem
        )
        out.update(
            {
                "logits_c_pure": logits_c_pure,
                "targets_c_pure": targets_c_pure,
                "logits_c_dual": logits_c_dual,
                "logits_n_dual": logits_n_dual,
                "targets_c_dual": sched["target_c"],
                "targets_n_dual": sched["target_n"],
            }
        )
        return out

    def compute_swap_bt_loss(
        self,
        mem: Dict[str, torch.Tensor],
        precursors: torch.Tensor,
        peptides_fwd: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        B = peptides_fwd.shape[0]
        device = peptides_fwd.device
        idx_i = self._residue_set.residue_to_index.get("I", -1)
        idx_l = self._residue_set.residue_to_index.get("L", -1)
        il_set = {x for x in (idx_i, idx_l) if x >= 0}

        valid_b, chosen_k, seq_true_list, seq_swap_list = [], [], [], []
        mass_k_list, mass_u_list, mass_v_list, u_list, v_list, tm_list = [], [], [], [], [], []

        pep_cpu = peptides_fwd.detach().cpu().tolist()
        len_cpu = target_lengths.detach().cpu().tolist()
        mass_table = self.res_masses.detach().cpu().tolist()
        tm_cpu = (precursors[:, 0].float() - H2O_MASS).clamp(min=0.0).detach().cpu().tolist()

        for b in range(B):
            L = int(len_cpu[b])
            if L < 4:
                continue
            seq = pep_cpu[b][:L]
            cand_ks = [
                k
                for k in range(L - 1)
                if seq[k] != seq[k + 1]
                and not ({seq[k], seq[k + 1]} <= il_set)
                and self.valid_aa_mask[seq[k]].item() > 0.5
                and self.valid_aa_mask[seq[k + 1]].item() > 0.5
            ]
            if not cand_ks:
                continue
            k = cand_ks[int(torch.randint(0, len(cand_ks), (1,)).item())]
            u, v = seq[k], seq[k + 1]
            st = torch.tensor(seq[: k + 2], dtype=torch.long, device=device)
            sw = st.clone()
            sw[k], sw[k + 1] = v, u
            valid_b.append(b)
            chosen_k.append(k)
            seq_true_list.append(st)
            seq_swap_list.append(sw)
            mass_k_list.append(sum(float(mass_table[t]) for t in seq[:k]))
            mass_u_list.append(float(mass_table[u]))
            mass_v_list.append(float(mass_table[v]))
            u_list.append(u)
            v_list.append(v)
            tm_list.append(float(tm_cpu[b]))

        if not valid_b:
            return torch.zeros((), dtype=torch.float32, device=device)

        K = len(valid_b)
        b_t = torch.tensor(valid_b, dtype=torch.long, device=device)
        k_t = torch.tensor(chosen_k, dtype=torch.long, device=device)
        max_len = max(int(s.shape[0]) for s in seq_true_list)
        y_pair = torch.zeros((2 * K, max_len), dtype=torch.long, device=device)
        for idx in range(K):
            s_len = seq_true_list[idx].shape[0]
            y_pair[idx, :s_len] = seq_true_list[idx]
            y_pair[K + idx, :s_len] = seq_swap_list[idx]

        sub_b = torch.cat([b_t, b_t], dim=0)
        sub_prec = precursors[sub_b]
        sub_mem = {k_m: v_m[sub_b] for k_m, v_m in mem.items()}

        h_n_all = self.forward_stream_states(
            "n", sub_mem["x_n_mem"], sub_mem["x_mask"], sub_mem["h_nar"], sub_mem["nar_mask"], y_pair, sub_prec, add_bos=True
        )
        h_c_zero = self.forward_stream_states(
            "c", sub_mem["x_c_mem"], sub_mem["x_mask"], sub_mem["h_nar"], sub_mem["nar_mask"], None, sub_prec, add_bos=False
        )[:, 0:1, :].expand(2 * K, 2, -1)

        p_idx = torch.arange(2 * K, device=device)
        k_pair = torch.cat([k_t, k_t], dim=0)
        h_n_steps = torch.stack([h_n_all[p_idx, k_pair], h_n_all[p_idx, k_pair + 1]], dim=1)

        mk_t = torch.tensor(mass_k_list, dtype=torch.float32, device=device)
        mu_t = torch.tensor(mass_u_list, dtype=torch.float32, device=device)
        mv_t = torch.tensor(mass_v_list, dtype=torch.float32, device=device)
        tm_t = torch.tensor(tm_list, dtype=torch.float32, device=device)

        mn_0 = torch.cat([mk_t, mk_t], dim=0)
        mn_1 = torch.cat([mk_t + mu_t, mk_t + mv_t], dim=0)
        mn_pair = torch.stack([mn_0, mn_1], dim=1)
        mc_pair = torch.zeros_like(mn_pair)
        dm_pair = (torch.cat([tm_t, tm_t], dim=0).unsqueeze(1).expand(2 * K, 2) - mn_pair).clamp(min=0.0)

        _, logits_n_pair = self._run_meeting(h_c_zero, h_n_steps, dm_pair, mc_pair, mn_pair, sub_prec, sub_mem)
        lp_pair = torch.log_softmax(logits_n_pair.float(), dim=-1)

        u_t = torch.tensor(u_list, dtype=torch.long, device=device)
        v_t = torch.tensor(v_list, dtype=torch.long, device=device)
        pk = torch.arange(K, device=device)
        s_true = lp_pair[pk, 0, u_t] + lp_pair[pk, 1, v_t]
        s_swap = lp_pair[K + pk, 0, v_t] + lp_pair[K + pk, 1, u_t]
        return -F.logsigmoid(s_true - s_swap).mean()

    def compute_loss(
        self,
        out: Dict[str, torch.Tensor],
        precursors: Optional[torch.Tensor] = None,
        target_lengths: Optional[torch.Tensor] = None,
        ctc_weight: float = 0.25,
        swap_weight: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        peptides_fwd = out["peptides_fwd"]
        tl = out["target_lengths"] if target_lengths is None else target_lengths
        ctc_lp = F.log_softmax(out["nar_ctc_logits"].float(), dim=-1).permute(1, 0, 2)
        in_lens = torch.full((peptides_fwd.shape[0],), ctc_lp.shape[0], dtype=torch.long, device=peptides_fwd.device)
        ctc_loss = F.ctc_loss(ctc_lp, peptides_fwd, in_lens, tl, blank=self.pad_idx, zero_infinity=True)

        tnp = out["targets_n_pure"]
        vp_n = tnp != 0
        ce_np = F.cross_entropy(out["logits_n_pure"].float()[vp_n], tnp[vp_n])

        if self.stage == "A":
            total = ce_np + float(ctc_weight) * ctc_loss
            return total, {"np": float(ce_np.item()), "ctc": float(ctc_loss.item())}

        tcp = out["targets_c_pure"]
        tcd, tnd = out["targets_c_dual"], out["targets_n_dual"]
        vp = tcp != 0
        vd = tcd != 0

        ce_cp = F.cross_entropy(out["logits_c_pure"].float()[vp], tcp[vp])
        ce_cd = F.cross_entropy(out["logits_c_dual"].float()[vd], tcd[vd])
        ce_nd = F.cross_entropy(out["logits_n_dual"].float()[vd], tnd[vd])

        lv = self.loss_log_vars.clamp(-4.0, 4.0)
        losses = torch.stack([ce_cp, ce_np, ce_cd, ce_nd])
        total = (0.5 * torch.exp(-lv) * losses + 0.5 * lv).sum() + float(ctc_weight) * ctc_loss
        stats = {
            "cp": float(ce_cp.item()),
            "np": float(ce_np.item()),
            "cd": float(ce_cd.item()),
            "nd": float(ce_nd.item()),
            "ctc": float(ctc_loss.item()),
        }
        if swap_weight > 0.0 and precursors is not None:
            swap_bt = self.compute_swap_bt_loss(out["mem"], precursors, peptides_fwd, tl)
            total = total + float(swap_weight) * swap_bt
            stats["swap"] = float(swap_bt.item())
        return total, stats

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
        self, spectra: torch.Tensor, precursors: torch.Tensor, spectra_mask: Optional[torch.Tensor] = None
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (self.use_bf16 and spectra.is_cuda) else nullcontext()
        with ctx:
            mem = self.encode_memories(spectra, precursors, spectra_mask)
            h_c0 = self.forward_stream_states("c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], None, precursors, add_bos=False)[:, -1:, :]
            h_n0 = self.forward_stream_states("n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], None, precursors, add_bos=False)[:, -1:, :]
            dm0 = (precursors[:, 0:1].float() - H2O_MASS).clamp(min=0.0)
            z0 = torch.zeros_like(dm0)
            lc, ln = self._run_meeting(h_c0, h_n0, dm0, z0, z0, precursors, mem)
        return mem, torch.log_softmax(lc[:, 0, :].float(), dim=-1), torch.log_softmax(ln[:, 0, :].float(), dim=-1)

    @torch.no_grad()
    def score_dual_step(
        self,
        y_c: Optional[torch.Tensor],
        len_c: torch.Tensor,
        y_n: Optional[torch.Tensor],
        len_n: torch.Tensor,
        delta_m: torch.Tensor,
        precursors: torch.Tensor,
        mem: Dict[str, torch.Tensor],
        mass_c: Optional[torch.Tensor] = None,
        mass_n: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = mem["x_c_mem"].shape[0]
        b_idx = torch.arange(B, device=mem["x_c_mem"].device)
        if mass_c is None:
            mass_c = torch.zeros((B,), dtype=torch.float32, device=mem["x_c_mem"].device)
        if mass_n is None:
            mass_n = torch.zeros((B,), dtype=torch.float32, device=mem["x_c_mem"].device)
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (self.use_bf16 and mem["x_c_mem"].is_cuda) else nullcontext()
        with ctx:
            h_c_all = self.forward_stream_states(
                "c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], y_c, precursors, add_bos=(y_c is not None)
            )
            h_n_all = self.forward_stream_states(
                "n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], y_n, precursors, add_bos=(y_n is not None)
            )
            h_c_cur = h_c_all[b_idx, len_c].unsqueeze(1)
            h_n_cur = h_n_all[b_idx, len_n].unsqueeze(1)
            lc, ln = self._run_meeting(
                h_c_cur, h_n_cur, delta_m.float().unsqueeze(1), mass_c.float().unsqueeze(1), mass_n.float().unsqueeze(1), precursors, mem
            )
        return torch.log_softmax(lc[:, 0, :].float(), dim=-1), torch.log_softmax(ln[:, 0, :].float(), dim=-1)

    @torch.no_grad()
    def score_pure_directions(
        self, seqs_str: List[str], precursors: torch.Tensor, mem: Dict[str, torch.Tensor]
    ) -> Tuple[List[float], List[float]]:
        B = len(seqs_str)
        device = mem["x_c_mem"].device
        encoded = [self.residue_set.encode(self.residue_set.tokenize(s)) if s else [self.eos_idx] for s in seqs_str]
        L_max = max(len(x) for x in encoded)
        pep_fwd = torch.zeros((B, L_max), dtype=torch.long, device=device)
        lens = torch.zeros((B,), dtype=torch.long, device=device)
        for i, e in enumerate(encoded):
            pep_fwd[i, : len(e)] = torch.tensor(e, device=device)
            lens[i] = len(e)
        pep_rev = self.reverse_sequences(pep_fwd, lens)

        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (self.use_bf16 and device.type == "cuda") else nullcontext()
        with ctx:
            h_c = self.forward_stream_states(
                "c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], pep_rev, precursors, add_bos=True
            )
            h_n = self.forward_stream_states(
                "n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], pep_fwd, precursors, add_bos=True
            )
            lc = self.c_head(h_c)
            ln = self.n_head(h_n)
            if self.phys_kernel is not None:
                mc_seq = F.pad(torch.cumsum(self.res_masses[pep_rev], dim=1), (1, 0), value=0.0)[:, : h_c.shape[1]]
                mn_seq = F.pad(torch.cumsum(self.res_masses[pep_fwd], dim=1), (1, 0), value=0.0)[:, : h_n.shape[1]]
                lc, ln = self.phys_kernel(
                    lc, ln, mc_seq, mn_seq, precursors[:, 0], mem["mz_da"], mem["r_k"], mem["pad_mask"]
                )
            lp_c = torch.log_softmax(lc.float(), dim=-1)
            lp_n = torch.log_softmax(ln.float(), dim=-1)

        eos_col = torch.zeros((B, 1), dtype=pep_fwd.dtype, device=device)
        tc = torch.cat([pep_rev, eos_col], dim=1)
        tn = torch.cat([pep_fwd, eos_col], dim=1)
        for b in range(B):
            L = int(lens[b].item())
            if L < tc.shape[1]:
                tc[b, L] = self.eos_idx
                tn[b, L] = self.eos_idx
        mc = (tc != 0) & (tc != self.eos_idx)
        mn = (tn != 0) & (tn != self.eos_idx)
        sc = (torch.gather(lp_c, -1, tc.unsqueeze(-1)).squeeze(-1) * mc).sum(dim=1).cpu().tolist()
        sn = (torch.gather(lp_n, -1, tn.unsqueeze(-1)).squeeze(-1) * mn).sum(dim=1).cpu().tolist()
        return [float(x) if s else -1e9 for x, s in zip(sc, seqs_str)], [float(x) if s else -1e9 for x, s in zip(sn, seqs_str)]
