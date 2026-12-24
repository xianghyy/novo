"""CrossNovo-style FM + InstaNovo 1.2 (AR) guided by continuous NAR (FMPrimeNovo) hidden states."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from esm2_ptm_bridge import DEFAULT_ESM35M_DIR, AttentionPool, ESM2PTMPeptideEncoder, StableHardInfoNCE
from fm_in12_esm35m_model import FourierMassEncoder, ZeroGatedESMXAttnBlock
from fm_primenovo_model import FMPrimeNovo
from instanovo.constants import H2O_MASS
from instanovo.inference.interfaces import Decodable
from instanovo.utils.residues import ResidueSet
from instanovo_fm.downstream.de_novo_sequencing.model import DownstreamDeNovo

MAX_NAR_LEN = 40


class FMIn12NARLatent(nn.Module, Decodable):
    """FM + IN 1.2 AR Decoder with FourierMassEncoder, spec_pool/InfoNCE, and continuous NAR latent X-Attn."""

    def __init__(
        self,
        residue_set: ResidueSet,
        foundation_checkpoint: Optional[str] = None,
        ar_warmstart_ckpt: Optional[str] = None,
        nar_ckpt: Optional[str] = None,
        esm_ckpt_dir: str = str(DEFAULT_ESM35M_DIR),
        unfreeze_esm_layers: int = 2,
        dim_model: int = 768,
        n_head: int = 12,
        dim_feedforward: int = 3072,
        encoder_layers: int = 12,
        decoder_layers: int = 9,
        n_nar_gated_layers: int = 3,
        dropout: float = 0.1,
        max_mz: float = 2500.0,
        min_mz: float = 50.0,
        max_charge: int = 10,
        max_nar_len: int = MAX_NAR_LEN,
    ) -> None:
        super().__init__()
        self._residue_set = residue_set
        self.dim_model = dim_model
        self.decoder_layers = decoder_layers
        self.n_nar_gated_layers = n_nar_gated_layers
        self.max_nar_len = max_nar_len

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
        self.base = DownstreamDeNovo(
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
        if ar_warmstart_ckpt:
            sd = torch.load(ar_warmstart_ckpt, map_location="cpu", weights_only=False)
            state = sd["state_dict"] if "state_dict" in sd else sd["model"]
            self.base.load_state_dict(state, strict=True)
        elif foundation_checkpoint:
            self.base.load_encoder_from_foundation(foundation_checkpoint)

        # Frozen FMPrimeNovo provides continuous bidirectional CTC decoder hidden states h_last
        self.nar_drafter = FMPrimeNovo(
            residue_set=residue_set,
            foundation_checkpoint=None,
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            dropout=dropout,
            max_mz=max_mz,
            min_mz=min_mz,
            max_charge=max_charge,
            max_pep_len=max_nar_len,
        )
        if nar_ckpt:
            nsd = torch.load(nar_ckpt, map_location="cpu", weights_only=False)
            nstate = nsd["state_dict"] if "state_dict" in nsd else nsd["model"]
            self.nar_drafter.load_state_dict(nstate, strict=True)
        for p in self.nar_drafter.parameters():
            p.requires_grad = False
        self.nar_drafter.eval()

        # Trainable projection from NAR CTC latent space (768) into AR cross-attention KV space (768)
        self.nar_proj = nn.Sequential(
            nn.LayerNorm(dim_model),
            nn.Linear(dim_model, dim_model),
            nn.GELU(),
            nn.Linear(dim_model, dim_model),
        )

        # Residue mass table for continuous step-wise prefix + residual mass conditioning
        masses = torch.tensor(
            [float(residue_set.residue_masses.get(residue_set.index_to_residue[i], 0.0)) for i in range(len(residue_set))],
            dtype=torch.float32,
        )
        self.register_buffer("res_masses", masses, persistent=False)
        self.mass_enc = FourierMassEncoder(dim_model=128)
        self.mass_proj = nn.Linear(256, dim_model)
        nn.init.zeros_(self.mass_proj.weight)
        nn.init.zeros_(self.mass_proj.bias)

        # Global spectral semantic alignment (identical to AR v2)
        self.spec_pool = AttentionPool(dim_model, dim_model)
        self.spec_to_mem = nn.Linear(dim_model, dim_model)
        nn.init.zeros_(self.spec_to_mem.weight)
        nn.init.zeros_(self.spec_to_mem.bias)

        # Used only during forward_train for InfoNCE alignment (never needed at inference)
        self.esm_encoder = ESM2PTMPeptideEncoder(
            residue_set=residue_set,
            ckpt_dir=esm_ckpt_dir,
            dim_out=dim_model,
            unfreeze_last_n=unfreeze_esm_layers,
        )
        self.infonce = StableHardInfoNCE(tau=0.07)

        # Zero-initialized gated cross-attention blocks reading continuous NAR hidden states
        self.nar_blocks = nn.ModuleList(
            [ZeroGatedESMXAttnBlock(dim_model=dim_model, n_head=n_head, dropout=dropout) for _ in range(n_nar_gated_layers)]
        )

    @property
    def residue_set(self) -> ResidueSet:
        return self._residue_set

    def get_residue_masses(self, mass_scale: int) -> torch.Tensor:
        return self.base.get_residue_masses(mass_scale)

    def get_eos_index(self) -> int:
        return self.base.get_eos_index()

    def get_empty_index(self) -> int:
        return self.base.get_empty_index()

    def decode(self, sequence: torch.Tensor) -> list[str]:
        return self.base.decode(sequence)

    @staticmethod
    def _reverse_valid_tokens(tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        B, _ = tokens.shape
        out = torch.zeros_like(tokens)
        for b in range(B):
            n = int(lengths[b].item())
            if n > 0:
                out[b, :n] = torch.flip(tokens[b, :n], dims=[0])
        return out

    def encode_with_sem(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, x_mask = self.base._encoder(spectra, precursors, spectra_mask)
        z_spec = self.spec_pool(x, x_mask)
        sem_tok = self.spec_to_mem(z_spec).unsqueeze(1)
        x_aug = torch.cat([sem_tok, x], dim=1)
        sem_mask = torch.zeros((x_mask.shape[0], 1), dtype=torch.bool, device=x_mask.device)
        x_mask_aug = torch.cat([sem_mask, x_mask], dim=1)
        return x_aug, x_mask_aug, z_spec

    def get_nar_latent(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract continuous bidirectional NAR decoder hidden states h_last: (B, 40, 768) without argmax."""
        with torch.no_grad():
            self.nar_drafter.eval()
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
        return h_nar, nar_mask

    def _prepare_dec_inputs(
        self,
        spec_mem: torch.Tensor,
        spec_mask: torch.Tensor,
        y: Optional[torch.Tensor],
        y_mask: Optional[torch.Tensor],
        p: torch.Tensor,
        add_bos: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        masses = self.base.peak_encoder.encode_mass(p[:, None, [0]])
        chg_idx = (p[:, 1].long() - 1).clamp(min=0, max=self.base.charge_encoder.num_embeddings - 1)
        charges = self.base.charge_encoder(chg_idx)
        prec_tok = masses + charges[:, None, :]
        x_full = torch.cat([prec_tok, spec_mem], dim=1)
        prec_mask = torch.zeros((spec_mask.shape[0], 1), dtype=torch.bool, device=spec_mask.device)
        x_mask_full = torch.cat([prec_mask, spec_mask], dim=1)

        if y is None:
            y = torch.full((x_full.shape[0], 1), self._residue_set.SOS_INDEX, dtype=torch.long, device=x_full.device)
        elif add_bos:
            bos = torch.full((y.shape[0], 1), self._residue_set.SOS_INDEX, dtype=y.dtype, device=y.device)
            y = torch.cat([bos, y], dim=1)
            if y_mask is not None:
                bos_mask = torch.zeros((y_mask.shape[0], 1), dtype=torch.bool, device=y_mask.device)
                y_mask = torch.cat([bos_mask, y_mask], dim=1)

        y_emb = self.base.aa_embed(y)
        if y_mask is None:
            y_mask = y == self._residue_set.PAD_INDEX

        step_m = self.res_masses[y]
        prefix_m = torch.cumsum(step_m, dim=1)
        target_m = (p[:, 0:1].float() - H2O_MASS).clamp(min=0.0)
        residual_m = (target_m - prefix_m).clamp(min=0.0)
        mass_feats = torch.cat(
            [self.mass_enc(prefix_m.unsqueeze(-1)), self.mass_enc(residual_m.unsqueeze(-1))], dim=-1
        )
        y_emb = y_emb + self.mass_proj(mass_feats)
        y_emb = self.base.aa_pos_embed(y_emb)
        c_mask = self.base._get_causal_mask(y_emb.shape[1]).to(y_emb.device)
        return y_emb, y_mask, c_mask, x_full, x_mask_full

    def _decode_with_nar(
        self,
        spec_mem: torch.Tensor,
        spec_mask: torch.Tensor,
        nar_mem: Optional[torch.Tensor],
        nar_mask: Optional[torch.Tensor],
        y: Optional[torch.Tensor],
        y_mask: Optional[torch.Tensor],
        p: torch.Tensor,
        add_bos: bool = True,
    ) -> torch.Tensor:
        y_emb, y_mask, c_mask, x_full, x_mask_full = self._prepare_dec_inputs(
            spec_mem, spec_mask, y, y_mask, p, add_bos=add_bos
        )
        h = y_emb
        start_nar = self.decoder_layers - self.n_nar_gated_layers
        for li, layer in enumerate(self.base.decoder.layers):
            h = layer(
                h,
                x_full,
                tgt_mask=c_mask,
                tgt_key_padding_mask=y_mask,
                memory_key_padding_mask=x_mask_full,
            )
            if nar_mem is not None and li >= start_nar:
                h = self.nar_blocks[li - start_nar](h, nar_mem, nar_mask)
        if self.base.decoder.norm is not None:
            h = self.base.decoder.norm(h)
        return self.base.head(h)

    def forward_train(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: torch.Tensor,
        peptides_rev: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        x_aug, x_mask_aug, z_spec = self.encode_with_sem(spectra, precursors, spectra_mask)
        h_nar, nar_mask = self.get_nar_latent(spectra, precursors, spectra_mask)

        y_mask = peptides_rev == self._residue_set.PAD_INDEX
        ar_logits = self._decode_with_nar(
            x_aug, x_mask_aug, h_nar, nar_mask, peptides_rev, y_mask, precursors, add_bos=True
        )

        # Global spectral-peptide alignment via InfoNCE (controlled parity with AR v2)
        peptides_fwd = self._reverse_valid_tokens(peptides_rev, target_lengths)
        z_pep_pos = self.esm_encoder(peptides_fwd, target_lengths)
        hard_negs = self.esm_encoder.generate_hard_negatives(peptides_fwd, target_lengths, num_neg=2)
        B, K, L = hard_negs.shape
        z_pep_syn = self.esm_encoder(
            hard_negs.view(B * K, L),
            target_lengths.unsqueeze(1).expand(B, K).reshape(B * K),
        ).view(B, K, -1)
        il_hashes = self.esm_encoder.compute_il_hashes(peptides_fwd, target_lengths)
        loss_nce, stats = self.infonce(z_spec, z_pep_pos, z_pep_syn, il_hashes)
        return ar_logits, loss_nce, stats

    # Decodable interface for KnapsackBeamSearchDecoder
    def init(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_aug, x_mask_aug, _ = self.encode_with_sem(spectra, precursors, spectra_mask)
            h_nar, nar_mask = self.get_nar_latent(spectra, precursors, spectra_mask)
            mem_cat = torch.cat([x_aug, h_nar], dim=1)
            mask_cat = torch.cat([x_mask_aug, nar_mask], dim=1)
            logits = self._decode_with_nar(x_aug, x_mask_aug, h_nar, nar_mask, None, None, precursors, add_bos=False)
        return (mem_cat, mask_cat), torch.log_softmax(logits[:, -1, :].float(), dim=-1)

    def score_candidates(
        self,
        sequences: torch.Tensor,
        precursor_mass_charge: torch.Tensor,
        spectra: torch.Tensor,
        spectra_mask: torch.Tensor,
    ) -> torch.Tensor:
        spec_mem = spectra[:, :-self.max_nar_len, :]
        spec_mask = spectra_mask[:, :-self.max_nar_len]
        nar_mem = spectra[:, -self.max_nar_len:, :]
        nar_mask = spectra_mask[:, -self.max_nar_len:]
        y = sequences if sequences.shape[1] > 0 else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = self._decode_with_nar(
                spec_mem, spec_mask, nar_mem, nar_mask, y, None, precursor_mass_charge, add_bos=(y is not None)
            )
        return torch.log_softmax(logits[:, -1, :].float(), dim=-1)
