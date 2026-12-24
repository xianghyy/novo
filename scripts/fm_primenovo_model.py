"""Nature-grade bridge connecting InstaNovo-FM encoder to PrimeNovo NAR CTC decoder."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from instanovo_fm.downstream.de_novo_sequencing.model import DownstreamDeNovo
from instanovo.utils.residues import ResidueSet


def _get_clones(module: nn.Module, n: int) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


class SinusoidalPositionalEncoder(nn.Module):
    """Standard sinusoidal positional encoding matching PrimeNovo PeptideDecoder."""

    def __init__(self, dim_model: int, max_len: int = 128) -> None:
        super().__init__()
        pe = torch.zeros(max_len, dim_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / dim_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class PrecursorMassEncoder(nn.Module):
    """Sinusoidal Fourier encoder for neutral precursor mass (matching PrimeNovo MassEncoder)."""

    def __init__(self, dim_model: int, min_val: float = 0.001, max_val: float = 10000.0) -> None:
        super().__init__()
        n_sin = dim_model // 2
        n_cos = dim_model - n_sin
        sin_term = torch.logspace(
            torch.log10(torch.tensor(min_val)),
            torch.log10(torch.tensor(max_val)),
            n_sin,
        )
        cos_term = torch.logspace(
            torch.log10(torch.tensor(min_val)),
            torch.log10(torch.tensor(max_val)),
            n_cos,
        )
        self.register_buffer("sin_term", sin_term)
        self.register_buffer("cos_term", cos_term)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 1)
        sin_emb = torch.sin(x * self.sin_term)
        cos_emb = torch.cos(x * self.cos_term)
        return torch.cat([sin_emb, cos_emb], dim=-1)


class FMToCTCBridge(nn.Module):
    """Residual pre-norm projection adapter from InstaNovo-FM space to NAR CTC decoder."""

    def __init__(self, dim_model: int = 768, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_in = nn.LayerNorm(dim_model)
        self.mlp = nn.Sequential(
            nn.Linear(dim_model, dim_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_model, dim_model),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.norm_out = nn.LayerNorm(dim_model)

    def forward(self, enc_out: torch.Tensor) -> torch.Tensor:
        return self.norm_out(enc_out + self.mlp(self.norm_in(enc_out)))


class PrimeNovoCTCDecoder(nn.Module):
    """Non-autoregressive bidirectional Transformer CTC decoder (PrimeNovo architecture at 768-d)."""

    def __init__(
        self,
        vocab_size: int,
        dim_model: int = 768,
        n_head: int = 12,
        dim_feedforward: int = 3072,
        n_layers: int = 9,
        dropout: float = 0.1,
        max_charge: int = 10,
        max_pep_len: int = 40,
    ) -> None:
        super().__init__()
        self.dim_model = dim_model
        self.max_pep_len = max_pep_len
        self.n_layers = n_layers

        self.mass_encoder = PrecursorMassEncoder(dim_model)
        self.charge_encoder = nn.Embedding(max_charge, dim_model)
        self.pos_encoder = SinusoidalPositionalEncoder(dim_model, max_len=max_pep_len + 4)

        layer = nn.TransformerDecoderLayer(
            d_model=dim_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=dropout,
        )
        self.layers = _get_clones(layer, n_layers)
        self.final = nn.Linear(dim_model, vocab_size)

    def forward(
        self,
        precursors: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
        return_all_layers: bool = False,
    ) -> torch.Tensor | List[torch.Tensor]:
        # precursors: (B, 3) -> [neutral_mass, charge, precursor_mz]
        masses = self.mass_encoder(precursors[:, None, [0]].float())
        charge_idx = (precursors[:, 1].long() - 1).clamp(min=0, max=self.charge_encoder.num_embeddings - 1)
        charges = self.charge_encoder(charge_idx)
        prec_emb = masses + charges[:, None, :]  # (B, 1, D)

        tgt = prec_emb.repeat(1, self.max_pep_len, 1)  # (B, T, D)
        tgt = self.pos_encoder(tgt)

        output = tgt
        outputs = []
        for mod in self.layers:
            output = mod(
                output,
                memory,
                tgt_mask=None,
                tgt_key_padding_mask=None,
                memory_key_padding_mask=memory_key_padding_mask,
            )
            if return_all_layers:
                outputs.append(self.final(output))

        if return_all_layers:
            return outputs
        return self.final(output)


class FMPrimeNovo(nn.Module):
    """InstaNovo-FM encoder + FMToCTCBridge + PrimeNovo non-autoregressive CTC decoder."""

    def __init__(
        self,
        residue_set: ResidueSet,
        foundation_checkpoint: Optional[str] = None,
        dim_model: int = 768,
        n_head: int = 12,
        dim_feedforward: int = 3072,
        encoder_layers: int = 12,
        decoder_layers: int = 9,
        dropout: float = 0.1,
        max_mz: float = 2500.0,
        min_mz: float = 50.0,
        max_charge: int = 10,
        max_pep_len: int = 40,
        fm_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.residue_set = residue_set
        self.vocab_size = len(residue_set)
        self.blank_idx = int(residue_set.PAD_INDEX)  # 0
        self.max_pep_len = max_pep_len

        default_fm_cfg = {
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
        cfg = fm_cfg or default_fm_cfg

        fm_backbone = DownstreamDeNovo(
            residue_set=residue_set,
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            encoder_layers=encoder_layers,
            decoder_layers=1,
            dropout=dropout,
            use_flash_attention=False,
            conv_peak_encoder=False,
            peak_encoder_type="multiscale",
            max_mz=max_mz,
            min_mz=min_mz,
            max_charge=max_charge,
            use_meta_token=False,
            cfg=cfg,
        )
        if foundation_checkpoint is not None:
            fm_backbone.load_encoder_from_foundation(foundation_checkpoint)

        # Strip unused autoregressive decoder heads to save VRAM/params
        for attr in ("decoder", "head", "aa_embed", "aa_pos_embed", "charge_encoder"):
            if hasattr(fm_backbone, attr):
                delattr(fm_backbone, attr)

        self.fm_encoder = fm_backbone
        self.bridge = FMToCTCBridge(dim_model=dim_model, dropout=dropout)
        self.ctc_decoder = PrimeNovoCTCDecoder(
            vocab_size=self.vocab_size,
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=decoder_layers,
            dropout=dropout,
            max_charge=max_charge,
            max_pep_len=max_pep_len,
        )

    def set_encoder_trainable(self, trainable: bool) -> None:
        for p in self.fm_encoder.parameters():
            p.requires_grad = trainable

    def forward(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: Optional[torch.Tensor] = None,
        return_all_layers: bool = False,
    ) -> torch.Tensor | List[torch.Tensor]:
        enc_out, enc_mask = self.fm_encoder._encoder(spectra, precursors, spectra_mask)
        memory = self.bridge(enc_out)
        return self.ctc_decoder(
            precursors=precursors,
            memory=memory,
            memory_key_padding_mask=enc_mask,
            return_all_layers=return_all_layers,
        )

    @staticmethod
    def ctc_greedy_collapse(token_ids: List[int], blank_idx: int = 0) -> List[int]:
        collapsed: List[int] = []
        prev = None
        for idx in token_ids:
            if idx != prev and idx != blank_idx and idx > 2:
                collapsed.append(idx)
            prev = idx
        return collapsed

    def decode_greedy(self, logits: torch.Tensor) -> Tuple[List[List[str]], List[float]]:
        """Greedy CTC decoding with sequence log-probability score."""
        log_probs = F.log_softmax(logits, dim=-1)  # (B, T, V)
        max_lp, pred_ids = log_probs.max(dim=-1)  # (B, T)
        seq_scores = max_lp.sum(dim=-1).cpu().tolist()
        pred_ids_list = pred_ids.cpu().tolist()

        peptides: List[List[str]] = []
        for ids in pred_ids_list:
            clean_ids = self.ctc_greedy_collapse(ids, blank_idx=self.blank_idx)
            peptides.append([self.residue_set.index_to_residue[i] for i in clean_ids])
        return peptides, seq_scores
