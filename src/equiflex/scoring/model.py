"""Single-checkpoint Reference-Calibrated MDN (``PMF-MDN``) model and crystal loss."""
from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch
from torch import Tensor, nn

from equiflex.scoring.pmf_mdn import ReferenceCalibratedMDN, pair_steric_allow_distance


@dataclass
class MDNScorerConfig:
    """Configuration for ``ReferenceCalibratedMDN`` over frozen EquiFlex ``q_chem``."""

    hidden: int = 128
    pair_hidden: int = 128
    n_gaussians: int = 10
    dropout: float = 0.15
    sigma_floor: float = 0.1
    mu_floor: float = 0.0
    backbone_loss_weight: float = 0.25
    loss_cutoff: float = 9.0
    score_cutoff: float = 5.0
    residual_init: float = 1e-3
    single_dim: int = 512
    single_source_checkpoint: str = ''
    single_source_sha256: str = ''
    nll_weight: float = 1.0
    clash_weight: float = 0.05

    def __post_init__(self):
        if not (0.0 <= self.backbone_loss_weight <= 1.0):
            raise ValueError('backbone_loss_weight must lie in [0, 1]')
        if self.nll_weight <= 0.0 or self.clash_weight < 0.0:
            raise ValueError('nll_weight must be > 0 and clash_weight must be >= 0')

    @classmethod
    def from_checkpoint_dict(cls, raw: dict) -> 'MDNScorerConfig':
        encoder = raw.get('encoder', 'equiflex_single')
        head = raw.get('single_head', 'pmf_mdn')
        single_input = raw.get('single_input', 'q_chem')
        if encoder != 'equiflex_single' or head != 'pmf_mdn' or single_input != 'q_chem' or raw.get('pair_dim', 0):
            raise ValueError(
                f'Legacy pre-PMF MDN checkpoint (encoder={encoder!r}, single_head={head!r}) is not supported; '
                f'use a ReferenceCalibratedMDN (pmf_mdn) checkpoint.'
            )
        valid = {f.name for f in fields(cls)}
        kw = {k: v for k, v in raw.items() if k in valid}
        if 'weights' in raw and isinstance(raw['weights'], dict):
            w = raw['weights']
            kw.setdefault('nll_weight', float(w.get('nll', 1.0)))
            kw.setdefault('clash_weight', float(w.get('clash', 0.05)))
        return cls(**kw)


class MDNScorer(nn.Module):
    """Wrapper around ``ReferenceCalibratedMDN`` providing crystal NLL + steric CDF loss."""

    def __init__(self, cfg: MDNScorerConfig | None = None):
        super().__init__()
        self.cfg = cfg or MDNScorerConfig()
        self.pmf_mdn = ReferenceCalibratedMDN(self.cfg)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        remapped = {}
        old_prefix = prefix + 'genscore.'
        new_prefix = prefix + 'pmf_mdn.'
        for k, v in state_dict.items():
            if k.startswith(old_prefix):
                remapped[new_prefix + k[len(old_prefix):]] = v
            else:
                remapped[k] = v
        state_dict.clear()
        state_dict.update(remapped)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def encode(self, batch: dict) -> tuple[Tensor, Tensor]:
        return self.pmf_mdn.encode(batch)

    def mixture(self, batch: dict) -> dict:
        return self.pmf_mdn.mixture(batch)

    @staticmethod
    def _log_prob(d: Tensor, pi: Tensor, mu: Tensor, sigma: Tensor) -> Tensor:
        z = (d.unsqueeze(-1) - mu) / sigma
        comp = -0.5 * z ** 2 - sigma.log() - 0.5 * math.log(2 * math.pi)
        return torch.logsumexp(pi.clamp_min(1e-10).log() + comp, dim=-1)

    @staticmethod
    def _cdf(x: float | Tensor, pi: Tensor, mu: Tensor, sigma: Tensor) -> Tensor:
        x_t = x.unsqueeze(-1) if torch.is_tensor(x) else x
        z = (x_t - mu) / (sigma * math.sqrt(2.0))
        return (pi * 0.5 * (1.0 + torch.erf(z))).sum(-1)

    def forward(self, batch: dict) -> dict:
        cfg = self.cfg
        out = self.mixture(batch)
        d = batch['pair_dist']
        logp = self._log_prob(d, out['pi'], out['mu'], out['sigma'])
        in_loss = d <= cfg.loss_cutoff

        per_pair = -logp
        nll = per_pair[in_loss].mean() if in_loss.any() else per_pair.sum() * 0.0
        per_pair_bg = -self.pmf_mdn.bg_log_prob(self._log_prob, d, out)
        bg_nll = per_pair_bg[in_loss].mean() if in_loss.any() else per_pair_bg.sum() * 0.0

        weighted_nll = nll
        weighted_bg_nll = bg_nll
        nll_weight_sum = float(in_loss.sum())
        if cfg.backbone_loss_weight != 1.0:
            bb = batch['rec_backbone'][batch['pair_rec']].bool()
            pair_weight = torch.where(bb, cfg.backbone_loss_weight, 1.0).to(per_pair.dtype)
            selected_weight = pair_weight[in_loss]
            denominator = selected_weight.sum()
            if in_loss.any():
                denom_safe = denominator.clamp_min(1e-12)
                weighted_nll = (per_pair[in_loss] * selected_weight).sum() / denom_safe
                weighted_bg_nll = (per_pair_bg[in_loss] * selected_weight).sum() / denom_safe
            else:
                weighted_nll = per_pair.sum() * 0.0
                weighted_bg_nll = per_pair.sum() * 0.0
            nll_weight_sum = float(denominator.detach())

        d_allow = pair_steric_allow_distance(
            batch['lig_feats'], batch['rec_feats'], batch['pair_lig'], batch['pair_rec'],
        ).to(d.dtype)
        d_thresh = torch.minimum(d_allow, (d - 0.15).clamp_min(0.5))
        clash = self._cdf(d_thresh, out['pi'], out['mu'], out['sigma'])
        clash_loss = clash[in_loss].mean() if in_loss.any() else clash.sum() * 0.0

        loss = cfg.nll_weight * (weighted_nll + weighted_bg_nll) + cfg.clash_weight * clash_loss

        return {
            'loss': loss,
            'nll': nll.detach(),
            'bg_nll': bg_nll.detach(),
            'weighted_nll': weighted_nll.detach(),
            'weighted_bg_nll': weighted_bg_nll.detach(),
            'clash': clash_loss.detach(),
            'n_pairs': int(in_loss.sum()),
            'nll_weight_sum': nll_weight_sum,
        }
