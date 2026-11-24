"""Reference-calibrated PMF readout, control arms, steric/strain gating, and pose aggregation."""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from equiflex.scoring.pmf_mdn import build_target_groups, pair_steric_allow_distance

ReadoutMode = Literal['pmf_hybrid', 'hybrid_pmf', 'pmf_pos', 'pmf_logodds', 'raw', 'gate_only']

VALID_SCORE_VARIANTS = (
    'pmf_hybrid',
    'hybrid_pmf_gated',
    'pmf_pos_gated',
    'pmf_pos_nophys',
    'raw_bb025',
    'raw_gated',
    'gate_only',
    'calibrated_score',
)


@dataclass(frozen=True)
class CalibratedReadoutConfig:
    """Configuration for ``PMF-MDN`` pairwise log-odds readout, control arms, and pose gating."""

    mode: ReadoutMode = 'hybrid_pmf'
    score_cutoff: float = 5.0
    backbone_weight: float = 0.25
    pmf_tau: float = 0.20
    hybrid_min_clip: float = -0.50
    hybrid_max_clip: float = 2.00
    damped_size: bool = False
    size_offset: float = 6.0
    size_alpha: float = 0.55
    ref_heavy_atoms: float = 25.0
    clash_weight: float = 10.0
    clash_slack_non_hb: float = 0.35
    clash_slack_hb: float = 0.65
    metal_coord_slack: float = 0.45
    physics_weight: float = 20.0
    physics_cap: float = 5.0

    @classmethod
    def from_mapping(cls, raw: dict | None) -> 'CalibratedReadoutConfig':
        if not raw:
            return cls()
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in valid})


def short_range_vdw_clash(
    dist: Tensor,
    lig_feats: Tensor,
    rec_feats: Tensor,
    pair_lig: Tensor,
    pair_rec: Tensor,
    slack_non_hb: float = 0.35,
    slack_hb: float = 0.65,
    metal_coord_slack: float = 0.45,
) -> Tensor:
    """Short-range squared intermolecular van der Waals overlap penalty per pose.

    Delegates minimum allowed distance calculation to ``pair_steric_allow_distance``
    so training and inference share one canonical steric/coordination rule.
    """
    d_allow = pair_steric_allow_distance(
        lig_feats,
        rec_feats,
        pair_lig,
        pair_rec,
        slack_non_hb=slack_non_hb,
        slack_hb=slack_hb,
        metal_coord_slack=metal_coord_slack,
    ).to(dist.dtype)
    overlap = (d_allow[None, :] - dist).clamp(min=0.0)
    return (overlap ** 2).sum(dim=-1)


def attractive_pair_score(
    density: Tensor,
    ref_density: Tensor | None,
    cfg: CalibratedReadoutConfig,
) -> Tensor:
    """Compute per-pair attractive score before atom/cutoff weighting."""
    if cfg.mode == 'gate_only':
        return torch.zeros_like(density)
    if cfg.mode == 'raw':
        return density
    if ref_density is None:
        raise ValueError(f'Reference density required for calibrated mode {cfg.mode!r}')
    log_odds = torch.log((density + cfg.pmf_tau) / (ref_density + cfg.pmf_tau))
    if cfg.mode == 'pmf_logodds':
        return log_odds
    if cfg.mode == 'pmf_pos':
        return log_odds.clamp(min=0.0)
    if cfg.mode in ('hybrid_pmf', 'pmf_hybrid'):
        gain = 1.0 + log_odds.clamp(min=cfg.hybrid_min_clip, max=cfg.hybrid_max_clip)
        return density * gain
    raise ValueError(f'Unknown calibrated readout mode: {cfg.mode!r}')


@torch.no_grad()
def score_calibrated_complex(
    model,
    qr: Tensor,
    ql: Tensor,
    lig_feats: Tensor,
    rec_feats: Tensor,
    rec_backbone: Tensor,
    rec_cb: Tensor,
    rec_coords: Tensor,
    lig_coords: Tensor,
    cfg: CalibratedReadoutConfig | None = None,
    physics_loss: Tensor | np.ndarray | None = None,
    max_pairs: int = 400_000,
    n_heavy_override: int | None = None,
    ql_hetero: Tensor | None = None,
    het_feats: Tensor | None = None,
    het_coords: Tensor | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate single-checkpoint ``PMF-MDN`` calibrated and control scores across poses.

    All named variants (``pmf_pos_gated``, ``hybrid_pmf_gated``, ``pmf_pos_nophys``,
    ``raw_bb025``, ``raw_gated``, ``gate_only``, and ``calibrated_score``) honor every
    parameter of ``cfg``. When ``cfg.physics_weight != 0.0``, ``physics_loss`` is
    mandatory so gated scores never silently degrade into ungated scores.
    """
    cfg = cfg or CalibratedReadoutConfig()
    if cfg.physics_weight != 0.0 and physics_loss is None:
        raise ValueError(
            'physics_loss is required when cfg.physics_weight != 0.0; '
            'pass per-pose physics_loss or set physics_weight=0.0 explicitly.'
        )

    device = qr.device
    n_r_prot, n_l = len(qr), len(ql)
    if lig_coords.ndim == 2:
        lig_coords = lig_coords[None]
    if rec_coords.ndim == 2:
        rec_coords = rec_coords[None].expand(len(lig_coords), -1, -1)
    if len(rec_coords) != len(lig_coords):
        raise ValueError('Receptor and ligand pose counts differ')

    phys_t = None
    if physics_loss is not None:
        phys_t = torch.as_tensor(physics_loss, device=device, dtype=torch.float32)
        if phys_t.shape != (len(lig_coords),):
            raise ValueError(f'physics_loss shape {phys_t.shape} != ({len(lig_coords)},)')

    has_het = ql_hetero is not None and len(ql_hetero) > 0
    if has_het:
        if het_feats is None or het_coords is None:
            raise ValueError('het_feats and het_coords are required when ql_hetero is non-empty')
        if het_coords.ndim == 2:
            het_coords = het_coords[None].expand(len(lig_coords), -1, -1)
        if len(het_coords) != len(lig_coords):
            raise ValueError('Hetero target and ligand pose counts differ')
        qr_eff = torch.cat([qr.float(), ql_hetero.float()], dim=0)
        tgt_feats = torch.cat(
            [rec_feats.to(device=device, dtype=torch.float32), het_feats.to(device=device, dtype=torch.float32)],
            dim=0,
        )
        tgt_backbone = torch.cat(
            [rec_backbone.bool().to(device), torch.zeros(len(ql_hetero), dtype=torch.bool, device=device)],
            dim=0,
        )
        tgt_coords = torch.cat([rec_coords.to(device), het_coords.to(device)], dim=1)
        rec_grp = build_target_groups(rec_backbone.to(device), rec_cb.to(device), het_feats)
    else:
        qr_eff = qr.float()
        tgt_feats = rec_feats.to(device=device, dtype=torch.float32)
        tgt_backbone = rec_backbone.bool().to(device)
        tgt_coords = rec_coords
        rec_grp = build_target_groups(rec_backbone.to(device), rec_cb.to(device))

    n_r = len(qr_eff)
    pair_lig = torch.arange(n_l, device=device).repeat_interleave(n_r)
    pair_rec = torch.arange(n_r, device=device).repeat(n_l)
    is_het_pair = (pair_rec >= n_r_prot)[None, :]
    n_pairs = len(pair_lig)

    lf_dev = lig_feats.to(device=device, dtype=torch.float32)
    mix = model.mixture(
        {
            'rec_single': qr_eff,
            'lig_single': ql.float(),
            'lig_feats': lf_dev,
            'rec_feats': tgt_feats,
            'rec_target_group': rec_grp,
            'pair_lig': pair_lig,
            'pair_rec': pair_rec,
        }
    )
    pi_m, mu_m, sg_m = mix['pi'], mix['mu'], mix['sigma']
    pi_r1, mu_r1, sg_r1 = mix['bg_l_pi'], mix['bg_l_mu'], mix['bg_l_sigma']
    pi_r2, mu_r2, sg_r2 = mix['bg_r_pi'], mix['bg_r_mu'], mix['bg_r_sigma']
    n_gauss = pi_m.shape[-1]

    atom_w = torch.where(tgt_backbone, cfg.backbone_weight, 1.0).to(torch.float32)[pair_rec][None, :]
    n_heavy = float(n_heavy_override if n_heavy_override is not None else n_l)
    size_div = ((n_heavy + cfg.size_offset) ** cfg.size_alpha) if cfg.damped_size else 1.0
    penalty_div = ((cfg.ref_heavy_atoms + cfg.size_offset) ** cfg.size_alpha) if cfg.damped_size else 1.0

    cfg_pmf = replace(cfg, mode='pmf_pos')
    cfg_hyb = replace(cfg, mode='hybrid_pmf')

    chunk = max(1, max_pairs // max(n_pairs, 1))
    acc: dict[str, list[np.ndarray]] = {}

    for start in range(0, len(lig_coords), chunk):
        end = min(start + chunk, len(lig_coords))
        b = end - start
        rc_c = tgt_coords[start:end].to(device=device, dtype=torch.float64)
        lc_c = lig_coords[start:end].to(device=device, dtype=torch.float64)
        dist_d = torch.cdist(lc_c, rc_c).flatten(1)
        d_flat = dist_d.reshape(-1)
        dist = dist_d.float()

        def _eval_density(pi_p: Tensor, mu_p: Tensor, sg_p: Tensor) -> Tensor:
            return model._log_prob(
                d_flat,
                pi_p[None].expand(b, -1, -1).reshape(-1, n_gauss),
                mu_p[None].expand(b, -1, -1).reshape(-1, n_gauss),
                sg_p[None].expand(b, -1, -1).reshape(-1, n_gauss),
            ).reshape(b, n_pairs).exp().float()

        dens = _eval_density(pi_m, mu_m, sg_m)
        ref_dens = 0.5 * (_eval_density(pi_r1, mu_r1, sg_r1) + _eval_density(pi_r2, mu_r2, sg_r2))

        in_cut = (dist <= cfg.score_cutoff).float()
        pair_attr = attractive_pair_score(dens, ref_dens, cfg)
        weighted_attr = atom_w * pair_attr * in_cut
        attr_raw = weighted_attr.sum(dim=-1)
        attr_scaled = attr_raw / size_div

        raw_attr = (atom_w * dens * in_cut).sum(dim=-1) / size_div
        pmf_attr = (atom_w * attractive_pair_score(dens, ref_dens, cfg_pmf) * in_cut).sum(dim=-1) / size_div
        hyb_attr = (atom_w * attractive_pair_score(dens, ref_dens, cfg_hyb) * in_cut).sum(dim=-1) / size_div

        clash = short_range_vdw_clash(
            dist, lf_dev, tgt_feats, pair_lig, pair_rec,
            slack_non_hb=cfg.clash_slack_non_hb, slack_hb=cfg.clash_slack_hb,
            metal_coord_slack=cfg.metal_coord_slack,
        )
        clash_pen = (cfg.clash_weight / penalty_div) * clash
        if phys_t is not None and cfg.physics_weight != 0.0:
            p_chunk = phys_t[start:end].clamp(min=0.0, max=cfg.physics_cap)
            phys_pen = (cfg.physics_weight / penalty_div) * p_chunk
        else:
            phys_pen = torch.zeros(b, device=device, dtype=torch.float32)

        gate_pen = clash_pen + phys_pen
        gate_only = -gate_pen
        raw_bb025 = raw_attr
        raw_gated = raw_attr - gate_pen
        pmf_pos_nophys = pmf_attr - clash_pen
        pmf_pos_gated = pmf_attr - gate_pen
        hybrid_pmf_gated = hyb_attr - gate_pen
        total = attr_scaled - gate_pen

        n_contacts = in_cut.sum(dim=-1)
        het_attr = (weighted_attr * is_het_pair.float()).sum(dim=-1)
        het_contacts = (in_cut * is_het_pair.float()).sum(dim=-1)

        batch_out = {
            'pmf_hybrid': hybrid_pmf_gated,
            'hybrid_pmf_gated': hybrid_pmf_gated,
            'pmf_pos_gated': pmf_pos_gated,
            'pmf_pos_nophys': pmf_pos_nophys,
            'raw_bb025': raw_bb025,
            'raw_gated': raw_gated,
            'gate_only': gate_only,
            'calibrated_score': total,
            'attractive_raw': attr_raw,
            'attractive_scaled': attr_scaled,
            'vdw_clash_penalty': clash,
            'n_contacts': n_contacts,
            'hetero_attractive': het_attr,
            'n_contacts_hetero': het_contacts,
        }
        for k, v in batch_out.items():
            acc.setdefault(k, []).append(v.detach().cpu().numpy())

    return {k: np.concatenate(v) for k, v in acc.items()}


def aggregate_ligand_poses(
    pose_scores: np.ndarray,
    method: Literal['best', 'mean', 'top20pct_mean'] = 'top20pct_mean',
) -> float:
    """Aggregate pose scores for a single ligand with outlier-resistant top-20% mean."""
    valid = pose_scores[np.isfinite(pose_scores)]
    if valid.size == 0:
        return float('nan')
    if method == 'best':
        return float(valid.max())
    if method == 'mean':
        return float(valid.mean())
    if method == 'top20pct_mean':
        k = max(1, int(np.ceil(0.20 * valid.size)))
        top_k = np.partition(valid, -k)[-k:]
        return float(top_k.mean())
    raise ValueError(f'Unknown pose aggregation method: {method!r}')


def residualize_library_size(
    scores: np.ndarray,
    n_heavy: np.ndarray,
    positive_slope_only: bool = True,
) -> np.ndarray:
    """Unlabeled within-library linear size detrending (no activity labels used)."""
    scores = np.asarray(scores, dtype=np.float64)
    n_heavy = np.asarray(n_heavy, dtype=np.float64)
    ok = np.isfinite(scores) & np.isfinite(n_heavy)
    out = np.full_like(scores, np.nan)
    if ok.sum() < 3 or np.std(n_heavy[ok]) < 1e-12:
        out[ok] = scores[ok]
        return out
    from sklearn.linear_model import HuberRegressor
    reg = HuberRegressor().fit(n_heavy[ok, None], scores[ok])
    slope = float(reg.coef_[0])
    if positive_slope_only and slope <= 0.0:
        out[ok] = scores[ok]
        return out
    out[ok] = scores[ok] - (float(reg.intercept_) + slope * n_heavy[ok])
    return out


__all__ = [
    'ReadoutMode',
    'VALID_SCORE_VARIANTS',
    'CalibratedReadoutConfig',
    'short_range_vdw_clash',
    'attractive_pair_score',
    'score_calibrated_complex',
    'aggregate_ligand_poses',
    'residualize_library_size',
]
