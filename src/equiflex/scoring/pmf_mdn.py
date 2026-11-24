"""Single-checkpoint AlphaFold / DFIRE-style Reference-Calibrated MDN (``pmf_mdn``).

Combines:
1. A foreground specific-chemistry MDN ``p_fg(d_ij | h_i^lig, h_j^tgt)`` with native
   target-side adapters for protein atoms, pocket metal ions, and bound cofactors.
2. Two lightweight, chemistry-stripped background reference MDNs trained with exact
   crystal NLL alongside the foreground MDN (detached from the chemistry adapters):
   - ``p_bg_L(d_ij | h_i^lig, burial_group_j, r_vdw_j)`` (target chemistry stripped)
   - ``p_bg_R(d_ij | h_j^tgt, r_vdw_i)`` (ligand chemistry stripped)
   whose average ``p_bg = 0.5 * (p_bg_L + p_bg_R)`` provides an exact learned
   inverse-Boltzmann / AlphaFold reference state ``log((p_fg + tau) / (p_bg + tau))``
   inside a single ``.pt`` checkpoint with zero external sidecar files.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from equiflex.model.loss import _coord_radius_from_features, _vdw_radius_from_features
from equiflex.prep.const import ATOM_CONTEXT_DIM, ELEMENT_VOCAB

TGT_BACKBONE = 0
TGT_CB = 1
TGT_SIDECHAIN = 2
TGT_METAL = 3
TGT_COFACTOR = 4
NUM_TARGET_GROUPS = 5


class ResidualAdapter(nn.Module):
    """Node-wise LayerNorm + gated residual projection from frozen ``q_chem`` to MDN hidden."""

    def __init__(self, source: int, hidden: int, dropout: float, residual_init: float):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(source), nn.Linear(source, hidden))
        self.residual = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 2 * hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden, hidden),
        )
        self.scale = nn.Parameter(torch.tensor(float(residual_init)))

    def forward(self, x: Tensor) -> Tensor:
        h = self.project(x)
        return h + self.scale * self.residual(h)


def is_metal_atom_features(atom_feats: Tensor) -> Tensor:
    """Identify metallic elements from the 299-dim EquiFlex atom feature tensor."""
    f = torch.as_tensor(atom_feats)
    if f.ndim != 2 or f.shape[1] < ATOM_CONTEXT_DIM + 26:
        raise ValueError(f"Expected [N, >= {ATOM_CONTEXT_DIM + 26}] atom features, got {tuple(f.shape)}")
    p_oh = f[:, ATOM_CONTEXT_DIM:ATOM_CONTEXT_DIM + 7]
    g_oh = f[:, ATOM_CONTEXT_DIM + 7:ATOM_CONTEXT_DIM + 26]
    valid = (p_oh.sum(dim=-1) > 0) & (g_oh.sum(dim=-1) > 0)
    period = p_oh.argmax(dim=-1) + 1
    group = g_oh.argmax(dim=-1) + 1
    metal = (
        ((period >= 2) & (group <= 12))
        | ((group == 13) & (period >= 3))
        | ((group == 14) & (period >= 5))
        | ((group == 15) & (period >= 6))
    )
    return valid & metal


def is_polar_coordinating_features(atom_feats: Tensor) -> Tensor:
    """Identify non-metal hetero-atoms capable of metal inner-sphere coordination."""
    f = torch.as_tensor(atom_feats)
    el_idx = f[:, 38:38 + len(ELEMENT_VOCAB)].argmax(dim=-1)
    # ELEMENT_VOCAB: 0=C, 1=N, 2=O, 3=S, 4=P, 5=F, 6=Cl, 7=Br, 8=I, 9=B, 10=Se
    coord_el = (
        (el_idx == 1) | (el_idx == 2) | (el_idx == 3) | (el_idx == 4)
        | (el_idx == 5) | (el_idx == 6) | (el_idx == 7) | (el_idx == 8) | (el_idx == 10)
    )
    is_acc = f[:, 170] > 0.5
    return (~is_metal_atom_features(f)) & (coord_el | is_acc)


def split_primary_and_hetero(lig_uid: Tensor | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Partition ``ligand_uid_vec`` into ``(primary_mask, hetero_mask)`` boolean arrays."""
    u = lig_uid.detach().cpu().numpy() if isinstance(lig_uid, Tensor) else np.asarray(lig_uid)
    if u.ndim != 1 or u.size == 0:
        raise ValueError(f"Invalid ligand_uid_vec shape: {u.shape}")
    primary_id = 0 if (u == 0).any() else int(u.min())
    prim_mask = u == primary_id
    return prim_mask, ~prim_mask


def build_target_groups(
    rec_backbone: Tensor,
    rec_cb: Tensor,
    het_feats: Tensor | None = None,
) -> Tensor:
    """Assign each target atom to ``{0: backbone, 1: cb, 2: sidechain, 3: metal, 4: cofactor}``."""
    bb = rec_backbone.bool()
    cb = rec_cb.bool() & (~bb)
    grp = torch.full((len(bb),), TGT_SIDECHAIN, dtype=torch.long, device=bb.device)
    grp[cb] = TGT_CB
    grp[bb] = TGT_BACKBONE
    if het_feats is not None and len(het_feats) > 0:
        hf = het_feats.to(device=bb.device)
        m_flag = is_metal_atom_features(hf)
        het_grp = torch.where(
            m_flag,
            torch.full((len(hf),), TGT_METAL, dtype=torch.long, device=bb.device),
            torch.full((len(hf),), TGT_COFACTOR, dtype=torch.long, device=bb.device),
        )
        grp = torch.cat([grp, het_grp], dim=0)
    return grp


def pair_steric_allow_distance(
    lig_feats: Tensor,
    tgt_feats: Tensor,
    pair_lig: Tensor,
    pair_rec: Tensor,
    slack_non_hb: float = 0.35,
    slack_hb: float = 0.65,
    metal_coord_slack: float = 0.45,
) -> Tensor:
    """Pairwise minimum sterically allowed distance using biological cation + Shannon radii."""
    vdw_l = _vdw_radius_from_features(lig_feats)
    vdw_r = _vdw_radius_from_features(tgt_feats)
    coord_l = _coord_radius_from_features(lig_feats)
    coord_r = _coord_radius_from_features(tgt_feats)

    l_metal = is_metal_atom_features(lig_feats)
    r_metal = is_metal_atom_features(tgt_feats)
    l_coord = is_polar_coordinating_features(lig_feats)
    r_coord = is_polar_coordinating_features(tgt_feats)

    is_metal_coord = (l_metal[pair_lig] & r_coord[pair_rec]) | (r_metal[pair_rec] & l_coord[pair_lig])
    vdw_sum = torch.where(
        is_metal_coord,
        coord_l[pair_lig] + coord_r[pair_rec],
        vdw_l[pair_lig] + vdw_r[pair_rec],
    )

    l_don = (lig_feats[:, 169] > 0.5)[pair_lig]
    l_acc = (lig_feats[:, 170] > 0.5)[pair_lig]
    r_don = (tgt_feats[:, 169] > 0.5)[pair_rec]
    r_acc = (tgt_feats[:, 170] > 0.5)[pair_rec]
    is_hb = (l_don & r_acc) | (l_acc & r_don)

    slack = torch.where(
        is_metal_coord,
        vdw_sum.new_tensor(metal_coord_slack),
        torch.where(
            is_hb,
            vdw_sum.new_tensor(slack_hb),
            vdw_sum.new_tensor(slack_non_hb),
        ),
    )
    return vdw_sum - slack


class _GaussianHead(nn.Module):
    """LayerNorm-stabilized pair MLP producing ``(pi, mu, sigma)`` Gaussian mixtures."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        n_gaussians: int,
        dropout: float,
        sigma_floor: float = 0.1,
        mu_floor: float = 0.0,
        mu_init_min: float = 1.8,
        mu_init_max: float = 7.8,
    ):
        super().__init__()
        self.sigma_floor = float(sigma_floor)
        self.mu_floor = float(mu_floor)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
        )
        self.z_pi = nn.Linear(hidden_dim, n_gaussians)
        self.z_mu = nn.Linear(hidden_dim, n_gaussians)
        self.z_sigma = nn.Linear(hidden_dim, n_gaussians)
        self._init_centers(n_gaussians, mu_init_min, mu_init_max)

    def _init_centers(self, n_gaussians: int, mu_min: float, mu_max: float) -> None:
        nn.init.zeros_(self.z_pi.bias)
        if n_gaussians > 1:
            centers = torch.linspace(mu_min, mu_max, n_gaussians)
        else:
            centers = torch.tensor([(mu_min + mu_max) * 0.5])
        z_init = (centers - 1.0 - self.mu_floor).clamp(min=0.05)
        with torch.no_grad():
            self.z_mu.bias.copy_(z_init)
            self.z_sigma.bias.fill_(-0.2)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        c = self.net(x)
        pi = F.softmax(self.z_pi(c), dim=-1)
        mu = F.elu(self.z_mu(c)) + 1.0 + self.mu_floor
        sigma = F.elu(self.z_sigma(c)) + 1.0 + self.sigma_floor
        return pi, mu, sigma


class ReferenceCalibratedMDN(nn.Module):
    """Foreground specific-chemistry MDN + detached chemistry-stripped reference MDN."""

    def __init__(self, cfg):
        super().__init__()
        self.hidden = cfg.hidden
        self.n_gaussians = cfg.n_gaussians
        self.sigma_floor = cfg.sigma_floor
        self.mu_floor = cfg.mu_floor

        # Native multi-entity chemistry adapters
        self.lig_adapter = ResidualAdapter(cfg.single_dim, cfg.hidden, cfg.dropout, cfg.residual_init)
        self.rec_adapter = ResidualAdapter(cfg.single_dim, cfg.hidden, cfg.dropout, cfg.residual_init)
        self.metal_adapter = ResidualAdapter(cfg.single_dim, cfg.hidden, cfg.dropout, cfg.residual_init)
        self.cofactor_adapter = ResidualAdapter(cfg.single_dim, cfg.hidden, cfg.dropout, cfg.residual_init)

        # Foreground specific-chemistry pair MDN
        self.fg_head = _GaussianHead(
            in_dim=2 * cfg.hidden,
            hidden_dim=cfg.pair_hidden,
            n_gaussians=cfg.n_gaussians,
            dropout=cfg.dropout,
            sigma_floor=cfg.sigma_floor,
            mu_floor=cfg.mu_floor,
            mu_init_min=1.8,
            mu_init_max=7.8,
        )

        # Background reference MDNs (strictly partner-chemistry-stripped, detached from adapters)
        bg_hidden = max(64, cfg.pair_hidden // 2)
        self.bg_l_head = _GaussianHead(
            in_dim=cfg.hidden + NUM_TARGET_GROUPS + 2,
            hidden_dim=bg_hidden,
            n_gaussians=cfg.n_gaussians,
            dropout=0.05,
            sigma_floor=cfg.sigma_floor,
            mu_floor=cfg.mu_floor,
            mu_init_min=2.2,
            mu_init_max=8.2,
        )
        self.bg_r_head = _GaussianHead(
            in_dim=cfg.hidden + 2,
            hidden_dim=bg_hidden,
            n_gaussians=cfg.n_gaussians,
            dropout=0.05,
            sigma_floor=cfg.sigma_floor,
            mu_floor=cfg.mu_floor,
            mu_init_min=2.2,
            mu_init_max=8.2,
        )

    def encode_targets(self, rec_single: Tensor, rec_target_group: Tensor) -> Tensor:
        """Encode protein, metal, and cofactor target atoms into the shared target space."""
        h_tgt = self.rec_adapter(rec_single)
        m_metal = rec_target_group == TGT_METAL
        m_cof = rec_target_group == TGT_COFACTOR
        if m_metal.any() or m_cof.any():
            h_tgt = h_tgt.clone()
            if m_metal.any():
                h_tgt[m_metal] = self.metal_adapter(rec_single[m_metal])
            if m_cof.any():
                h_tgt[m_cof] = self.cofactor_adapter(rec_single[m_cof])
        return h_tgt

    def _resolve_target_groups(self, batch: dict) -> Tensor:
        rec_grp = batch.get("rec_target_group")
        if rec_grp is not None:
            return rec_grp
        bb = batch.get("rec_backbone")
        cb = batch.get("rec_cb")
        if bb is None:
            return torch.full(
                (len(batch["rec_single"]),),
                TGT_SIDECHAIN,
                dtype=torch.long,
                device=batch["rec_single"].device,
            )
        if cb is None:
            cb = torch.zeros_like(bb)
        return build_target_groups(bb, cb)

    def encode(self, batch: dict) -> tuple[Tensor, Tensor]:
        rec_grp = self._resolve_target_groups(batch)
        h_rec = self.encode_targets(batch["rec_single"], rec_grp)
        h_lig = self.lig_adapter(batch["lig_single"])
        return h_rec, h_lig

    def mixture(self, batch: dict) -> dict:
        rec_grp = self._resolve_target_groups(batch)
        h_rec = self.encode_targets(batch["rec_single"], rec_grp)
        h_lig = self.lig_adapter(batch["lig_single"])

        pair_lig = batch["pair_lig"]
        pair_rec = batch["pair_rec"]

        # 1. Foreground specific-chemistry MDN
        fg_in = torch.cat([h_lig[pair_lig], h_rec[pair_rec]], dim=-1)
        pi, mu, sigma = self.fg_head(fg_in)

        # 2. Chemistry-stripped background MDNs (detached from h_lig / h_rec)
        lig_feats = batch["lig_feats"]
        rec_feats = batch["rec_feats"]
        r_lig = _vdw_radius_from_features(lig_feats).to(dtype=h_lig.dtype)
        r_rec = _vdw_radius_from_features(rec_feats).to(dtype=h_rec.dtype)

        r_lig_n = (r_lig - 1.70) / 0.30
        r_rec_n = (r_rec - 1.65) / 0.30
        r_lig_feat = torch.stack([r_lig_n, r_lig_n * r_lig_n], dim=-1)
        r_rec_feat = torch.stack([r_rec_n, r_rec_n * r_rec_n], dim=-1)
        grp_oh = F.one_hot(rec_grp.clamp(min=0, max=NUM_TARGET_GROUPS - 1), NUM_TARGET_GROUPS).to(dtype=h_rec.dtype)

        tgt_coarse = torch.cat([grp_oh, r_rec_feat], dim=-1)  # [n_rec, 7]
        bg_l_in = torch.cat([h_lig.detach()[pair_lig], tgt_coarse[pair_rec]], dim=-1)
        bg_r_in = torch.cat([h_rec.detach()[pair_rec], r_lig_feat[pair_lig]], dim=-1)

        bg_l_pi, bg_l_mu, bg_l_sigma = self.bg_l_head(bg_l_in)
        bg_r_pi, bg_r_mu, bg_r_sigma = self.bg_r_head(bg_r_in)

        return {
            "pi": pi,
            "mu": mu,
            "sigma": sigma,
            "bg_l_pi": bg_l_pi,
            "bg_l_mu": bg_l_mu,
            "bg_l_sigma": bg_l_sigma,
            "bg_r_pi": bg_r_pi,
            "bg_r_mu": bg_r_mu,
            "bg_r_sigma": bg_r_sigma,
            "h_lig": h_lig,
            "h_rec": h_rec,
        }

    @staticmethod
    def bg_log_prob(log_prob_fn, d: Tensor, mix: dict) -> Tensor:
        """Exact log-density of ``0.5 * (p_bg_L(d) + p_bg_R(d))``."""
        lp_l = log_prob_fn(d, mix["bg_l_pi"], mix["bg_l_mu"], mix["bg_l_sigma"])
        lp_r = log_prob_fn(d, mix["bg_r_pi"], mix["bg_r_mu"], mix["bg_r_sigma"])
        return torch.logaddexp(lp_l, lp_r) - math.log(2.0)


__all__ = [
    "TGT_BACKBONE",
    "TGT_CB",
    "TGT_SIDECHAIN",
    "TGT_METAL",
    "TGT_COFACTOR",
    "NUM_TARGET_GROUPS",
    "ResidualAdapter",
    "is_metal_atom_features",
    "is_polar_coordinating_features",
    "split_primary_and_hetero",
    "build_target_groups",
    "pair_steric_allow_distance",
    "ReferenceCalibratedMDN",
]
