"""
Inference-time physics guidance for the Flex flow matching sampler.

Implements g^cov-A from "On the Guidance of Flow Matching" (Feng et al., 2025).
Under the affine path assumption (x_t = t*x_1 + (1-t)*x_0), the guidance VF is
the gradient of the energy J at the clean estimate, preconditioned by the
covariance of p(x_1|x_t). cov-A approximates that covariance with a scalar
schedule lambda_t:

    x_1_hat = x_t + (1-t) * v_pred                 # 1-step Euler clean estimate
    g       = -scale * lambda_t * grad_{x1} J(x_1_hat)
    v_corr  = v_pred + g                           # add directly to the velocity

Key properties:
  - guidance is added to the velocity field, NOT divided by (1-t);
  - the schedule lambda_t DECAYS toward t=1, where p(x_1|x_t) localizes
    (Sigma_{1|t} -> 0) so guidance weakens toward the data endpoint;
  - the gradient is taken at x_1_hat only — no backprop through the flow model
    (cov-A, not cov-G), so no extra NFE.

The corrector reuses BondLengthLoss / BondAngleLoss / VdWHingeLoss /
TorsionLoss / ChiralAtomLoss from equiflex.model.loss so coefficients and
flat-bottom buffers match v10 training semantics.
"""
import logging
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from torch.profiler import record_function

from equiflex.model.loss import (
    BondAngleLoss,
    BondLengthLoss,
    ChiralAtomLoss,
    TorsionLoss,
    VdWHingeLoss,
    _vdw_clash_components,
)

logger = logging.getLogger(__name__)


def guidance_schedule(name: str, t: torch.Tensor) -> torch.Tensor:
    """Decaying-in-t cov-A schedules. t=1 is data; weight -> 0 there because
    p(x_1|x_t) localizes and its covariance vanishes."""
    if name == 'const':
        return torch.ones_like(t)
    if name == 'linear_decay':
        return (1.0 - t).clamp(min=0.0)
    if name == 'cosine_decay':
        return torch.cos(t * math.pi / 2)
    if name == 'exp_decay':
        return (torch.exp(-t) - math.exp(-1)) / (1.0 - math.exp(-1))
    raise ValueError(f"Unknown guidance schedule: {name}")


@dataclass
class GuidanceConfig:
    """cov-A physics guidance hyperparameters (v10 defaults).

    scale (lambda prefactor) and schedule together set the guidance strength.
    WARNING: scale and grad_clip are redundant once the clip binds. TweedieGuidance
    tracks the clipped fraction (see clip_fraction) so saturation is visible.

    vdw_buffer / vdw_cutoff / vdw_rec_rec_ratio / bond_buffer / angle_buffer
    default to the v10 training values below; run_inference also syncs any of
    them not set explicitly in the YAML from the checkpoint's loss config.
    """
    enabled: bool = False
    t_start: float = 0.0              # gate: no guidance below this t
    scale: float = 100.0              # cov-A guidance scale lambda
    schedule: str = 'linear_decay'    # decaying schedule in t (see guidance_schedule)
    grad_clip: float = 10.0           # 0 = off; per-atom max ||g|| (outlier guard)
    bond_coef: float = 10.0
    angle_coef: float = 10.0
    vdw_coef: float = 1.0
    vdw_rec_rec_ratio: float = 0.15   # weight of receptor-receptor pairs relative to ligand pairs
    torsion_coef: float = 0.5         # planarity loss for aromatic-ring sp2 torsions
    chiral_coef: float = 1.0          # signed-improper restraint on ligand stereocentres
    chiral_buffer: float = 0.5236     # 30 deg margin away from the planar phi=0 state
    bond_buffer: float = 0.05         # absolute slack (A) for bond flat-bottom
    angle_buffer: float = 0.05        # absolute slack (A) for 1-3 flat-bottom
    vdw_buffer: float = 0.20
    vdw_cutoff: float = 6.0


class TweedieGuidance:
    """Stateful x_1-space corrector. Build once per sampling run, call inside Euler loop."""

    def __init__(
        self,
        config: GuidanceConfig,
        batch: Dict[str, torch.Tensor],
        rec_fixed_mask_3d: torch.Tensor,   # [B, N_rec, 1] backbone + CB
        device: str,
        rec_torsion_indices: torch.Tensor = None,   # [K_rec, 4] sp2 torsion atom indices
        lig_torsion_indices: torch.Tensor = None,   # [K_lig, 4]
        lig_chiral_indices: torch.Tensor = None,    # [K_chi, 5] (a0,a1,a2,centre,is_r)
    ):
        self.config = config
        self.device = device

        rec_feats = batch['rec_atom_feats']
        lig_feats = batch['lig_atom_feats']
        B = rec_fixed_mask_3d.shape[0]
        N_rec = rec_feats.shape[1]
        N_lig = lig_feats.shape[1]
        N = N_rec + N_lig
        self.N_rec = N_rec
        self.N_lig = N_lig

        if rec_feats.shape[0] == 1 and B > 1:
            rec_feats = rec_feats.expand(B, -1, -1)
            lig_feats = lig_feats.expand(B, -1, -1)
        self.atom_feats = torch.cat([rec_feats, lig_feats], dim=1).to(device)

        rec_mask = batch['rec_atom_mask'].float()
        lig_mask = batch['lig_atom_mask'].float()
        rec_missing = batch.get('rec_missing_mask')
        if rec_missing is not None:
            rec_mask = rec_mask * (~rec_missing.bool()).float()
        self.atom_mask = torch.cat([rec_mask, lig_mask], dim=1).to(device)

        rec_bf = batch['rec_bond_feats']
        lig_bf = batch['lig_bond_feats']
        if rec_bf.shape[0] == 1 and B > 1:
            rec_bf = rec_bf.expand(B, -1, -1, -1)
            lig_bf = lig_bf.expand(B, -1, -1, -1)
        rec_bond_mask = (rec_bf.abs().sum(-1) > 0).float()
        lig_bond_mask = (lig_bf.abs().sum(-1) > 0).float()
        bond_mask = torch.zeros(B, N, N, device=device)
        bond_mask[:, :N_rec, :N_rec] = rec_bond_mask
        bond_mask[:, N_rec:, N_rec:] = lig_bond_mask
        # Drop bonds touching a missing receptor atom BEFORE deriving 1-3 / 1-4,
        # so a 1-3 pair whose middle atom is missing also disappears. Mirrors the
        # training-time context builder in FlexLoss.
        atom_pair_mask = self.atom_mask.unsqueeze(-1) * self.atom_mask.unsqueeze(-2)
        bond_mask = bond_mask * atom_pair_mask
        self.bond_mask = bond_mask

        eye = torch.eye(N, device=device).unsqueeze(0)
        bm13 = torch.bmm(bond_mask, bond_mask).clamp(max=1.0)
        bm13 = bm13 * (1 - eye)
        self.angle_mask = bm13 * (1 - bond_mask)

        # 1-4 (dihedral) pairs: reachable in 3 bonds but not 1-2 or 1-3. Excluded
        # from the vdW lower bound — their separation is set by torsion geometry,
        # so a full vdW restraint spuriously pushes them apart (matches training).
        bm14 = torch.bmm(bm13, bond_mask).clamp(max=1.0)
        bm14 = bm14 * (1 - eye)
        self.dihedral_mask = bm14 * (1 - bond_mask) * (1 - self.angle_mask)

        rec_cm = batch['rec_constraint_matrix']
        lig_cm = batch['lig_constraint_matrix']
        if rec_cm.ndim == 4:
            rec_cm = rec_cm.squeeze(-1)
        if lig_cm.ndim == 4:
            lig_cm = lig_cm.squeeze(-1)
        if rec_cm.shape[0] == 1 and B > 1:
            rec_cm = rec_cm.expand(B, -1, -1)
            lig_cm = lig_cm.expand(B, -1, -1)
        cm = torch.zeros(B, N, N, device=device)
        cm[:, :N_rec, :N_rec] = rec_cm
        cm[:, N_rec:, N_rec:] = lig_cm
        self.constraint_matrix = cm

        if config.bond_coef > 0 or config.angle_coef > 0:
            self._check_bounds(cm, bond_mask, N_rec)

        # Receptor backbone + CB frozen; ligand fully free
        fixed_rec = rec_fixed_mask_3d.squeeze(-1).clamp(max=1.0)
        fixed_lig = torch.zeros(B, N_lig, device=device)
        self.fixed_mask = torch.cat([fixed_rec, fixed_lig], dim=1).clamp(max=1.0)

        # Frozen-frozen pairs are excluded from the vdW terms. Both atoms are
        # immobile, so they contribute zero force — but they would otherwise
        # inflate the reported energy (notably inter-residue peptide C(i)-N(i+1)
        # pairs across block-diagonal residue topologies).
        self.frozen_pair_mask = (
            self.fixed_mask.unsqueeze(-1) * self.fixed_mask.unsqueeze(-2)
        )

        # Diagnostics: fraction of guided atoms whose gradient hit grad_clip.
        self._clip_hits = 0.0
        self._clip_total = 0.0

        # Expand sp2 torsion indices to TorsionLoss's [K_total, 5] format
        # (col 0 = batch index, cols 1-4 = atom indices). Lig atom indices stay
        # in their local frame; TorsionLoss.compute offsets them by n_rec.
        self.rec_torsion_indices = self._expand_torsions(rec_torsion_indices, B, device)
        self.lig_torsion_indices = self._expand_torsions(lig_torsion_indices, B, device)
        self.lig_chiral_indices = self._expand_chirals(lig_chiral_indices, B, device)

        # Loss modules — driven via explicit coefficients
        self.bond_loss = BondLengthLoss(weight=1.0, buffer=config.bond_buffer)
        self.angle_loss = BondAngleLoss(weight=1.0, buffer=config.angle_buffer)
        self.vdw_loss = VdWHingeLoss(
            weight=1.0,
            buffer=config.vdw_buffer,
            cutoff=config.vdw_cutoff,
            rec_rec_ratio=config.vdw_rec_rec_ratio,
        )
        self.torsion_loss = TorsionLoss(weight=1.0)
        self.chiral_loss = ChiralAtomLoss(weight=1.0, buffer=config.chiral_buffer)

    @staticmethod
    def _check_bounds(cm: torch.Tensor, bond_mask: torch.Tensor, n_rec: int) -> None:
        """Reject a constraint matrix that carries no bounds for bonded pairs."""
        for label, sl in (('receptor', slice(0, n_rec)), ('ligand', slice(n_rec, None))):
            bonded = bond_mask[:, sl, sl]
            n_bonded = float(bonded.sum())
            if n_bonded == 0:
                continue
            has_bound = ((cm[:, sl, sl] > 0) & bonded.bool()).float().sum()
            if has_bound == 0:
                raise ValueError(
                    f"Physics guidance: the {label} constraint matrix is all-zero "
                    f"on its {int(n_bonded / 2)} bonded pairs, so the bond/angle "
                    f"restraints would pull every bond to <= the flat-bottom "
                    f"buffer. Load systems via equiflex.inference.process.load_system_data, "
                    f"or set bond_coef=angle_coef=0 to run without them."
                )
            missing = int((n_bonded - float(has_bound)) / 2)
            if missing > 0:
                logger.warning(
                    "Physics guidance: %d %s bonded pair(s) have zero distance "
                    "bounds and will be driven toward zero length by BondLengthLoss.",
                    missing, label,
                )

    @staticmethod
    def _expand_torsions(idx_4col, B, device):
        """[K, 4] -> [B*K, 5] with batch index in col 0; replicate per sample."""
        if idx_4col is None or idx_4col.numel() == 0:
            return torch.empty((0, 5), dtype=torch.long, device=device)
        K = idx_4col.shape[0]
        idx_4col = idx_4col.to(device).long()
        atom_block = idx_4col.unsqueeze(0).expand(B, K, 4).reshape(B * K, 4)
        batch_col = torch.arange(B, device=device).repeat_interleave(K).unsqueeze(-1)
        return torch.cat([batch_col, atom_block], dim=-1)

    @staticmethod
    def _expand_chirals(idx_5col, B, device):
        """[K, 5] -> [B*K, 6] with batch index in col 0; replicate per sample."""
        if idx_5col is None or len(idx_5col) == 0:
            return torch.empty((0, 6), dtype=torch.long, device=device)
        if not torch.is_tensor(idx_5col):
            idx_5col = torch.as_tensor(idx_5col)
        idx_5col = idx_5col.to(device).long()
        K = idx_5col.shape[0]
        block = idx_5col.unsqueeze(0).expand(B, K, 5).reshape(B * K, 5)
        batch_col = torch.arange(B, device=device).repeat_interleave(K).unsqueeze(-1)
        return torch.cat([batch_col, block], dim=-1)

    def is_active(self, t: torch.Tensor) -> bool:
        return self.config.enabled and bool(t.mean().item() >= self.config.t_start)

    def _has_torsions(self) -> bool:
        return self.rec_torsion_indices.numel() > 0 or self.lig_torsion_indices.numel() > 0

    def _context(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Build loss context for B samples at combined coordinates x [B, N, 3]."""
        return {
            'x_1_pred': x,
            'pred_dists': torch.cdist(x, x),
            'bond_mask': self.bond_mask,
            'angle_mask': self.angle_mask,
            'dihedral_mask': self.dihedral_mask,
            'nonbonded_exclude_mask': self.frozen_pair_mask,
            'mask': self.atom_mask,
            'atom_feats': self.atom_feats,
            'constraint_matrix': self.constraint_matrix,
            'rec_torsion_indices': self.rec_torsion_indices,
            'lig_torsion_indices': self.lig_torsion_indices,
            'lig_chiral_indices': self.lig_chiral_indices,
            'n_rec': self.N_rec,
        }

    def _physics_energy(self, ctx: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Per-sample weighted sum of the v10 physics terms [B]."""
        cfg = self.config
        energy = ctx['x_1_pred'].new_zeros(ctx['x_1_pred'].shape[0])
        if cfg.bond_coef > 0:
            energy = energy + cfg.bond_coef * self.bond_loss.compute(ctx)
        if cfg.angle_coef > 0:
            energy = energy + cfg.angle_coef * self.angle_loss.compute(ctx)
        if cfg.vdw_coef > 0:
            energy = energy + cfg.vdw_coef * self.vdw_loss.compute(ctx)
        if cfg.torsion_coef > 0 and self._has_torsions():
            energy = energy + cfg.torsion_coef * self.torsion_loss.compute(ctx)
        if cfg.chiral_coef > 0 and self.lig_chiral_indices.numel() > 0:
            energy = energy + cfg.chiral_coef * self.chiral_loss.compute(ctx)
        return energy

    def physics_energy(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample weighted physics energy J at combined [B, N_rec+N_lig, 3]
        coordinates."""
        return self._physics_energy(self._context(x))

    def physics_report(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Per-sample [B] energy and vdW violation diagnostics at x."""
        ctx = self._context(x)
        terms = _vdw_clash_components(
            ctx, self.config.vdw_buffer, self.config.vdw_cutoff,
        )
        pen = terms['penetration'] * terms['pair_mask']
        return {
            'energy': self._physics_energy(ctx),
            'n_clash': (pen > 0).float().sum(dim=(-1, -2)),
            'max_penetration': pen.flatten(1).amax(dim=-1),
        }

    def guidance_velocity(
        self,
        rec_x1_hat: torch.Tensor,
        lig_x1_hat: torch.Tensor,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """cov-A guidance VF term g = -scale * lambda_t * grad_{x1} J(x_1_hat).

        Returns (rec_g, lig_g) to be ADDED directly to the predicted velocity.
        Gradient is taken at the clean estimate only (no model backprop); the
        schedule decays toward t=1. Fixed atoms (rec backbone + CB) get zero.
        """
        cfg = self.config
        free = (1.0 - self.fixed_mask).unsqueeze(-1)
        x = torch.cat([rec_x1_hat, lig_x1_hat], dim=1).detach()

        with torch.enable_grad(), record_function("flex::guidance_energy_grad"):
            x = x.requires_grad_(True)
            ctx = self._context(x)
            # Sum over batch: samples are independent through the losses, so the
            # gradient at sample b depends only on J_b (matches per-sample cov-A).
            with record_function("flex::guidance_energy_forward"):
                energy = self._physics_energy(ctx).sum()
            with record_function("flex::guidance_energy_backward"):
                grad = torch.autograd.grad(energy, x)[0]

        lam = guidance_schedule(cfg.schedule, t).view(-1, 1, 1)
        g = -cfg.scale * lam * grad * free

        if cfg.grad_clip > 0:
            norm = g.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            moving = free.squeeze(-1) > 0
            self._clip_hits += float(
                ((norm.squeeze(-1) > cfg.grad_clip) & moving).sum()
            )
            self._clip_total += float(moving.sum())
            g = g * (norm.clamp(max=cfg.grad_clip) / norm)

        return g[:, :self.N_rec], g[:, self.N_rec:]

    def clip_fraction(self) -> Optional[float]:
        """Fraction of guided per-atom gradients that hit grad_clip over the run."""
        if self._clip_total == 0:
            return None
        return self._clip_hits / self._clip_total
