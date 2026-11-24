"""
Flow matching inference sampler for EquiFlex (v10).

Integrates the learned velocity field from t=0 (noise) to t=1 (data)
using Euler integration with configurable time scheduling.

Usage:
    sampler = FlowMatchingSampler(model, device='cuda')
    results = sampler.sample(
        data=processed_data,
        num_samples=10,
        num_steps=20,
        schedule='uniform',
    )
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from torch.profiler import record_function
from tqdm import tqdm

from equiflex.inference.guidance import GuidanceConfig, TweedieGuidance
from equiflex.prep.geometry import place_cb_ideal

logger = logging.getLogger(__name__)


@dataclass
class SDEConfig:
    """Drift-free stochastic perturbation on top of the deterministic Euler step.

    The standard Euler update y_{t+dt} = y_t + v*dt is augmented with isotropic
    Gaussian noise whose variance is the exact integral of 2*sigma*w(s) over the
    step [t0, t1], t1 = min(t0+dt, w_cutoff):
        var = 2*sigma*((1+eps_w)*log((t1+eps_w)/(t0+eps_w)) - (t1-t0)),
    where w(s) = (1-s)/(s + eps_w); no noise for t0 >= w_cutoff (avoids noise
    near the data endpoint). sigma=0 reduces to the deterministic ODE.

    Frozen atoms (receptor backbone + CB, and missing receptor atoms whose
    coordinates are placeholders) get neither drift nor noise.

    `score_drift=True` replaces the drift-free kick with the marginal-preserving
    Ornstein-Uhlenbeck step implied by the linear interpolant x_t = t*x_1 +
    (1-t)*x_0 with x_0 ~ N(mu, s0^2 I):

        x1_hat = x_t + (1-t)*v
        m      = t*x1_hat + (1-t)*mu          # marginal mean
        c      = sigma * log((t1+eps_w)/(t0+eps_w))
        x <- m + (x - m)*exp(-c) + N(0, (1-t1)^2 * s0^2 * (1-exp(-2c)))

    `mode` selects which subsystem receives noise:
        'both'     — receptor (mobile atoms) + ligand (default).
        'receptor' — only receptor mobile atoms; ligand stays deterministic.
        'ligand'   — only ligand.
    """

    enabled: bool = False
    sigma: float = 0.15  # noise scale; 0 = deterministic.
    eps_w: float = 0.01  # epsilon in w(t) denominator (controls noise envelope shape)
    w_cutoff: float = 0.99  # zero noise above this t (avoid endpoint blow-up)
    mode: Literal["both", "receptor", "ligand"] = "both"
    score_drift: bool = False  # marginal-preserving OU step instead of bare noise


def get_time_schedule(
    num_steps: int,
    schedule: Literal["uniform", "log"] = "uniform",
) -> torch.Tensor:
    """
    Generate time schedule from t=0 to t=1.

    Args:
        num_steps: Number of integration steps
        schedule: Time scheduling strategy
            - 'uniform': Uniform spacing in [0, 1]
            - 'log': Log-spaced (dense near t=1, coarse near t=0)

    Returns:
        Tensor of shape [num_steps + 1] with time values from 0 to 1
    """
    if schedule == "uniform":
        return torch.linspace(0.0, 1.0, num_steps + 1)
    elif schedule == "log":
        t = 1.0 - torch.logspace(-2, 0, num_steps + 1).flip(0)
        t = t - t.min()
        t = t / t.max()
        return t.clamp(0.0, 1.0)
    else:
        raise ValueError(f"Unknown schedule: {schedule}")


class FlowMatchingSampler:
    """
    Sampler for FlexModel using Euler integration.

    The chemistry trunk is run once (B=1) before integration.
    The flow trunk is called per timestep with q_chem/p_chem cached.
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = "cuda",
    ):
        self.model = model
        self.device = device
        self.model.eval()
        self.model.to(device)

    def _build_batch(
        self,
        data: Dict[str, torch.Tensor],
        B: int,
    ) -> Dict[str, torch.Tensor]:
        """
        Build batched inputs for FlexModel.

        System-level tensors (chemistry trunk inputs) stay at [1, ...].
        Per-timestep tensors (masks) are expanded to [B, ...].
        Coordinate tensors (rec_coords, lig_coords) are handled separately
        in the integration loop.
        """
        N_rec = data["_n_rec"]
        N_lig = data["_n_lig"]

        rec_uid_vec = torch.as_tensor(data["rec_uid_vec"], dtype=torch.long)
        lig_uid_vec = torch.as_tensor(data["lig_uid_vec"], dtype=torch.long)
        rec_backbone_mask = torch.as_tensor(data["rec_backbone_mask"], dtype=torch.float32)
        rec_cb_mask = torch.as_tensor(data["rec_cb_mask"], dtype=torch.float32)
        rec_missing_mask = torch.as_tensor(data["rec_missing_mask"], dtype=torch.bool)

        for key in ("rec_constraint_matrix", "lig_constraint_matrix"):
            if data.get(key) is None:
                raise KeyError(
                    f"{key} is missing from the inference data. It is a required "
                    "input (pair feature for the model, distance bounds for the "
                    "physics guidance). Load systems via "
                    "equiflex.inference.process.load_system_data."
                )
        rec_constraint_matrix = data["rec_constraint_matrix"]
        lig_constraint_matrix = data["lig_constraint_matrix"]

        return {
            # System-level [1, ...] — chemistry trunk inputs
            "rec_atom_feats": data["rec_atom_feats"].unsqueeze(0),
            "rec_atom_ref_coords": data["rec_atom_ref_coords"].unsqueeze(0),
            "rec_constraint_matrix": rec_constraint_matrix.unsqueeze(0),
            "rec_bond_feats": data["rec_bond_feats"].unsqueeze(0),
            "rec_uid_vec": rec_uid_vec.unsqueeze(0),
            "esm_embeddings": data["esm_embeddings"].unsqueeze(0),
            "lig_atom_feats": data["lig_atom_feats"].unsqueeze(0),
            "lig_atom_ref_coords": data["lig_atom_ref_coords"].unsqueeze(0),
            "lig_constraint_matrix": lig_constraint_matrix.unsqueeze(0),
            "lig_bond_feats": data["lig_bond_feats"].unsqueeze(0),
            "lig_uid_vec": lig_uid_vec.unsqueeze(0),
            "unimol_embeddings": data["unimol_embeddings"].unsqueeze(0),
            # Per-timestep [B, ...]
            "rec_atom_mask": torch.ones(B, N_rec, dtype=torch.bool),
            "lig_atom_mask": torch.ones(B, N_lig, dtype=torch.bool),
            "rec_backbone_mask": rec_backbone_mask.unsqueeze(0).expand(B, -1).clone(),
            "rec_cb_mask": rec_cb_mask.unsqueeze(0).expand(B, -1).clone(),
            "rec_missing_mask": rec_missing_mask.unsqueeze(0).expand(B, -1).clone(),
        }

    def _init_coords(
        self,
        data: Dict[str, torch.Tensor],
        B: int,
        seeds: Optional[List[int]],
    ):
        """
        Initialize noise coordinates, matching _prepare_flow_matching in trainer.py:
          - Backbone + CB: fixed at GT (CB keeps its GT coordinates)
          - Sidechain (non-CB): N(ideal CB position, sidechain_prior_sigma^2 I)
          - Ligand: N(0, ligand_prior_sigma^2 I)
        """
        N_rec = data["_n_rec"]
        N_lig = data["_n_lig"]
        device = self.device

        rec_gt = data["rec_atom_coords"].to(device)  # [N_rec, 3]
        rec_backbone_mask = torch.as_tensor(
            data["rec_backbone_mask"], dtype=torch.float32, device=device
        )
        rec_cb_mask = torch.as_tensor(
            data["rec_cb_mask"], dtype=torch.float32, device=device
        )
        rec_missing_mask = torch.as_tensor(
            data.get("rec_missing_mask", torch.zeros(N_rec, dtype=torch.bool, device=device)),
            dtype=torch.bool,
            device=device,
        )
        rec_uid_vec = torch.as_tensor(
            data["rec_uid_vec"], dtype=torch.long, device=device
        )

        backbone_mask_3d = rec_backbone_mask.unsqueeze(-1)  # [N_rec, 1]
        cb_mask_3d = rec_cb_mask.unsqueeze(-1)  # [N_rec, 1]
        missing_mask_3d = rec_missing_mask.float().unsqueeze(-1)  # [N_rec, 1]
        fixed_mask = (backbone_mask_3d + cb_mask_3d + missing_mask_3d).clamp(max=1.0)  # [N_rec, 1]

        n_residues = int(rec_uid_vec.max().item()) + 1 if N_rec > 0 else 0
        present_3d = (~rec_missing_mask).float().unsqueeze(-1)
        res_sum = torch.zeros(max(n_residues, 1), 3, device=device, dtype=rec_gt.dtype)
        res_cnt = torch.zeros(max(n_residues, 1), 1, device=device, dtype=rec_gt.dtype)
        if N_rec > 0:
            res_sum.scatter_add_(0, rec_uid_vec.unsqueeze(-1).expand(-1, 3), rec_gt * present_3d)
            res_cnt.scatter_add_(0, rec_uid_vec.unsqueeze(-1), present_3d)
        res_fallback = torch.where(
            res_cnt > 0, res_sum / res_cnt.clamp(min=1.0), torch.zeros_like(res_sum)
        )

        bai = data.get("rec_backbone_atom_indices")
        if bai is not None and n_residues > 0:
            n_idx = bai["n_idx"].to(device)
            ca_idx = bai["ca_idx"].to(device)
            c_idx = bai["c_idx"].to(device)
            is_gly = bai["is_gly"].to(device)

            safe_n = n_idx.clamp(min=0)
            safe_ca = ca_idx.clamp(min=0)
            safe_c = c_idx.clamp(min=0)
            has_n = (n_idx >= 0) & (~rec_missing_mask[safe_n])
            has_ca = (ca_idx >= 0) & (~rec_missing_mask[safe_ca])
            has_c = (c_idx >= 0) & (~rec_missing_mask[safe_c])
            valid_frame = has_n & has_ca & has_c

            n_coords = rec_gt[safe_n]
            ca_coords = rec_gt[safe_ca]
            c_coords = rec_gt[safe_c]

            cb_ideal = place_cb_ideal(n_coords, ca_coords, c_coords)
            cb_frame = torch.where(is_gly.unsqueeze(-1), ca_coords, cb_ideal)
            fallback = torch.where(
                has_ca.unsqueeze(-1), ca_coords, res_fallback[: len(n_idx)]
            )
            cb_center = torch.where(valid_frame.unsqueeze(-1), cb_frame, fallback)
            atom_noise_center = cb_center[rec_uid_vec]  # [N_rec, 3]
        else:
            atom_noise_center = res_fallback[rec_uid_vec]

        cfg = getattr(self.model, 'config', None)
        sc_sigma = getattr(cfg, 'sidechain_prior_sigma', 2.0)
        lig_sigma = getattr(cfg, 'ligand_prior_sigma', 4.0)

        def _randn(shape):
            return torch.randn(shape, device=device)

        if seeds is not None:
            rec_coords_list, lig_coords_list = [], []
            for s in seeds:
                torch.manual_seed(s)
                rec_noise = _randn((N_rec, 3)) * sc_sigma + atom_noise_center
                rec_coords_list.append(
                    fixed_mask * rec_gt + (1 - fixed_mask) * rec_noise
                )
                lig_coords_list.append(_randn((N_lig, 3)) * lig_sigma)
            rec_coords = torch.stack(rec_coords_list, dim=0)
            lig_coords = torch.stack(lig_coords_list, dim=0)
        else:
            rec_noise = _randn((B, N_rec, 3)) * sc_sigma + atom_noise_center.unsqueeze(0)
            rec_coords = (
                fixed_mask.unsqueeze(0) * rec_gt.unsqueeze(0)
                + (1 - fixed_mask.unsqueeze(0)) * rec_noise
            )
            lig_coords = _randn((B, N_lig, 3)) * lig_sigma

        prior = {
            "rec_mu": atom_noise_center.unsqueeze(0),  # [1, N_rec, 3]
            "lig_mu": torch.zeros(1, 1, 3, device=device),  # pocket-COM frame
            "rec_sigma": float(sc_sigma),
            "lig_sigma": float(lig_sigma),
        }
        return rec_coords, lig_coords, prior

    @torch.no_grad()
    def sample(
        self,
        data: Dict[str, torch.Tensor],
        num_samples: Optional[int] = None,
        num_steps: int = 100,
        schedule: Literal["uniform", "log"] = "uniform",
        seed: Optional[Union[int, List[int]]] = None,
        return_trajectory: bool = True,
        guidance: Optional[GuidanceConfig] = None,
        sde: Optional[SDEConfig] = None,
        progress: bool = True,
        return_q_chem: bool = False,
        return_chemistry_single: bool = False,
        return_chemistry_pair: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Generate structures by integrating the flow.

        Args:
            data: Processed system data (unbatched), as returned by
                equiflex.inference.process.load_system_data
            num_samples: Number of samples to generate. Ignored if seed is a list.
            num_steps: Number of Euler integration steps
            schedule: 'uniform' or 'log'
            seed: Int (base seed, sample i uses seed+i) or list of ints.
            return_trajectory: Whether to return full coordinate trajectory
            progress: Show the per-step tqdm bar (off for many-system screens)

        Returns:
            - rec_coords_final: [B, N_rec, 3]
            - lig_coords_final: [B, N_lig, 3]
            - timesteps: [num_steps+1]
            - backbone_com: [3] for recovering absolute coordinates
            - seeds: list of seeds used (None if random)
            - rec_trajectory: [B, num_steps+1, N_rec, 3] (if return_trajectory)
            - lig_trajectory: [B, num_steps+1, N_lig, 3] (if return_trajectory)
        """
        if isinstance(seed, list):
            seeds = seed
            B = len(seeds)
        elif seed is not None:
            B = num_samples if num_samples is not None else 10
            seeds = [seed + i for i in range(B)]
        else:
            B = num_samples if num_samples is not None else 10
            seeds = None

        data = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in data.items()
        }

        with record_function("flex::build_batch"):
            batch = self._build_batch(data, B)
            batch = {k: v.to(self.device) for k, v in batch.items()}

        with record_function("flex::init_coords"):
            rec_coords, lig_coords, prior = self._init_coords(data, B, seeds)
        rec_backbone_mask_3d = batch["rec_backbone_mask"].unsqueeze(-1)  # [B, N_rec, 1]
        rec_cb_mask_3d = batch["rec_cb_mask"].unsqueeze(-1)  # [B, N_rec, 1]
        rec_fixed_mask_3d = (
            rec_backbone_mask_3d + rec_cb_mask_3d
        ).clamp(max=1.0)  # backbone + CB frozen
        # Missing atoms hold placeholder coordinates: never move them either.
        rec_missing_mask_3d = batch["rec_missing_mask"].unsqueeze(-1).float()
        rec_frozen_3d = torch.clamp(rec_fixed_mask_3d + rec_missing_mask_3d, max=1.0)

        guidance_engine: Optional[TweedieGuidance] = None
        if guidance is not None and guidance.enabled:
            with record_function("flex::guidance_setup"):
                guidance_engine = TweedieGuidance(
                    config=guidance,
                    batch=batch,
                    rec_fixed_mask_3d=rec_fixed_mask_3d,
                    device=self.device,
                    rec_torsion_indices=data.get("rec_sp2_torsion_indices"),
                    lig_torsion_indices=data.get("lig_sp2_torsion_indices"),
                    lig_chiral_indices=data.get("lig_chiral_indices"),
                )

        # Pre-compute chemistry features once (two-trunk architecture)
        with record_function("flex::forward_chemistry"):
            q_chem, p_chem = self.model.forward_chemistry(
                rec_atom_feats=batch["rec_atom_feats"],
                rec_atom_ref_coords=batch["rec_atom_ref_coords"],
                rec_constraint_matrix=batch["rec_constraint_matrix"],
                rec_bond_feats=batch["rec_bond_feats"],
                rec_uid_vec=batch["rec_uid_vec"],
                esm_embeddings=batch["esm_embeddings"],
                lig_atom_feats=batch["lig_atom_feats"],
                lig_atom_ref_coords=batch["lig_atom_ref_coords"],
                lig_constraint_matrix=batch["lig_constraint_matrix"],
                lig_bond_feats=batch["lig_bond_feats"],
                lig_uid_vec=batch["lig_uid_vec"],
                unimol_embeddings=batch["unimol_embeddings"],
            )

        timesteps = get_time_schedule(num_steps, schedule).to(self.device)

        if return_trajectory:
            rec_trajectory = [rec_coords.cpu().clone()]
            lig_trajectory = [lig_coords.cpu().clone()]

        for i in tqdm(range(num_steps), desc="Integrating flow", disable=not progress):
            t = timesteps[i].expand(B)
            dt = timesteps[i + 1] - timesteps[i]

            with record_function("flex::model_forward"):
                output = self.model(
                    rec_atom_feats=batch["rec_atom_feats"],
                    rec_atom_coords=rec_coords,
                    rec_atom_ref_coords=batch["rec_atom_ref_coords"],
                    rec_constraint_matrix=batch["rec_constraint_matrix"],
                    rec_bond_feats=batch["rec_bond_feats"],
                    rec_uid_vec=batch["rec_uid_vec"],
                    rec_atom_mask=batch["rec_atom_mask"],
                    rec_backbone_mask=batch["rec_backbone_mask"],
                    esm_embeddings=batch["esm_embeddings"],
                    lig_atom_feats=batch["lig_atom_feats"],
                    lig_atom_coords=lig_coords,
                    lig_atom_ref_coords=batch["lig_atom_ref_coords"],
                    lig_constraint_matrix=batch["lig_constraint_matrix"],
                    lig_bond_feats=batch["lig_bond_feats"],
                    lig_uid_vec=batch["lig_uid_vec"],
                    lig_atom_mask=batch["lig_atom_mask"],
                    unimol_embeddings=batch["unimol_embeddings"],
                    rec_missing_mask=batch["rec_missing_mask"],
                    t=t,
                    q_chem=q_chem,
                    p_chem=p_chem,
                )

            rec_flow = output["rec_flow"]  # [B, N_rec, 3]
            lig_flow = output["lig_flow"]  # [B, N_lig, 3]

            # Clean estimate from the raw (un-guided) velocity: the score identity
            # holds for the model's own velocity, not the guided one.
            if sde is not None and sde.enabled and sde.score_drift:
                one_minus_t0 = (1 - t).view(B, 1, 1)
                rec_x1_raw = rec_coords + one_minus_t0 * rec_flow
                lig_x1_raw = lig_coords + one_minus_t0 * lig_flow

            # cov-A physics guidance on the clean x_1 estimate
            if guidance_engine is not None and guidance_engine.is_active(t):
                with record_function("flex::guidance"):
                    one_minus_t_true = (1 - t).view(B, 1, 1)
                    rec_x1_hat = rec_coords + one_minus_t_true * rec_flow
                    lig_x1_hat = lig_coords + one_minus_t_true * lig_flow

                    # Snap fixed atoms (backbone + CB) back to their actual positions.
                    rec_x1_hat = (
                        rec_fixed_mask_3d * rec_coords
                        + (1 - rec_fixed_mask_3d) * rec_x1_hat
                    )

                    rec_g, lig_g = guidance_engine.guidance_velocity(
                        rec_x1_hat, lig_x1_hat, t
                    )
                    rec_flow = rec_flow + rec_g
                    lig_flow = lig_flow + lig_g

            # Backbone + CB (and missing atoms) stay fixed; only other sidechain and ligand move
            with record_function("flex::coord_update"):
                rec_coords = rec_coords + rec_flow * dt * (1 - rec_frozen_3d)
                lig_coords = lig_coords + lig_flow * dt

            is_last_step = i == num_steps - 1
            if (
                sde is not None and sde.enabled and sde.sigma > 0
                and sde.score_drift and not is_last_step
            ):
                t0 = float(timesteps[i])
                t1 = float(timesteps[i + 1])
                c = sde.sigma * np.log((t1 + sde.eps_w) / (t0 + sde.eps_w))
                decay = float(np.exp(-c))
                noise_frac = float(max(1.0 - np.exp(-2.0 * c), 0.0)) ** 0.5
                if sde.mode in ("both", "receptor"):
                    m = t1 * rec_x1_raw + (1 - t1) * prior["rec_mu"]
                    std = (1 - t1) * prior["rec_sigma"] * noise_frac
                    ou = m + (rec_coords - m) * decay + torch.randn_like(rec_coords) * std
                    rec_coords = (
                        rec_frozen_3d * rec_coords + (1 - rec_frozen_3d) * ou
                    )
                if sde.mode in ("both", "ligand"):
                    m = t1 * lig_x1_raw + (1 - t1) * prior["lig_mu"]
                    std = (1 - t1) * prior["lig_sigma"] * noise_frac
                    lig_coords = (
                        m + (lig_coords - m) * decay + torch.randn_like(lig_coords) * std
                    )
            elif sde is not None and sde.enabled and sde.sigma > 0 and not is_last_step:
                t0 = float(timesteps[i])
                if t0 < sde.w_cutoff:
                    t1 = min(float(timesteps[i + 1]), sde.w_cutoff)
                    var = 2.0 * sde.sigma * (
                        (1.0 + sde.eps_w) * np.log((t1 + sde.eps_w) / (t0 + sde.eps_w)) - (t1 - t0)
                    )
                    noise_amp = max(var, 0.0) ** 0.5
                    if sde.mode in ("both", "receptor"):
                        rec_noise = torch.randn_like(rec_coords) * noise_amp
                        rec_coords = rec_coords + rec_noise * (1 - rec_frozen_3d)
                    if sde.mode in ("both", "ligand"):
                        lig_noise = torch.randn_like(lig_coords) * noise_amp
                        lig_coords = lig_coords + lig_noise

            if return_trajectory:
                rec_trajectory.append(rec_coords.cpu().clone())
                lig_trajectory.append(lig_coords.cpu().clone())

        results = {
            "rec_coords_final": rec_coords.cpu(),
            "lig_coords_final": lig_coords.cpu(),
            "timesteps": timesteps.cpu(),
            "backbone_com": data["_backbone_com"].cpu(),
            "seeds": seeds,
        }
        if return_q_chem or return_chemistry_single:
            n_rec_single = int(data["_n_rec"])
            q_single = q_chem[0].detach().to(dtype=torch.float16)
            if return_q_chem:
                results["q_chem"] = q_single.cpu()
                results["n_rec"] = n_rec_single
            if return_chemistry_single:
                # Shared across all B poses; snatched directly from forward_chemistry
                # so PMF-MDN scoring needs zero extra backbone forward passes.
                results["rec_q_chem"] = q_single[:n_rec_single]
                results["lig_q_chem"] = q_single[n_rec_single:]

        if return_chemistry_pair:
            n_rec_pair = int(data["_n_rec"])
            results["cross_p_chem"] = (
                p_chem[0, n_rec_pair:, :n_rec_pair]
                .detach()
                .to(device="cpu", dtype=torch.float16)
            )

        # Always compute final-pose physics energy so PMF-Hybrid scoring and
        # summary reporting have results["physics_loss"] regardless of whether
        # sampling-time Tweedie guidance was enabled.
        with torch.no_grad():
            eval_engine = guidance_engine
            if eval_engine is None:
                rec_cm = batch["rec_constraint_matrix"]
                lig_cm = batch["lig_constraint_matrix"]
                rec_bf = batch["rec_bond_feats"].abs().sum(-1) > 0
                lig_bf = batch["lig_bond_feats"].abs().sum(-1) > 0
                has_bounds = True
                for cm_part, bf_part in ((rec_cm, rec_bf), (lig_cm, lig_bf)):
                    if bool(bf_part.any()):
                        cm_sq = cm_part.squeeze(-1) if cm_part.ndim == 4 else cm_part
                        if not bool(((cm_sq > 0) & bf_part).any()):
                            has_bounds = False
                            break
                eval_cfg = (
                    GuidanceConfig()
                    if has_bounds
                    else GuidanceConfig(bond_coef=0.0, angle_coef=0.0)
                )
                eval_engine = TweedieGuidance(
                    config=eval_cfg,
                    batch=batch,
                    rec_fixed_mask_3d=rec_fixed_mask_3d,
                    device=self.device,
                    rec_torsion_indices=data.get("rec_sp2_torsion_indices"),
                    lig_torsion_indices=data.get("lig_sp2_torsion_indices"),
                    lig_chiral_indices=data.get("lig_chiral_indices"),
                )
            final_x = torch.cat([rec_coords, lig_coords], dim=1)
            final_ctx = eval_engine._context(final_x)
            results["physics_loss"] = eval_engine._physics_energy(final_ctx).cpu()

        if guidance_engine is not None:
            clip_frac = guidance_engine.clip_fraction()
            if clip_frac is not None:
                results["guidance_clip_fraction"] = clip_frac
                if clip_frac > 0.5:
                    logger.warning(
                        "guidance: %.0f%% of per-atom gradients hit grad_clip=%.3g — "
                        "grad_clip, not scale=%.3g, is setting guidance strength",
                        100 * clip_frac, guidance.grad_clip, guidance.scale,
                    )

        if return_trajectory:
            results["rec_trajectory"] = torch.stack(
                rec_trajectory, dim=1
            )  # [B, T, N_rec, 3]
            results["lig_trajectory"] = torch.stack(
                lig_trajectory, dim=1
            )  # [B, T, N_lig, 3]

        return results
