"""Single-checkpoint ``PMF-MDN`` pose scorer.

Consumes EquiFlex sampler/featurizer tensors directly (pocket features, ESM3, ligand
features, Uni-Mol, per-pose receptor coordinates, per-pose ligand coordinates) and
computes reference-calibrated PMF scores (``pmf_hybrid`` / ``hybrid_pmf_gated``,
``pmf_pos_gated``) from a single ``.pt`` checkpoint with zero external sidecar files.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from equiflex.scoring.calibrated_readout import CalibratedReadoutConfig, score_calibrated_complex
from equiflex.scoring.data import GraphSpec, receptor_atom_mask
from equiflex.scoring.model import MDNScorer, MDNScorerConfig
from equiflex.scoring.pmf_mdn import split_primary_and_hetero
from equiflex.scoring.single_features import FrozenSingleExtractor, are_backbone_shas_equivalent

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PMF_MDN_CHECKPOINT = (
    _REPO_ROOT / 'weights' / 'pmf_mdn.pt'
    if (_REPO_ROOT / 'weights' / 'pmf_mdn.pt').exists()
    else Path('weights/pmf_mdn.pt')
)
DEFAULT_EQUIFLEX_CHECKPOINT = (
    _REPO_ROOT / 'weights' / 'weights.ckpt'
    if (_REPO_ROOT / 'weights' / 'weights.ckpt').exists()
    else Path('weights/weights.ckpt')
)


def load_scorer(ckpt_path: Path | str | None = None, device: str = 'cuda') -> tuple[MDNScorer, GraphSpec]:
    """Load a ``ReferenceCalibratedMDN`` (``PMF-MDN``) checkpoint."""
    resolved = Path(ckpt_path) if ckpt_path is not None else DEFAULT_PMF_MDN_CHECKPOINT
    ckpt = torch.load(resolved, map_location='cpu', weights_only=False)
    cfg = MDNScorerConfig.from_checkpoint_dict(dict(ckpt['config']))
    spec = GraphSpec.from_checkpoint_dict(dict(ckpt['graph']))
    model = MDNScorer(cfg)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    return model, spec


class MDNPoseScorer:
    """Score 3D poses against per-pose predicted receptors using ``PMF-MDN``."""

    def __init__(
        self,
        ckpt_path: Path | str | None = None,
        device: str = 'cuda',
        max_pairs: int = 400_000,
        route_hetero_to_target: bool | None = None,
    ):
        self.ckpt_path = Path(ckpt_path) if ckpt_path is not None else DEFAULT_PMF_MDN_CHECKPOINT
        self.model, self.spec = load_scorer(self.ckpt_path, device)
        self.device = device
        self.max_pairs = max_pairs
        self.single_extractor: FrozenSingleExtractor | None = None
        self.route_hetero_to_target = (
            bool(route_hetero_to_target)
            if route_hetero_to_target is not None
            else bool(self.spec.route_hetero_to_target)
        )

    @torch.no_grad()
    def score(
        self,
        pocket_features: dict,
        esm3: Tensor,
        ligand_features: dict,
        unimol: Tensor,
        rec_coords: Tensor,
        lig_coords: Tensor,
        cached_single: tuple[Tensor, Tensor] | None = None,
        single_source_sha256: str | None = None,
        calibrated_cfg: CalibratedReadoutConfig | None = None,
        physics_loss: Tensor | np.ndarray | None = None,
        route_hetero_to_target: bool | None = None,
    ) -> dict[str, np.ndarray]:
        """Score poses and return ``pmf_hybrid`` (``hybrid_pmf_gated``), ``pmf_pos_gated``, etc."""
        cfg = self.model.cfg
        if cached_single is not None:
            if not are_backbone_shas_equivalent(single_source_sha256, cfg.single_source_sha256):
                raise ValueError('Cached q_chem source does not match PMF-MDN backbone checkpoint')
            qr, ql = cached_single
        else:
            if self.single_extractor is None:
                backbone_ckpt = Path(cfg.single_source_checkpoint) if cfg.single_source_checkpoint else DEFAULT_EQUIFLEX_CHECKPOINT
                if not backbone_ckpt.exists():
                    backbone_ckpt = DEFAULT_EQUIFLEX_CHECKPOINT
                self.single_extractor = FrozenSingleExtractor(
                    backbone_ckpt,
                    self.device,
                    expected_sha256=cfg.single_source_sha256 or None,
                )
            qr, ql = self.single_extractor.extract(pocket_features, ligand_features, esm3, unimol)
            qr, ql = qr.half(), ql.half()

        if qr.shape != (len(pocket_features['atom_features']), cfg.single_dim) or ql.shape != (
            len(ligand_features['atom_features']),
            cfg.single_dim,
        ):
            raise ValueError('Cached q_chem atom ordering/shape differs from supplied features')

        keep = torch.from_numpy(receptor_atom_mask(pocket_features['missing_mask'])).to(self.device)
        qr = qr.to(device=self.device, dtype=torch.float32)[keep]
        ql = ql.to(device=self.device, dtype=torch.float32)
        if not torch.isfinite(qr).all() or not torch.isfinite(ql).all():
            raise ValueError('Nonfinite cached q_chem')
        if not len(qr) or not len(ql):
            raise ValueError('No observed receptor or ligand atoms to score')

        rc = rec_coords.to(self.device)
        lc = lig_coords.to(self.device)
        if lc.ndim == 2:
            lc = lc[None]
        if rc.ndim == 2:
            rc = rc[None].expand(len(lc), -1, -1)
        if len(rc) != len(lc):
            raise ValueError('Receptor and ligand pose counts differ')
        rc = rc[:, keep]

        use_holo = self.route_hetero_to_target if route_hetero_to_target is None else bool(route_hetero_to_target)
        has_het = False
        ql_het = lf_het = lc_het = None
        lf_prim = ligand_features['atom_features'].to(self.device).float()

        if use_holo and 'ligand_uid_vec' in ligand_features:
            prim_np, het_np = split_primary_and_hetero(ligand_features['ligand_uid_vec'])
            if het_np.any():
                has_het = True
                prim_t = torch.from_numpy(prim_np).to(self.device)
                het_t = torch.from_numpy(het_np).to(self.device)
                ql_het = ql[het_t]
                ql = ql[prim_t]
                lc_het = lc[:, het_t]
                lc = lc[:, prim_t]
                lf_het = lf_prim[het_t]
                lf_prim = lf_prim[prim_t]
                if not len(ql):
                    raise ValueError('No primary ligand atoms left after hetero split')

        rec_feats = pocket_features['atom_features'].to(self.device).float()[keep]
        rec_bb = (
            pocket_features['backbone_mask'].to(self.device).bool()[keep]
            if 'backbone_mask' in pocket_features
            else torch.zeros(len(qr), dtype=torch.bool, device=self.device)
        )
        rec_cb = (
            pocket_features['cb_mask'].to(self.device).bool()[keep]
            if 'cb_mask' in pocket_features
            else torch.zeros(len(qr), dtype=torch.bool, device=self.device)
        )

        return score_calibrated_complex(
            model=self.model,
            qr=qr,
            ql=ql,
            lig_feats=lf_prim,
            rec_feats=rec_feats,
            rec_backbone=rec_bb,
            rec_cb=rec_cb,
            rec_coords=rc,
            lig_coords=lc,
            cfg=calibrated_cfg or CalibratedReadoutConfig(),
            physics_loss=physics_loss,
            max_pairs=self.max_pairs,
            ql_hetero=ql_het if has_het else None,
            het_feats=lf_het if has_het else None,
            het_coords=lc_het if has_het else None,
        )
