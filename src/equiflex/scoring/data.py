"""Dataset and collate for all-atom ``PMF-MDN`` training over cached ``q_chem``."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from equiflex.scoring.cache import ScorerCache
from equiflex.scoring.pmf_mdn import is_metal_atom_features, split_primary_and_hetero
from equiflex.scoring.single_features import SingleFeatureCache


@dataclass
class GraphSpec:
    pair_cutoff: float = 10.0
    all_cross_pairs: bool = True
    route_hetero_to_target: bool = True

    @classmethod
    def from_checkpoint_dict(cls, raw: dict) -> 'GraphSpec':
        if raw.get('rec_node_mode', 'atom') != 'atom' or raw.get('pair_mode', 'atom') != 'atom':
            raise ValueError('Legacy residue-graph MDN checkpoints are not supported.')
        if raw.get('rec_atom_subset', 'all') != 'all':
            raise ValueError('Legacy receptor-subset MDN checkpoints are not supported.')
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in valid})


def receptor_atom_mask(missing) -> np.ndarray:
    """Observed receptor heavy-atom mask used identically in training and inference."""
    if isinstance(missing, torch.Tensor):
        missing = missing.detach().cpu().numpy()
    return ~np.asarray(missing, dtype=bool)


class ScorerDataset(Dataset):
    def __init__(
        self,
        cache_dir: Path,
        spec: GraphSpec | None = None,
        single_cache_dir: Path | None = None,
    ):
        self.cache = ScorerCache(cache_dir)
        self.spec = spec or GraphSpec()
        if single_cache_dir is None:
            raise ValueError('PMF-MDN dataset requires single_cache_dir (cached q_chem)')
        self.single_cache = SingleFeatureCache(single_cache_dir, self.cache)
        self.index = np.arange(len(self.cache), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, k: int) -> dict:
        i = int(self.index[k])
        c = self.cache
        spec = self.spec

        keep = receptor_atom_mask(c.get(i, 'rec_missing'))
        if not keep.any():
            raise ValueError(f'No observed receptor atoms in {c.system_id[i]}')

        rec_coords = c.get(i, 'rec_coords')[keep].astype(np.float32)
        rec_feats = c.get(i, 'rec_atom_feats')[keep].astype(np.float32)
        rec_bb_arr = c.get(i, 'rec_backbone')[keep].astype(bool)
        rec_cb_arr = c.get(i, 'rec_cb')[keep].astype(bool)
        rec_tgt_grp = np.full(len(rec_bb_arr), 2, dtype=np.int64)
        rec_tgt_grp[rec_cb_arr & (~rec_bb_arr)] = 1
        rec_tgt_grp[rec_bb_arr] = 0

        lig_coords = c.get(i, 'lig_coords').astype(np.float32)
        lig_feats = c.get(i, 'lig_atom_feats').astype(np.float32)

        raw_rec_s = self.single_cache.get(i, 'rec')[keep].astype(np.float32)
        raw_lig_s = self.single_cache.get(i, 'lig').astype(np.float32)

        if spec.route_hetero_to_target:
            prim_mask, het_mask = split_primary_and_hetero(c.get(i, 'lig_uid'))
            if het_mask.any():
                het_coords = lig_coords[het_mask]
                het_feats = lig_feats[het_mask]
                het_metal = is_metal_atom_features(torch.from_numpy(het_feats)).numpy().astype(bool)
                het_grp = np.where(het_metal, 3, 4).astype(np.int64)
                n_het = len(het_coords)

                rec_coords = np.concatenate([rec_coords, het_coords], axis=0)
                rec_feats = np.concatenate([rec_feats, het_feats], axis=0)
                rec_bb_arr = np.concatenate([rec_bb_arr, np.zeros(n_het, dtype=bool)], axis=0)
                rec_cb_arr = np.concatenate([rec_cb_arr, np.zeros(n_het, dtype=bool)], axis=0)
                rec_tgt_grp = np.concatenate([rec_tgt_grp, het_grp], axis=0)
                raw_rec_s = np.concatenate([raw_rec_s, raw_lig_s[het_mask]], axis=0)

                lig_coords = lig_coords[prim_mask]
                lig_feats = lig_feats[prim_mask]
                raw_lig_s = raw_lig_s[prim_mask]

        pair_lc = lig_coords.astype(np.float64) if spec.all_cross_pairs else lig_coords
        pair_rc = rec_coords.astype(np.float64) if spec.all_cross_pairs else rec_coords
        d = np.linalg.norm(pair_lc[:, None, :] - pair_rc[None, :, :], axis=-1)
        mask_p = np.isfinite(d) if spec.all_cross_pairs else (d <= spec.pair_cutoff)
        pair = np.stack(np.nonzero(mask_p), axis=1).astype(np.int64)
        pair_d = d[pair[:, 0], pair[:, 1]].astype(np.float32)

        return {
            'rec_feats': torch.from_numpy(rec_feats),
            'lig_feats': torch.from_numpy(lig_feats),
            'rec_single': torch.from_numpy(raw_rec_s),
            'lig_single': torch.from_numpy(raw_lig_s),
            'rec_backbone': torch.from_numpy(rec_bb_arr),
            'rec_cb': torch.from_numpy(rec_cb_arr),
            'rec_target_group': torch.from_numpy(rec_tgt_grp),
            'pair_idx': torch.from_numpy(pair),
            'pair_dist': torch.from_numpy(pair_d),
            'system_id': c.system_id[i],
        }


def collate_scorer(items: list[dict]) -> dict:
    """Concatenate per-complex node and cross-pair lists with batch offsets."""
    rec_off = np.cumsum([0] + [it['rec_feats'].shape[0] for it in items])
    lig_off = np.cumsum([0] + [it['lig_feats'].shape[0] for it in items])

    out: dict = {}
    for key in ('rec_feats', 'lig_feats', 'rec_single', 'lig_single', 'rec_backbone', 'rec_cb', 'rec_target_group'):
        out[key] = torch.cat([it[key] for it in items], dim=0)

    if any(it['pair_idx'].numel() for it in items):
        pair = torch.cat([
            torch.stack([
                it['pair_idx'][:, 0] + int(lig_off[b]),
                it['pair_idx'][:, 1] + int(rec_off[b]),
                torch.full((it['pair_idx'].shape[0],), b, dtype=torch.long),
            ], dim=0)
            for b, it in enumerate(items) if it['pair_idx'].numel()
        ], dim=1)
        pair_dist = torch.cat([it['pair_dist'] for it in items if it['pair_dist'].numel()], dim=0)
    else:
        pair = torch.zeros(3, 0, dtype=torch.long)
        pair_dist = torch.zeros(0, dtype=torch.float32)

    out['pair_lig'], out['pair_rec'], out['pair_batch'] = pair[0], pair[1], pair[2]
    out['pair_dist'] = pair_dist
    out['system_id'] = [it['system_id'] for it in items]
    out['n_systems'] = len(items)
    return out
