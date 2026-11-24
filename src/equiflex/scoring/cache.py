"""Compact memmap cache for PMF-MDN scorer training and evaluation."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ATOM_FEAT_DIM = 299
BOND_FEAT_DIM = 26
ESM_DIM = 1536
UNIMOL_DIM = 1536

# name -> (per-item shape, dtype, which count it is indexed by)
FIELDS = {
    'lig_atom_feats': ((ATOM_FEAT_DIM,), np.float16, 'nl'),
    'lig_unimol': ((UNIMOL_DIM,), np.float16, 'nl'),
    'lig_coords': ((3,), np.float32, 'nl'),
    'lig_uid': ((), np.int16, 'nl'),
    'rec_atom_feats': ((ATOM_FEAT_DIM,), np.float16, 'np'),
    'rec_coords': ((3,), np.float32, 'np'),
    'rec_res_uid': ((), np.int16, 'np'),
    'rec_missing': ((), np.bool_, 'np'),
    'rec_backbone': ((), np.uint8, 'np'),
    'rec_cb': ((), np.uint8, 'np'),
    'rec_esm3': ((ESM_DIM,), np.float16, 'nr'),
    'lig_edge_idx': ((2,), np.int16, 'ne'),
    'lig_edge_feat': ((BOND_FEAT_DIM,), np.float16, 'ne'),
}

COUNTS = ('nl', 'np', 'nr', 'ne')


def _system_shapes(args: tuple[Path, str]) -> tuple[str, int, int, int, int] | None:
    """Read only the shapes needed to size the memmaps."""
    root, sid = args
    d = root / sid
    try:
        lig = torch.load(d / 'ligand_features.pt', map_location='cpu', mmap=True, weights_only=False)
        pkt = torch.load(d / 'pocket_features.pt', map_location='cpu', mmap=True, weights_only=False)
        nl = int(lig['atom_features'].shape[0])
        npk = int(pkt['atom_features'].shape[0])
        nr = len(pkt['residue_keys'])
        ne = int((lig['bond_features'].abs().sum(-1) > 0).sum())
    except Exception:
        return None
    return sid, nl, npk, nr, ne


def _write_system(args) -> str | None:
    root, cache_dir, sid, off, counts = args
    d = root / sid
    try:
        lig = torch.load(d / 'ligand_features.pt', map_location='cpu', mmap=True, weights_only=False)
        pkt = torch.load(d / 'pocket_features.pt', map_location='cpu', mmap=True, weights_only=False)
        esm = torch.load(d / 'esm3_embeddings.pt', map_location='cpu', mmap=True, weights_only=False)
        uni = torch.load(d / 'unimol_embeddings.pt', map_location='cpu', mmap=True, weights_only=False)
    except Exception:
        return sid

    nl, npk, nr, ne = (counts[k] for k in COUNTS)
    bond = lig['bond_features']
    ei = (bond.abs().sum(-1) > 0).nonzero(as_tuple=False)

    data = {
        'lig_atom_feats': lig['atom_features'].numpy(),
        'lig_unimol': uni.numpy(),
        'lig_coords': lig['coords'].numpy(),
        'lig_uid': lig['ligand_uid_vec'].numpy(),
        'rec_atom_feats': pkt['atom_features'].numpy(),
        'rec_coords': pkt['coords'].numpy(),
        'rec_res_uid': pkt['residue_uid_vec'].numpy(),
        'rec_missing': pkt['missing_mask'].numpy(),
        'rec_backbone': pkt['backbone_mask'].numpy(),
        'rec_cb': pkt['cb_mask'].numpy(),
        'rec_esm3': esm.numpy(),
        'lig_edge_idx': ei.numpy(),
        'lig_edge_feat': bond[ei[:, 0], ei[:, 1]].numpy(),
    }
    sizes = {'nl': nl, 'np': npk, 'nr': nr, 'ne': ne}
    for name, (_, dtype, cnt) in FIELDS.items():
        n = sizes[cnt]
        if n == 0:
            continue
        arr = np.lib.format.open_memmap(cache_dir / f'{name}.npy', mode='r+')
        arr[off[cnt]:off[cnt] + n] = data[name][:n].astype(dtype, copy=False)
        del arr
    return None


def build_cache(
    data_root: Path,
    split_csv: Path,
    split: str,
    cache_dir: Path,
    affinity_csv: Path | None = None,
    workers: int = 16,
) -> None:
    data_root, cache_dir = Path(data_root), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    ids = pd.read_csv(split_csv).query('split == @split')['system_id'].tolist()
    print(f'[{split}] {len(ids)} systems; reading shapes', flush=True)

    with ProcessPoolExecutor(workers) as ex:
        shapes = list(ex.map(_system_shapes, [(data_root, s) for s in ids], chunksize=64))
    bad = [s for s, r in zip(ids, shapes) if r is None]
    shapes = [r for r in shapes if r is not None]
    if bad:
        print(f'[{split}] {len(bad)} unreadable, dropped', flush=True)

    sids = [r[0] for r in shapes]
    counts = {k: np.array([r[i + 1] for r in shapes], dtype=np.int64) for i, k in enumerate(COUNTS)}
    totals = {k: int(v.sum()) for k, v in counts.items()}
    offsets = {k: np.concatenate([[0], np.cumsum(v)[:-1]]).astype(np.int64) for k, v in counts.items()}
    print(f'[{split}] totals {totals}', flush=True)

    nbytes = 0
    for name, (shape, dtype, cnt) in FIELDS.items():
        full = (totals[cnt],) + shape
        arr = np.lib.format.open_memmap(cache_dir / f'{name}.npy', mode='w+', dtype=dtype, shape=full)
        nbytes += arr.nbytes
        del arr
    print(f'[{split}] allocated {nbytes / 2**30:.2f} GiB; filling', flush=True)

    tasks = [
        (data_root, cache_dir, sid, {k: int(offsets[k][i]) for k in COUNTS},
         {k: int(counts[k][i]) for k in COUNTS})
        for i, sid in enumerate(sids)
    ]
    failed = []
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(_write_system, tasks, chunksize=16)):
            if r is not None:
                failed.append(r)
            if (i + 1) % 5000 == 0:
                print(f'[{split}] {i + 1}/{len(tasks)}', flush=True)

    affinity = np.full(len(sids), np.nan, dtype=np.float32)
    if affinity_csv is not None and Path(affinity_csv).exists():
        lut = pd.read_csv(affinity_csv).set_index('system_id')['affinity'].to_dict()
        for i, sid in enumerate(sids):
            v = lut.get(sid)
            if v is not None and np.isfinite(v):
                affinity[i] = v

    np.savez(
        cache_dir / 'index.npz',
        system_id=np.array(sids, dtype=object),
        affinity=affinity,
        **{f'count_{k}': counts[k] for k in COUNTS},
        **{f'offset_{k}': offsets[k] for k in COUNTS},
    )
    (cache_dir / 'meta.json').write_text(json.dumps({
        'split': split,
        'n_systems': len(sids),
        'totals': totals,
        'bytes': nbytes,
        'dropped': bad,
        'failed': failed,
    }, indent=2))
    print(f'[{split}] done; {len(failed)} write failures', flush=True)


@dataclass
class ScorerCache:
    """Read-only view over a built cache."""

    cache_dir: Path

    def __post_init__(self):
        self.cache_dir = Path(self.cache_dir)
        idx = np.load(self.cache_dir / 'index.npz', allow_pickle=True)
        self.system_id = list(idx['system_id'])
        self.affinity = idx['affinity']
        self.counts = {k: idx[f'count_{k}'] for k in COUNTS}
        self.offsets = {k: idx[f'offset_{k}'] for k in COUNTS}
        self._arrays: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.system_id)

    def array(self, name: str) -> np.ndarray:
        if name not in self._arrays:
            self._arrays[name] = np.load(self.cache_dir / f'{name}.npy', mmap_mode='r')
        return self._arrays[name]

    def get(self, i: int, name: str) -> np.ndarray:
        cnt = FIELDS[name][2]
        o, n = int(self.offsets[cnt][i]), int(self.counts[cnt][i])
        return self.array(name)[o:o + n]
