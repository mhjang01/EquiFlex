#!/usr/bin/env python
"""Build the compact PMF-MDN scorer cache (and optional PLINDER affinity table)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from equiflex.scoring.cache import build_cache  # noqa: E402


def extract_affinity(out_csv: Path, annotation: Path) -> None:
    import pandas as pd

    cols = ['system_id', 'system_has_binding_affinity', 'ligand_binding_affinity']
    df = pd.read_parquet(annotation, columns=cols)
    df = df[df['system_has_binding_affinity'].fillna(False)]
    df = df.dropna(subset=['ligand_binding_affinity'])
    out = (
        df.groupby('system_id')['ligand_binding_affinity']
        .max()
        .rename('affinity')
        .reset_index()
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    print(f'{len(out)} systems with affinity -> {out_csv}')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=Path('data_v2_plinder'))
    p.add_argument('--split-csv', type=Path, default=Path('data_v2_plinder/splits.csv'))
    p.add_argument('--cache-root', type=Path, default=Path('data_v2_plinder/scorer_cache'))
    p.add_argument('--splits', nargs='+', default=['val', 'test', 'train'])
    p.add_argument('--affinity-csv', type=Path, default=Path('data_v2_plinder/affinity.csv'))
    p.add_argument('--plinder-annotation', type=Path, default=None,
                   help='Path to PLINDER annotation_table.parquet (required with --extract-affinity)')
    p.add_argument('--extract-affinity', action='store_true')
    p.add_argument('--workers', type=int, default=16)
    a = p.parse_args()

    if a.extract_affinity:
        if a.plinder_annotation is None:
            p.error('--extract-affinity requires --plinder-annotation')
        extract_affinity(a.affinity_csv, a.plinder_annotation)

    for split in a.splits:
        subdir = {'train': 'train', 'val': 'val', 'test': 'test'}[split]
        build_cache(
            data_root=a.data_root / subdir,
            split_csv=a.split_csv,
            split=split,
            cache_dir=a.cache_root / split,
            affinity_csv=a.affinity_csv if a.affinity_csv.exists() else None,
            workers=a.workers,
        )


if __name__ == '__main__':
    main()
