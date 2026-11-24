#!/usr/bin/env python
"""Extract frozen EMA EquiFlex chemistry single representations (``q_chem``) into aligned caches."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from equiflex.scoring.single_features import (  # noqa: E402
    DEFAULT_EQUIFLEX_CHECKPOINT,
    FrozenSingleExtractor,
    extract_cache,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=DEFAULT_EQUIFLEX_CHECKPOINT)
    p.add_argument('--data-root', type=Path, default=Path('data_v2_plinder'))
    p.add_argument('--cache-root', type=Path, default=Path('data_v2_plinder/scorer_cache'))
    p.add_argument('--out-root', type=Path, default=Path('data_v2_plinder/equiflex_single_cache'))
    p.add_argument('--splits', nargs='+', choices=['train', 'val', 'test'], default=['val', 'train'])
    p.add_argument('--limit', type=int, default=None,
                   help='Maximum newly extracted systems per split')
    p.add_argument('--device', default='cuda')
    a = p.parse_args()

    extractor = FrozenSingleExtractor(a.checkpoint, a.device)
    for split in a.splits:
        extract_cache(
            extractor,
            a.data_root / split,
            a.cache_root / split,
            a.out_root / split,
            a.limit,
        )


if __name__ == '__main__':
    main()
