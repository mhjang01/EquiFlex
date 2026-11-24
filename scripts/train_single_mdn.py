#!/usr/bin/env python
"""Train a single-checkpoint Reference-Calibrated MDN (``PMF-MDN``) on frozen EquiFlex ``q_chem``."""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from equiflex.scoring.data import GraphSpec  # noqa: E402
from equiflex.scoring.model import MDNScorerConfig  # noqa: E402
from equiflex.scoring.single_features import DEFAULT_EQUIFLEX_CHECKPOINT  # noqa: E402
from equiflex.scoring.train import train  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-root', type=Path, default=Path('data_v2_plinder/scorer_cache'))
    p.add_argument('--single-cache-root', type=Path, default=Path('data_v2_plinder/equiflex_single_cache'))
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--backbone-loss-weight', type=float, default=0.25)
    p.add_argument('--loss-cutoff', type=float, default=9.0)
    p.add_argument('--clash-weight', type=float, default=0.05)
    p.add_argument('--lr-schedule', choices=['cosine', 'fixed'], default='cosine')
    p.add_argument('--keep-eval-checkpoints', action='store_true')
    p.add_argument('--min-steps', type=int, default=10000)
    p.add_argument('--no-decay-adapter-residual', action='store_true', default=True)
    p.add_argument('--extract-first', action='store_true')
    p.add_argument('--backbone', type=Path, default=DEFAULT_EQUIFLEX_CHECKPOINT)
    p.add_argument('--data-root', type=Path, default=Path('data_v2_plinder'))
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--pair-hidden', type=int, default=128)
    p.add_argument('--gaussians', type=int, default=10)
    p.add_argument('--dropout', type=float, default=0.15)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--max-steps', type=int, default=32000)
    p.add_argument('--eval-every', type=int, default=2000)
    p.add_argument('--patience', type=int, default=6)
    p.add_argument('--num-workers', type=int, default=8)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=990131)
    p.add_argument('--wandb-mode', choices=['offline', 'online', 'disabled'], default='offline')
    a = p.parse_args()

    if not (0.0 <= a.backbone_loss_weight <= 1.0):
        p.error('--backbone-loss-weight must lie in [0, 1]')
    if a.out_dir.exists() and any(a.out_dir.glob('*.pt')):
        p.error('Output directory already has checkpoints; choose a fresh directory')

    if a.extract_first:
        import torch
        from equiflex.scoring.single_features import FrozenSingleExtractor, extract_cache

        extractor = FrozenSingleExtractor(a.backbone, a.device)
        for split in ('val', 'train'):
            extract_cache(extractor, a.data_root / split, a.cache_root / split, a.single_cache_root / split)
        del extractor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    origin = json.loads((a.single_cache_root / 'train/meta.json').read_text())['extractor']
    cfg = MDNScorerConfig(
        hidden=a.hidden,
        pair_hidden=a.pair_hidden,
        n_gaussians=a.gaussians,
        dropout=a.dropout,
        backbone_loss_weight=a.backbone_loss_weight,
        loss_cutoff=a.loss_cutoff,
        single_dim=origin['single_dim'],
        single_source_checkpoint=origin['checkpoint'],
        single_source_sha256=origin['checkpoint_sha256'],
        clash_weight=a.clash_weight,
    )
    spec = GraphSpec(all_cross_pairs=True, route_hetero_to_target=True)
    train(
        a.cache_root,
        a.out_dir,
        cfg,
        spec,
        single_cache_root=a.single_cache_root,
        batch_size=a.batch_size,
        lr=a.lr,
        max_steps=a.max_steps,
        eval_every=a.eval_every,
        patience=a.patience,
        num_workers=a.num_workers,
        device=a.device,
        seed=a.seed,
        no_decay_adapter_residual=a.no_decay_adapter_residual,
        lr_schedule=a.lr_schedule,
        min_steps=a.min_steps,
        keep_eval_checkpoints=a.keep_eval_checkpoints,
        wandb_mode=a.wandb_mode,
    )


if __name__ == '__main__':
    main()
