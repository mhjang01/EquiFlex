"""Training and validation loop for single-checkpoint ``PMF-MDN``."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from equiflex.scoring.data import GraphSpec, ScorerDataset, collate_scorer
from equiflex.scoring.model import MDNScorer, MDNScorerConfig
from equiflex.scoring.single_features import are_backbone_shas_equivalent


def _save_checkpoint(checkpoint: dict, path: Path) -> None:
    tmp = path.with_suffix('.tmp.pt')
    try:
        torch.save(checkpoint, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _to(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model: MDNScorer, loader: DataLoader, device) -> dict:
    model.eval()
    acc = {
        'nll': [], 'bg_nll': [], 'clash': [], 'n': [],
        'contact': [], 'n_contact': [],
        'weighted_nll_sum': [], 'weighted_bg_nll_sum': [], 'weight_sum': [],
        'loss': [], 'systems': [],
        'rec_std': [], 'lig_std': [], 'pi_std': [], 'mu_std': [], 'sigma_std': [],
    }
    for batch in loader:
        batch = _to(batch, device)
        out = model(batch)
        acc['nll'].append(float(out['nll']) * out['n_pairs'])
        acc['bg_nll'].append(float(out['bg_nll']) * out['n_pairs'])
        acc['clash'].append(float(out['clash']) * out['n_pairs'])
        acc['n'].append(out['n_pairs'])
        acc['weighted_nll_sum'].append(float(out['weighted_nll']) * out['nll_weight_sum'])
        acc['weighted_bg_nll_sum'].append(float(out['weighted_bg_nll']) * out['nll_weight_sum'])
        acc['weight_sum'].append(out['nll_weight_sum'])
        acc['loss'].append(float(out['loss']) * batch['n_systems'])
        acc['systems'].append(batch['n_systems'])

        mix = model.mixture(batch)
        acc['rec_std'].append(float(mix['h_rec'].std(0, unbiased=False).mean()))
        acc['lig_std'].append(float(mix['h_lig'].std(0, unbiased=False).mean()))
        acc['pi_std'].append(float(mix['pi'].std(0, unbiased=False).mean()))
        acc['mu_std'].append(float(mix['mu'].std(0, unbiased=False).mean()))
        acc['sigma_std'].append(float(mix['sigma'].std(0, unbiased=False).mean()))

        d = batch['pair_dist']
        lp = model._log_prob(d, mix['pi'], mix['mu'], mix['sigma'])
        cm = d <= 3.5
        if cm.any():
            acc['contact'].append(float(-lp[cm].sum()))
            acc['n_contact'].append(int(cm.sum()))

    model.train()
    n = max(sum(acc['n']), 1)
    nc = max(sum(acc['n_contact']), 1)
    w_sum = max(sum(acc['weight_sum']), 1e-12)
    return {
        'nll': sum(acc['nll']) / n,
        'bg_nll': sum(acc['bg_nll']) / n,
        'weighted_nll': sum(acc['weighted_nll_sum']) / w_sum,
        'weighted_bg_nll': sum(acc['weighted_bg_nll_sum']) / w_sum,
        'clash': sum(acc['clash']) / n,
        'contact_nll': sum(acc['contact']) / nc,
        'loss': sum(acc['loss']) / max(sum(acc['systems']), 1),
        'rec_embedding_std': float(np.mean(acc['rec_std'])) if acc['rec_std'] else float('nan'),
        'lig_embedding_std': float(np.mean(acc['lig_std'])) if acc['lig_std'] else float('nan'),
        'pi_pair_std': float(np.mean(acc['pi_std'])) if acc['pi_std'] else float('nan'),
        'mu_pair_std': float(np.mean(acc['mu_std'])) if acc['mu_std'] else float('nan'),
        'sigma_pair_std': float(np.mean(acc['sigma_std'])) if acc['sigma_std'] else float('nan'),
    }


def train(
    cache_root: Path,
    out_dir: Path,
    cfg: MDNScorerConfig | None = None,
    spec: GraphSpec | None = None,
    single_cache_root: Path | None = None,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    max_steps: int = 32000,
    warmup: int = 500,
    eval_every: int | None = 2000,
    patience: int = 6,
    num_workers: int = 8,
    device: str = 'cuda',
    seed: int = 990131,
    wandb_project: str | None = 'equiflex-scorer',
    wandb_run_name: str | None = None,
    wandb_mode: str = 'offline',
    no_decay_adapter_residual: bool = True,
    lr_schedule: str = 'cosine',
    min_steps: int = 10000,
    keep_eval_checkpoints: bool = False,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    cache_root, out_dir = Path(cache_root), Path(out_dir)
    if single_cache_root is None:
        raise ValueError('PMF-MDN training requires single_cache_root')
    single_root = Path(single_cache_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = cfg or MDNScorerConfig()
    spec = spec or GraphSpec()

    train_ds = ScorerDataset(cache_root / 'train', spec, single_cache_dir=single_root / 'train')
    val_ds = ScorerDataset(cache_root / 'val', spec, single_cache_dir=single_root / 'val')
    for ds in (train_ds, val_ds):
        origin = ds.single_cache.meta['extractor']
        if origin['single_dim'] != cfg.single_dim or not are_backbone_shas_equivalent(
            origin['checkpoint_sha256'], cfg.single_source_sha256
        ):
            raise ValueError('Frozen-feature cache differs from configured backbone')
    print(f'train {len(train_ds)} | val {len(val_ds)}', flush=True)

    train_dl = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_scorer,
        num_workers=num_workers, pin_memory=str(device).startswith('cuda'), drop_last=False,
        persistent_workers=num_workers > 0, generator=torch.Generator().manual_seed(seed),
    )
    val_dl = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_scorer,
        num_workers=min(4, num_workers), pin_memory=str(device).startswith('cuda'),
    )
    eval_every = eval_every or len(train_dl)

    model = MDNScorer(cfg).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f'params {n_param / 1e6:.2f} M', flush=True)

    if no_decay_adapter_residual:
        gated = [p for n, p in model.named_parameters() if 'adapter' in n and ('.residual.' in n or n.endswith('.scale'))]
        gated_ids = {id(p) for p in gated}
        groups = [
            {'params': [p for p in model.parameters() if id(p) not in gated_ids]},
            {'params': gated, 'weight_decay': 0.0},
        ]
    else:
        groups = model.parameters()
    opt = torch.optim.Adam(groups, lr=lr, weight_decay=weight_decay)
    sched = (
        torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / warmup, 1.0) * (0.5 * (1 + np.cos(np.pi * min(s / max_steps, 1.0))))
        )
        if lr_schedule == 'cosine'
        else None
    )

    run_config = {
        'model': asdict(cfg),
        'graph': asdict(spec),
        'batch_size': batch_size,
        'lr': lr,
        'max_steps': max_steps,
        'n_param': n_param,
        'n_train': len(train_ds),
        'n_val': len(val_ds),
        'weight_decay': weight_decay,
        'seed': seed,
        'data_loader_seed': seed,
        'optimizer': 'Adam',
        'schedule': 'warmup_cosine' if lr_schedule == 'cosine' else 'fixed',
        'warmup': warmup,
        'eval_every': eval_every,
        'patience': patience,
        'min_steps': min_steps,
        'selection_metric': 'loss',
        'single_cache_root': str(single_root.resolve()),
        'frozen_backbone': train_ds.single_cache.meta['extractor'],
    }
    (out_dir / 'config.json').write_text(json.dumps(run_config, indent=2))

    wb = None
    if wandb_project and wandb_mode != 'disabled':
        import wandb
        wb = wandb.init(
            project=wandb_project, name=wandb_run_name or out_dir.name,
            config=run_config, dir=str(out_dir), mode=wandb_mode,
        )
    log = (out_dir / 'log.csv').open('w')
    log.write(
        'step,loss,nll,bg_nll,clash,lr,val_nll,val_bg_nll,val_weighted_nll,val_clash,'
        'val_contact_nll,val_loss,val_rec_embedding_std,val_lig_embedding_std,'
        'val_pi_pair_std,val_mu_pair_std,val_sigma_pair_std\n'
    )

    best, bad, step, t0 = float('inf'), 0, 0, time.time()
    run = dict.fromkeys(('loss', 'nll', 'bg_nll', 'clash', 'k'), 0.0)
    stop = False
    while not stop:
        for batch in train_dl:
            batch = _to(batch, device)
            out = model(batch)
            if not torch.isfinite(out['loss']):
                raise RuntimeError(f'Nonfinite loss at step {step + 1}')
            opt.zero_grad(set_to_none=True)
            out['loss'].backward()
            opt.step()
            if sched is not None:
                sched.step()
            step += 1
            for k in ('loss', 'nll', 'bg_nll', 'clash'):
                run[k] += float(out[k].detach())
            run['k'] += 1

            if step % 200 == 0:
                k = run['k']
                print(
                    f"step {step} loss {run['loss']/k:.4f} nll {run['nll']/k:.4f} "
                    f"bg_nll {run['bg_nll']/k:.4f} clash {run['clash']/k:.4f} "
                    f"lr {opt.param_groups[0]['lr']:.2e} {(time.time()-t0)/step:.3f} s/step",
                    flush=True,
                )

            if step % eval_every == 0 or step >= max_steps:
                ev = evaluate(model, val_dl, device)
                k = max(run['k'], 1.0)
                log.write(
                    f"{step},{run['loss']/k:.5f},{run['nll']/k:.5f},{run['bg_nll']/k:.5f},{run['clash']/k:.5f},"
                    f"{opt.param_groups[0]['lr']:.3e},{ev['nll']:.5f},{ev['bg_nll']:.5f},{ev['weighted_nll']:.5f},"
                    f"{ev['clash']:.5f},{ev['contact_nll']:.5f},{ev['loss']:.5f},"
                    f"{ev['rec_embedding_std']:.6g},{ev['lig_embedding_std']:.6g},"
                    f"{ev['pi_pair_std']:.6g},{ev['mu_pair_std']:.6g},{ev['sigma_pair_std']:.6g}\n"
                )
                log.flush()
                print(
                    f"  [val] step {step} loss {ev['loss']:.4f} nll {ev['nll']:.4f} "
                    f"bg_nll {ev['bg_nll']:.4f} weighted_nll {ev['weighted_nll']:.4f} "
                    f"contact_nll {ev['contact_nll']:.4f} clash {ev['clash']:.4f}",
                    flush=True,
                )
                if wb is not None:
                    wb.log({f'val/{m}': value for m, value in ev.items()}, step=step)
                run = dict.fromkeys(run, 0.0)

                ckpt = {
                    'model_state_dict': model.state_dict(),
                    'config': asdict(cfg),
                    'graph': asdict(spec),
                    'step': step,
                    'val': ev,
                }
                _save_checkpoint(ckpt, out_dir / 'last.pt')
                if keep_eval_checkpoints:
                    (out_dir / 'evals').mkdir(exist_ok=True)
                    _save_checkpoint(ckpt, out_dir / 'evals' / f'step{step}.pt')
                if ev['rec_embedding_std'] < 1e-6 or ev['lig_embedding_std'] < 1e-6:
                    raise RuntimeError('Encoder conditioning collapsed; last checkpoint saved')
                if max(ev['pi_pair_std'], ev['mu_pair_std'], ev['sigma_pair_std']) < 1e-7:
                    raise RuntimeError('MDN conditioning collapsed; last checkpoint saved')

                if ev['loss'] < best:
                    best, bad = ev['loss'], 0
                    _save_checkpoint(ckpt, out_dir / 'best.pt')
                elif step >= min_steps:
                    bad += 1
                    if bad >= patience:
                        print(f'early stop at {step} (best val_loss {best:.4f})', flush=True)
                        stop = True
                if step >= max_steps:
                    stop = True
            if stop:
                break
    log.close()
    if wb is not None:
        wb.finish()
    print(f'done; best validation loss {best:.4f}', flush=True)
