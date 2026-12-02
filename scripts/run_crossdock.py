#!/usr/bin/env python3
"""End-to-end CrossDock inference, PMF-Hybrid scoring, and PoseBusters evaluation.

Supports both raw CrossDock benchmark trees (``--crossdock-root``) and explicit
batch YAML configs (``--config``):

  1. **Prepare** (automatic; skipped if ``system_data/`` is already current):
     selects 5.0 A pockets and optional catalytic metal ions around each
     reference ligand, then computes ESM-3 and Uni-Mol embeddings once per
     system.
  2. **Inference + PMF-Hybrid scoring**:
     runs unbranched EquiFlex v10 sampling (default: 40 samples, 20 uniform
     steps, cov-A guidance scale 300.0), snatches ``q_chem`` directly from the
     Flow Matching chemistry trunk, scores all poses on GPU with ``PMF-MDN``
     (``pmf_hybrid``), computes symmetry-corrected ligand RMSD for every pose,
     and writes ``results.pt`` plus ``sample_<best>/{complex.cif,ligand.sdf}``.
  3. **PoseBusters evaluation** (``PB-valid`` + ``ligand RMSD < 2.0 A``):
     runs ``PoseBusters('redock')`` on each system's top-1 ``pmf_hybrid`` pose
     against its own sampled receptor, computes overall and per-subset metrics
     (``lig_rmsd_median``, ``lig<2A_%``, ``pb_valid_%``, ``lig_success_pb_%``,
     plus best-of-N oracle ``oracle_lig<2A_%``), and saves CSV + JSON summaries.

Single-GPU / full pipeline:
    python scripts/run_crossdock.py \\
        --crossdock-root /path/to/CrossDock \\
        --output-dir ./crossdock_output

Multi-GPU sharded inference followed by merged PoseBusters evaluation:
    CUDA_VISIBLE_DEVICES=0 python scripts/run_crossdock.py \\
        --crossdock-root /path/to/CrossDock --output-dir ./crossdock_output \\
        --num-shards 2 --shard-idx 0 --skip-eval
    CUDA_VISIBLE_DEVICES=1 python scripts/run_crossdock.py \\
        --crossdock-root /path/to/CrossDock --output-dir ./crossdock_output \\
        --num-shards 2 --shard-idx 1 --skip-eval
    python scripts/run_crossdock.py \\
        --crossdock-root /path/to/CrossDock --output-dir ./crossdock_output \\
        --eval-only --pb-workers 10
"""

from __future__ import annotations

import os

os.environ.setdefault('MPLCONFIGDIR', '/tmp/equiflex_mpl')
os.environ.setdefault('TRITON_CACHE_DIR', '/tmp/equiflex_triton_cache')
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', '/tmp/equiflex_inductor_cache')

import argparse
import csv
import functools
import gc
import hashlib
import json
import multiprocessing as mp
import queue
import sys
import tempfile
import threading
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]

import numpy as np
import pandas as pd
import torch
import yaml
from joblib import load as joblib_load
from posebusters import PoseBusters
from posebusters.modules import energy_ratio
from posebusters.modules.rmsd import check_rmsd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

from equiflex.inference.guidance import GuidanceConfig  # noqa: E402
from equiflex.inference.process import (  # noqa: E402
    _normalize_input_signature,
    load_system_data,
    parse_residues_spec,
    prepare_system,
    system_data_is_current,
)
from equiflex.inference.relaxation import (  # noqa: E402
    _build_ligand_mol_from_source_data,
    extract_protein_pdb,
    write_complex_cif,
    write_ligand_sdf,
)
from equiflex.inference.sampler import FlowMatchingSampler  # noqa: E402
from equiflex.model import FlexTrainer  # noqa: E402
from equiflex.model.config import (  # noqa: E402
    DataConfig,
    EMAConfig,
    FullConfig,
    LoggingConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
)
from equiflex.model.loss import LossConfig  # noqa: E402
from equiflex.model.models import FlexConfig  # noqa: E402
from equiflex.prep.featurize import ESM3Extractor, UniMolExtractor  # noqa: E402
from equiflex.prep.parse import (  # noqa: E402
    extract_ligand_data,
    get_pocket_residues,
    parse_structure,
)
from equiflex.scoring.calibrated_readout import (  # noqa: E402
    VALID_SCORE_VARIANTS,
    CalibratedReadoutConfig,
)
from equiflex.scoring.score import DEFAULT_PMF_MDN_CHECKPOINT, MDNPoseScorer  # noqa: E402
from equiflex.scoring.single_features import (  # noqa: E402
    DEFAULT_EQUIFLEX_CHECKPOINT,
    are_backbone_shas_equivalent,
    sha256,
)
from select_pocket import detect_pocket_ions_from_coords  # noqa: E402

torch.serialization.add_safe_globals([
    FullConfig, DataConfig, OptimizerConfig, SchedulerConfig,
    EMAConfig, LoggingConfig, TrainingConfig, LossConfig, FlexConfig,
])

PMF_COLS = (
    'system', 'sample', 'pmf_hybrid', 'pmf_pos_gated',
    'raw_gated', 'gate_only', 'physics_loss', 'error',
)
RMSD_COLS = ('system', 'sample', 'rmsd')
_TRAINING_MATCHED_FIELDS = (
    'bond_buffer', 'angle_buffer', 'vdw_buffer', 'vdw_cutoff', 'vdw_rec_rec_ratio',
)
LIG_RMSD_THRESHOLD = 2.0

_BUSTER: Optional[PoseBusters] = None


@dataclass
class CrossDockCase:
    system_id: str
    subset: str
    receptor_path: Path
    gt_ligand_path: Path
    smiles: Optional[str] = None
    chain_residues: Optional[Dict[str, Set[int]]] = None
    ions: Optional[List[str]] = None


# ---------------------------------------------------------------------------
# Case discovery
# ---------------------------------------------------------------------------

def _infer_subset(system_id: str) -> str:
    """Extract subset label from a ``__``-delimited CrossDock system ID."""
    parts = system_id.split('__')
    if len(parts) == 1:
        return 'Default'
    if parts[0] == 'Ensemble' and len(parts) >= 2:
        return f'Ensemble__{parts[1].split("_")[0]}'
    return parts[0]


def _find_receptor_file(case_dir: Path) -> Optional[Path]:
    for name in ('protein.pdb', 'receptor.pdb', 'protein.cif', 'receptor.cif'):
        p = case_dir / name
        if p.exists():
            return p
    for pattern in ('*_protein.pdb', '*_receptor.pdb', '*.pdb', '*_protein.cif', '*.cif'):
        hits = sorted(
            p for p in case_dir.glob(pattern)
            if p.is_file() and 'ligand' not in p.name.lower()
        )
        if hits:
            return hits[0]
    return None


def _find_ligand_file(case_dir: Path) -> Optional[Path]:
    for name in ('ligand.sdf', 'ligands.sdf'):
        p = case_dir / name
        if p.exists():
            return p
    for pattern in ('*_ligands.sdf', '*_ligand.sdf', '*.sdf'):
        hits = sorted(
            p for p in case_dir.glob(pattern)
            if p.is_file() and 'start_conf' not in p.name.lower()
        )
        if hits:
            return hits[0]
    return None


def discover_cases_from_root(root: Path) -> List[CrossDockCase]:
    """Recursively discover ``(receptor, ligand.sdf)`` pairs under *root*."""
    root = root.resolve()
    cases: List[CrossDockCase] = []
    seen_dirs: Set[Path] = set()

    for sdf_path in sorted(root.rglob('*.sdf')):
        if 'start_conf' in sdf_path.name.lower():
            continue
        case_dir = sdf_path.parent
        if case_dir in seen_dirs:
            continue
        # Skip generated EquiFlex pose directories if output_dir is nested inside root
        if case_dir.name.startswith('sample_') or 'system_data' in case_dir.parts:
            continue
        rec_path = _find_receptor_file(case_dir)
        lig_path = _find_ligand_file(case_dir)
        if rec_path is None or lig_path is None:
            continue
        seen_dirs.add(case_dir)
        rel = case_dir.relative_to(root)
        system_id = '__'.join(rel.parts) if rel.parts else case_dir.name
        cases.append(CrossDockCase(
            system_id=system_id,
            subset=_infer_subset(system_id),
            receptor_path=rec_path,
            gt_ligand_path=lig_path,
        ))

    cases.sort(key=lambda c: c.system_id)
    return cases


def load_cases_from_yaml(config_path: Path) -> List[CrossDockCase]:
    """Load CrossDock cases from a ``run_inference.py``-style YAML manifest."""
    raw = yaml.safe_load(config_path.read_text())
    systems_raw = raw.get('systems') or {}
    if not systems_raw:
        raise ValueError(f"{config_path}: YAML has no 'systems' section")

    cases: List[CrossDockCase] = []
    for sid, spec in sorted(systems_raw.items()):
        prot = spec.get('protein') or {}
        lig = spec.get('ligand') or {}
        rec_path = prot.get('path')
        ref_sdf = lig.get('reference_sdf') or lig.get('reference_ligand') or lig.get('reference_path')
        if rec_path is None or ref_sdf is None:
            raise ValueError(f"System {sid!r} must define both protein.path and ligand.reference_sdf")
        residues = prot.get('residues')
        cases.append(CrossDockCase(
            system_id=str(sid),
            subset=_infer_subset(str(sid)),
            receptor_path=Path(rec_path),
            gt_ligand_path=Path(ref_sdf),
            smiles=lig.get('smiles'),
            chain_residues=parse_residues_spec(residues) if residues else None,
            ions=lig.get('ions'),
        ))
    return cases


# ---------------------------------------------------------------------------
# Stage 1: Pocket selection + ESM-3 / Uni-Mol featurization
# ---------------------------------------------------------------------------

def _resolve_case_inputs(
    case: CrossDockCase,
    pocket_cutoff: float,
    detect_ions: bool,
) -> Tuple[Dict[str, Set[int]], str, List[str]]:
    """Determine ``(chain_residues, canonical_smiles, ions)`` for a case."""
    lig_data = None
    smiles = case.smiles
    if smiles is None or case.chain_residues is None or (detect_ions and case.ions is None):
        lig_data = extract_ligand_data(case.gt_ligand_path)
        if lig_data is None:
            raise RuntimeError(f"Failed to parse reference ligand: {case.gt_ligand_path}")
        if smiles is None:
            smiles = lig_data['smiles']

    chain_residues = case.chain_residues
    if chain_residues is None:
        protein_data = parse_structure(case.receptor_path)
        if not protein_data:
            raise RuntimeError(f"Failed to parse receptor: {case.receptor_path}")
        pocket_data, _ = get_pocket_residues(
            protein_data, [lig_data], pocket_cutoff=pocket_cutoff,
        )
        chain_residues = {
            str(cid): {int(r['resnum']) for r in rs}
            for cid, rs in pocket_data.items() if rs
        }
        if not chain_residues:
            raise RuntimeError(f"No pocket residues within {pocket_cutoff} A of {case.gt_ligand_path}")

    if case.ions is not None:
        ions = list(case.ions)
    elif detect_ions and lig_data is not None and lig_data.get('coords') is not None:
        ions = detect_pocket_ions_from_coords(case.receptor_path, lig_data['coords'], pocket_cutoff)
    else:
        ions = []

    return chain_residues, smiles, ions


def _system_data_dir(case: CrossDockCase, pred_root: Path, system_data_root: Optional[Path]) -> Path:
    if system_data_root is not None:
        external = system_data_root / case.system_id / 'system_data'
        if external.is_dir():
            return external
    return pred_root / case.system_id / 'system_data'


def prepare_cases(
    cases: List[CrossDockCase],
    pred_root: Path,
    system_data_root: Optional[Path],
    pocket_cutoff: float,
    detect_ions: bool,
    prep_device: str,
    force_prepare: bool,
) -> Dict[str, str]:
    """Ensure every case has a valid ``system_data/``; returns ``{system_id: error}``."""
    to_prepare: List[Tuple[CrossDockCase, Path]] = []
    for case in cases:
        sd = _system_data_dir(case, pred_root, system_data_root)
        if not force_prepare and system_data_is_current(sd) is None:
            continue
        to_prepare.append((case, pred_root / case.system_id / 'system_data'))

    if not to_prepare:
        print(f"[prepare] All {len(cases)} system(s) already featurized — reusing system_data/", flush=True)
        return {}

    print(
        f"[prepare] Featurizing {len(to_prepare)}/{len(cases)} system(s) on {prep_device} "
        f"(pocket cutoff={pocket_cutoff} A, detect_ions={detect_ions})...",
        flush=True,
    )
    esm_ext = ESM3Extractor(device=prep_device)
    unimol_ext = UniMolExtractor(
        model_size='1.1B',
        use_cuda=not str(prep_device).startswith('cpu'),
    )
    failures: Dict[str, str] = {}
    t0 = time.perf_counter()

    for idx, (case, sys_dir) in enumerate(to_prepare, 1):
        try:
            chain_residues, smiles, ions = _resolve_case_inputs(case, pocket_cutoff, detect_ions)
            expected_sig = _normalize_input_signature(
                case.receptor_path, chain_residues, smiles, ions,
            )
            if not force_prepare and system_data_is_current(sys_dir, expected_inputs=expected_sig) is None:
                continue
            prepare_system(
                receptor_path=case.receptor_path,
                chain_residues=chain_residues,
                smiles=smiles,
                system_dir=sys_dir,
                device=prep_device,
                esm_extractor=esm_ext,
                unimol_extractor=unimol_ext,
                ions=ions,
            )
        except Exception as exc:
            failures[case.system_id] = repr(exc)
            print(f"  [prepare ERR] {case.system_id}: {exc!r}", flush=True)

        if idx % 50 == 0 or idx == len(to_prepare):
            dt = time.perf_counter() - t0
            print(
                f"  [prepare] {idx}/{len(to_prepare)} ({100.0 * idx / len(to_prepare):.1f}%) "
                f"| elapsed {dt / 60:.1f}m | errs {len(failures)}",
                flush=True,
            )

    del esm_ext, unimol_ext
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return failures


# ---------------------------------------------------------------------------
# Stage 2: Unbranched CrossDock sampling + in-pass PMF-Hybrid + RMSD
# ---------------------------------------------------------------------------

def _sync_guidance(guidance_cfg: GuidanceConfig, train_config) -> None:
    if train_config is None:
        return
    loss_cfg = getattr(train_config, 'loss', train_config)
    for field in _TRAINING_MATCHED_FIELDS:
        val = getattr(loss_cfg, field, None)
        if val is not None and val != getattr(guidance_cfg, field):
            setattr(guidance_cfg, field, val if isinstance(val, (bool, str)) else float(val))


def _load_system_bundle(sd: Path):
    data = load_system_data(sd)
    pf = torch.load(sd / 'pocket_features.pt', map_location='cpu', weights_only=False)
    lf = torch.load(sd / 'ligand_features.pt', map_location='cpu', weights_only=False)
    esm = torch.load(sd / 'esm3_embeddings.pt', map_location='cpu', weights_only=False)
    uni = torch.load(sd / 'unimol_embeddings.pt', map_location='cpu', weights_only=False)
    if isinstance(uni, dict):
        uni = uni['embeddings']
    ligands_data = joblib_load(sd / 'ligands.pkl')
    return data, pf, lf, esm, uni, ligands_data


def _compute_all_pose_rmsds(
    lig_data: dict,
    lig_coords_final: torch.Tensor,
    backbone_com: torch.Tensor,
    gt_sdf: Path,
) -> List[float]:
    """Symmetry-corrected PoseBusters ligand RMSD across all B sampled poses."""
    B = int(lig_coords_final.shape[0])
    if not gt_sdf.exists():
        return [float('nan')] * B

    com_np = backbone_com.detach().cpu().numpy().astype(np.float64)
    coords_np = lig_coords_final.detach().cpu().numpy().astype(np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        copies = [m for m in Chem.SDMolSupplier(str(gt_sdf)) if m is not None]
        if not copies:
            return [float('nan')] * B
        out: List[float] = []
        for b in range(B):
            abs_coords = coords_np[b] + com_np[None, :]
            mol, _ = _build_ligand_mol_from_source_data(lig_data, abs_coords)
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                pass
            best: Optional[float] = None
            for true_mol in copies:
                try:
                    r = check_rmsd(mol_pred=mol, mol_true=true_mol)['results']['rmsd']
                except Exception:
                    continue
                if r is not None and np.isfinite(r) and (best is None or r < best):
                    best = float(r)
            out.append(float('nan') if best is None else best)
        return out


def _shard_csv_paths(out_dir: Path, num_shards: int, shard_idx: int) -> Tuple[Path, Path]:
    if num_shards > 1:
        return (
            out_dir / f'pmf_scores.shard{shard_idx}.csv',
            out_dir / f'rmsd_all.shard{shard_idx}.csv',
        )
    return out_dir / 'pmf_scores.csv', out_dir / 'rmsd_all.csv'


def run_inference_shard(
    cases: List[CrossDockCase],
    args: argparse.Namespace,
) -> None:
    pred_root = args.output_dir / 'predictions'
    pred_root.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pmf_csv, rmsd_csv = _shard_csv_paths(args.output_dir, args.num_shards, args.shard_idx)

    done: Set[str] = set()
    if (
        not args.force_inference
        and pmf_csv.exists() and pmf_csv.stat().st_size > 0
        and rmsd_csv.exists() and rmsd_csv.stat().st_size > 0
    ):
        pmf_done = set(pd.read_csv(pmf_csv, usecols=['system'])['system'].astype(str).unique())
        rmsd_done = set(pd.read_csv(rmsd_csv, usecols=['system'])['system'].astype(str).unique())
        for sid in pmf_done & rmsd_done:
            if (pred_root / sid / 'results.pt').exists():
                done.add(sid)

    todo = [c for c in cases if c.system_id not in done]
    tag = f"shard {args.shard_idx}/{args.num_shards}" if args.num_shards > 1 else "crossdock"
    print(f"[{tag}] total={len(cases)} done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        print(f"[{tag}] All systems already inferred.", flush=True)
        return

    # Stage 1: prepare any missing system_data/
    prep_failures = prepare_cases(
        cases=todo,
        pred_root=pred_root,
        system_data_root=args.system_data_root,
        pocket_cutoff=args.pocket_cutoff,
        detect_ions=not args.no_detect_ions,
        prep_device=args.prep_device,
        force_prepare=args.force_prepare,
    )
    if prep_failures:
        skip_path = args.output_dir / f'skipped.shard{args.shard_idx}.json'
        skip_path.write_text(json.dumps(prep_failures, indent=2))
        todo = [c for c in todo if c.system_id not in prep_failures]

    if args.prepare_only or not todo:
        return

    # Stage 2: load EquiFlex v10 sampler + PMF-MDN scorer
    print(f"[{tag}] Loading model {args.checkpoint} and scorer {args.scorer_checkpoint}...", flush=True)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    trainer = FlexTrainer.load_from_checkpoint(args.checkpoint, map_location='cpu')
    gcfg = GuidanceConfig(
        enabled=not args.no_guidance,
        t_start=0.0,
        scale=args.guidance_scale,
        schedule='linear_decay',
        grad_clip=10.0,
        chiral_buffer=0.5236,
    )
    _sync_guidance(gcfg, ckpt.get('hyper_parameters', {}).get('config'))
    if 'ema_state_dict' in ckpt:
        shadow = ckpt['ema_state_dict']['shadow']
        for name, param in trainer.model.named_parameters():
            if name in shadow:
                param.data = shadow[name]
    del ckpt

    sampler = FlowMatchingSampler(trainer.model, device=args.device)
    del trainer

    scorer = MDNPoseScorer(args.scorer_checkpoint, device=args.device)
    sampler_sha = sha256(Path(args.checkpoint))
    use_cached_single = are_backbone_shas_equivalent(
        sampler_sha, scorer.model.cfg.single_source_sha256,
    )
    rcfg = CalibratedReadoutConfig(
        mode='hybrid_pmf', clash_weight=10.0, physics_weight=20.0,
    )
    print(
        f"[{tag}] Ready (samples={args.num_samples}, steps={args.num_steps}, "
        f"guidance_scale={gcfg.scale if gcfg.enabled else 0.0}, "
        f"variant={args.score_variant}, reuse_q_chem={use_cached_single})",
        flush=True,
    )

    # Background I/O prefetcher
    q: queue.Queue = queue.Queue(maxsize=4)
    sentinel = object()

    def _prefetch():
        for case in todo:
            sd = _system_data_dir(case, pred_root, args.system_data_root)
            try:
                bundle = _load_system_bundle(sd)
                q.put((case, sd, bundle, None))
            except Exception as exc:
                q.put((case, sd, None, repr(exc)))
        q.put(sentinel)

    t_fetch = threading.Thread(target=_prefetch, daemon=True)
    t_fetch.start()

    pmf_new = not pmf_csv.exists() or pmf_csv.stat().st_size == 0
    rmsd_new = not rmsd_csv.exists() or rmsd_csv.stat().st_size == 0
    f_pmf = pmf_csv.open('a', newline='')
    f_rmsd = rmsd_csv.open('a', newline='')
    w_pmf = csv.writer(f_pmf)
    w_rmsd = csv.writer(f_rmsd)
    if pmf_new:
        w_pmf.writerow(PMF_COLS)
    if rmsd_new:
        w_rmsd.writerow(RMSD_COLS)

    t0 = time.perf_counter()
    n_done = 0
    n_err = 0
    pmf_buf: List[Tuple] = []
    rmsd_buf: List[Tuple] = []

    try:
        while True:
            item = q.get()
            if item is sentinel:
                break
            case, sd, bundle, load_err = item
            sid = case.system_id
            if load_err is not None or bundle is None:
                n_err += 1
                pmf_buf.append((sid, 'sample_0', '', '', '', '', '', f'load: {load_err}'))
            else:
                data, pf, lf, esm, uni, ligands_data = bundle
                try:
                    res = sampler.sample(
                        data=data,
                        num_samples=args.num_samples,
                        num_steps=args.num_steps,
                        schedule=args.schedule,
                        seed=args.seed,
                        return_trajectory=False,
                        guidance=gcfg if gcfg.enabled else None,
                        progress=False,
                        return_chemistry_single=use_cached_single,
                    )
                    cached_single = (
                        (res['rec_q_chem'], res['lig_q_chem'])
                        if use_cached_single and 'rec_q_chem' in res
                        else None
                    )
                    physics_loss = res['physics_loss']
                    sc = scorer.score(
                        pf,
                        esm,
                        lf,
                        uni,
                        res['rec_coords_final'],
                        res['lig_coords_final'],
                        cached_single=cached_single,
                        single_source_sha256=sampler_sha if cached_single is not None else None,
                        calibrated_cfg=rcfg,
                        physics_loss=physics_loss,
                    )
                    primary = np.asarray(sc[args.score_variant], dtype=np.float64)
                    best_idx = int(np.nanargmax(primary))

                    rmsds = _compute_all_pose_rmsds(
                        ligands_data[0],
                        res['lig_coords_final'],
                        res['backbone_com'],
                        case.gt_ligand_path,
                    )

                    sys_out = pred_root / sid
                    sys_out.mkdir(parents=True, exist_ok=True)
                    local_sd = sys_out / 'system_data'
                    if sd.resolve() != local_sd.resolve() and not local_sd.exists() and not local_sd.is_symlink():
                        local_sd.symlink_to(sd.resolve())

                    write_indices = range(args.num_samples) if args.save_all_poses else [best_idx]
                    for b in write_indices:
                        b_dir = sys_out / f'sample_{b}'
                        b_dir.mkdir(parents=True, exist_ok=True)
                        write_complex_cif(
                            pf,
                            lf,
                            res['rec_coords_final'][b],
                            res['lig_coords_final'][b],
                            res['backbone_com'],
                            b_dir / 'complex.cif',
                            protein_path=case.receptor_path,
                        )
                        write_ligand_sdf(
                            ligands_data[0],
                            res['lig_coords_final'][b],
                            res['backbone_com'],
                            b_dir / 'ligand.sdf',
                        )

                    save_res = {
                        'rec_coords_final': res['rec_coords_final'],
                        'lig_coords_final': res['lig_coords_final'],
                        'backbone_com': res['backbone_com'],
                        'seeds': res['seeds'],
                        'physics_loss': physics_loss,
                        'pmf_hybrid': torch.tensor(sc['pmf_hybrid'], dtype=torch.float32),
                        'ligand_rmsd': torch.tensor(rmsds, dtype=torch.float32),
                        'best_sample': best_idx,
                    }
                    torch.save(save_res, sys_out / 'results.pt')

                    for idx in range(args.num_samples):
                        pmf_buf.append((
                            sid,
                            f'sample_{idx}',
                            f"{float(sc['pmf_hybrid'][idx]):.6f}",
                            f"{float(sc['pmf_pos_gated'][idx]):.6f}",
                            f"{float(sc['raw_gated'][idx]):.6f}",
                            f"{float(sc['gate_only'][idx]):.6f}",
                            f"{float(physics_loss[idx]):.6f}",
                            '',
                        ))
                        rmsd_buf.append((sid, idx, '' if np.isnan(rmsds[idx]) else f"{rmsds[idx]:.6f}"))
                except Exception as exc:
                    n_err += 1
                    pmf_buf.append((sid, 'sample_0', '', '', '', '', '', f'run: {exc!r}'))
                    print(f"  [{tag} ERR] {sid}: {exc!r}", flush=True)

            n_done += 1
            if n_done % 25 == 0 or n_done == len(todo):
                w_pmf.writerows(pmf_buf)
                w_rmsd.writerows(rmsd_buf)
                f_pmf.flush()
                f_rmsd.flush()
                pmf_buf.clear()
                rmsd_buf.clear()
                dt = time.perf_counter() - t0
                rate = n_done / max(dt, 1e-6)
                eta_m = (len(todo) - n_done) / max(rate, 1e-6) / 60.0
                print(
                    f"  [{tag}] {n_done}/{len(todo)} ({100.0 * n_done / len(todo):.1f}%) "
                    f"| {rate:.2f} sys/s | elapsed {dt / 60:.1f}m | ETA {eta_m:.1f}m | errs {n_err}",
                    flush=True,
                )
    finally:
        f_pmf.close()
        f_rmsd.close()
        t_fetch.join(timeout=5)

    del sampler, scorer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[{tag}] Finished {n_done} system(s) ({n_err} errors) in {(time.perf_counter() - t0) / 60:.1f}m.", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: PoseBusters evaluation (PB-valid + ligand RMSD < 2.0 A)
# ---------------------------------------------------------------------------

def _configure_pb_energy_cache(cache_dir: Optional[Path]) -> None:
    """Share UFF conformer-ensemble energies across PoseBusters workers."""
    if cache_dir is None:
        return
    compute = getattr(energy_ratio.get_energies, '__wrapped__', None)
    if compute is None:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _cached_get_energies(inchi, n_confs=50, num_threads=0):
        key = hashlib.sha1(f'{inchi}|{n_confs}'.encode()).hexdigest() + '.json'
        path = cache_dir / key
        if path.exists():
            try:
                return json.loads(path.read_text())
            except Exception:
                pass
        energies = compute(inchi, n_confs, num_threads)
        tmp = path.with_suffix(f'.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(energies))
        tmp.replace(path)
        return energies

    energy_ratio.get_energies = functools.cache(_cached_get_energies)


def _init_pb_worker(energy_cache_dir: Optional[str]) -> None:
    global _BUSTER
    RDLogger.DisableLog('rdApp.*')
    if energy_cache_dir:
        _configure_pb_energy_cache(Path(energy_cache_dir))
    _BUSTER = PoseBusters('redock')
    for module in _BUSTER.config['modules']:
        if module.get('function') == 'energy_ratio':
            module.setdefault('parameters', {})['num_threads'] = 1


def _pb_one_pose(task: Tuple[str, str, str, str, str]) -> Dict:
    """Run ``PoseBusters('redock')`` for one selected pose against its sampled receptor."""
    global _BUSTER
    system_id, sample_name, pred_lig, pred_cif, gt_sdf = task
    if _BUSTER is None:
        _init_pb_worker(None)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                cond_pdb = tmp_dir / 'receptor.pdb'
                if not extract_protein_pdb(pred_cif, cond_pdb, setup_entities=True):
                    return {'system': system_id, 'sample': sample_name, 'pb_error': 'empty receptor'}
                copies = [m for m in Chem.SDMolSupplier(str(gt_sdf)) if m is not None]
                if not copies:
                    return {'system': system_id, 'sample': sample_name, 'pb_error': 'unreadable GT SDF'}

                best_row: Optional[Dict] = None
                for i, mol in enumerate(copies):
                    gt_copy = tmp_dir / f'gt_{i}.sdf'
                    w = Chem.SDWriter(str(gt_copy))
                    w.write(mol)
                    w.close()
                    df_one = _BUSTER.bust(
                        mol_pred=str(pred_lig),
                        mol_true=str(gt_copy),
                        mol_cond=str(cond_pdb),
                        full_report=True,
                    )
                    if len(df_one) == 0:
                        continue
                    row = df_one.iloc[0].to_dict()
                    if best_row is None or (
                        pd.notna(row.get('rmsd'))
                        and (pd.isna(best_row.get('rmsd')) or float(row['rmsd']) < float(best_row['rmsd']))
                    ):
                        best_row = row

                if best_row is None:
                    return {'system': system_id, 'sample': sample_name, 'pb_error': 'PoseBusters returned no rows'}
                best_row.update(system=system_id, sample=sample_name, n_gt_copies=len(copies))
                return best_row
        except Exception as exc:
            return {'system': system_id, 'sample': sample_name, 'pb_error': repr(exc)[:240]}


def _canonical_check_columns(task: Tuple[str, str, str, str, str]) -> List[str]:
    """Return PoseBusters' standard boolean check columns (excluding ``rmsd_*``)."""
    _, _, pred_lig, pred_cif, gt_sdf = task
    buster = PoseBusters('redock')
    with tempfile.TemporaryDirectory() as tmp:
        cond_pdb = Path(tmp) / 'receptor.pdb'
        extract_protein_pdb(pred_cif, cond_pdb, setup_entities=True)
        out = buster.bust(mol_pred=pred_lig, mol_true=gt_sdf, mol_cond=str(cond_pdb))
    return [c for c in out.columns if c not in ('file', 'molecule', 'position')]


def _merge_shard_tables(out_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pmf_parts = sorted(out_dir.glob('pmf_scores.shard*.csv'))
    if pmf_parts:
        pmf_df = pd.concat([pd.read_csv(p) for p in pmf_parts], ignore_index=True)
        pmf_df = pmf_df.drop_duplicates(['system', 'sample'], keep='last').sort_values(['system', 'sample'])
        pmf_df.to_csv(out_dir / 'pmf_scores.csv', index=False)
    else:
        pmf_path = out_dir / 'pmf_scores.csv'
        if not pmf_path.exists():
            raise FileNotFoundError(f"No pmf_scores.csv or pmf_scores.shard*.csv found in {out_dir}")
        pmf_df = pd.read_csv(pmf_path).drop_duplicates(['system', 'sample'], keep='last')

    rmsd_parts = sorted(out_dir.glob('rmsd_all.shard*.csv'))
    if rmsd_parts:
        rmsd_df = pd.concat([pd.read_csv(p) for p in rmsd_parts], ignore_index=True)
        rmsd_df = rmsd_df.drop_duplicates(['system', 'sample'], keep='last').sort_values(['system', 'sample'])
        rmsd_df.to_csv(out_dir / 'rmsd_all.csv', index=False)
    elif (out_dir / 'rmsd_all.csv').exists():
        rmsd_df = pd.read_csv(out_dir / 'rmsd_all.csv').drop_duplicates(['system', 'sample'], keep='last')
    else:
        rmsd_df = pd.DataFrame(columns=list(RMSD_COLS))

    return pmf_df, rmsd_df


def evaluate_crossdock(cases: List[CrossDockCase], args: argparse.Namespace) -> None:
    """Select top-1 ``pmf_hybrid`` poses, run PoseBusters, and write summary CSVs."""
    out_dir = args.output_dir
    pred_root = out_dir / 'predictions'
    pmf_df, rmsd_df = _merge_shard_tables(out_dir)

    case_by_id = {c.system_id: c for c in cases}
    systems = sorted(case_by_id.keys())

    score_col = 'pmf_hybrid' if 'pmf_hybrid' in pmf_df.columns else 'hybrid_pmf_gated'
    pool = pmf_df[pmf_df['system'].astype(str).isin(case_by_id)].copy()
    pool[score_col] = pd.to_numeric(pool[score_col], errors='coerce')
    pool = pool[np.isfinite(pool[score_col])].copy()
    pool['sample_number'] = pool['sample'].astype(str).str.removeprefix('sample_').astype(int)

    selected = (
        pool.sort_values([score_col, 'sample_number'], ascending=[False, True])
        .drop_duplicates('system')
        .set_index('system')
        .reindex(systems)
        .reset_index()
    )

    tasks: List[Tuple[str, str, str, str, str]] = []
    for row in selected.itertuples():
        if pd.isna(row.sample):
            continue
        case = case_by_id[str(row.system)]
        sample_dir = pred_root / case.system_id / str(row.sample)
        lig_sdf = sample_dir / 'ligand.sdf'
        cplx_cif = sample_dir / 'complex.cif'
        if lig_sdf.exists() and cplx_cif.exists() and case.gt_ligand_path.exists():
            tasks.append((
                case.system_id,
                str(row.sample),
                str(lig_sdf),
                str(cplx_cif),
                str(case.gt_ligand_path),
            ))

    if not tasks:
        raise RuntimeError(f"No PoseBusters tasks found under {pred_root}")

    check_columns = _canonical_check_columns(tasks[0])
    validity_checks = [c for c in check_columns if not c.startswith('rmsd_')]
    energy_cache = out_dir / '.pb_energy_cache'

    print(
        f"[eval] Running PoseBusters ('redock', {len(validity_checks)} validity checks + RMSD < {LIG_RMSD_THRESHOLD} A) "
        f"on {len(tasks)} selected pose(s) with {args.pb_workers} worker(s)...",
        flush=True,
    )
    rows: List[Dict] = []
    t0 = time.perf_counter()
    workers = max(1, int(args.pb_workers))
    if workers == 1:
        _init_pb_worker(str(energy_cache))
        for i, task in enumerate(tasks, 1):
            rows.append(_pb_one_pose(task))
            if i % 100 == 0 or i == len(tasks):
                print(f"  [eval] {i}/{len(tasks)} ({100.0 * i / len(tasks):.1f}%)", flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context('spawn'),
            initializer=_init_pb_worker,
            initargs=(str(energy_cache),),
        ) as ex:
            futs = {ex.submit(_pb_one_pose, t): t for t in tasks}
            done_cnt = 0
            for fut in as_completed(futs):
                rows.append(fut.result())
                done_cnt += 1
                if done_cnt % 200 == 0 or done_cnt == len(tasks):
                    dt = time.perf_counter() - t0
                    rate = done_cnt / max(dt, 1e-6)
                    eta = (len(tasks) - done_cnt) / max(rate, 1e-6)
                    print(
                        f"  [eval] {done_cnt}/{len(tasks)} ({100.0 * done_cnt / len(tasks):.1f}%) "
                        f"| {rate:.1f} pose/s | ETA {eta:.0f}s",
                        flush=True,
                    )

    pb_df = pd.DataFrame(rows)
    frame = selected.merge(pb_df, on=['system', 'sample'], how='left', validate='one_to_one')
    frame['subset'] = [case_by_id[str(s)].subset for s in frame['system']]
    frame['pb_valid'] = frame.reindex(columns=validity_checks).fillna(False).astype(bool).all(axis=1)
    frame['rmsd'] = pd.to_numeric(frame.get('rmsd'), errors='coerce')
    frame['lig_success'] = frame['rmsd'] < LIG_RMSD_THRESHOLD
    frame['lig_success_pb'] = frame['lig_success'] & frame['pb_valid']

    # Attach best-of-N oracle ligand RMSD from rmsd_all.csv when available
    if not rmsd_df.empty and 'rmsd' in rmsd_df.columns:
        rmsd_num = rmsd_df.copy()
        rmsd_num['rmsd'] = pd.to_numeric(rmsd_num['rmsd'], errors='coerce')
        oracle = rmsd_num.groupby('system')['rmsd'].min().rename('oracle_rmsd').reset_index()
        frame = frame.merge(oracle, on='system', how='left')
        frame['oracle_lig_success'] = frame['oracle_rmsd'] < LIG_RMSD_THRESHOLD
    else:
        frame['oracle_rmsd'] = np.nan
        frame['oracle_lig_success'] = False

    frame.to_csv(out_dir / 'selected_poses.csv', index=False)

    pb_err_col = frame['pb_error'] if 'pb_error' in frame.columns else pd.Series([np.nan] * len(frame))
    summary = {
        'selector': args.score_variant,
        'systems': len(frame),
        'scored_systems': int(frame[score_col].notna().sum()),
        'pb_evaluated': len(rows),
        'pb_errors': int(pb_err_col.notna().sum()),
        'missing_lig_rmsd': int(frame['rmsd'].isna().sum()),
        'lig_rmsd_median': round(float(frame['rmsd'].median()), 4),
        'lig_success_count': int(frame['lig_success'].sum()),
        'lig_success_pct': round(100.0 * float(frame['lig_success'].mean()), 2),
        'pb_valid_count': int(frame['pb_valid'].sum()),
        'pb_valid_pct': round(100.0 * float(frame['pb_valid'].mean()), 2),
        'lig_success_pb_count': int(frame['lig_success_pb'].sum()),
        'lig_success_pb_pct': round(100.0 * float(frame['lig_success_pb'].mean()), 2),
        'oracle_lig_success_pct': round(100.0 * float(frame['oracle_lig_success'].mean()), 2),
    }
    pd.DataFrame([summary]).to_csv(out_dir / 'summary.csv', index=False)

    subset_names = sorted(frame['subset'].unique().tolist())
    sub_rows = []
    for sname in [*subset_names, 'All']:
        sub = frame if sname == 'All' else frame[frame['subset'] == sname]
        if len(sub) == 0:
            continue
        sub_rows.append({
            'subset': sname,
            'systems': len(sub),
            'scored': int(sub[score_col].notna().sum()),
            'lig_rmsd_median': round(float(sub['rmsd'].median()), 3),
            'lig<2A_%': round(100.0 * float(sub['lig_success'].mean()), 2),
            'pb_valid_%': round(100.0 * float(sub['pb_valid'].mean()), 2),
            'lig_success_pb_%': round(100.0 * float(sub['lig_success_pb'].mean()), 2),
            'oracle_lig<2A_%': round(100.0 * float(sub['oracle_lig_success'].mean()), 2),
        })
    by_sub_df = pd.DataFrame(sub_rows)
    by_sub_df.to_csv(out_dir / 'by_subset.csv', index=False)

    meta = {
        'posebusters_version': pkg_version('posebusters'),
        'selector': f'maximum {args.score_variant} per system (ties by lowest sample index)',
        'rmsd_threshold_A': LIG_RMSD_THRESHOLD,
        'validity_checks': validity_checks,
        'validity_excludes': [c for c in check_columns if c.startswith('rmsd_')],
        'receptor_frame': 'each selected pose is busted against its own sampled flexible receptor (complex.cif)',
        'denominator': 'all benchmark cases in scope; missing scores or PoseBusters errors count as failures',
        'summary': summary,
    }
    (out_dir / 'eval_metadata.json').write_text(json.dumps(meta, indent=2))

    print('\n=== CrossDock Evaluation (Top-1 pmf_hybrid | PB-valid & RMSD < 2.0 A) ===', flush=True)
    print(by_sub_df.to_string(index=False), flush=True)
    print(f'\nOutputs written to: {out_dir}', flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument(
        '--crossdock-root', type=Path, default=None,
        help='Root directory of the CrossDock benchmark (<subset>/<case>/{protein.pdb,ligand.sdf})',
    )
    src.add_argument(
        '--config', type=Path, default=None,
        help='Explicit batch YAML manifest (run_inference.py format with reference_sdf per system)',
    )
    ap.add_argument('--output-dir', type=Path, required=True,
                    help='Output directory for predictions, scores, and PoseBusters evaluation CSVs')
    ap.add_argument('--system-data-root', type=Path, default=None,
                    help='Optional directory containing precomputed <system_id>/system_data/ to reuse')
    ap.add_argument('--subset', action='append', default=None,
                    help='Filter to specific subset(s) (repeatable, e.g. --subset ApoRef --subset GPCR_AF2)')
    ap.add_argument('--limit', type=int, default=None,
                    help='Process only the first N systems (for quick smoke tests)')

    # Model & sampling
    ap.add_argument('--checkpoint', type=Path, default=DEFAULT_EQUIFLEX_CHECKPOINT,
                    help='EquiFlex model checkpoint (default: weights/weights.ckpt)')
    ap.add_argument('--scorer-checkpoint', type=Path, default=DEFAULT_PMF_MDN_CHECKPOINT,
                    help='PMF-MDN scorer checkpoint (default: weights/pmf_mdn.pt)')
    ap.add_argument('--score-variant', type=str, default='pmf_hybrid',
                    choices=VALID_SCORE_VARIANTS,
                    help='PMF-MDN readout variant used for top-1 pose selection (default: pmf_hybrid)')
    ap.add_argument('--num-samples', type=int, default=40,
                    help='Unbranched pose samples per system (default: 40)')
    ap.add_argument('--num-steps', type=int, default=20,
                    help='Euler integration steps (default: 20)')
    ap.add_argument('--schedule', choices=['uniform', 'log'], default='uniform')
    ap.add_argument('--guidance-scale', type=float, default=300.0,
                    help='cov-A Tweedie physics guidance scale (default: 300.0 for CrossDock)')
    ap.add_argument('--no-guidance', action='store_true',
                    help='Disable Tweedie physics guidance')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--prep-device', type=str, default=None,
                    help='Device for ESM-3 / Uni-Mol featurization (defaults to --device)')

    # Pocket prep & I/O
    ap.add_argument('--pocket-cutoff', type=float, default=5.0,
                    help='Pocket heavy-atom cutoff in Angstroms (default: 5.0)')
    ap.add_argument('--no-detect-ions', action='store_true',
                    help='Disable automatic detection of standalone pocket metal ions')
    ap.add_argument('--force-prepare', action='store_true',
                    help='Re-featurize systems even if system_data/ is present')
    ap.add_argument('--force-inference', action='store_true',
                    help='Re-run sampling even if results.pt and CSV rows already exist')
    ap.add_argument('--save-all-poses', action='store_true',
                    help='Write complex.cif + ligand.sdf for every sample instead of top-1 only')

    # Sharding & stage control
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--shard-idx', type=int, default=0)
    ap.add_argument('--prepare-only', action='store_true',
                    help='Run pocket featurization only and exit')
    ap.add_argument('--skip-eval', action='store_true',
                    help='Skip PoseBusters evaluation after inference (recommended for multi-shard runs)')
    ap.add_argument('--eval-only', action='store_true',
                    help='Merge shard CSVs (if present) and run PoseBusters evaluation only')
    ap.add_argument('--pb-workers', type=int, default=8,
                    help='Parallel worker processes for PoseBusters evaluation (default: 8)')
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    if args.prep_device is None:
        args.prep_device = args.device
    if args.shard_idx < 0 or args.shard_idx >= args.num_shards:
        ap.error(f'--shard-idx must satisfy 0 <= shard_idx < num_shards ({args.num_shards})')

    cases = (
        discover_cases_from_root(args.crossdock_root)
        if args.crossdock_root is not None
        else load_cases_from_yaml(args.config)
    )
    if args.subset:
        wanted = set(args.subset)
        cases = [c for c in cases if c.subset in wanted]
    if not cases:
        raise SystemExit('No CrossDock cases discovered matching the specified inputs/filters.')

    if args.eval_only:
        if args.limit is not None:
            cases = cases[: args.limit]
        evaluate_crossdock(cases, args)
        return

    shard_cases = cases[args.shard_idx :: args.num_shards]
    if args.limit is not None:
        shard_cases = shard_cases[: args.limit]

    run_inference_shard(shard_cases, args)

    if not args.prepare_only and not args.skip_eval:
        if args.num_shards > 1:
            print(
                '[eval] Skipping automatic evaluation for multi-shard run; '
                're-run with --eval-only after all shards finish.',
                flush=True,
            )
        else:
            evaluate_crossdock(shard_cases, args)


if __name__ == '__main__':
    main()
