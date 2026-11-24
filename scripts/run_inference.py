"""End-to-end EquiFlex (v10) inference: receptor structure + pocket residues + SMILES.

``equiflex.prep.parse.parse_structure`` loads ``.pdb`` / ``.ent`` or ``.cif`` / ``.mmcif``.

Residue numbers in ``--residues`` / YAML must match parsed ``residue['resnum']``:
  * **mmCIF:** ``label_seq_id`` (integer).
  * **PDB:** 1-based index among the chain's standard amino-acid residues in file
    order (use ``scripts/select_pocket.py`` rather than counting by hand).

Supports single-system CLI mode and batch mode via a YAML config file.
By default, sampled poses are scored and ranked with the in-house Reference-Calibrated
MDN scorer (**PMF-Hybrid**, ``weights/pmf_mdn.pt``), reusing the frozen chemistry
single representations (``q_chem``) computed once during Flow Matching sampling.

Single system:
    python scripts/run_inference.py \\
        --checkpoint weights/weights.ckpt \\
        --receptor protein.pdb \\
        --residues A:42 A:43 A:44 B:10 B:11 \\
        --smiles "CC(=O)Nc1ccc(O)cc1" \\
        --guidance \\
        --output-dir ./output

Batch (YAML):
    python scripts/run_inference.py --config data/5SAK_ZRY/inference.yaml
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import multiprocessing
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

import numpy as np
import torch
import yaml
from joblib import load
from rdkit import Chem

from equiflex.inference.guidance import GuidanceConfig
from equiflex.inference.process import (
    _normalize_input_signature,
    assemble_system_data,
    build_ion_ligand,
    build_ligand_from_smiles,
    load_system_data,
    parse_residues_spec,
    prepare_system,
    select_pocket_by_residues,
    system_data_is_current,
)
from equiflex.inference.relaxation import (
    compute_ligand_rmsd_from_coords,
    write_complex_cif,
    write_complex_trajectory_cif,
    write_ligand_sdf,
    write_protein_pdb,
)
from equiflex.inference.sampler import FlowMatchingSampler, SDEConfig
from equiflex.model import FlexTrainer
from equiflex.model.config import (
    DataConfig,
    EMAConfig,
    FullConfig,
    LoggingConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
)
from equiflex.model.loss import LossConfig
from equiflex.model.models import FlexConfig
from equiflex.prep.featurize import ESM3Extractor, UniMolExtractor
from equiflex.prep.validation import validate_cached_unimol
from equiflex.scoring.calibrated_readout import (
    VALID_SCORE_VARIANTS,
    CalibratedReadoutConfig,
)
from equiflex.scoring.score import DEFAULT_PMF_MDN_CHECKPOINT, MDNPoseScorer
from equiflex.scoring.single_features import are_backbone_shas_equivalent, sha256

# Backwards-compatible alias
_parse_residues_spec = parse_residues_spec

_TRAINING_MATCHED_FIELDS = (
    'bond_buffer', 'angle_buffer', 'vdw_buffer', 'vdw_cutoff', 'vdw_rec_rec_ratio',
)
_VALID_SCHEDULES = ('uniform', 'log')

torch.serialization.add_safe_globals([
    FullConfig, DataConfig, OptimizerConfig, SchedulerConfig,
    EMAConfig, LoggingConfig, TrainingConfig, LossConfig, FlexConfig,
])

logger = logging.getLogger(__name__)


def _build_guidance_config(spec) -> Tuple[Optional[GuidanceConfig], Set[str]]:
    """Build a GuidanceConfig from a dict (YAML/CLI) or None."""
    if not spec:
        return None, set()
    if not spec.get('enabled', True):
        return None, set()
    fields = {
        'enabled', 't_start', 'scale', 'schedule', 'grad_clip',
        'bond_coef', 'angle_coef', 'vdw_coef', 'vdw_rec_rec_ratio',
        'torsion_coef', 'chiral_coef', 'chiral_buffer',
        'bond_buffer', 'angle_buffer', 'vdw_buffer', 'vdw_cutoff',
    }
    kwargs = {k: v for k, v in spec.items() if k in fields and v is not None}
    kwargs.setdefault('enabled', True)
    return GuidanceConfig(**kwargs), set(kwargs)


def _sync_guidance_to_checkpoint(
    guidance_cfg: Optional[GuidanceConfig],
    explicit: Set[str],
    train_config,
) -> None:
    """Align guidance buffers/cutoffs with the checkpoint's training values."""
    if guidance_cfg is None or train_config is None:
        return
    loss_cfg = getattr(train_config, 'loss', train_config)
    synced = {}
    for field in _TRAINING_MATCHED_FIELDS:
        if field in explicit:
            continue
        value = getattr(loss_cfg, field, None)
        if value is None or value == getattr(guidance_cfg, field):
            continue
        value = value if isinstance(value, (bool, str)) else float(value)
        setattr(guidance_cfg, field, value)
        synced[field] = value
    if synced:
        pairs = '  '.join(f'{k}={v}' for k, v in synced.items())
        print(f"  guidance   : synced from checkpoint -> {pairs}")


def _build_sde_config(spec) -> Optional[SDEConfig]:
    """Build an SDEConfig from a dict (YAML) or None."""
    if not spec:
        return None
    if not spec.get('enabled', True):
        return None
    fields = {'enabled', 'sigma', 'eps_w', 'w_cutoff', 'mode', 'score_drift'}
    kwargs = {k: v for k, v in spec.items() if k in fields and v is not None}
    kwargs.setdefault('enabled', True)
    return SDEConfig(**kwargs)


def _build_scoring_config(
    spec: Optional[Dict],
    default_checkpoint: str = str(DEFAULT_PMF_MDN_CHECKPOINT),
    default_variant: str = 'pmf_hybrid',
    enabled_override: Optional[bool] = None,
    enable_genscore: bool = False,
) -> Dict:
    """Normalise scoring settings (PMF-Hybrid enabled by default)."""
    raw = dict(spec or {})
    enabled = bool(raw.get('enabled', True))
    if enabled_override is not None:
        enabled = enabled_override

    variant = str(raw.get('variant', default_variant))
    if variant not in VALID_SCORE_VARIANTS:
        raise ValueError(
            f"scoring.variant must be one of {VALID_SCORE_VARIANTS}, got {variant!r}"
        )
    readout = CalibratedReadoutConfig.from_mapping(dict(raw.get('readout') or {}))

    gs_raw = dict(raw.get('genscore') or {})
    gs_enabled = bool(gs_raw.get('enabled', enable_genscore))
    gs_cfg = {
        'enabled': gs_enabled,
        'model': str(gs_raw.get('model', 'GT_0.0_1')),
        'cutoff': float(gs_raw.get('cutoff', 10.0)),
    }

    return {
        'enabled': enabled,
        'checkpoint': str(raw.get('checkpoint', default_checkpoint)),
        'variant': variant,
        'readout': readout,
        'genscore': gs_cfg,
    }


def find_reference_ligand_path(
    receptor_path: Optional[Path],
    system_id: Optional[str] = None,
    explicit_path: Optional[Path] = None,
) -> Optional[Path]:
    """Find a GT/reference ligand SDF for optional coordinate-topology RMSD."""
    if explicit_path is not None:
        explicit_path = Path(explicit_path)
        return explicit_path if explicit_path.exists() else None

    if receptor_path is None:
        return None

    receptor_path = Path(receptor_path)
    parent = receptor_path.parent
    stems = []
    if system_id:
        stems.append(system_id)
    stem = receptor_path.stem
    stems.extend([stem, stem.removesuffix('_protein')])

    for st in dict.fromkeys(x for x in stems if x):
        for candidate in (parent / f'{st}_ligand.sdf', parent / f'{st}_ligands.sdf'):
            if candidate.exists() and 'start_conf' not in candidate.name:
                return candidate
    return None


def _write_trajectory_worker(task):
    """Process-pool worker for one sample trajectory."""
    (sample, pocket_feats, ligand_feats, rec_trajectory, lig_trajectory,
     backbone_com, output_path, protein_path, stride) = task
    meta = write_complex_trajectory_cif(
        pocket_feats, ligand_feats, rec_trajectory, lig_trajectory,
        backbone_com, output_path, protein_path=protein_path, stride=stride,
    )
    return sample, {
        'path': str(meta['path']),
        'format': str(meta['format']),
        'n_frames': int(meta['n_frames']),
        'chimerax': str(meta['chimerax_hint']),
    }


def _write_sample_score_summary(
    output_dir: Path,
    sample_stats: List[Dict],
    score_variant: str,
    primary_scores: List[Optional[float]],
    physics_vals: List[Optional[float]],
    genscores: Optional[List[Optional[float]]] = None,
    notes: Optional[List[str]] = None,
) -> Path:
    """Write per-sample PMF-Hybrid, physics loss, and optional GenScore to ``summary.md``."""
    notes = list(notes or [])
    valid_primary = [
        (int(stat['sample']), float(primary_scores[int(stat['sample'])]))
        for stat in sample_stats
        if primary_scores[int(stat['sample'])] is not None
        and np.isfinite(primary_scores[int(stat['sample'])])
    ]
    best_sample, best_val = (
        max(valid_primary, key=lambda x: x[1]) if valid_primary else (None, None)
    )

    def fmt(value):
        return 'N/A' if value is None or not np.isfinite(value) else f'{value:.6f}'

    has_gs = genscores is not None and any(v is not None for v in genscores)
    has_rmsd = any(stat.get('ligand_rmsd') is not None for stat in sample_stats)

    lines = ['# Inference score summary', '']
    if best_sample is not None:
        lines.extend([
            f'Best pose (`{score_variant}`): `sample_{best_sample}` (`{best_val:.6f}`)',
            '',
        ])

    headers = ['Sample', score_variant, 'Physics loss']
    if has_gs:
        headers.append('GenScore')
    if has_rmsd:
        headers.append('Ligand RMSD (A)')

    lines.append('| ' + ' | '.join(headers) + ' |')
    lines.append('|' + '|'.join(['---:'] * len(headers)) + '|')

    for stat in sample_stats:
        b = int(stat['sample'])
        row_cells = [
            f'sample_{b}',
            fmt(primary_scores[b]),
            fmt(physics_vals[b]),
        ]
        if has_gs:
            row_cells.append(fmt(genscores[b]))
        if has_rmsd:
            rmsd_val = stat.get('ligand_rmsd')
            row_cells.append('N/A' if rmsd_val is None else f'{float(rmsd_val):.4f}')
        lines.append('| ' + ' | '.join(row_cells) + ' |')

    if notes:
        lines.extend(['', '## Notes', '', *notes])

    summary_path = output_dir / 'summary.md'
    summary_path.write_text('\n'.join(lines) + '\n')
    return summary_path


def run_single_system(
    system_dir: Path,
    output_dir: Path,
    sampler: FlowMatchingSampler,
    num_samples: int,
    num_steps: int,
    schedule: str,
    seed: int,
    scoring_cfg: Dict,
    score_summary: bool = True,
    return_trajectory: bool = False,
    trajectory_stride: int = 1,
    trajectory_workers: int = 0,
    protein_path: Optional[Path] = None,
    reference_ligand_path: Optional[Path] = None,
    guidance: Optional[GuidanceConfig] = None,
    sde: Optional[SDEConfig] = None,
    mdn_scorer: Optional[MDNPoseScorer] = None,
    mdn_single_source_sha256: Optional[str] = None,
    mdn_init_error: Optional[str] = None,
    gs_scorer=None,
    gs_init_error: Optional[str] = None,
) -> Dict:
    """Sample, score with PMF-Hybrid (reusing FM ``q_chem``), and write outputs."""
    pocket_feats = torch.load(system_dir / 'pocket_features.pt', weights_only=False)
    ligand_feats = torch.load(system_dir / 'ligand_features.pt', weights_only=False)
    esm_emb = torch.load(system_dir / 'esm3_embeddings.pt', weights_only=False)
    unimol_emb = torch.load(system_dir / 'unimol_embeddings.pt', weights_only=False)
    validate_cached_unimol(system_dir, ligand_feats, unimol_emb)

    data = assemble_system_data(
        ligand_feats=ligand_feats,
        pocket_feats=pocket_feats,
        esm_emb=esm_emb,
        unimol_emb=unimol_emb,
    )
    n_rec = int(data['_n_rec'])
    n_lig = int(data['_n_lig'])
    print(f"  rec={n_rec} atoms, lig={n_lig} atoms")

    snatch_q_chem = mdn_scorer is not None and mdn_single_source_sha256 is not None
    t0 = time.perf_counter()
    results = sampler.sample(
        data=data,
        num_samples=num_samples,
        num_steps=num_steps,
        schedule=schedule,
        seed=seed,
        return_trajectory=return_trajectory,
        guidance=guidance,
        sde=sde,
        return_chemistry_single=snatch_q_chem,
    )
    inference_s = round(time.perf_counter() - t0, 3)
    print(f"  inference: {inference_s:.1f}s  ({num_samples} samples × {num_steps} steps)")

    rec_q_chem = results.pop('rec_q_chem', None)
    lig_q_chem = results.pop('lig_q_chem', None)

    backbone_com = results['backbone_com']
    ligands_data = load(system_dir / 'ligands.pkl')

    B = int(results['lig_coords_final'].shape[0])
    if reference_ligand_path is not None:
        reference_ligand_path = Path(reference_ligand_path)
        if not reference_ligand_path.exists():
            print(f"  reference ligand not found, skipping RMSD: {reference_ligand_path}")
            reference_ligand_path = None
        else:
            print(f"  reference ligand RMSD: {reference_ligand_path}")
            results['ligand_rmsd'] = torch.full((B,), float('nan'))

    physics = results.get('physics_loss')
    physics_vals: List[Optional[float]] = [
        float(physics[b]) if physics is not None else None for b in range(B)
    ]

    score_variant = scoring_cfg['variant']
    primary_scores: List[Optional[float]] = [None] * B
    notes: List[str] = []

    if mdn_scorer is not None:
        try:
            cached_single = (
                (rec_q_chem, lig_q_chem)
                if snatch_q_chem and rec_q_chem is not None and lig_q_chem is not None
                else None
            )
            sc = mdn_scorer.score(
                pocket_feats,
                esm_emb,
                ligand_feats,
                unimol_emb,
                results['rec_coords_final'],
                results['lig_coords_final'],
                cached_single=cached_single,
                single_source_sha256=mdn_single_source_sha256 if cached_single is not None else None,
                calibrated_cfg=scoring_cfg['readout'],
                physics_loss=physics,
            )
            primary_scores = [float(v) for v in sc[score_variant]]
            score_tensor = torch.tensor(primary_scores, dtype=torch.float32)
            results[score_variant] = score_tensor
            if score_variant != 'pmf_hybrid' and 'pmf_hybrid' in sc:
                results['pmf_hybrid'] = torch.tensor(
                    [float(v) for v in sc['pmf_hybrid']], dtype=torch.float32
                )
        except Exception as exc:
            notes.append(f'- PMF-MDN scoring failed: `{exc}`')
            logger.warning("PMF-MDN scoring failed: %s", exc)
    elif mdn_init_error:
        notes.append(f'- PMF-MDN unavailable: `{mdn_init_error}`')

    sample_stats: List[Dict] = []
    for b in range(B):
        sample_dir = output_dir / f'sample_{b}'
        sample_dir.mkdir(parents=True, exist_ok=True)

        rec_b = results['rec_coords_final'][b]
        lig_b = results['lig_coords_final'][b]

        write_complex_cif(
            pocket_feats, ligand_feats,
            rec_b, lig_b, backbone_com,
            sample_dir / 'complex.cif',
            protein_path=protein_path,
        )
        write_ligand_sdf(
            ligands_data[0], lig_b, backbone_com,
            sample_dir / 'ligand.sdf',
        )

        s_stat: Dict = {'sample': b}
        if physics_vals[b] is not None and np.isfinite(physics_vals[b]):
            s_stat['physics_loss'] = round(physics_vals[b], 4)
        if primary_scores[b] is not None and np.isfinite(primary_scores[b]):
            s_stat[score_variant] = round(primary_scores[b], 4)
        if reference_ligand_path is not None:
            rmsd = compute_ligand_rmsd_from_coords(
                ligands_data[0], lig_b, backbone_com, reference_ligand_path,
            )
            s_stat['ligand_rmsd'] = round(rmsd, 4) if np.isfinite(rmsd) else None
            results['ligand_rmsd'][b] = float(rmsd)

        sample_stats.append(s_stat)

    genscores: Optional[List[Optional[float]]] = None
    if gs_scorer is not None:
        genscores = [None] * B
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp = Path(tmp_dir)
                pose_pairs = []
                pdb_paths = []
                for b in range(B):
                    pdb_path = write_protein_pdb(
                        pocket_feats,
                        results['rec_coords_final'][b],
                        backbone_com,
                        tmp / f'sample_{b}.pdb',
                        protein_path=protein_path,
                    )
                    lig_mol = Chem.MolFromMolFile(
                        str(output_dir / f'sample_{b}' / 'ligand.sdf'),
                        removeHs=False,
                        sanitize=True,
                    )
                    pdb_paths.append((b, pdb_path))
                    pose_pairs.append((pdb_path, lig_mol))
                scored = gs_scorer.score_poses(pose_pairs)
                for (b, pdb_path), val in zip(pdb_paths, scored):
                    genscores[b] = val
                    sample_stats[b]['genscore'] = (
                        round(float(val), 4) if val is not None and np.isfinite(val) else None
                    )
                    if val is None:
                        reason = gs_scorer.failures.pop(str(pdb_path), 'GenScore returned None')
                        notes.append(f'- `sample_{b}` GenScore failed: `{reason}`')
            results['genscore'] = torch.tensor(
                [float('nan') if v is None else float(v) for v in genscores],
                dtype=torch.float32,
            )
        except Exception as exc:
            notes.append(f'- GenScore batch scoring failed: `{exc}`')
    elif gs_init_error:
        notes.append(f'- GenScore unavailable: `{gs_init_error}`')

    valid_primary = [
        (b, float(primary_scores[b]))
        for b in range(B)
        if primary_scores[b] is not None and np.isfinite(primary_scores[b])
    ]
    best_sample, best_score = (
        max(valid_primary, key=lambda x: x[1]) if valid_primary else (None, None)
    )
    if best_sample is not None:
        results['best_sample'] = int(best_sample)
        print(f"  best pose ({score_variant}): sample_{best_sample} ({best_score:.4f})")

    if return_trajectory and results.get('rec_trajectory') is not None:
        workers = trajectory_workers or min(B, max(1, os.cpu_count() or 1))
        workers = max(1, min(int(workers), B))
        tasks = [
            (b, pocket_feats, ligand_feats, results['rec_trajectory'][b],
             results['lig_trajectory'][b], backbone_com,
             output_dir / f'sample_{b}' / 'trajectory_complex.cif',
             protein_path, trajectory_stride)
            for b in range(B)
        ]
        context = multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=context,
        ) as pool:
            for sample, meta in pool.map(_write_trajectory_worker, tasks):
                sample_stats[sample]['trajectory'] = meta
                print(
                    f"    sample_{sample}: trajectory {meta['format']} "
                    f"({meta['n_frames']} frames) -> {meta['path']}"
                )

    if score_summary:
        summary_path = _write_sample_score_summary(
            output_dir=output_dir,
            sample_stats=sample_stats,
            score_variant=score_variant,
            primary_scores=primary_scores,
            physics_vals=physics_vals,
            genscores=genscores,
            notes=notes,
        )
        print(f"  score summary: {summary_path}")

    torch.save(results, output_dir / 'results.pt')

    out_stats = {
        'n_rec': n_rec,
        'n_lig': n_lig,
        'n_samples': B,
        'n_steps': num_steps,
        'inference_s': inference_s,
        'samples': sample_stats,
    }
    if best_sample is not None:
        out_stats['score_variant'] = score_variant
        out_stats['best_sample'] = best_sample
        out_stats[f'best_{score_variant}'] = round(best_score, 4)
        if sample_stats[best_sample].get('ligand_rmsd') is not None:
            out_stats['best_sample_ligand_rmsd'] = sample_stats[best_sample]['ligand_rmsd']
    return out_stats


def parse_yaml_config(config_path: Path) -> Dict:
    """Parse a batch YAML config and return a normalised dict."""
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    systems_raw = raw.pop('systems', {})
    if not systems_raw:
        raise ValueError("YAML config has no 'systems' section")

    output_root = Path(raw.pop('output_root', './inference_output'))

    systems = []
    for sys_id, spec in systems_raw.items():
        protein = spec.get('protein', {})
        ligand = spec.get('ligand', {})

        receptor = protein.get('path')
        if receptor is None:
            raise ValueError(f"System '{sys_id}' missing protein.path")
        smiles = ligand.get('smiles')
        if smiles is None:
            raise ValueError(f"System '{sys_id}' missing ligand.smiles")
        residues = protein.get('residues')
        if not residues:
            raise ValueError(f"System '{sys_id}' missing protein.residues")

        sys_out = spec.get('output_dir')
        sys_out = Path(sys_out) if sys_out is not None else (output_root / sys_id)

        reference_ligand = (
            ligand.get('reference_sdf')
            or ligand.get('reference_ligand')
            or ligand.get('reference_path')
        )

        systems.append({
            'id': sys_id,
            'receptor': Path(receptor),
            'chain_residues': parse_residues_spec(residues),
            'smiles': smiles,
            'ions': ligand.get('ions'),
            'reference_ligand': Path(reference_ligand) if reference_ligand else None,
            'output_dir': sys_out,
        })

    return {'globals': raw, 'output_root': output_root, 'systems': systems}


def main():
    parser = argparse.ArgumentParser(
        description='End-to-end EquiFlex inference: receptor PDB/CIF + pocket residues + SMILES',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--config', type=str, default=None,
                      help='Path to YAML config for batch inference')
    mode.add_argument('--receptor', type=str,
                      help='Path to receptor .pdb / .ent / .cif / .mmcif (single-system mode)')

    parser.add_argument('--residues', type=str, nargs='+',
                        help='Pocket residues as chain:resnum pairs, e.g. A:42 A:43 B:10')
    parser.add_argument('--smiles', type=str, help='Ligand SMILES string')
    parser.add_argument('--ions', type=str, nargs='+',
                        help='Optional ion SMILES added as separate ligand entities, e.g. "[Zn+2]"')
    parser.add_argument('--reference-ligand', type=str,
                        help='Optional reference ligand SDF for coordinate/topology RMSD')
    parser.add_argument('--output-dir', type=str, default='./inference_output')

    parser.add_argument('--checkpoint', type=str, default='weights/weights.ckpt',
                        help='Path to EquiFlex model checkpoint (.ckpt)')
    parser.add_argument('--num-samples', type=int, default=10)
    parser.add_argument('--num-steps', type=int, default=20)
    parser.add_argument('--schedule', type=str, default='uniform',
                        choices=_VALID_SCHEDULES)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--force-prepare', action='store_true',
                        help='Re-run featurization even if system_data/ already exists')

    score_group = parser.add_argument_group(
        'scoring', 'PMF-Hybrid pose scoring (enabled by default, reuses FM q_chem)')
    score_group.add_argument('--scorer-checkpoint', type=str,
                             default=str(DEFAULT_PMF_MDN_CHECKPOINT),
                             help='Path to PMF-MDN checkpoint (.pt)')
    score_group.add_argument('--score-variant', type=str, default='pmf_hybrid',
                             choices=VALID_SCORE_VARIANTS,
                             help='PMF-MDN readout variant (default: pmf_hybrid)')
    score_group.add_argument('--no-score', action='store_true',
                             help='Disable PMF-MDN pose scoring')
    score_group.add_argument('--genscore', action='store_true',
                             help='Also run external GenScore rescoring ($GENSCORE_ROOT)')
    score_group.add_argument('--score-summary', dest='score_summary',
                             action='store_true', default=None,
                             help='Write per-sample summary.md (default: enabled when scoring)')
    score_group.add_argument('--no-score-summary', dest='score_summary',
                             action='store_false',
                             help='Do not write per-sample summary.md')

    parser.add_argument('--return-trajectory', action='store_true', default=False)
    parser.add_argument('--trajectory-stride', type=int, default=1)
    parser.add_argument('--trajectory-workers', type=int, default=0)

    guide_group = parser.add_argument_group(
        'guidance', 'Tweedie x_1 physics guidance during integration')
    guide_group.add_argument('--guidance', action='store_true')
    guide_group.add_argument('--guide-t-start', type=float, default=0.0)
    guide_group.add_argument('--guide-scale', type=float, default=100.0)
    guide_group.add_argument('--guide-schedule', type=str, default='linear_decay',
                             choices=['const', 'linear_decay', 'cosine_decay', 'exp_decay'])
    guide_group.add_argument('--guide-bond-coef', type=float, default=10.0)
    guide_group.add_argument('--guide-angle-coef', type=float, default=10.0)
    guide_group.add_argument('--guide-vdw-coef', type=float, default=1.0)
    guide_group.add_argument('--guide-vdw-rec-rec-ratio', type=float, default=0.15)
    guide_group.add_argument('--guide-torsion-coef', type=float, default=0.5)
    guide_group.add_argument('--guide-chiral-coef', type=float, default=1.0)
    guide_group.add_argument('--guide-chiral-buffer', type=float, default=0.5236)
    guide_group.add_argument('--guide-grad-clip', type=float, default=10.0)

    sde_group = parser.add_argument_group(
        'sde', 'Stochastic Euler-Maruyama integration')
    sde_group.add_argument('--sde', action='store_true')
    sde_group.add_argument('--sde-sigma', type=float, default=0.1)
    sde_group.add_argument('--sde-eps-w', type=float, default=0.01)
    sde_group.add_argument('--sde-w-cutoff', type=float, default=0.99)
    sde_group.add_argument('--sde-score-drift', action='store_true')
    sde_group.add_argument('--sde-mode', type=str, default='both',
                           choices=['both', 'receptor', 'ligand'])

    args = parser.parse_args()

    if args.config:
        cfg = parse_yaml_config(Path(args.config))
        g = cfg['globals']

        checkpoint = g.get('checkpoint', args.checkpoint)
        num_samples = g.get('num_samples', args.num_samples)
        num_steps = g.get('num_steps', args.num_steps)
        schedule = g.get('schedule', args.schedule)
        if schedule not in _VALID_SCHEDULES:
            parser.error(
                f"schedule {schedule!r} in {args.config} is not supported; "
                f"choose one of {list(_VALID_SCHEDULES)}"
            )
        seed = g.get('seed', args.seed)
        device = g.get('device', args.device)
        scoring_cfg = _build_scoring_config(
            g.get('scoring'),
            default_checkpoint=args.scorer_checkpoint,
            default_variant=args.score_variant,
            enabled_override=(False if args.no_score else None),
            enable_genscore=args.genscore,
        )
        if args.score_summary is not None:
            score_summary = bool(args.score_summary)
        elif 'score_summary' in g:
            score_summary = bool(g['score_summary'])
        else:
            score_summary = bool(scoring_cfg['enabled'] or scoring_cfg['genscore']['enabled'])

        force_prepare = g.get('force_prepare', args.force_prepare)
        return_traj = g.get('return_trajectory', args.return_trajectory)
        traj_stride = g.get('trajectory_stride', args.trajectory_stride)
        traj_workers = g.get('trajectory_workers', args.trajectory_workers)
        guidance_cfg, guidance_explicit = _build_guidance_config(g.get('guidance'))
        sde_cfg = _build_sde_config(g.get('sde'))
        systems = cfg['systems']
        stats_root = cfg['output_root']
    else:
        if not args.residues or not args.smiles:
            parser.error("--receptor mode requires --residues and --smiles")
        if not args.checkpoint:
            parser.error("--checkpoint is required")

        chain_residues: Dict[str, Set[int]] = {}
        for token in args.residues:
            if ':' not in token:
                parser.error(f"Residue '{token}' must be chain:resnum, e.g. A:42")
            chain_id, resnum_str = token.split(':', 1)
            chain_residues.setdefault(chain_id, set()).add(int(resnum_str))

        checkpoint = args.checkpoint
        num_samples = args.num_samples
        num_steps = args.num_steps
        schedule = args.schedule
        seed = args.seed
        device = args.device
        scoring_cfg = _build_scoring_config(
            None,
            default_checkpoint=args.scorer_checkpoint,
            default_variant=args.score_variant,
            enabled_override=(not args.no_score),
            enable_genscore=args.genscore,
        )
        score_summary = (
            bool(args.score_summary)
            if args.score_summary is not None
            else bool(scoring_cfg['enabled'] or scoring_cfg['genscore']['enabled'])
        )
        force_prepare = args.force_prepare
        return_traj = args.return_trajectory
        traj_stride = args.trajectory_stride
        traj_workers = args.trajectory_workers
        guidance_cfg, guidance_explicit = _build_guidance_config({
            'enabled': args.guidance,
            't_start': args.guide_t_start,
            'scale': args.guide_scale,
            'schedule': args.guide_schedule,
            'bond_coef': args.guide_bond_coef,
            'angle_coef': args.guide_angle_coef,
            'vdw_coef': args.guide_vdw_coef,
            'vdw_rec_rec_ratio': args.guide_vdw_rec_rec_ratio,
            'torsion_coef': args.guide_torsion_coef,
            'chiral_coef': args.guide_chiral_coef,
            'chiral_buffer': args.guide_chiral_buffer,
            'grad_clip': args.guide_grad_clip,
        })
        sde_cfg = _build_sde_config({
            'enabled': args.sde,
            'sigma': args.sde_sigma,
            'score_drift': args.sde_score_drift,
            'eps_w': args.sde_eps_w,
            'w_cutoff': args.sde_w_cutoff,
            'mode': args.sde_mode,
        })
        stats_root = Path(args.output_dir)

        systems = [{
            'id': 'system',
            'receptor': Path(args.receptor),
            'chain_residues': chain_residues,
            'smiles': args.smiles,
            'ions': args.ions,
            'reference_ligand': Path(args.reference_ligand) if args.reference_ligand else None,
            'output_dir': Path(args.output_dir),
        }]

    if not checkpoint:
        parser.error("checkpoint is required (via --checkpoint or YAML globals)")

    n_sys = len(systems)
    scorer_desc = (
        f"{scoring_cfg['variant']} ({scoring_cfg['checkpoint']})"
        if scoring_cfg['enabled']
        else 'disabled'
    )
    if scoring_cfg['genscore']['enabled']:
        scorer_desc += f" + GenScore ({scoring_cfg['genscore']['model']})"

    print(f"{'='*60}")
    print(f"EquiFlex Inference — {n_sys} system(s)")
    print(f"  checkpoint : {checkpoint}")
    print(f"  samples    : {num_samples}  steps: {num_steps}  schedule: {schedule}")
    print(f"  device     : {device}")
    print(f"  scoring    : {scorer_desc}")
    print(f"  summary.md : {'enabled' if score_summary else 'disabled'}")
    if return_traj:
        worker_label = traj_workers or 'auto'
        print(f"  trajectory : save CIF (stride={traj_stride}, workers={worker_label})")
    if guidance_cfg is not None:
        print(
            f"  guidance   : mode=cov-A t_start={guidance_cfg.t_start} "
            f"scale={guidance_cfg.scale} schedule={guidance_cfg.schedule} "
            f"bond={guidance_cfg.bond_coef} angle={guidance_cfg.angle_coef} "
            f"vdw={guidance_cfg.vdw_coef} torsion={guidance_cfg.torsion_coef} "
            f"chiral={guidance_cfg.chiral_coef}"
        )
    if sde_cfg is not None:
        print(
            f"  sde        : mode={sde_cfg.mode}  sigma={sde_cfg.sigma}  "
            f"eps_w={sde_cfg.eps_w}  w_cutoff={sde_cfg.w_cutoff}"
        )
    print(f"{'='*60}\n")

    # ── Step 1: Prepare systems ───────────────────────────────────────
    stale_reasons = {}
    systems_to_prepare = []
    for s in systems:
        if force_prepare:
            systems_to_prepare.append(s)
            continue
        expected_sig = _normalize_input_signature(
            s['receptor'], s['chain_residues'], s['smiles'], s.get('ions'),
        )
        reason = system_data_is_current(
            s['output_dir'] / 'system_data', expected_inputs=expected_sig,
        )
        if reason is not None:
            systems_to_prepare.append(s)
            stale_reasons[s['id']] = reason

    prepare_failures: Dict[str, str] = {}
    if systems_to_prepare:
        print(f"Preparing {len(systems_to_prepare)}/{n_sys} system(s) "
              f"({'forced' if force_prepare else 'missing or outdated data'})...")
        outdated = {k: v for k, v in stale_reasons.items() if 'predates' in v}
        if outdated:
            sample = list(outdated.items())[:3]
            print(f"  {len(outdated)} system(s) have outdated features and will be "
                  f"re-featurised, e.g. " +
                  '; '.join(f'{k}: {v}' for k, v in sample))
        print("Loading embedding models (shared across systems)...")
        esm_ext = ESM3Extractor(device=device)
        unimol_ext = UniMolExtractor(
            model_size='1.1B', use_cuda=not str(device).startswith('cpu'),
        )

        for i, s in enumerate(systems_to_prepare, 1):
            sys_dir = s['output_dir'] / 'system_data'
            print(f"\n[{i}/{len(systems_to_prepare)}] Preparing: {s['id']}")
            try:
                prepare_system(
                    receptor_path=s['receptor'],
                    chain_residues=s['chain_residues'],
                    smiles=s['smiles'],
                    system_dir=sys_dir,
                    device=device,
                    esm_extractor=esm_ext,
                    unimol_extractor=unimol_ext,
                    ions=s.get('ions'),
                )
                print("  Preparation complete.")
            except Exception as e:
                prepare_failures[s['id']] = repr(e)
                print(f"  [FAIL] {e}")

        del esm_ext, unimol_ext
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print(f"All {n_sys} system(s) already prepared — reusing existing data.")

    # ── Step 2: Load EquiFlex model & PMF-MDN scorer ─────────────────
    print(f"\nLoading model: {checkpoint}")
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    trainer = FlexTrainer.load_from_checkpoint(checkpoint, map_location='cpu')

    _sync_guidance_to_checkpoint(
        guidance_cfg, guidance_explicit, ckpt.get('hyper_parameters', {}).get('config'),
    )

    if 'ema_state_dict' in ckpt:
        shadow = ckpt['ema_state_dict']['shadow']
        for name, param in trainer.model.named_parameters():
            if name in shadow:
                param.data = shadow[name]
        print(f"Applied EMA weights (decay={ckpt['ema_state_dict']['decay']})")
    del ckpt

    sampler = FlowMatchingSampler(trainer.model, device=device)
    del trainer
    print(f"Model loaded. Device: {device}")

    mdn_scorer: Optional[MDNPoseScorer] = None
    mdn_single_source_sha256: Optional[str] = None
    mdn_init_error: Optional[str] = None
    if scoring_cfg['enabled']:
        try:
            mdn_scorer = MDNPoseScorer(scoring_cfg['checkpoint'], device=device)
            sampler_sha = sha256(Path(checkpoint))
            expected_sha = mdn_scorer.model.cfg.single_source_sha256
            if are_backbone_shas_equivalent(sampler_sha, expected_sha):
                mdn_single_source_sha256 = sampler_sha
            else:
                print(
                    "  [WARN] Generation checkpoint differs from PMF-MDN single_source_sha256; "
                    "PMF-MDN will extract frozen q_chem from its own backbone."
                )
            print(f"PMF-MDN loaded: {scoring_cfg['checkpoint']} (variant={scoring_cfg['variant']})")
        except Exception as exc:
            mdn_init_error = str(exc)
            print(f"  [WARN] PMF-MDN unavailable ({exc})")

    gs_scorer = None
    gs_init_error = None
    if scoring_cfg['genscore']['enabled']:
        try:
            from equiflex.inference.genscore_scoring import GenScoreScorer
            gs_scorer = GenScoreScorer(
                model_name=scoring_cfg['genscore']['model'],
                device=device,
                cutoff=scoring_cfg['genscore']['cutoff'],
            )
            print(f"GenScore loaded: {scoring_cfg['genscore']['model']}")
        except Exception as exc:
            gs_init_error = str(exc)
            print(f"  [WARN] GenScore unavailable ({exc})")
    print()

    # ── Step 3: Sample & score each system ────────────────────────────
    stats_file = Path(stats_root) / 'stats.jsonl'
    stats_file.parent.mkdir(parents=True, exist_ok=True)

    n_done, n_fail = 0, 0
    with open(stats_file, 'a') as sf:
        for i, s in enumerate(systems, 1):
            sys_dir = s['output_dir'] / 'system_data'
            reason = prepare_failures.get(s['id']) or system_data_is_current(sys_dir)
            if reason is not None:
                print(f"[{i}/{n_sys}] {s['id']}: skipped ({reason})")
                sf.write(json.dumps({'system': s['id'], 'error': reason}) + '\n')
                sf.flush()
                n_fail += 1
                continue

            print(f"[{i}/{n_sys}] Sampling: {s['id']}")
            try:
                stats = run_single_system(
                    system_dir=sys_dir,
                    output_dir=s['output_dir'],
                    sampler=sampler,
                    num_samples=num_samples,
                    num_steps=num_steps,
                    schedule=schedule,
                    seed=seed,
                    scoring_cfg=scoring_cfg,
                    score_summary=score_summary,
                    return_trajectory=return_traj,
                    trajectory_stride=traj_stride,
                    trajectory_workers=traj_workers,
                    protein_path=Path(s['receptor']) if s.get('receptor') else None,
                    reference_ligand_path=find_reference_ligand_path(
                        Path(s['receptor']) if s.get('receptor') else None,
                        system_id=s.get('id'),
                        explicit_path=s.get('reference_ligand'),
                    ),
                    guidance=guidance_cfg,
                    sde=sde_cfg,
                    mdn_scorer=mdn_scorer,
                    mdn_single_source_sha256=mdn_single_source_sha256,
                    mdn_init_error=mdn_init_error,
                    gs_scorer=gs_scorer,
                    gs_init_error=gs_init_error,
                )
                stats['system'] = s['id']
                sf.write(json.dumps(stats) + '\n')
                sf.flush()
                n_done += 1
                print(f"  -> {s['output_dir']}")
            except Exception as e:
                n_fail += 1
                sf.write(json.dumps({'system': s['id'], 'error': repr(e)}) + '\n')
                sf.flush()
                print(f"  [FAIL] {e}")

    print(f"\n{'='*60}")
    print(f"Done: {n_done}  Failed: {n_fail}")
    print(f"Stats: {stats_file}")


if __name__ == '__main__':
    main()
