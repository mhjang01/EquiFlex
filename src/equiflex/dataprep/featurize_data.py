"""Featurization pipeline for parsed system directories.

Processes per-system pickles (``ligands.pkl``, ``pocket_residues.pkl``,
``sequence_data.pkl``) into model-ready feature tensors:
  1. Graph featurization (parallel CPU) -> ``ligand_features.pt``, ``pocket_features.pt``
  2. ESM3 extraction (GPU/CPU)          -> ``esm3_embeddings.pt``
  3. UniMol extraction (batched)        -> ``unimol_embeddings.pt`` + ``.meta.json``
"""

import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from joblib import Parallel, delayed, load
from tqdm import tqdm

from equiflex.prep.featurize import ESM3Extractor, UniMolExtractor
from equiflex.prep.process import process_ligands, process_pocket_residues
from equiflex.prep.validation import (
    save_unimol_cache,
    unimol_cache_reason,
    validate_ligand_records,
)


class FeaturizationStats:
    """Collects statistics during dataset featurization."""

    def __init__(self):
        self.ligand_atom_counts = []
        self.pocket_atom_counts = []
        self.missing_atom_counts = []
        self.total_missing_atoms = 0
        self.total_pocket_atoms = 0
        self.removed_dirs = []

    def add_ligand_stats(self, n_atoms: int):
        self.ligand_atom_counts.append(n_atoms)

    def add_pocket_stats(self, n_atoms: int, n_missing: int):
        self.pocket_atom_counts.append(n_atoms)
        self.missing_atom_counts.append(n_missing)
        self.total_pocket_atoms += n_atoms
        self.total_missing_atoms += n_missing

    def add_removed_dir(self, dir_name: str):
        self.removed_dirs.append(dir_name)

    def summarize(self) -> Dict:
        if not self.ligand_atom_counts:
            return {'error': 'no data collected'}

        lig_counts = np.array(self.ligand_atom_counts)
        pocket_counts = np.array(self.pocket_atom_counts)
        missing_counts = np.array(self.missing_atom_counts)

        return {
            'n_systems': len(self.ligand_atom_counts),
            'ligand_atoms': {
                'total': int(lig_counts.sum()),
                'mean': float(lig_counts.mean()),
                'std': float(lig_counts.std()),
                'min': int(lig_counts.min()),
                'max': int(lig_counts.max()),
                'median': float(np.median(lig_counts)),
            },
            'pocket_atoms': {
                'total': int(pocket_counts.sum()),
                'mean': float(pocket_counts.mean()),
                'std': float(pocket_counts.std()),
                'min': int(pocket_counts.min()),
                'max': int(pocket_counts.max()),
                'median': float(np.median(pocket_counts)),
            },
            'missing_atoms': {
                'total': int(missing_counts.sum()),
                'mean': float(missing_counts.mean()),
                'std': float(missing_counts.std()),
                'min': int(missing_counts.min()),
                'max': int(missing_counts.max()),
                'median': float(np.median(missing_counts)),
                'missing_ratio': (
                    float(self.total_missing_atoms / self.total_pocket_atoms)
                    if self.total_pocket_atoms > 0 else 0.0
                ),
            },
            'removed_dirs': {
                'count': len(self.removed_dirs),
                'names': self.removed_dirs[:20],
            },
        }

    def print_summary(self):
        stats = self.summarize()
        if 'error' in stats:
            print(f"Stats error: {stats['error']}")
            return

        print("\n" + "=" * 60)
        print("FEATURIZATION STATISTICS")
        print("=" * 60)
        print(f"\nTotal systems processed: {stats['n_systems']}")

        lig = stats['ligand_atoms']
        print("\n--- Ligand Atoms ---")
        print(f"  Total: {lig['total']:,}")
        print(f"  Mean ± Std: {lig['mean']:.1f} ± {lig['std']:.1f}")
        print(f"  Min / Median / Max: {lig['min']} / {lig['median']:.0f} / {lig['max']}")

        pkt = stats['pocket_atoms']
        print("\n--- Pocket Atoms ---")
        print(f"  Total: {pkt['total']:,}")
        print(f"  Mean ± Std: {pkt['mean']:.1f} ± {pkt['std']:.1f}")
        print(f"  Min / Median / Max: {pkt['min']} / {pkt['median']:.0f} / {pkt['max']}")

        miss = stats['missing_atoms']
        print("\n--- Missing Atoms ---")
        print(f"  Total: {miss['total']:,}")
        print(f"  Mean ± Std: {miss['mean']:.1f} ± {miss['std']:.1f}")
        print(f"  Min / Median / Max: {miss['min']} / {miss['median']:.0f} / {miss['max']}")
        print(f"  Missing Ratio: {miss['missing_ratio'] * 100:.2f}%")

        rm = stats['removed_dirs']
        print("\n--- Removed Directories ---")
        print(f"  Count: {rm['count']}")
        if rm['names']:
            print(f"  Examples: {rm['names'][:5]}")
        print("=" * 60 + "\n")


def extract_esm3_for_system(
    esm3_extractor: ESM3Extractor,
    pocket_residues: Dict,
    sequence_data: Dict[str, str],
    residue_keys: List[Tuple],
    system_dir: Optional[Path] = None,
) -> Optional[torch.Tensor]:
    """Extract ESM3 embeddings ordered to match *residue_keys*."""
    pocket_embeddings = esm3_extractor.extract_pocket_embeddings(
        sequence_data, pocket_residues, system_dir=system_dir,
    )
    embeddings = [
        pocket_embeddings.get((chain_id, resnum, entity_id), torch.zeros(1536))
        for chain_id, _resname, resnum, entity_id in residue_keys
    ]
    if not embeddings:
        return None
    return torch.stack(embeddings, dim=0)


def extract_unimol_for_system(
    unimol_extractor: UniMolExtractor,
    ligands: List[Dict],
    n_atoms_per_ligand: List[int],
) -> Optional[torch.Tensor]:
    """Extract concatenated Uni-Mol atomic representations ``[N_lig, 1536]``."""
    smiles_list = [lig['smiles'] for lig in ligands]
    atoms_list = [lig['atoms'] for lig in ligands]
    embeddings_list = unimol_extractor.extract_batch(smiles_list, atoms_list)

    all_embeddings = [
        torch.zeros(n_atoms_per_ligand[i], 1536) if emb is None else emb
        for i, emb in enumerate(embeddings_list)
    ]
    if not all_embeddings:
        return None
    return torch.cat(all_embeddings, dim=0)


def featurize_single_system(
    system_dir: Path,
    cleanup_invalid: bool = True,
    skip_existing: bool = True,
) -> Tuple[str, bool, str, Optional[Dict]]:
    system_name = system_dir.name
    stats = {'n_ligand_atoms': 0, 'n_pocket_atoms': 0, 'n_missing_atoms': 0, 'removed': False}

    ligands_path = system_dir / 'ligands.pkl'
    pocket_path = system_dir / 'pocket_residues.pkl'
    if not ligands_path.exists() or not pocket_path.exists():
        return system_name, False, "missing input files", stats

    try:
        ligands = load(ligands_path)
        pocket_residues = load(pocket_path)

        if len(ligands) < 1:
            if cleanup_invalid:
                shutil.rmtree(system_dir)
                stats['removed'] = True
                return system_name, False, "removed (no ligands)", stats
            return system_name, False, "no ligands", stats

        ligand_out = system_dir / 'ligand_features.pt'
        pocket_out = system_dir / 'pocket_features.pt'
        if skip_existing and ligand_out.exists() and pocket_out.exists():
            try:
                lig_data = torch.load(ligand_out, weights_only=False)
                pkt_data = torch.load(pocket_out, weights_only=False)
                validate_ligand_records(ligands, lig_data, system_name)
                if 'chiral_atom_indices' not in lig_data or 'overlay_residue_keys' not in pkt_data:
                    raise KeyError('missing chiral_atom_indices or overlay_residue_keys')
                stats['n_ligand_atoms'] = lig_data['atom_features'].shape[0]
                stats['n_pocket_atoms'] = pkt_data['atom_features'].shape[0]
                stats['n_missing_atoms'] = int(pkt_data['missing_mask'].sum().item())
                return system_name, True, "skipped (validated)", stats
            except Exception as exc:
                print(f'{system_name}: rebuilding graph features: {exc}')

        ligand_features = process_ligands(ligands)
        stats['n_ligand_atoms'] = ligand_features['atom_features'].shape[0]

        pocket_features = process_pocket_residues(pocket_residues)
        if pocket_features is None:
            if cleanup_invalid:
                shutil.rmtree(system_dir)
                stats['removed'] = True
                return system_name, False, "removed (no pocket residues)", stats
            return system_name, False, "no pocket residues", stats

        stats['n_pocket_atoms'] = pocket_features['atom_features'].shape[0]
        stats['n_missing_atoms'] = int(pocket_features['missing_mask'].sum().item())

        torch.save(ligand_features, ligand_out)
        torch.save(pocket_features, pocket_out)
        return system_name, True, "success", stats
    except Exception as e:
        return system_name, False, f"error: {e}", stats


def run_step1_graph_featurization(
    data_path: Path,
    n_jobs: int = -1,
    cleanup_invalid: bool = True,
    skip_existing: bool = True,
) -> Tuple[FeaturizationStats, List[Path]]:
    print("\n" + "=" * 60)
    print("STEP 1: Graph Featurization")
    print("=" * 60)

    system_dirs = sorted(
        d for d in data_path.iterdir()
        if d.is_dir() and (d / 'ligands.pkl').exists()
    )
    print(f"Found {len(system_dirs)} systems to process")

    results = Parallel(n_jobs=n_jobs)(
        delayed(featurize_single_system)(d, cleanup_invalid, skip_existing)
        for d in tqdm(system_dirs, desc="Graph features")
    )

    global_stats = FeaturizationStats()
    valid_dirs = []
    for name, success, msg, stats in results:
        if stats['removed']:
            global_stats.add_removed_dir(name)
        elif success or 'skipped' in msg:
            if stats['n_ligand_atoms'] > 0:
                global_stats.add_ligand_stats(stats['n_ligand_atoms'])
            if stats['n_pocket_atoms'] > 0:
                global_stats.add_pocket_stats(stats['n_pocket_atoms'], stats['n_missing_atoms'])
            valid_dirs.append(data_path / name)

    success = sum(1 for _, s, m, _ in results if s and 'success' in m)
    skipped = sum(1 for _, s, m, _ in results if s and 'skipped' in m)
    removed = sum(1 for _, _, m, _ in results if 'removed' in m)
    failed = sum(1 for _, s, m, _ in results if not s and 'removed' not in m)
    print(f"Step 1 Complete: Success={success}, Skipped={skipped}, Removed={removed}, Failed={failed}")

    failures = [(n, m) for n, s, m, _ in results if not s and 'removed' not in m]
    if failures:
        with open(data_path / 'step1_errors.txt', 'w') as f:
            for name, msg in failures:
                f.write(f"{name}: {msg}\n")

    return global_stats, valid_dirs


def run_step2_esm3_extraction(
    data_path: Path,
    valid_dirs: List[Path],
    device: str = 'cuda',
    skip_existing: bool = True,
    strict: bool = False,
) -> List[Path]:
    print("\n" + "=" * 60)
    print("STEP 2: ESM3 Embedding Extraction")
    print("=" * 60)

    esm3_extractor = ESM3Extractor(device=device)
    success_count = skip_count = error_count = removed_count = 0
    errors = []
    succeeded_dirs = []

    for system_dir in tqdm(valid_dirs, desc="ESM3 extraction"):
        system_name = system_dir.name
        esm3_out = system_dir / 'esm3_embeddings.pt'

        if skip_existing and esm3_out.exists():
            skip_count += 1
            succeeded_dirs.append(system_dir)
            continue

        try:
            pocket_residues = load(system_dir / 'pocket_residues.pkl')
            sequence_data = load(system_dir / 'sequence_data.pkl')
            pocket_features = torch.load(system_dir / 'pocket_features.pt', weights_only=False)
            residue_keys = pocket_features['residue_keys']

            esm3_embeddings = extract_esm3_for_system(
                esm3_extractor, pocket_residues, sequence_data, residue_keys, system_dir=system_dir,
            )
            if esm3_embeddings is not None:
                torch.save(esm3_embeddings, esm3_out)
                success_count += 1
                succeeded_dirs.append(system_dir)
            else:
                errors.append((system_name, "no ESM3 embeddings generated"))
                error_count += 1
                if strict:
                    shutil.rmtree(system_dir)
                    removed_count += 1
        except Exception as e:
            errors.append((system_name, str(e)))
            error_count += 1
            if strict:
                shutil.rmtree(system_dir)
                removed_count += 1

    print(
        f"Step 2 Complete: Success={success_count}, Skipped={skip_count}, Errors={error_count}"
        + (f", Removed={removed_count}" if strict else "")
    )
    if errors:
        with open(data_path / 'step2_esm3_errors.txt', 'w') as f:
            for name, msg in errors:
                f.write(f"{name}: {msg}\n")
    return succeeded_dirs


def _is_oom_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return ('out of memory' in msg) or isinstance(exc, torch.cuda.OutOfMemoryError)


def _run_unimol_subbatch(
    unimol_extractor,
    sub_dirs,
    sub_smiles,
    sub_atoms,
    sub_per_system_n_atoms,
    errors,
    pbar,
):
    if not sub_dirs:
        return []

    try:
        embeddings_flat = unimol_extractor.extract_batch(sub_smiles, sub_atoms)
        expected_ligands = sum(len(counts) for counts in sub_per_system_n_atoms)
        if len(embeddings_flat) != expected_ligands:
            raise ValueError(
                f'Uni-Mol returned {len(embeddings_flat)} ligand tensors '
                f'for {expected_ligands} ligand entities'
            )
    except Exception as e:
        if _is_oom_error(e):
            torch.cuda.empty_cache()
            if len(sub_dirs) == 1:
                errors.append((sub_dirs[0].name, f"singleton OOM: {e}"))
                pbar.update(1)
                return []
            mid = len(sub_dirs) // 2
            left_n = sub_per_system_n_atoms[:mid]
            right_n = sub_per_system_n_atoms[mid:]
            left_ligs = sum(len(n_list) for n_list in left_n)
            ok = []
            ok += _run_unimol_subbatch(
                unimol_extractor, sub_dirs[:mid], sub_smiles[:left_ligs],
                sub_atoms[:left_ligs], left_n, errors, pbar,
            )
            ok += _run_unimol_subbatch(
                unimol_extractor, sub_dirs[mid:], sub_smiles[left_ligs:],
                sub_atoms[left_ligs:], right_n, errors, pbar,
            )
            return ok
        for sd in sub_dirs:
            errors.append((sd.name, f"batch error: {e}"))
            pbar.update(1)
        return []

    succeeded = []
    flat_idx = 0
    for sd, n_atoms_per_lig in zip(sub_dirs, sub_per_system_n_atoms):
        system_embeddings = embeddings_flat[flat_idx:flat_idx + len(n_atoms_per_lig)]
        flat_idx += len(n_atoms_per_lig)
        try:
            embeds = []
            for n, emb in zip(n_atoms_per_lig, system_embeddings):
                if emb is None:
                    embeds.append(torch.zeros(n, 1536))
                elif emb.ndim != 2 or emb.shape[0] != n:
                    raise ValueError(
                        f'ligand entity expects {n} embedding rows; got tensor shape {tuple(emb.shape)}'
                    )
                else:
                    embeds.append(emb)
            full = torch.cat(embeds, dim=0) if embeds else None
            if full is None:
                raise ValueError("no embeddings produced")
            ligand_features = torch.load(sd / 'ligand_features.pt', weights_only=False)
            ligands = load(sd / 'ligands.pkl')
            save_unimol_cache(sd, ligand_features, ligands, full)
            succeeded.append(sd)
        except Exception as e:
            errors.append((sd.name, str(e)))
        pbar.update(1)
    return succeeded


def run_step3_unimol_extraction(
    data_path: Path,
    valid_dirs: List[Path],
    model_size: str = '1.1B',
    batch_size: int = 16,
    skip_existing: bool = True,
    strict: bool = False,
    device: str = 'cuda',
) -> List[Path]:
    print("\n" + "=" * 60)
    print("STEP 3: UniMol Embedding Extraction")
    print("=" * 60)

    items_to_process = []
    skip_count = 0
    succeeded_dirs = []

    for system_dir in valid_dirs:
        unimol_out = system_dir / 'unimol_embeddings.pt'
        if skip_existing and unimol_out.exists():
            try:
                features = torch.load(system_dir / 'ligand_features.pt', weights_only=False)
                ligands = load(system_dir / 'ligands.pkl')
                reason = unimol_cache_reason(system_dir, features, ligands)
            except Exception as exc:
                reason = str(exc)
            if reason is None:
                skip_count += 1
                succeeded_dirs.append(system_dir)
                continue
            print(f'{system_dir.name}: regenerating Uni-Mol cache: {reason}')
        items_to_process.append(system_dir)

    print(f"Items to process: {len(items_to_process)}, Skipped: {skip_count}, batch_size={batch_size}")
    if not items_to_process:
        return succeeded_dirs

    use_cuda = not str(device).startswith('cpu')
    unimol_extractor = UniMolExtractor(model_size=model_size, use_cuda=use_cuda)
    errors = []

    pbar = tqdm(total=len(items_to_process), desc="UniMol extraction (batched)")
    for batch_start in range(0, len(items_to_process), batch_size):
        batch_dirs = items_to_process[batch_start:batch_start + batch_size]
        flat_smiles, flat_atoms, per_system_n_atoms, loaded_dirs = [], [], [], []
        for system_dir in batch_dirs:
            try:
                ligands = load(system_dir / 'ligands.pkl')
                ligand_features = torch.load(system_dir / 'ligand_features.pt', weights_only=False)
                n_atoms_per_ligand = list(ligand_features['n_atoms_per_ligand'])
                validate_ligand_records(ligands, ligand_features, system_dir.name)
            except Exception as e:
                errors.append((system_dir.name, f"load error: {e}"))
                pbar.update(1)
                continue
            loaded_dirs.append(system_dir)
            per_system_n_atoms.append(n_atoms_per_ligand)
            for lig in ligands:
                flat_smiles.append(lig['smiles'])
                flat_atoms.append(lig['atoms'])

        ok = _run_unimol_subbatch(
            unimol_extractor, loaded_dirs, flat_smiles, flat_atoms,
            per_system_n_atoms, errors, pbar,
        )
        succeeded_dirs.extend(ok)

    pbar.close()
    print(f"Step 3 Complete: Success={len(succeeded_dirs) - skip_count}, Skipped={skip_count}, Errors={len(errors)}")
    if errors:
        with open(data_path / 'step3_unimol_errors.txt', 'w') as f:
            for name, msg in errors:
                f.write(f"{name}: {msg}\n")
    return succeeded_dirs


def main(
    data_dir: str = 'data',
    n_jobs: int = -1,
    skip_existing: bool = True,
    cleanup_invalid: bool = True,
    run_esm3: bool = True,
    run_unimol: bool = True,
    unimol_size: str = '1.1B',
    device: str = 'cuda',
    strict: bool = False,
):
    data_path = Path(data_dir)
    global_stats, valid_dirs = run_step1_graph_featurization(
        data_path, n_jobs, cleanup_invalid, skip_existing,
    )
    if run_esm3:
        valid_dirs = run_step2_esm3_extraction(
            data_path, valid_dirs, device, skip_existing, strict=strict,
        )
    if run_unimol:
        valid_dirs = run_step3_unimol_extraction(
            data_path, valid_dirs, unimol_size,
            skip_existing=skip_existing, strict=strict, device=device,
        )

    global_stats.print_summary()
    print(f"Final valid directories: {len(valid_dirs)}")
    with open(data_path / 'featurize_stats.json', 'w') as f:
        json.dump(global_stats.summarize(), f, indent=2)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Root holding one parsed system directory per system')
    parser.add_argument('--n_jobs', type=int, default=-1)
    parser.add_argument('--no_skip', action='store_true')
    parser.add_argument('--no_cleanup', action='store_true')
    parser.add_argument('--no_esm3', action='store_true')
    parser.add_argument('--no_unimol', action='store_true')
    parser.add_argument('--unimol_size', type=str, default='1.1B', choices=['570m', '1.1B'])
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--strict', action='store_true')
    args = parser.parse_args()

    main(
        data_dir=args.data_dir,
        n_jobs=args.n_jobs,
        skip_existing=not args.no_skip,
        cleanup_invalid=not args.no_cleanup,
        run_esm3=not args.no_esm3,
        run_unimol=not args.no_unimol,
        unimol_size=args.unimol_size,
        device=args.device,
        strict=args.strict,
    )
