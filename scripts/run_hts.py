"""High-throughput screening: one receptor template + a SMILES library.

The pocket is taken from a reference ligand in the template structure (its
CCD / residue name, or an external SDF) at the training cutoff
(``equiflex.prep.parse.get_pocket_residues``, 5.0 A). Free metal ions next to the
reference ligand are detected automatically and sampled as separate entities.

Work is split so the three large models are never resident together and every
stage resumes from disk:

  1. receptor/   pocket parsed + featurised once, ESM3 embedded once
  2. ligands/    RDKit conformers + featurisation in a process pool, UniMol
                 embedded in batches on the GPU, written as shards
  3. poses/      each ligand sampled against the same pocket and scored on the
                 GPU against its own predicted receptor (default: in-house
                 **PMF-Hybrid** / ``PMF-MDN`` reusing ``q_chem`` snatched directly
                 from the Flow Matching chemistry trunk forward pass)

    python scripts/run_hts.py --config hts.yaml [--limit N] [--force-prepare]

YAML:
    checkpoint: weights/weights.ckpt
    output_root: ./hts_output
    device: cuda
    prep_device: cuda               # ESM3 / UniMol device; cpu if the GPU cannot hold them (~10 GB)
    seed: 42
    num_samples: 8
    num_steps: 20
    schedule: uniform               # uniform | log
    return_trajectory: false
    trajectory_stride: 1
    trajectory_workers: 4           # 0 = auto (used only when return_trajectory: true)
    keep_samples: best              # best | all | coords   (pose files kept per ligand)
    coords_verify_cif: 0            # coords mode: also write complex.cif under poses/<lig>/verify/ for N ligands
    save_qchem: false               # write the sampler's frozen q_chem to <output_root>/qchem/<lig_id>.npz
    on_legacy_scores: refuse        # scores.csv from pre-PMF runs: refuse | keep | resample
    force_prepare: false
    guidance: {...}                 # same keys as run_inference.py
    sde: {...}

    receptor:
      path: /data/5SAK.pdb          # template holding the reference ligand (.pdb/.cif)
      reference:
        ccd: ZRY                    # residue name of the reference ligand
        chain: A                    # optional: disambiguate multiple copies
        resnum: 404                 # optional: author residue number
        # sdf: /data/ref.sdf        # alternative: external reference ligand
      pocket_cutoff: 5.0
      ions: auto                    # auto | [] | ['[Zn+2]']
      # residues: {A: [35, 79]}     # optional: explicit pocket, skips extraction

    ligands:
      path: library.smi             # .smi/.txt (SMILES [name]) | .csv/.tsv | .sdf
      smiles_column: smiles         # csv/tsv only
      name_column: name             # csv/tsv only, optional
      limit: null
      largest_fragment: true        # drop counter-ions / solvent fragments
      workers: 0                    # conformer + featurisation processes (0 = auto)
      unimol_batch_size: 128        # SMILES per UniMol call
      shard_size: 256               # ligands per shard file

    scoring:
      select_by: mdn                # mdn (default) | genscore
      mdn:
        enabled: true               # default: in-house PMF-MDN reusing FM q_chem
        checkpoint: weights/pmf_mdn.pt
        variant: pmf_hybrid         # pmf_hybrid | hybrid_pmf_gated | pmf_pos_gated | pmf_pos_nophys | raw_bb025 | raw_gated | gate_only | calibrated_score
        # readout: {}               # optional CalibratedReadoutConfig overrides
      genscore:
        enabled: false              # optional external GenScore ($GENSCORE_ROOT)
        model: GT_0.0_1
        cutoff: 10.0
        batch_size: 32

Outputs under ``output_root``:
    receptor/pocket.yaml, pocket_features.pt, esm3_embeddings.pt, reference_ligand.pdb
    ligands/manifest.csv, library.yaml, shard_XXXX.pt
    poses/<lig_id>/sample_<i>/{complex.cif, ligand.sdf}  (or {pack.npz, ligands.sdf} for keep_samples: coords)
    scores.csv        one row per pose: genscore, mdn, physics_loss
    pmf_variants.csv  (mdn enabled) every PMF-MDN readout per pose
    qchem/            (save_qchem) <lig_id>.npz rec_single / lig_single fp16 + meta.json
    ranking.csv       one row per ligand, best select_by score first
    errors.tsv        ligands that failed sampling or scoring
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import os
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent / 'src'))
sys.path.insert(0, str(SCRIPT_DIR))

import gemmi
import numpy as np
import pandas as pd
import torch
import yaml
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from tqdm.auto import tqdm

from equiflex.inference.process import (
    assemble_system_data,
    build_ion_ligand,
    build_ligand_from_smiles,
    parse_residues_spec,
    select_pocket_by_residues,
)
from equiflex.inference.relaxation import (
    pocket_overlay_plan,
    write_complex_cif,
    write_ligand_sdf,
    write_protein_pdb,
)
from equiflex.inference.sampler import FlowMatchingSampler
from equiflex.model import FlexTrainer
from equiflex.prep.featurize import ESM3Extractor, UniMolExtractor
from equiflex.prep.parse import (
    get_pocket_residues,
    overwrite_coords_on_reference_data,
    parse_structure,
    read_structure_sanitised,
    resolve_structure_altlocs,
)
from equiflex.prep.process import process_ligands, process_pocket_residues
from equiflex.scoring.calibrated_readout import (
    VALID_SCORE_VARIANTS,
    CalibratedReadoutConfig,
)
from equiflex.scoring.score import DEFAULT_PMF_MDN_CHECKPOINT, MDNPoseScorer
from equiflex.scoring.single_features import are_backbone_shas_equivalent, sha256

from run_inference import (
    _VALID_SCHEDULES,
    _build_guidance_config,
    _build_sde_config,
    _sync_guidance_to_checkpoint,
    _write_trajectory_worker,
)
from select_pocket import detect_pocket_ions_from_coords

_POCKET_FILES = ('pocket.yaml', 'pocket_features.pt', 'esm3_embeddings.pt')
_SCORE_COLUMNS = ('lig_id', 'sample', 'genscore', 'mdn', 'physics_loss', 'error')
_LEGACY_SCORE_COLUMNS = ('lig_id', 'sample', 'vina', 'vinardo', 'physics_loss', 'error')
_PMF_EXTRA_COLUMNS = (
    'attractive_raw', 'vdw_clash_penalty', 'n_contacts', 'hetero_attractive', 'n_contacts_hetero',
)


def load_config(path: Path, limit_override: Optional[int], force_prepare: bool) -> Dict:
    """Read the HTS YAML and fill defaults; raises on missing required keys."""
    raw = yaml.safe_load(path.read_text())
    for key in ('checkpoint', 'receptor', 'ligands'):
        if key not in raw:
            raise ValueError(f'{path}: missing top-level key {key!r}')

    receptor = dict(raw['receptor'])
    if 'path' not in receptor:
        raise ValueError('receptor.path is required')
    if 'reference' not in receptor and 'residues' not in receptor:
        raise ValueError('receptor needs either reference (ccd/sdf) or residues')
    receptor['path'] = str(Path(receptor['path']).resolve())
    receptor.setdefault('pocket_cutoff', 5.0)
    receptor.setdefault('ions', 'auto')

    ligands = dict(raw['ligands'])
    if 'path' not in ligands:
        raise ValueError('ligands.path is required')
    ligands['path'] = str(Path(ligands['path']).resolve())
    ligands.setdefault('smiles_column', 'smiles')
    ligands.setdefault('name_column', 'name')
    ligands.setdefault('largest_fragment', True)
    ligands.setdefault('workers', 0)
    ligands.setdefault('unimol_batch_size', 128)
    ligands.setdefault('shard_size', 256)
    if limit_override is not None:
        ligands['limit'] = limit_override
    ligands.setdefault('limit', None)

    scoring = dict(raw.get('scoring') or {})

    # Default scorer: in-house PMF-MDN (pmf_hybrid) reusing FM q_chem
    mdn = dict(scoring.get('mdn') or {})
    mdn.setdefault('enabled', True)
    mdn.setdefault('checkpoint', str(DEFAULT_PMF_MDN_CHECKPOINT))
    mdn.setdefault('variant', 'pmf_hybrid')
    mdn['readout'] = CalibratedReadoutConfig.from_mapping(dict(mdn.get('readout') or {}))
    scoring['mdn'] = mdn
    if mdn['variant'] not in VALID_SCORE_VARIANTS:
        raise ValueError(
            f"scoring.mdn.variant must be one of {VALID_SCORE_VARIANTS}, got {mdn['variant']!r}"
        )

    genscore = dict(scoring.get('genscore') or {})
    genscore.setdefault('enabled', False)
    genscore.setdefault('model', 'GT_0.0_1')
    genscore.setdefault('cutoff', 10.0)
    genscore.setdefault('batch_size', 32)
    scoring['genscore'] = genscore

    if not genscore['enabled'] and not mdn['enabled']:
        raise ValueError('at least one of scoring.mdn or scoring.genscore must be enabled')

    scoring.setdefault('select_by', 'mdn' if mdn['enabled'] else 'genscore')
    if scoring['select_by'] not in ('genscore', 'mdn'):
        raise ValueError(
            f"scoring.select_by must be mdn or genscore, got {scoring['select_by']!r}"
        )
    if scoring['select_by'] == 'genscore' and not genscore['enabled']:
        raise ValueError('scoring.select_by=genscore but scoring.genscore.enabled is false')
    if scoring['select_by'] == 'mdn' and not mdn['enabled']:
        raise ValueError('scoring.select_by=mdn but scoring.mdn.enabled is false')

    schedule = raw.get('schedule', 'uniform')
    if schedule not in _VALID_SCHEDULES:
        raise ValueError(f'schedule {schedule!r} not in {list(_VALID_SCHEDULES)}')
    keep = raw.get('keep_samples', 'best')
    if keep not in ('best', 'all', 'coords'):
        raise ValueError(f"keep_samples must be best, all or coords, got {keep!r}")
    legacy_policy = str(raw.get('on_legacy_scores', 'refuse'))
    if legacy_policy not in ('refuse', 'keep', 'resample'):
        raise ValueError(f"on_legacy_scores must be refuse, keep or resample, got {legacy_policy!r}")

    return {
        'checkpoint': raw['checkpoint'],
        'output_root': Path(raw.get('output_root', './hts_output')),
        'device': raw.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'),
        'prep_device': raw.get('prep_device', raw.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')),
        'seed': int(raw.get('seed', 42)),
        'num_samples': int(raw.get('num_samples', 8)),
        'num_steps': int(raw.get('num_steps', 20)),
        'schedule': schedule,
        'return_trajectory': bool(raw.get('return_trajectory', False)),
        'trajectory_stride': int(raw.get('trajectory_stride', 1)),
        'trajectory_workers': int(raw.get('trajectory_workers', 4)),
        'keep_samples': keep,
        'coords_verify_cif': int(raw.get('coords_verify_cif', 0)),
        'save_qchem': bool(raw.get('save_qchem', False)),
        'on_legacy_scores': legacy_policy,
        'force_prepare': force_prepare or bool(raw.get('force_prepare', False)),
        'guidance': raw.get('guidance'),
        'sde': raw.get('sde'),
        'receptor': receptor,
        'ligands': ligands,
        'scoring': scoring,
    }


def _is_hetero(residue: gemmi.Residue) -> bool:
    info = gemmi.find_tabulated_residue(residue.name)
    return info is None or not (info.is_amino_acid() or info.is_water())


def reference_from_structure(
    receptor: Path, resname: str, chain: Optional[str], resnum: Optional[int],
) -> Tuple[np.ndarray, str, gemmi.Structure]:
    """Heavy-atom coords of the reference ligand residue in the template file."""
    st = read_structure_sanitised(str(receptor)).clone()
    st.remove_hydrogens()
    resolve_structure_altlocs(st)
    matches = []
    for ch in st[0]:
        for res in ch:
            if res.name.upper() != resname.upper():
                continue
            if chain is not None and ch.name != str(chain):
                continue
            if resnum is not None and res.seqid.num != int(resnum):
                continue
            matches.append((ch.name, res))
    if not matches:
        hetero = sorted({res.name for ch in st[0] for res in ch if _is_hetero(res)})
        raise ValueError(
            f'no residue {resname!r} in {receptor}'
            + (f' (chain={chain}, resnum={resnum})' if chain or resnum else '')
            + f'; hetero residues present: {hetero}'
        )
    labels = [f'{res.name} {cid}:{res.seqid.num}{res.seqid.icode.strip()}' for cid, res in matches]
    if len(matches) > 1:
        print(f'  reference {resname}: {len(matches)} copies {labels}, using {labels[0]} '
              f'(set receptor.reference.chain / resnum to choose)')
    chain_name, res = matches[0]
    coords = np.array(
        [[a.pos.x, a.pos.y, a.pos.z] for a in res if a.occ > 0.0],
        dtype=np.float32,
    )
    if len(coords) == 0:
        coords = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in res], dtype=np.float32)

    ref_st = gemmi.Structure()
    model = gemmi.Model('1')
    ref_chain = gemmi.Chain(chain_name)
    ref_chain.add_residue(res)
    model.add_chain(ref_chain)
    ref_st.add_model(model)
    return coords, labels[0], ref_st


def reference_from_sdf(path: Path) -> Tuple[np.ndarray, str]:
    mol = Chem.MolFromMolFile(str(path))
    if mol is None:
        raise ValueError(f'failed to parse reference ligand {path}')
    return mol.GetConformer().GetPositions().astype(np.float32), f'{path.name} ({mol.GetNumAtoms()} atoms)'


def prepare_receptor(receptor_cfg: Dict, out_dir: Path, device: str, force: bool) -> Dict:
    """Featurise the pocket once. Reused from *out_dir* when its inputs match."""
    meta_path = out_dir / 'pocket.yaml'
    if not force and all((out_dir / f).exists() for f in _POCKET_FILES):
        meta = yaml.safe_load(meta_path.read_text())
        if meta.get('inputs') == receptor_cfg:
            print(f'  reusing pocket from {out_dir} ({meta["n_residues"]} residues, ions={meta["ions"]})')
            return {
                'features': torch.load(out_dir / 'pocket_features.pt', weights_only=False),
                'esm': torch.load(out_dir / 'esm3_embeddings.pt', weights_only=False),
                'ions': list(meta['ions']),
                'residues': meta['residues'],
            }
        print('  pocket inputs changed, re-featurising')
    out_dir.mkdir(parents=True, exist_ok=True)

    receptor = Path(receptor_cfg['path'])
    cutoff = float(receptor_cfg['pocket_cutoff'])
    protein_data = parse_structure(receptor)
    if not protein_data:
        raise RuntimeError(f'failed to parse receptor {receptor}')

    ref_coords, ref_label = None, None
    reference = receptor_cfg.get('reference')
    if reference:
        if 'sdf' in reference:
            ref_coords, ref_label = reference_from_sdf(Path(reference['sdf']))
        else:
            resname = reference.get('ccd') or reference.get('resname')
            if not resname:
                raise ValueError('receptor.reference needs ccd (residue name) or sdf')
            ref_coords, ref_label, ref_st = reference_from_structure(
                receptor, resname, reference.get('chain'), reference.get('resnum'),
            )
            ref_st.write_pdb(str(out_dir / 'reference_ligand.pdb'))
        print(f'  reference ligand: {ref_label}, {len(ref_coords)} heavy atoms')

    if receptor_cfg.get('residues'):
        chain_residues = parse_residues_spec(receptor_cfg['residues'])
        pocket_data, sequence_data = select_pocket_by_residues(protein_data, chain_residues)
    else:
        pocket_data, sequence_data = get_pocket_residues(
            protein_data, [{'coords': ref_coords}], pocket_cutoff=cutoff,
        )
    pocket_data = {c: r for c, r in pocket_data.items() if r}
    if not pocket_data:
        raise RuntimeError('no pocket residues selected')
    residues = {c: sorted({int(r['resnum']) for r in rs}) for c, rs in pocket_data.items()}
    n_residues = sum(len(v) for v in residues.values())
    print(f'  pocket: {n_residues} residues on chain(s) {list(residues)} (cutoff {cutoff} A)')

    ions_cfg = receptor_cfg['ions']
    if ions_cfg == 'auto':
        ions = detect_pocket_ions_from_coords(receptor, ref_coords, cutoff) if ref_coords is not None else []
    else:
        ions = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in (ions_cfg or [])]
    if ions:
        print(f'  ions: {ions}')

    pocket_residues = overwrite_coords_on_reference_data(pocket_data)
    pocket_features = process_pocket_residues(pocket_residues)
    if pocket_features is None:
        raise RuntimeError('failed to featurise pocket residues')

    print('  ESM3 embeddings...')
    esm = ESM3Extractor(device=device)
    pocket_embeddings = esm.extract_pocket_embeddings(sequence_data, pocket_residues, system_dir=out_dir)
    esm_emb = torch.stack([
        pocket_embeddings.get((cid, rn, eid), torch.zeros(1536))
        for cid, _, rn, eid in pocket_features['residue_keys']
    ])
    del esm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    torch.save(pocket_features, out_dir / 'pocket_features.pt')
    torch.save(esm_emb, out_dir / 'esm3_embeddings.pt')
    meta = {
        'inputs': receptor_cfg,
        'reference_label': ref_label,
        'residues': residues,
        'ions': ions,
        'n_residues': n_residues,
        'n_atoms': int(pocket_features['coords'].shape[0]),
        'pocket_provenance': f'cutoff={cutoff} selector=equiflex.prep.parse.get_pocket_residues',
    }
    meta_path.write_text(yaml.safe_dump(meta, sort_keys=False, default_flow_style=None, width=120))
    return {'features': pocket_features, 'esm': esm_emb, 'ions': ions, 'residues': residues}


def read_library(path: Path, smiles_column: str, name_column: Optional[str],
                 limit: Optional[int]) -> List[Tuple[str, str]]:
    """``[(name, smiles), ...]`` from .smi/.txt, .csv/.tsv or .sdf."""
    suffix = path.suffix.lower()
    entries: List[Tuple[str, str]] = []
    if suffix in ('.smi', '.txt', '.ism'):
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(None, 1)
            entries.append((parts[1].strip() if len(parts) > 1 else '', parts[0]))
    elif suffix in ('.csv', '.tsv'):
        df = pd.read_csv(path, sep='\t' if suffix == '.tsv' else ',', keep_default_na=False)
        if smiles_column not in df.columns:
            raise ValueError(f'{path}: no column {smiles_column!r} (columns: {list(df.columns)})')
        names = df[name_column].astype(str) if name_column in df.columns else [''] * len(df)
        entries = list(zip(names, df[smiles_column].astype(str)))
    elif suffix == '.sdf':
        for mol in Chem.SDMolSupplier(str(path)):
            if mol is None:
                entries.append(('', ''))
            else:
                entries.append((mol.GetProp('_Name') if mol.HasProp('_Name') else '', Chem.MolToSmiles(mol)))
    else:
        raise ValueError(f'unsupported library format {suffix}; use .smi/.txt, .csv/.tsv or .sdf')
    if limit is not None:
        entries = entries[:limit]
    if not entries:
        raise ValueError(f'{path}: no ligands read')
    return entries


def ligand_id(idx: int, name: str) -> str:
    safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', name).strip('_')[:40]
    return f'{idx:06d}_{safe}' if safe else f'{idx:06d}'


def _worker_init():
    torch.set_num_threads(1)
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')


def _featurize_ligand_worker(job):
    """Conformer + features for one library entry; returns ``(idx, record | None, error)``."""
    idx, smiles, ions, largest_fragment = job
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError('RDKit cannot parse SMILES')
        if largest_fragment:
            mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
        ligands = [build_ligand_from_smiles(Chem.MolToSmiles(mol))]
        ligands.extend(build_ion_ligand(ion) for ion in ions)
        features = process_ligands(ligands)
        return idx, {'ligands': ligands, 'features': features, 'smiles': ligands[0]['smiles']}, None
    except Exception as exc:
        return idx, None, repr(exc)


def _embed_shard(unimol: UniMolExtractor, records: List[Dict], ions: List[str],
                 ion_cache: Dict[str, torch.Tensor], batch_size: int) -> None:
    """Attach ``unimol`` ([n_atoms_total, 1536]) and ``unimol_status`` to every record in place."""
    for ion in ions:
        if ion not in ion_cache:
            atoms = build_ion_ligand(ion)['atoms']
            (emb,), (status,) = unimol.extract_batch([ion], [atoms], return_status=True)
            if emb is None:
                print(f'  ion {ion}: UniMol {status}, using zero embedding')
            ion_cache[ion] = emb if emb is not None else torch.zeros(len(atoms), 1536)

    main_embs: List[Optional[torch.Tensor]] = []
    statuses: List[str] = []
    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        embs, chunk_status = unimol.extract_batch(
            [r['ligands'][0]['smiles'] for r in chunk],
            [r['ligands'][0]['atoms'] for r in chunk],
            return_status=True,
        )
        main_embs.extend(embs)
        statuses.extend(chunk_status)
    for record, emb, status in zip(records, main_embs, statuses):
        n_main = len(record['ligands'][0]['atoms'])
        record['unimol_status'] = status
        parts = [emb if emb is not None else torch.zeros(n_main, 1536)]
        parts.extend(ion_cache[ion] for ion in ions)
        record['unimol'] = torch.cat(parts)


def prepare_ligands(lig_cfg: Dict, entries: List[Tuple[str, str]], out_dir: Path,
                    ions: List[str], force: bool, device: str) -> Tuple[pd.DataFrame, Set[str]]:
    """Featurise the library into ``shard_XXXX.pt`` files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_size = int(lig_cfg['shard_size'])
    n_shards = math.ceil(len(entries) / shard_size)
    signature = {'largest_fragment': bool(lig_cfg['largest_fragment']),
                 'shard_size': shard_size, 'ions': ions}
    sig_path = out_dir / 'library.yaml'
    manifest_path = out_dir / 'manifest.csv'

    rows: List[Dict] = []
    if not force and sig_path.exists() and manifest_path.exists():
        if yaml.safe_load(sig_path.read_text()) != signature:
            raise RuntimeError(
                f'{out_dir} was prepared with different settings ({sig_path}: '
                f'largest_fragment / shard_size / ions); pass --force-prepare or use a new output_root'
            )
        rows = pd.read_csv(manifest_path, keep_default_na=False).to_dict('records')

    def shard_is_current(k: int) -> bool:
        if not (out_dir / f'shard_{k:04d}.pt').exists():
            return False
        have = sorted((int(r['idx']), str(r['input_smiles'])) for r in rows if int(r['shard']) == k)
        want = [(i, entries[i][1]) for i in range(k * shard_size, min((k + 1) * shard_size, len(entries)))]
        return have == want

    pending = [k for k in range(n_shards) if force or not shard_is_current(k)]
    old_smiles = {r['lig_id']: str(r['input_smiles']) for r in rows}
    rows = [r for r in rows if int(r['shard']) not in pending and int(r['shard']) < n_shards]
    print(f'  {len(entries)} ligands in {n_shards} shard(s) of {shard_size}; '
          f'{n_shards - len(pending)} ready, {len(pending)} to prepare')
    stale: Set[str] = set()
    if not pending:
        return pd.DataFrame(rows), stale

    sig_path.write_text(yaml.safe_dump(signature, sort_keys=False))
    workers = int(lig_cfg['workers']) or max(1, (os.cpu_count() or 2) - 2)
    unimol: Optional[UniMolExtractor] = None
    ion_cache: Dict[str, torch.Tensor] = {}
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_worker_init) as pool:
        for k in pending:
            t0 = time.perf_counter()
            lo, hi = k * shard_size, min((k + 1) * shard_size, len(entries))
            jobs = [(i, entries[i][1], ions, bool(lig_cfg['largest_fragment'])) for i in range(lo, hi)]
            results = list(tqdm(pool.map(_featurize_ligand_worker, jobs, chunksize=4),
                                total=len(jobs), desc=f'shard {k} conformers', leave=False))
            records = []
            for idx, record, error in results:
                name = entries[idx][0] or f'lig{idx}'
                row = {'idx': idx, 'lig_id': ligand_id(idx, name), 'name': name,
                       'input_smiles': entries[idx][1], 'smiles': '', 'shard': k,
                       'n_atoms': 0, 'unimol_status': '', 'error': error or ''}
                if record is not None:
                    record.update(idx=idx, lig_id=row['lig_id'], name=name)
                    row['smiles'] = record['smiles']
                    row['n_atoms'] = len(record['ligands'][0]['atoms'])
                    records.append(record)
                rows.append(row)
                if force or old_smiles.get(row['lig_id']) != row['input_smiles']:
                    stale.add(row['lig_id'])
            if records:
                if unimol is None:
                    print('  loading UniMol...')
                    unimol = UniMolExtractor(
                        model_size='1.1B', use_cuda=not str(device).startswith('cpu'),
                    )
                _embed_shard(unimol, records, ions, ion_cache, int(lig_cfg['unimol_batch_size']))
                by_id = {r['lig_id']: r for r in records}
                for row in rows:
                    if row['lig_id'] in by_id:
                        row['unimol_status'] = by_id[row['lig_id']]['unimol_status']
            torch.save(records, out_dir / f'shard_{k:04d}.pt')
            manifest = pd.DataFrame(rows).sort_values('idx')
            manifest.to_csv(manifest_path, index=False)
            n_fail = sum(1 for _, r, _ in results if r is None)
            print(f'  shard {k}: {len(records)} ligands featurised, {n_fail} failed, '
                  f'{time.perf_counter() - t0:.0f}s')
    del unimol
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pd.DataFrame(rows).sort_values('idx'), stale


def load_sampler(checkpoint: str, device: str, guidance_cfg, guidance_explicit) -> FlowMatchingSampler:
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
        print(f"  applied EMA weights (decay={ckpt['ema_state_dict']['decay']})")
    del ckpt
    sampler = FlowMatchingSampler(trainer.model, device=device)
    del trainer
    return sampler


def _write_coords_pack(lig_dir: Path, record: Dict, results: Dict, overlay_idx: np.ndarray,
                       samples: List[int]) -> None:
    """keep_samples=coords: compact ``pack.npz`` + ``ligands.sdf`` per ligand."""
    lig_dir.mkdir(parents=True, exist_ok=True)
    com = torch.as_tensor(results['backbone_com']).detach().cpu()
    xyz = np.stack([
        (torch.as_tensor(results['rec_coords_final'][b]).detach().cpu() + com).numpy().astype(np.float64)[overlay_idx]
        for b in samples
    ]).astype(np.float32)
    sdf_tmp = lig_dir / 'ligands.sdf.tmp'
    one = lig_dir / 'one.sdf.tmp'
    with open(sdf_tmp, 'w') as out:
        for b in samples:
            write_ligand_sdf(record['ligands'][0], results['lig_coords_final'][b], results['backbone_com'], one)
            txt = one.read_text()
            out.write(txt if txt.endswith('$$$$\n') else txt.rstrip('\n') + '\n$$$$\n')
    one.unlink(missing_ok=True)
    sdf_tmp.replace(lig_dir / 'ligands.sdf')
    pack_tmp = lig_dir / 'pack.tmp.npz'
    extra = {}
    uid = np.asarray(record['features']['ligand_uid_vec'])
    het = np.flatnonzero(uid != (0 if (uid == 0).any() else uid.min()))
    if len(het):
        extra['het_xyz'] = np.stack([
            (torch.as_tensor(results['lig_coords_final'][b]).detach().cpu() + com).numpy().astype(np.float64)[het]
            for b in samples
        ]).astype(np.float32)
        extra['het_idx'] = het.astype(np.int32)
    np.savez(pack_tmp, rec_xyz=xyz, samples=np.asarray(samples, dtype=np.int32), **extra)
    pack_tmp.replace(lig_dir / 'pack.npz')


def _handle_legacy_scores(scores_path: Path, poses_root: Path, policy: str) -> None:
    """Handle scores.csv from pre-PMF runs if encountered."""
    if not scores_path.exists() or scores_path.stat().st_size == 0:
        return
    with scores_path.open() as fh:
        header = tuple(fh.readline().strip().split(','))
    if header == _SCORE_COLUMNS:
        return
    if header != _LEGACY_SCORE_COLUMNS:
        raise ValueError(f'{scores_path}: unexpected header {list(header)}')
    if policy == 'refuse':
        raise ValueError(
            f'{scores_path} has legacy vina/vinardo columns; set on_legacy_scores to '
            f'keep or resample'
        )
    df = pd.read_csv(scores_path, keep_default_na=False)
    lig_ids = sorted(set(df['lig_id'].astype(str)))
    if policy == 'keep':
        if (df['vina'].astype(str) != '').any() or (df['vinardo'].astype(str) != '').any():
            raise ValueError(f'{scores_path}: vina/vinardo hold values; refusing to relabel')
        lines = scores_path.read_text().split('\n')
        lines[0] = ','.join(_SCORE_COLUMNS)
        tmp = scores_path.with_suffix('.csv.tmp')
        tmp.write_text('\n'.join(lines))
        os.replace(tmp, scores_path)
        print(f'  legacy scores.csv relabelled ({len(lig_ids)} ligands)')
        return
    print(f'  legacy scores.csv: discarding {len(lig_ids)} ligands to sample again')
    for lig_id in lig_ids:
        shutil.rmtree(poses_root / lig_id, ignore_errors=True)
    scores_path.unlink()


def _init_qchem_dir(qdir: Path, cfg: Dict) -> None:
    """Initialize qchem/meta.json and refuse to mix checkpoints in one directory."""
    ckpt = Path(cfg['checkpoint'])
    sha = sha256(ckpt)
    meta = {
        'run_dir': str(cfg['output_root'].resolve()),
        'extractor': {
            'checkpoint': str(ckpt),
            'checkpoint_sha256': sha,
            'representation': 'q_chem',
            'dtype': 'float16',
        },
    }
    qdir.mkdir(parents=True, exist_ok=True)
    meta_path = qdir / 'meta.json'
    if meta_path.exists():
        prev = json.loads(meta_path.read_text())
        prev_sha = prev.get('extractor', {}).get('checkpoint_sha256')
        if not are_backbone_shas_equivalent(sha, prev_sha):
            raise ValueError(f'{meta_path} belongs to a different checkpoint')
    else:
        meta_path.write_text(json.dumps(meta, indent=2))


def _write_qchem(qdir: Path, lig_id: str, rec_q: torch.Tensor, lig_q: torch.Tensor) -> None:
    rec_np = rec_q.detach().cpu().numpy().astype(np.float16)
    lig_np = lig_q.detach().cpu().numpy().astype(np.float16)
    if not np.isfinite(rec_np).all() or not np.isfinite(lig_np).all():
        raise ValueError('nonfinite q_chem')
    tmp = qdir / f'{lig_id}.tmp.npz'
    np.savez(tmp, rec_single=rec_np, lig_single=lig_np)
    os.replace(tmp, qdir / f'{lig_id}.npz')


def write_ranking(out_root: Path, manifest: pd.DataFrame, score_rows: List[Dict],
                  ligand_meta: Dict[str, Dict], select_by: str = 'mdn',
                  keep_samples: str = 'best') -> Optional[pd.DataFrame]:
    """Build ``ranking.csv`` sorted descending by each ligand's best pose score."""
    scores = pd.DataFrame(score_rows, columns=list(_SCORE_COLUMNS))
    for col in ('genscore', 'mdn', 'physics_loss'):
        scores[col] = pd.to_numeric(scores[col], errors='coerce')
    if select_by not in scores.columns or not np.isfinite(scores[select_by]).any():
        return None
    ok = scores[np.isfinite(scores[select_by])]
    if ok.empty:
        return None
    cols = ['lig_id', 'sample', 'genscore', 'mdn', 'physics_loss']
    picked = ok.groupby('lig_id')[select_by]
    best = ok.loc[picked.idxmax(), cols]
    best = best.rename(columns={
        'sample': 'best_sample',
        'genscore': 'genscore_best',
        'mdn': 'mdn_best',
        'physics_loss': 'physics_best',
    })
    agg = ok.groupby('lig_id').agg(
        genscore_mean=('genscore', 'mean'),
        mdn_mean=('mdn', 'mean'),
        n_scored=(select_by, 'size'),
    ).reset_index()
    ranking = (
        manifest[['lig_id', 'name', 'smiles', 'n_atoms']]
        .merge(best, on='lig_id')
        .merge(agg, on='lig_id')
        .sort_values([f'{select_by}_best', 'lig_id'], ascending=[False, True])
        .reset_index(drop=True)
    )
    ranking.insert(0, 'rank', np.arange(1, len(ranking) + 1))
    ranking['inference_s'] = [ligand_meta.get(l, {}).get('inference_s') for l in ranking['lig_id']]
    if keep_samples == 'coords':
        ranking['pose'] = [
            str(out_root / 'poses' / l / 'ligands.sdf') for l in ranking['lig_id']
        ]
    else:
        ranking['pose'] = [
            str(out_root / 'poses' / l / f'sample_{int(s)}' / 'ligand.sdf')
            for l, s in zip(ranking['lig_id'], ranking['best_sample'])
        ]
    ranking.to_csv(out_root / 'ranking.csv', index=False)
    return ranking


def run_screen(cfg: Dict, pocket: Dict, manifest: pd.DataFrame, stale: Set[str],
               sampler: FlowMatchingSampler, guidance_cfg, sde_cfg) -> Dict:
    out_root: Path = cfg['output_root']
    poses_root = out_root / 'poses'
    scores_path = out_root / 'scores.csv'
    errors_path = out_root / 'errors.tsv'
    receptor_path = Path(cfg['receptor']['path'])
    scoring = cfg['scoring']
    select_by = scoring['select_by']
    num_samples = cfg['num_samples']

    genscore_cfg = scoring.get('genscore') or {}
    gs_scorer = None
    if genscore_cfg.get('enabled'):
        from equiflex.inference.genscore_scoring import GenScoreScorer
        gs_scorer = GenScoreScorer(
            model_name=genscore_cfg['model'],
            device=getattr(sampler, 'device', 'cuda'),
            cutoff=genscore_cfg['cutoff'],
        )
        print(f"  GenScore: model {genscore_cfg['model']}, pocket cut per pose from the "
              f"predicted receptor ({genscore_cfg['cutoff']} A)")

    mdn_cfg = scoring.get('mdn') or {}
    mdn_scorer: Optional[MDNPoseScorer] = None
    mdn_single_source_sha256: Optional[str] = None
    if mdn_cfg.get('enabled'):
        mdn_scorer = MDNPoseScorer(
            Path(mdn_cfg['checkpoint']),
            device=getattr(sampler, 'device', 'cuda'),
        )
        sampler_sha = sha256(Path(cfg['checkpoint']))
        expected_sha = mdn_scorer.model.cfg.single_source_sha256
        if not are_backbone_shas_equivalent(sampler_sha, expected_sha):
            raise ValueError(
                'Generation checkpoint differs from the frozen-single PMF-MDN backbone'
            )
        mdn_single_source_sha256 = sampler_sha
        print(
            f"  PMF-MDN: {mdn_cfg['checkpoint']}, variant {mdn_cfg['variant']}, "
            f"reusing FM q_chem against each pose's own predicted receptor"
        )

    score_rows: List[Dict] = []
    _handle_legacy_scores(scores_path, poses_root, cfg['on_legacy_scores'])
    if scores_path.exists():
        score_rows = pd.read_csv(scores_path, keep_default_na=False).to_dict('records')
    invalidated = {r['lig_id'] for r in score_rows} & stale
    if invalidated:
        print(f'  {len(invalidated)} ligands re-featurised: discarding their poses and scores')
        score_rows = [r for r in score_rows if r['lig_id'] not in invalidated]
        pd.DataFrame(score_rows, columns=list(_SCORE_COLUMNS)).to_csv(scores_path, index=False)
        for lig_id in invalidated:
            shutil.rmtree(poses_root / lig_id, ignore_errors=True)
    done = {r['lig_id'] for r in score_rows}
    todo = manifest[(manifest['error'] == '') & ~manifest['lig_id'].isin(done)]
    print(f'  {len(todo)} ligands to screen ({len(done)} already scored, '
          f'{int((manifest["error"] != "").sum())} failed featurisation)')

    scores_file = scores_path.open('a', newline='')
    writer = csv.DictWriter(scores_file, fieldnames=list(_SCORE_COLUMNS))
    if scores_path.stat().st_size == 0:
        writer.writeheader()
    errors_file = errors_path.open('a')

    pmf_file = pmf_writer = None
    pmf_cols: List[str] = []
    if mdn_scorer is not None:
        pmf_cols = ['lig_id', 'sample', *VALID_SCORE_VARIANTS, *_PMF_EXTRA_COLUMNS]
        pmf_path = out_root / 'pmf_variants.csv'
        pmf_file = pmf_path.open('a', newline='')
        pmf_writer = csv.DictWriter(pmf_file, fieldnames=pmf_cols)
        if pmf_path.stat().st_size == 0:
            pmf_writer.writeheader()

    qchem_dir: Optional[Path] = None
    if cfg['save_qchem']:
        qchem_dir = out_root / 'qchem'
        _init_qchem_dir(qchem_dir, cfg)

    overlay_idx = None
    verify_left = [cfg['coords_verify_cif']]
    if cfg['keep_samples'] == 'coords':
        overlay_rows, overlay_idx = pocket_overlay_plan(receptor_path, pocket['features'])
        out_root.mkdir(parents=True, exist_ok=True)
        with open(out_root / 'overlay_atoms.csv', 'w', newline='') as fh:
            ow = csv.writer(fh)
            ow.writerow(['chain', 'resname', 'resseq', 'icode', 'atom'])
            ow.writerows(overlay_rows)
        print(f'  coords output: {len(overlay_rows)} receptor atoms per pose '
              f'-> {out_root / "overlay_atoms.csv"}')

    def log_error(lig_id: str, stage_name: str, message: str) -> None:
        errors_file.write(f'{lig_id}\t{stage_name}\t{message}\n')
        errors_file.flush()

    ligand_meta: Dict[str, Dict] = {}
    traj_futures: List[Future] = []
    stage = {
        'sample_s': 0.0,
        'write_s': 0.0,
        'genscore_s': 0.0,
        'mdn_s': 0.0,
        'complex_s': 0.0,
        'n_poses': 0,
    }

    scratch_dir = Path(tempfile.mkdtemp(prefix='hts_poses_')) if gs_scorer is not None else None
    traj_pool: Optional[ProcessPoolExecutor] = None
    if cfg['return_trajectory']:
        traj_workers = int(cfg['trajectory_workers']) or min(num_samples, max(1, os.cpu_count() or 1))
        traj_pool = ProcessPoolExecutor(
            max(1, traj_workers),
            mp_context=multiprocessing.get_context('spawn'),
            initializer=_worker_init,
        )

    shards = sorted(todo['shard'].unique())
    t_start = time.perf_counter()
    n_done = 0
    try:
        for shard_idx in shards:
            records = torch.load(out_root / 'ligands' / f'shard_{int(shard_idx):04d}.pt', weights_only=False)
            wanted = set(todo.loc[todo['shard'] == shard_idx, 'lig_id'])
            for record in tqdm([r for r in records if r['lig_id'] in wanted],
                               desc=f'shard {shard_idx} sampling', leave=False):
                lig_id = record['lig_id']
                try:
                    data = assemble_system_data(
                        record['features'], pocket['features'], pocket['esm'], record['unimol'],
                    )
                    t0 = time.perf_counter()
                    results = sampler.sample(
                        data=data,
                        num_samples=num_samples,
                        num_steps=cfg['num_steps'],
                        schedule=cfg['schedule'],
                        seed=cfg['seed'],
                        return_trajectory=cfg['return_trajectory'],
                        guidance=guidance_cfg,
                        sde=sde_cfg,
                        progress=False,
                        return_chemistry_single=(mdn_single_source_sha256 is not None) or (qchem_dir is not None),
                        return_chemistry_pair=False,
                    )
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    inference_s = time.perf_counter() - t0
                    stage['sample_s'] += inference_s
                    stage['n_poses'] += num_samples

                    physics = results.get('physics_loss')
                    physics_vals = [
                        float(physics[b]) if physics is not None else None
                        for b in range(num_samples)
                    ]
                    ligand_meta[lig_id] = {'inference_s': round(inference_s, 3)}

                    gs_scores: List[Optional[float]] = [None] * num_samples
                    pose_errors: List[List[str]] = [[] for _ in range(num_samples)]

                    if gs_scorer is not None and scratch_dir is not None:
                        t_write = time.perf_counter()
                        pose_pairs = []
                        pdb_paths = []
                        for b in range(num_samples):
                            pdb_path = write_protein_pdb(
                                pocket['features'],
                                results['rec_coords_final'][b],
                                results['backbone_com'],
                                scratch_dir / f'{lig_id}_s{b}.pdb',
                                protein_path=receptor_path,
                            )
                            sdf_path = write_ligand_sdf(
                                record['ligands'][0],
                                results['lig_coords_final'][b],
                                results['backbone_com'],
                                scratch_dir / f'{lig_id}_s{b}.sdf',
                            )
                            lig_mol = Chem.MolFromMolFile(str(sdf_path), removeHs=False, sanitize=True)
                            pdb_paths.append(pdb_path)
                            pose_pairs.append((pdb_path, lig_mol))
                        stage['write_s'] += time.perf_counter() - t_write

                        t_gs = time.perf_counter()
                        try:
                            gs_scores = gs_scorer.score_poses(
                                pose_pairs, batch_size=genscore_cfg['batch_size'],
                            )
                            for b, val in enumerate(gs_scores):
                                if val is None:
                                    reason = gs_scorer.failures.pop(str(pdb_paths[b]), 'GenScore returned None')
                                    pose_errors[b].append(f'genscore: {reason}')
                        except Exception as exc:
                            gs_scores = [None] * num_samples
                            log_error(lig_id, 'genscore', repr(exc))
                            for b in range(num_samples):
                                pose_errors[b].append(f'genscore: {exc!r}')
                        stage['genscore_s'] += time.perf_counter() - t_gs

                    mdn_scores: List[Optional[float]] = [None] * num_samples
                    mdn_variants = None
                    if mdn_scorer is not None:
                        t_mdn = time.perf_counter()
                        try:
                            sc = mdn_scorer.score(
                                pocket['features'], pocket['esm'], record['features'],
                                record['unimol'], results['rec_coords_final'],
                                results['lig_coords_final'],
                                cached_single=(results['rec_q_chem'], results['lig_q_chem'])
                                              if mdn_single_source_sha256 is not None else None,
                                single_source_sha256=mdn_single_source_sha256,
                                calibrated_cfg=mdn_cfg['readout'],
                                physics_loss=physics,
                            )
                            mdn_scores = [float(v) for v in sc[mdn_cfg['variant']]]
                            mdn_variants = sc
                        except Exception as exc:
                            mdn_scores = [None] * num_samples
                            log_error(lig_id, 'mdn', repr(exc))
                            for b in range(num_samples):
                                pose_errors[b].append(f'mdn: {exc!r}')
                        stage['mdn_s'] += time.perf_counter() - t_mdn

                    if mdn_variants is not None and pmf_writer is not None:
                        for b in range(num_samples):
                            pmf_writer.writerow({
                                'lig_id': lig_id,
                                'sample': b,
                                **{k: float(mdn_variants[k][b]) for k in pmf_cols[2:]},
                            })
                        pmf_file.flush()

                    if qchem_dir is not None:
                        try:
                            _write_qchem(qchem_dir, lig_id, results['rec_q_chem'], results['lig_q_chem'])
                        except Exception as exc:
                            log_error(lig_id, 'qchem', repr(exc))

                    if cfg['keep_samples'] == 'coords':
                        try:
                            t_cx = time.perf_counter()
                            _write_coords_pack(
                                poses_root / lig_id, record, results, overlay_idx,
                                list(range(num_samples)),
                            )
                            if verify_left[0] > 0:
                                verify_left[0] -= 1
                                for b in range(num_samples):
                                    vdir = poses_root / lig_id / 'verify' / f'sample_{b}'
                                    vdir.mkdir(parents=True, exist_ok=True)
                                    write_ligand_sdf(
                                        record['ligands'][0], results['lig_coords_final'][b],
                                        results['backbone_com'], vdir / 'ligand.sdf',
                                    )
                                    write_complex_cif(
                                        pocket['features'], record['features'],
                                        results['rec_coords_final'][b],
                                        results['lig_coords_final'][b],
                                        results['backbone_com'],
                                        vdir / 'complex.cif', protein_path=receptor_path,
                                    )
                            stage['complex_s'] += time.perf_counter() - t_cx
                        except Exception as exc:
                            log_error(lig_id, 'write_pack', repr(exc))
                            if scratch_dir is not None:
                                for b in range(num_samples):
                                    (scratch_dir / f'{lig_id}_s{b}.pdb').unlink(missing_ok=True)
                                    (scratch_dir / f'{lig_id}_s{b}.sdf').unlink(missing_ok=True)
                            continue

                    rows: List[Dict] = []
                    for b in range(num_samples):
                        err_str = '; '.join(pose_errors[b]) if pose_errors[b] else None
                        if err_str:
                            log_error(lig_id, 'score', f'sample_{b}: {err_str}')
                        row = {
                            'lig_id': lig_id,
                            'sample': b,
                            'genscore': gs_scores[b],
                            'mdn': mdn_scores[b],
                            'physics_loss': physics_vals[b],
                            'error': err_str,
                        }
                        writer.writerow({k: ('' if row[k] is None else row[k]) for k in _SCORE_COLUMNS})
                        score_rows.append(row)
                        rows.append(row)
                    scores_file.flush()

                    scored_finite = [
                        r for r in rows
                        if r.get(select_by) is not None and math.isfinite(float(r[select_by]))
                    ]
                    if cfg['keep_samples'] == 'best' and scored_finite:
                        best_sample = max(scored_finite, key=lambda r: float(r[select_by]))['sample']
                        keep = {best_sample}
                    else:
                        keep = set(range(num_samples))

                    for b in (sorted(keep) if cfg['keep_samples'] != 'coords' else []):
                        sample_dir = poses_root / lig_id / f'sample_{b}'
                        try:
                            t_cx = time.perf_counter()
                            sample_dir.mkdir(parents=True, exist_ok=True)
                            if scratch_dir is not None and (scratch_dir / f'{lig_id}_s{b}.sdf').exists():
                                shutil.copyfile(
                                    scratch_dir / f'{lig_id}_s{b}.sdf',
                                    sample_dir / 'ligand.sdf',
                                )
                            else:
                                write_ligand_sdf(
                                    record['ligands'][0],
                                    results['lig_coords_final'][b],
                                    results['backbone_com'],
                                    sample_dir / 'ligand.sdf',
                                )
                            write_complex_cif(
                                pocket['features'],
                                record['features'],
                                results['rec_coords_final'][b],
                                results['lig_coords_final'][b],
                                results['backbone_com'],
                                sample_dir / 'complex.cif',
                                protein_path=receptor_path,
                            )
                            stage['complex_s'] += time.perf_counter() - t_cx
                            if (
                                traj_pool is not None
                                and cfg['return_trajectory']
                                and results.get('rec_trajectory') is not None
                            ):
                                traj_futures.append(traj_pool.submit(
                                    _write_trajectory_worker,
                                    (
                                        b,
                                        pocket['features'],
                                        record['features'],
                                        results['rec_trajectory'][b],
                                        results['lig_trajectory'][b],
                                        results['backbone_com'],
                                        sample_dir / 'trajectory_complex.cif',
                                        receptor_path,
                                        cfg['trajectory_stride'],
                                    ),
                                ))
                        except Exception as exc:
                            log_error(lig_id, 'write_complex', repr(exc))

                    if scratch_dir is not None:
                        for b in range(num_samples):
                            (scratch_dir / f'{lig_id}_s{b}.pdb').unlink(missing_ok=True)
                            (scratch_dir / f'{lig_id}_s{b}.sdf').unlink(missing_ok=True)

                    n_done += 1
                except Exception as exc:
                    log_error(lig_id, 'sample', repr(exc))
                    print(f'  [FAIL] {lig_id}: {exc}')
                    if scratch_dir is not None:
                        for b in range(num_samples):
                            (scratch_dir / f'{lig_id}_s{b}.pdb').unlink(missing_ok=True)
                            (scratch_dir / f'{lig_id}_s{b}.sdf').unlink(missing_ok=True)

            elapsed = time.perf_counter() - t_start
            rate = n_done / elapsed * 60 if elapsed > 0 else 0.0
            print(f'  shard {shard_idx} sampled: {n_done}/{len(todo)} ligands, {rate:.1f} ligands/min')
            write_ranking(out_root, manifest, score_rows, ligand_meta, select_by, cfg['keep_samples'])

        for future in traj_futures:
            try:
                future.result()
            except Exception as exc:
                log_error('-', 'trajectory', repr(exc))
    finally:
        if traj_pool is not None:
            traj_pool.shutdown(wait=True)
        scores_file.close()
        errors_file.close()
        if pmf_file is not None:
            pmf_file.close()
        if scratch_dir is not None:
            shutil.rmtree(scratch_dir, ignore_errors=True)

    ranking = write_ranking(out_root, manifest, score_rows, ligand_meta, select_by, cfg['keep_samples'])

    n = max(stage['n_poses'], 1)
    wall = (
        stage['sample_s']
        + stage['write_s']
        + stage['genscore_s']
        + stage['mdn_s']
        + stage['complex_s']
    )
    print('\n  stage breakdown (main process, ms/pose):')
    for key in ('sample_s', 'write_s', 'genscore_s', 'mdn_s', 'complex_s'):
        print(f"    {key:<11} {stage[key]:8.1f}s  {stage[key] / n * 1000:7.2f} ms  "
              f"{stage[key] / max(wall, 1e-9) * 100:5.1f}%")
    print(f"    {'(total)':<11} {wall:8.1f}s  {wall / n * 1000:7.2f} ms")

    print(f'\n  scores : {scores_path}')
    if ranking is None:
        print('  no scored poses; see errors.tsv')
        return stage
    print(f'  ranking: {out_root / "ranking.csv"} ({len(ranking)} ligands)')
    cols = [
        c for c in ('rank', 'lig_id', 'mdn_best', 'mdn_mean', 'genscore_best', 'physics_best', 'smiles')
        if c in ranking and ranking[c].notna().any()
    ]
    print(ranking[cols].head(10).to_string(index=False))
    return stage


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--limit', type=int, default=None, help='screen only the first N library entries')
    ap.add_argument('--force-prepare', action='store_true',
                    help='re-featurise the pocket and every ligand shard')
    args = ap.parse_args()

    cfg = load_config(args.config, args.limit, args.force_prepare)
    out_root: Path = cfg['output_root']
    out_root.mkdir(parents=True, exist_ok=True)
    guidance_cfg, guidance_explicit = _build_guidance_config(cfg['guidance'])
    sde_cfg = _build_sde_config(cfg['sde'])

    active_scorers = [
        f"mdn:{cfg['scoring']['mdn']['variant']}" if name == 'mdn' else 'genscore'
        for name in ('mdn', 'genscore') if cfg['scoring'][name]['enabled']
    ]
    print('=' * 60)
    print('EquiFlex HTS')
    print(f"  checkpoint : {cfg['checkpoint']}")
    print(f"  receptor   : {cfg['receptor']['path']}")
    print(f"  library    : {cfg['ligands']['path']}"
          + (f" (limit {cfg['ligands']['limit']})" if cfg['ligands']['limit'] else ''))
    print(f"  samples    : {cfg['num_samples']}  steps: {cfg['num_steps']}  schedule: {cfg['schedule']}")
    print(f"  scoring    : {'+'.join(active_scorers)} (select_by={cfg['scoring']['select_by']}; "
          f"keep {cfg['keep_samples']})")
    if guidance_cfg is not None:
        print(f"  guidance   : scale={guidance_cfg.scale} schedule={guidance_cfg.schedule} "
              f"t_start={guidance_cfg.t_start}")
    if sde_cfg is not None:
        print(f"  sde        : sigma={sde_cfg.sigma} mode={sde_cfg.mode}")
    print(f"  device     : {cfg['device']}  (prep: {cfg['prep_device']})")
    print(f"  output     : {out_root}")
    print('=' * 60)

    timings: Dict[str, float] = {}

    print('\n[1/4] Receptor')
    t0 = time.perf_counter()
    pocket = prepare_receptor(cfg['receptor'], out_root / 'receptor', cfg['prep_device'], cfg['force_prepare'])
    timings['receptor_s'] = time.perf_counter() - t0

    print('\n[2/4] Ligands')
    t0 = time.perf_counter()
    entries = read_library(Path(cfg['ligands']['path']), cfg['ligands']['smiles_column'],
                           cfg['ligands']['name_column'], cfg['ligands']['limit'])
    manifest, stale = prepare_ligands(cfg['ligands'], entries, out_root / 'ligands', pocket['ions'],
                                      cfg['force_prepare'], cfg['prep_device'])
    timings['ligand_prep_s'] = time.perf_counter() - t0
    timings['n_ligands'] = float(len(manifest))

    print(f"\n[3/4] Model: {cfg['checkpoint']}")
    t0 = time.perf_counter()
    sampler = load_sampler(cfg['checkpoint'], cfg['device'], guidance_cfg, guidance_explicit)
    timings['model_load_s'] = time.perf_counter() - t0

    print('\n[4/4] Screening')
    t0 = time.perf_counter()
    stage = run_screen(cfg, pocket, manifest, stale, sampler, guidance_cfg, sde_cfg)
    timings['screening_s'] = time.perf_counter() - t0
    if stage:
        timings.update({f'screen_{k}': float(v) for k, v in stage.items()})

    timings['prep_total_s'] = timings['receptor_s'] + timings['ligand_prep_s']
    timings['total_s'] = sum(timings[k] for k in
                             ('receptor_s', 'ligand_prep_s', 'model_load_s', 'screening_s'))
    stamp = time.strftime('%Y%m%dT%H%M%S')
    (out_root / f'timings_{stamp}.json').write_text(json.dumps(timings, indent=2))
    print('\n  timing (s): ' + '  '.join(
        f'{k}={timings[k]:.1f}' for k in ('receptor_s', 'ligand_prep_s', 'model_load_s',
                                          'screening_s', 'total_s')))


if __name__ == '__main__':
    main()
