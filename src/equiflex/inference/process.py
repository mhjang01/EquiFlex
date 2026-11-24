"""Inference data preparation, validation, and loading for EquiFlex (v10).

Provides the unified inference featurization and loading API consumed by
``scripts/run_inference.py``, ``scripts/run_hts.py``, and programmatic callers.
"""

from __future__ import annotations

import json
import os
import random
import string
from pathlib import Path
from typing import Dict, List, Optional, Set, Union

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from joblib import dump
from rdkit import Chem
from rdkit.Chem import AllChem

from equiflex.prep.featurize import ESM3Extractor, UniMolExtractor
from equiflex.prep.parse import (
    compute_mol_context,
    extract_atom_data,
    extract_ligand_data,
    get_pocket_residues,
    overwrite_coords_on_reference_data,
    parse_structure,
)
from equiflex.prep.process import process_ligands, process_pocket_residues
from equiflex.prep.reference import generate_ligand_reference_data
from equiflex.prep.validation import (
    save_unimol_cache,
    validate_cached_unimol,
    validate_unimol_shape,
)

SCRIPT_DIR = Path(__file__).parent.resolve()

_REQUIRED_SYSTEM_FILES = (
    'ligands.pkl',
    'ligand_features.pt',
    'pocket_features.pt',
    'esm3_embeddings.pt',
    'unimol_embeddings.pt',
)
_REQUIRED_FEATURE_KEYS = {
    'ligand_features.pt': ('constraint_matrix', 'sp2_torsion_indices', 'chiral_atom_indices'),
    'pocket_features.pt': ('constraint_matrix', 'sp2_torsion_indices', 'cb_mask', 'missing_mask'),
}


def generate_run_id(prefix: str = 'run') -> str:
    chars = string.ascii_lowercase + string.digits
    suffix = ''.join(random.choices(chars, k=6))
    return f'{prefix}_{suffix}'


def get_default_output_dir(run_id: Optional[str] = None) -> Path:
    if run_id is None:
        run_id = generate_run_id()
    return SCRIPT_DIR / '.tmp' / run_id


def parse_residues_spec(raw_residues) -> Dict[str, Set[int]]:
    """Convert YAML ``residues`` into ``{chain_id: {resnum, ...}}``."""
    if isinstance(raw_residues, dict):
        out: Dict[str, Set[int]] = {}
        for chain_id, nums in raw_residues.items():
            if not isinstance(nums, (list, tuple, set)):
                raise ValueError(
                    f"residues[{chain_id!r}] must be a list of integers, got {type(nums)}"
                )
            out[str(chain_id)] = {int(n) for n in nums}
        return out

    if isinstance(raw_residues, list):
        chain_residues: Dict[str, Set[int]] = {}
        for entry in raw_residues:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError(
                    f"Each residue entry must be [chain, resnum], got: {entry}"
                )
            chain_id, resnum = str(entry[0]), int(entry[1])
            chain_residues.setdefault(chain_id, set()).add(resnum)
        return chain_residues

    raise ValueError(
        f"protein.residues must be a dict chain -> [resnums] or a list of pairs, "
        f"got {type(raw_residues)}"
    )


def select_pocket_by_residues(
    protein_data: Dict,
    chain_residues: Dict[str, Set[int]],
):
    """Select pocket residues from a parsed structure by ``{chain_id: {resnum, ...}}``."""
    pocket_data: Dict[str, list] = {}
    sequence_data: Dict[str, str] = {}

    for chain_id, chain_data in protein_data.items():
        if chain_id not in chain_residues:
            for res_key, res_data in chain_data.items():
                if res_key[0] is None and res_key[1] == 'sequence':
                    sequence_data[chain_id] = res_data
            continue

        target_resnums = chain_residues[chain_id]
        per_chain: list = []

        for res_key, res_data in chain_data.items():
            if res_key[0] is None:
                if res_key[1] == 'sequence':
                    sequence_data[chain_id] = res_data
                continue

            resnum = res_data.get('resnum', res_key[0])
            try:
                rn = int(resnum)
            except (ValueError, TypeError):
                continue

            if rn in target_resnums:
                per_chain.append(res_data)

        if per_chain:
            pocket_data[chain_id] = per_chain

    return pocket_data, sequence_data


def build_ligand_from_smiles(smiles: str, chain: str = 'L') -> Dict:
    """Build a full ligand data dict (atoms, bonds, ref conformer, bounds, chirality) from SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse SMILES: {smiles}")
    canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
    mol_can = Chem.MolFromSmiles(canonical_smiles) or mol

    ref = generate_ligand_reference_data(mol_can)
    if ref is None:
        raise ValueError(f"Failed to generate ligand data from SMILES: {smiles}")

    return {
        'chain': chain,
        'smiles': canonical_smiles,
        'atoms': ref['atoms'],
        'bonds': ref['bonds'],
        'coords': ref['ref_coords'].copy(),
        'ref_coords': ref['ref_coords'],
        'constraint_matrix': ref['constraint_matrix'],
        'sp2_torsion_indices': ref['sp2_torsion_indices'],
        'chiral_atom_indices': ref['chiral_atom_indices'],
        'mapping': ref['mapping'],
    }


def build_ion_ligand(ion_smiles: str) -> Dict:
    """Build a separate ligand entity for a monoatomic or polyatomic ion from SMILES."""
    mol = Chem.MolFromSmiles(ion_smiles)
    if mol is None:
        raise ValueError(f"Failed to parse ion SMILES: {ion_smiles}")
    canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
    mol = Chem.MolFromSmiles(canonical_smiles) or mol
    n = mol.GetNumAtoms()
    el = mol.GetAtomWithIdx(0).GetSymbol().upper()

    if n > 1:
        ref = generate_ligand_reference_data(mol)
        if ref is not None:
            return {
                'chain': el,
                'smiles': canonical_smiles,
                'atoms': ref['atoms'],
                'bonds': ref['bonds'],
                'coords': ref['ref_coords'].copy(),
                'ref_coords': ref['ref_coords'],
                'mapping': ref['mapping'],
                'sp2_torsion_indices': ref['sp2_torsion_indices'],
                'chiral_atom_indices': ref['chiral_atom_indices'],
                'constraint_matrix': ref['constraint_matrix'],
            }

    canonical_ranks = AllChem.CanonicalRankAtoms(mol)
    mapping = {i: str(canonical_ranks[i] + 1) for i in range(n)}
    ctx = compute_mol_context(mol)
    atoms = [
        extract_atom_data(a, f'{a.GetSymbol().upper()}{mapping[a.GetIdx()]}', mol_ctx=ctx)
        for a in mol.GetAtoms()
    ]
    z = np.zeros((n, 3), dtype=np.float32)
    return {
        'chain': el,
        'smiles': canonical_smiles,
        'atoms': atoms,
        'bonds': [],
        'coords': z.copy(),
        'ref_coords': z.copy(),
        'mapping': mapping,
        'sp2_torsion_indices': np.empty((0, 4), dtype=np.int32),
        'chiral_atom_indices': np.empty((0, 5), dtype=np.int64),
        'constraint_matrix': np.zeros((n, n), dtype=np.float32),
    }


def assemble_system_data(
    ligand_feats: Dict,
    pocket_feats: Dict,
    esm_emb: torch.Tensor,
    unimol_emb: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Build the unbatched ``FlowMatchingSampler`` input dict from in-memory feature dicts."""
    validate_unimol_shape(ligand_feats, unimol_emb, 'in-memory inference input')
    rec_coords = pocket_feats['coords']
    lig_coords = ligand_feats['coords']

    rec_backbone_mask = torch.as_tensor(pocket_feats['backbone_mask'], dtype=torch.float32)
    rec_cb_mask = torch.as_tensor(pocket_feats['cb_mask'], dtype=torch.float32)
    rec_missing_mask = torch.as_tensor(pocket_feats['missing_mask'], dtype=torch.bool)
    backbone_atom_indices = pocket_feats['backbone_atom_indices']

    valid_backbone_mask = rec_backbone_mask * (~rec_missing_mask).float()
    if valid_backbone_mask.sum() > 0:
        backbone_com = (
            (rec_coords * valid_backbone_mask.unsqueeze(-1)).sum(0)
            / valid_backbone_mask.sum()
        )
    else:
        obs_mask = (~rec_missing_mask).float()
        backbone_com = (
            (rec_coords * obs_mask.unsqueeze(-1)).sum(0) / obs_mask.sum()
            if obs_mask.sum() > 0
            else rec_coords.mean(0)
        )

    rec_coords_centered = rec_coords - backbone_com
    lig_coords_centered = lig_coords - backbone_com

    def _load_constraint(feats: Dict, label: str) -> torch.Tensor:
        cm = feats.get('constraint_matrix')
        if cm is None:
            raise KeyError(
                f"{label}_features.pt has no 'constraint_matrix' — re-run featurisation."
            )
        cm_t = torch.as_tensor(cm, dtype=torch.float32)
        return cm_t.unsqueeze(-1) if cm_t.ndim == 2 else cm_t

    def _load_indices(feats: Dict, key: str, label: str):
        if key not in feats:
            raise KeyError(
                f"{label}_features.pt has no '{key}' — re-run with --force-prepare."
            )
        return feats[key]

    N_rec = int(rec_coords.shape[0])
    N_lig = int(lig_coords.shape[0])

    return {
        'rec_atom_feats': pocket_feats['atom_features'],
        'rec_atom_coords': rec_coords_centered,
        'rec_atom_ref_coords': pocket_feats['ref_coords'],
        'rec_bond_feats': pocket_feats['bond_features'],
        'rec_uid_vec': pocket_feats['residue_uid_vec'],
        'rec_backbone_mask': rec_backbone_mask,
        'rec_cb_mask': rec_cb_mask,
        'rec_missing_mask': rec_missing_mask,
        'rec_backbone_atom_indices': backbone_atom_indices,
        'rec_constraint_matrix': _load_constraint(pocket_feats, 'pocket'),
        'rec_sp2_torsion_indices': _load_indices(pocket_feats, 'sp2_torsion_indices', 'pocket'),
        'esm_embeddings': esm_emb,
        'lig_atom_feats': ligand_feats['atom_features'],
        'lig_atom_coords': lig_coords_centered,
        'lig_atom_ref_coords': ligand_feats['ref_coords'],
        'lig_bond_feats': ligand_feats['bond_features'],
        'lig_uid_vec': ligand_feats['ligand_uid_vec'],
        'lig_constraint_matrix': _load_constraint(ligand_feats, 'ligand'),
        'lig_sp2_torsion_indices': _load_indices(ligand_feats, 'sp2_torsion_indices', 'ligand'),
        'lig_chiral_indices': _load_indices(ligand_feats, 'chiral_atom_indices', 'ligand'),
        'unimol_embeddings': unimol_emb,
        '_backbone_com': backbone_com,
        '_n_rec': N_rec,
        '_n_lig': N_lig,
        '_n_rec_tokens': int(esm_emb.shape[0]),
    }


def load_system_data(system_dir: Union[str, Path]) -> Dict[str, torch.Tensor]:
    """Load featurized ``system_data/`` directory into the unbatched sampler dict."""
    system_dir = Path(system_dir)
    ligand_feats = torch.load(system_dir / 'ligand_features.pt', map_location='cpu', weights_only=False)
    pocket_feats = torch.load(system_dir / 'pocket_features.pt', map_location='cpu', weights_only=False)
    esm_emb = torch.load(system_dir / 'esm3_embeddings.pt', map_location='cpu', weights_only=False)
    unimol_emb = torch.load(system_dir / 'unimol_embeddings.pt', map_location='cpu', weights_only=False)
    validate_cached_unimol(system_dir, ligand_feats, unimol_emb)
    return assemble_system_data(
        ligand_feats=ligand_feats,
        pocket_feats=pocket_feats,
        esm_emb=esm_emb,
        unimol_emb=unimol_emb,
    )


def _normalize_input_signature(
    receptor_path: Path,
    chain_residues: Dict[str, Set[int]],
    smiles: str,
    ions: Optional[List[str]] = None,
) -> Dict:
    mol = Chem.MolFromSmiles(smiles)
    can_smi = Chem.MolToSmiles(mol, canonical=True) if mol is not None else smiles
    can_ions = []
    for ion in (ions or []):
        im = Chem.MolFromSmiles(ion)
        can_ions.append(Chem.MolToSmiles(im, canonical=True) if im is not None else str(ion))
    return {
        'receptor_name': Path(receptor_path).name,
        'residues': {str(c): sorted(int(r) for r in rs) for c, rs in sorted(chain_residues.items())},
        'smiles': can_smi,
        'ions': can_ions,
    }


def system_data_is_current(
    sys_dir: Union[str, Path],
    expected_inputs: Optional[Dict] = None,
) -> Optional[str]:
    """Return ``None`` if *sys_dir* holds a valid, up-to-date featurisation, else the reason."""
    sys_dir = Path(sys_dir)
    for fname in _REQUIRED_SYSTEM_FILES:
        if not (sys_dir / fname).exists():
            return f'missing {fname}'

    loaded = {}
    for fname, keys in _REQUIRED_FEATURE_KEYS.items():
        try:
            feats = torch.load(sys_dir / fname, map_location='cpu', weights_only=False)
        except Exception as exc:
            return f'{fname} unreadable ({exc})'
        absent = [k for k in keys if k not in feats]
        if absent:
            return f'{fname} predates {"/".join(absent)}'
        loaded[fname] = feats

    try:
        esm_emb = torch.load(sys_dir / 'esm3_embeddings.pt', map_location='cpu', weights_only=False)
        if esm_emb.shape[0] != len(loaded['pocket_features.pt']['residue_keys']):
            return 'esm3_embeddings residue count mismatch'
        unimol_emb = torch.load(sys_dir / 'unimol_embeddings.pt', map_location='cpu', weights_only=False)
        validate_cached_unimol(sys_dir, loaded['ligand_features.pt'], unimol_emb)
    except Exception as exc:
        return str(exc)

    meta_path = sys_dir / 'system_inputs.json'
    if expected_inputs is not None and meta_path.exists():
        try:
            recorded = json.loads(meta_path.read_text())
            if recorded != expected_inputs:
                return 'inputs changed since featurisation'
        except Exception as exc:
            return f'system_inputs.json unreadable ({exc})'

    return None


def prepare_system(
    receptor_path: Union[str, Path],
    chain_residues: Dict[str, Set[int]],
    smiles: str,
    system_dir: Union[str, Path],
    device: str = 'cuda',
    esm_extractor: Optional[ESM3Extractor] = None,
    unimol_extractor: Optional[UniMolExtractor] = None,
    ions: Optional[List[str]] = None,
) -> None:
    """Full inference preparation pipeline: parse -> pocket selection -> featurize -> embed."""
    receptor_path = Path(receptor_path)
    system_dir = Path(system_dir)
    system_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Parsing receptor: {receptor_path}")
    protein_data = parse_structure(receptor_path)
    if not protein_data:
        raise RuntimeError(f"Failed to parse receptor: {receptor_path}")

    pocket_data, sequence_data = select_pocket_by_residues(protein_data, chain_residues)
    if not pocket_data or all(len(v) == 0 for v in pocket_data.values()):
        req = {c: sorted(rs) for c, rs in chain_residues.items()}
        raise RuntimeError(
            f"No residues matched. Requested: {req}. "
            f"Available chains: {[c for c in protein_data if not isinstance(c, tuple)]}"
        )
    total_res = sum(len(v) for v in pocket_data.values())
    print(f"  Pocket: {total_res} residues from chain(s) {list(pocket_data.keys())}")

    pocket_residues = overwrite_coords_on_reference_data(pocket_data)

    ligand_data = build_ligand_from_smiles(smiles)
    ligands = [ligand_data]
    print(f"  Ligand: {len(ligand_data['atoms'])} heavy atoms")

    for ion_smiles in (ions or []):
        ligands.append(build_ion_ligand(ion_smiles))
    if ions:
        print(f"  Ions: {len(ions)} ({', '.join(ions)})")

    dump(ligands, system_dir / 'ligands.pkl')
    dump(pocket_residues, system_dir / 'pocket_residues.pkl')
    dump(sequence_data, system_dir / 'sequence_data.pkl')

    ligand_features = process_ligands(ligands)
    pocket_features = process_pocket_residues(pocket_residues)
    if pocket_features is None:
        raise RuntimeError("Failed to featurize pocket residues")
    torch.save(ligand_features, system_dir / 'ligand_features.pt')
    torch.save(pocket_features, system_dir / 'pocket_features.pt')

    own_esm = esm_extractor is None
    if own_esm:
        esm_extractor = ESM3Extractor(device=device)
    pocket_embeddings = esm_extractor.extract_pocket_embeddings(
        sequence_data, pocket_residues, system_dir=system_dir,
    )
    residue_keys = pocket_features['residue_keys']
    emb_list = [
        pocket_embeddings.get((cid, rn, eid), torch.zeros(1536))
        for cid, _, rn, eid in residue_keys
    ]
    torch.save(torch.stack(emb_list), system_dir / 'esm3_embeddings.pt')
    if own_esm:
        del esm_extractor

    own_unimol = unimol_extractor is None
    if own_unimol:
        unimol_extractor = UniMolExtractor(
            model_size='1.1B',
            use_cuda=not str(device).startswith('cpu'),
        )
    embeddings = unimol_extractor.extract_batch(
        [lig['smiles'] for lig in ligands],
        [lig['atoms'] for lig in ligands],
    )
    n_atoms_per_lig = ligand_features['n_atoms_per_ligand']
    all_emb = [
        emb if emb is not None else torch.zeros(n_atoms_per_lig[i], 1536)
        for i, emb in enumerate(embeddings)
    ]
    save_unimol_cache(system_dir, ligand_features, ligands, torch.cat(all_emb))
    if own_unimol:
        del unimol_extractor

    sig = _normalize_input_signature(receptor_path, chain_residues, smiles, ions)
    (system_dir / 'system_inputs.json').write_text(json.dumps(sig, indent=2))


class InferenceProcessor:
    """Programmatic v10 complex processor (reference ligand SDF + target SMILES -> sampler dict)."""

    def __init__(
        self,
        device: str = 'cuda',
        esm_model: str = 'esm3_sm_open_v1',
        unimol_size: str = '1.1B',
        pocket_distance: float = 5.0,
    ):
        self.device = device
        self.esm_model = esm_model
        self.unimol_size = unimol_size
        self.pocket_distance = pocket_distance
        self._esm3_extractor: Optional[ESM3Extractor] = None
        self._unimol_extractor: Optional[UniMolExtractor] = None

    @property
    def esm3_extractor(self) -> ESM3Extractor:
        if self._esm3_extractor is None:
            self._esm3_extractor = ESM3Extractor(device=self.device)
        return self._esm3_extractor

    @property
    def unimol_extractor(self) -> UniMolExtractor:
        if self._unimol_extractor is None:
            self._unimol_extractor = UniMolExtractor(
                model_size=self.unimol_size,
                use_cuda=not str(self.device).startswith('cpu'),
            )
        return self._unimol_extractor

    def process(
        self,
        protein_path: Union[str, Path],
        ref_ligand_path: Union[str, Path],
        target_smiles: Union[str, List[str]],
        ions: Optional[List[str]] = None,
    ) -> Dict[str, torch.Tensor]:
        protein_path = Path(protein_path)
        ref_ligand_path = Path(ref_ligand_path)
        smiles_list = [target_smiles] if isinstance(target_smiles, str) else list(target_smiles)
        if not smiles_list:
            raise ValueError("No target SMILES provided")

        protein_data = parse_structure(protein_path)
        ref_ligand_data = extract_ligand_data(ref_ligand_path)
        if ref_ligand_data is None:
            raise ValueError(f"Failed to parse reference ligand: {ref_ligand_path}")

        pocket_data, sequence_data = get_pocket_residues(
            protein_data, [ref_ligand_data], pocket_cutoff=self.pocket_distance,
        )
        pocket_residues = overwrite_coords_on_reference_data(pocket_data)
        pocket_features = process_pocket_residues(pocket_residues)
        if pocket_features is None:
            raise ValueError("No pocket residues found within cutoff")

        ligands = [build_ligand_from_smiles(smi, chain=f'L{i}') for i, smi in enumerate(smiles_list)]
        for ion_smi in (ions or []):
            ligands.append(build_ion_ligand(ion_smi))
        ligand_features = process_ligands(ligands)

        pocket_embeddings = self.esm3_extractor.extract_pocket_embeddings(sequence_data, pocket_residues)
        esm_embeddings = torch.stack([
            pocket_embeddings.get((cid, rn, eid), torch.zeros(1536))
            for cid, _, rn, eid in pocket_features['residue_keys']
        ])

        raw_unimol = self.unimol_extractor.extract_batch(
            [lig['smiles'] for lig in ligands],
            [lig['atoms'] for lig in ligands],
        )
        n_per_lig = ligand_features['n_atoms_per_ligand']
        unimol_embeddings = torch.cat([
            emb if emb is not None else torch.zeros(n_per_lig[i], 1536)
            for i, emb in enumerate(raw_unimol)
        ])

        return assemble_system_data(
            ligand_feats=ligand_features,
            pocket_feats=pocket_features,
            esm_emb=esm_embeddings,
            unimol_emb=unimol_embeddings,
        )


def process_single_complex(
    protein_path: Union[str, Path],
    ref_ligand_path: Union[str, Path],
    target_smiles: Union[str, List[str]],
    output_dir: Optional[Union[str, Path]] = None,
    run_id: Optional[str] = None,
    device: str = 'cuda',
    pocket_cutoff: float = 5.0,
    ions: Optional[List[str]] = None,
) -> Path:
    """Prepare a single complex directory in standard ``system_data/`` format."""
    if output_dir is None:
        out_path = get_default_output_dir(run_id)
    else:
        out_path = Path(output_dir)
        if run_id is not None:
            out_path = out_path / run_id

    protein_data = parse_structure(protein_path)
    ref_ligand_data = extract_ligand_data(Path(ref_ligand_path))
    if ref_ligand_data is None:
        raise ValueError(f"Failed to parse reference ligand: {ref_ligand_path}")

    pocket_data, _ = get_pocket_residues(
        protein_data, [ref_ligand_data], pocket_cutoff=pocket_cutoff,
    )
    chain_residues = {
        c: {int(r['resnum']) for r in rs}
        for c, rs in pocket_data.items() if rs
    }
    primary_smiles = target_smiles if isinstance(target_smiles, str) else target_smiles[0]
    prepare_system(
        receptor_path=Path(protein_path),
        chain_residues=chain_residues,
        smiles=primary_smiles,
        system_dir=out_path,
        device=device,
        ions=ions,
    )
    return out_path
