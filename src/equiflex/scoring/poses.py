"""Read stored poses back into the scorer's atom order.

run_hts persists each pose as ``sample_<i>/complex.cif`` (full protein with the
pocket sidechains overlaid by the sampler's predicted coordinates) and
``ligand.sdf``. This inverts ``relaxation._build_full_protein_gemmi`` so a pose can
be rescored without rerunning the sampler: the pocket-feature atom ``base_offset+i``
of residue ``r`` is atom ``STD_AA_ATOMS[resname][i]`` of the matching CIF residue.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from equiflex.prep.const import NONSTD_AA_ATOMS, STD_AA_ATOMS


def _overlay_keys(pocket_features: dict) -> list[tuple[str, str, int, str]]:
    """Residue keys in the numbering the CIF actually uses (PDB numbers)."""
    raw = pocket_features.get('overlay_residue_keys')
    rk = pocket_features['residue_keys']
    if raw and len(raw) == len(rk):
        return [(str(c), str(n).upper(), int(num), ic or '') for c, n, num, ic in raw]
    return [(str(c), str(n).upper(), int(num), '') for c, n, num, _ in rk]


def read_pose_receptor(cif_path: Path, pocket_features: dict) -> tuple[np.ndarray, np.ndarray]:
    """Predicted receptor coordinates in pocket-feature atom order.

    Returns ``(coords [nP, 3], found [nP] bool)``. Atoms the sampler flagged missing,
    or absent from the CIF, are not found and keep the input pocket coordinate, so
    callers must drop them with ``found`` / ``missing_mask`` exactly as in training.
    """
    import gemmi

    st = gemmi.read_structure(str(cif_path))
    model = st[0]
    case_sensitive = len({c.name.upper() for c in model}) != len({c.name for c in model})
    norm = (lambda s: str(s)) if case_sensitive else (lambda s: str(s).upper())

    keys = _overlay_keys(pocket_features)
    n_per = pocket_features['n_atoms_per_residue']
    offsets = np.concatenate([[0], np.cumsum(n_per)[:-1]]).astype(int)
    lookup = {(norm(c), n, num, ic): (int(offsets[r]), r) for r, (c, n, num, ic) in enumerate(keys)}

    out = pocket_features['coords'].detach().cpu().numpy().astype(np.float64).copy()
    found = np.zeros(len(out), dtype=bool)
    missing = pocket_features['missing_mask'].detach().cpu().numpy().astype(bool)

    for chain in model:
        cid = norm(chain.name)
        for res in chain:
            ic = res.seqid.icode.strip() if res.seqid.icode else ''
            hit = lookup.get((cid, res.name.upper(), res.seqid.num, ic))
            if hit is None:
                continue
            base, r = hit
            names = STD_AA_ATOMS.get(res.name, NONSTD_AA_ATOMS.get(
                res.name, NONSTD_AA_ATOMS.get('UNK', ['N', 'CA', 'C', 'O', 'CB'])))
            for i, aname in enumerate(names[:int(n_per[r])]):
                gi = base + i
                if missing[gi]:
                    continue
                atom = res.find_atom(aname, '\0')
                if atom is not None:
                    out[gi] = (atom.pos.x, atom.pos.y, atom.pos.z)
                    found[gi] = True
    return out.astype(np.float32), found


def read_pose_ligand(sdf_path: Path) -> np.ndarray:
    """Ligand heavy-atom coordinates in feature order (SDF order == feature order)."""
    from rdkit import Chem

    mol = Chem.MolFromMolFile(str(sdf_path), removeHs=False, sanitize=False)
    if mol is None:
        raise ValueError(f'unreadable ligand sdf: {sdf_path}')
    return mol.GetConformer().GetPositions().astype(np.float32)


def read_pose_extra_ligands(cif_path: Path, ligand_features: dict) -> np.ndarray:
    """Read co-sampled extra ligand/ion/cofactor entities (``lig_uid > 0``) from ``complex.cif``.

    Inverts ``relaxation._build_gemmi_complex_single_model``, which writes ``lig_idx == 1``
    on chain ``W`` (``LIG 2``), ``lig_idx == 2`` on chain ``V`` (``LIG 3``), and ``L{k}``
    thereafter, permuting SMILES-ordered atoms via ``_find_sdf_to_smi_mapping``.
    """
    import gemmi
    from equiflex.inference.relaxation import _find_sdf_to_smi_mapping

    n_per = list(ligand_features.get('n_atoms_per_ligand', []))
    smiles_list = list(ligand_features.get('smiles_list', []))
    if len(n_per) <= 1:
        return np.zeros((0, 3), dtype=np.float32)

    st = gemmi.read_structure(str(cif_path))
    model = st[0]
    lig_res_lookup: dict[tuple[str, int], gemmi.Residue] = {}
    for ch in model:
        for res in ch:
            if res.name.strip().upper() == 'LIG':
                lig_res_lookup[(ch.name, int(res.seqid.num))] = res

    parts: list[np.ndarray] = []
    atom_offset = int(n_per[0])
    for lig_idx in range(1, len(n_per)):
        n_heavy = int(n_per[lig_idx])
        chain_id = chr(ord('X') - lig_idx) if lig_idx < 3 else f'L{lig_idx}'
        res = lig_res_lookup.get((chain_id, lig_idx + 1))
        if res is None:
            raise ValueError(f'Extra ligand entity {lig_idx} ({chain_id}:LIG:{lig_idx + 1}) missing from {cif_path}')
        if len(res) != n_heavy:
            raise ValueError(f'Extra ligand entity {lig_idx} atom count {len(res)} != {n_heavy} in {cif_path}')
        smi_coords = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in res], dtype=np.float32)
        if n_heavy > 1 and lig_idx < len(smiles_list):
            lig_af = ligand_features['atom_features'][atom_offset:atom_offset + n_heavy]
            lig_bf = ligand_features['bond_features'][atom_offset:atom_offset + n_heavy, atom_offset:atom_offset + n_heavy]
            smi_to_sdf = _find_sdf_to_smi_mapping(smiles_list[lig_idx], lig_af, lig_bf, n_heavy)
            if smi_to_sdf is not None:
                sdf_coords = np.zeros_like(smi_coords)
                for smi_i, sdf_i in enumerate(smi_to_sdf):
                    sdf_coords[sdf_i] = smi_coords[smi_i]
                smi_coords = sdf_coords
        parts.append(smi_coords)
        atom_offset += n_heavy
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, 3), dtype=np.float32)


def read_pose(
    sample_dir: Path,
    pocket_features: dict,
    ligand_features: dict | None = None,
) -> tuple[torch.Tensor, np.ndarray, torch.Tensor]:
    """-> (rec_coords [nP,3], found [nP], lig_coords [nL_total,3]).

    When ``ligand_features`` is provided and contains extra co-entities (``lig_uid > 0``,
    such as ``[Zn+2]``), their coordinates are reconstructed from ``complex.cif`` and
    concatenated after ``ligand.sdf`` in exact feature atom order.
    """
    sample_dir = Path(sample_dir)
    cif_path = sample_dir / 'complex.cif'
    rec, found = read_pose_receptor(cif_path, pocket_features)
    lig = read_pose_ligand(sample_dir / 'ligand.sdf')
    if ligand_features is not None:
        n_total = int(ligand_features['atom_features'].shape[0])
        if len(lig) < n_total:
            extra = read_pose_extra_ligands(cif_path, ligand_features)
            lig = np.concatenate([lig, extra], axis=0)
    return torch.from_numpy(rec), found, torch.from_numpy(lig)
