from pathlib import Path
import numpy as np
import requests
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdDistGeom import GetMoleculeBoundsMatrix

from .const import AA_URL, NONSTD_AA_ATOMS, STD_AA_ATOMS
from .parse import (
    REFS_DIR,
    compute_mol_context,
    extract_atom_data,
    extract_bond_data,
    extract_coordinates,
    get_chiral_atom_indices,
    get_rdkit_mol,
    get_refs_cache_dir,
    get_sp2_torsion_indices,
)


#### Amino Acid Reference ####


def download_aa_reference_mol(aa_code: str, out_path: Path = REFS_DIR) -> Path:
    """Download the CCD ideal SDF for an amino acid when not bundled locally."""
    target = aa_code if aa_code in AA_URL else 'UNK'
    out_path.mkdir(parents=True, exist_ok=True)
    out_file = out_path / f'{target}.sdf'
    response = requests.get(AA_URL[target], timeout=30)
    response.raise_for_status()
    out_file.write_bytes(response.content)
    return out_file


def generate_constraint_matrix(mol: Chem.Mol, len_atoms: int):
    """Generate RDKit distance-bounds matrix ``[:len_atoms, :len_atoms]``."""
    mat = GetMoleculeBoundsMatrix(
        mol,
        set15bounds=True,
        scaleVDW=True,
        doTriangleSmoothing=True,
        useMacrocycle14config=False,
    )
    return mat[:len_atoms, :len_atoms]


def generate_aa_reference_data(aa_code: str):
    target_code = aa_code if aa_code in STD_AA_ATOMS else 'UNK'
    aa_atoms = STD_AA_ATOMS[target_code] if target_code in STD_AA_ATOMS else NONSTD_AA_ATOMS['UNK']

    sdf_path = REFS_DIR / f'{target_code}.sdf'
    if not sdf_path.exists():
        cache_dir = get_refs_cache_dir()
        sdf_path = cache_dir / f'{target_code}.sdf'
        if not sdf_path.exists():
            sdf_path = download_aa_reference_mol(target_code, out_path=cache_dir)

    len_atoms = len(aa_atoms)
    mol = get_rdkit_mol(sdf_path)
    if mol is None:
        raise RuntimeError(f"Failed to parse amino-acid template SDF: {sdf_path}")

    mat = generate_constraint_matrix(mol, len_atoms)
    coords = extract_coordinates(mol)[:len_atoms, :]
    mol_ctx = compute_mol_context(mol)

    atoms, bonds = [], []
    for idx, atom in enumerate(mol.GetAtoms()):
        if idx >= len_atoms:
            break
        atom_name = aa_atoms[idx]
        atom_data = extract_atom_data(atom, name=atom_name, mol_ctx=mol_ctx)
        assert atom_data['symbol'].upper() == atom_name[0].upper(), (
            f'Mismatching atom symbol: {atom_data["symbol"]} != {atom_name[0]}'
        )
        atoms.append(atom_data)

    for bond in mol.GetBonds():
        bond_data = extract_bond_data(bond)
        if bond_data['begin_atom_idx'] >= len_atoms or bond_data['end_atom_idx'] >= len_atoms:
            continue
        bonds.append(bond_data)

    sp2_torsion_indices = get_sp2_torsion_indices(atoms, bonds)
    ref_data = {
        'aa_code': target_code,
        'atoms': atoms,
        'bonds': bonds,
        'ref_coords': coords,
        'constraint_matrix': mat,
        'sp2_torsion_indices': sp2_torsion_indices,
    }

    npz_out = get_refs_cache_dir() / f'{target_code}.npz'
    np.savez_compressed(npz_out, **ref_data)


#### Ligand Reference ####


def extract_ligand_dist_info(mol: Chem.Mol):
    """Generate a 3D conformer and distance-bounds matrix for *mol*."""
    num_atoms = mol.GetNumAtoms()
    mol_h = Chem.AddHs(mol)

    result = AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
    if result == -1:
        result = AllChem.EmbedMolecule(mol_h, useRandomCoords=True)
        if result == -1:
            print('Failed to generate reference conformer')
            return None

    if mol_h.GetNumConformers() == 0:
        return None

    coords = mol_h.GetConformer(0).GetPositions()[:num_atoms].astype(np.float32)
    mat = generate_constraint_matrix(mol_h, num_atoms)
    return coords, mat


def generate_ligand_reference_data(mol_or_smiles):
    """Generate reference conformer, constraint matrix, and torsion/chiral indices."""
    mol = get_rdkit_mol(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
    if mol is None:
        return None

    dist_info = extract_ligand_dist_info(mol)
    if dist_info is None:
        return None
    coords, mat = dist_info

    canonical_ranks = AllChem.CanonicalRankAtoms(mol)
    mapping = {i: str(canonical_ranks[i] + 1) for i in range(mol.GetNumAtoms())}

    mol_ctx = compute_mol_context(mol)
    atoms = [
        extract_atom_data(atom, f'{atom.GetSymbol().upper()}{mapping[atom.GetIdx()]}', mol_ctx=mol_ctx)
        for atom in mol.GetAtoms()
    ]
    bonds = [extract_bond_data(bond) for bond in mol.GetBonds()]
    sp2_torsion_indices = get_sp2_torsion_indices(atoms, bonds)
    chiral_atom_indices = get_chiral_atom_indices(mol)

    return {
        'atoms': atoms,
        'bonds': bonds,
        'ref_coords': coords,
        'constraint_matrix': mat,
        'sp2_torsion_indices': sp2_torsion_indices,
        'chiral_atom_indices': chiral_atom_indices,
        'mapping': mapping,
    }


def main():
    for aa_code in STD_AA_ATOMS:
        generate_aa_reference_data(aa_code)
    for aa_code in NONSTD_AA_ATOMS:
        generate_aa_reference_data(aa_code)


if __name__ == '__main__':
    main()
