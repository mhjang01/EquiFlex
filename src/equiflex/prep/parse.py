import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, RDConfig
from rdkit.Chem import AllChem, ChemicalFeatures, rdCIPLabeler, rdFingerprintGenerator

from .const import *

logger = logging.getLogger(__name__)

# Bundled amino-acid reference SDF/NPZ directory inside the package.
REFS_DIR = Path(__file__).resolve().parent / '.refs'
_AA_REF_CACHE: Dict[str, Dict] = {}

def _opt_int(val, default: Optional[int] = None) -> Optional[int]:
    if pd.isna(val):
        return default
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return default


def _opt_float(val) -> Optional[float]:
    if pd.isna(val):
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


# Pre-indexed periodic table by atomic number for O(1) lookup.
_PT_BY_Z: Dict[int, Tuple[int, Optional[int], Optional[float]]] = {
    int(_row.atomic_number): (
        _opt_int(_row.group, default=19),
        _opt_int(_row.period, default=None),
        _opt_float(_row.pauling_en),
    )
    for _row in PERIODIC_TABLE.itertuples(index=False)
}

# Pharmacophore feature factory (donor / acceptor / hydrophobe atom typing).
_FDEF_PATH = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
_FEATURE_FACTORY = ChemicalFeatures.BuildFeatureFactory(_FDEF_PATH)


def get_refs_cache_dir() -> Path:
    """Return a writable directory for generated ``.npz`` AA reference files."""
    override = os.environ.get('EQUIFLEX_REFS_CACHE')
    if override:
        p = Path(override)
        p.mkdir(parents=True, exist_ok=True)
        return p
    if os.access(REFS_DIR, os.W_OK):
        return REFS_DIR
    fallback = Path('/tmp/equiflex_refs')
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


### General ###


def sanitize_sequence(sequence: str) -> str:
    """Sanitize protein sequence by replacing non-standard tokens with 'X'."""
    sanitized = re.sub(r'\([^)]+\)', 'X', sequence)
    standard_aa = set('ACDEFGHIKLMNPQRSTVWY')
    result = []
    for char in sanitized:
        cu = char.upper()
        if cu in standard_aa:
            result.append(cu)
        elif char in '\n\r\t ':
            continue
        else:
            result.append('X')
    return ''.join(result)


def read_structure_sanitised(path: Union[str, Path]) -> gemmi.Structure:
    """``gemmi.read_structure`` with numeric PDB segID values (cols 67-76) stripped.

    Some prepared PDB receptors (e.g. DEKOIS2.0) store per-atom partial charges
    such as ``.346`` in columns 67-76 (PDB segment ID). Gemmi folds segment ID
    into residue identity, shattering each residue into single-atom fragments.
    Blank numeric values in columns 67-76 before parsing while leaving genuine
    alphanumeric segment IDs untouched.
    """
    path = Path(path)
    if path.suffix.lower() not in ('.pdb', '.ent'):
        return gemmi.read_structure(str(path))

    text = path.read_text()
    lines = text.splitlines(keepends=True)
    n_fixed = 0
    for i, line in enumerate(lines):
        if not line.startswith(('ATOM  ', 'HETATM')) or len(line) < 76:
            continue
        seg = line[66:76]
        if seg.strip() and '.' in seg:
            lines[i] = line[:66] + ' ' * 10 + line[76:]
            n_fixed += 1
    if not n_fixed:
        st = gemmi.read_pdb(str(path), split_chain_on_ter=False)
        st.setup_entities()
        return st

    logger.warning(
        'receptor %s: stripped numeric per-atom values from PDB segID columns '
        '67-76 on %d atoms',
        path.name,
        n_fixed,
    )
    st = gemmi.read_pdb_string(''.join(lines), split_chain_on_ter=False)
    st.setup_entities()
    return st


def get_rdkit_mol(data: Union[str, Path]):
    if isinstance(data, str):
        mol = Chem.MolFromSmiles(data)
    elif isinstance(data, Path):
        suffix = data.suffix.lower()
        if suffix == '.pdb':
            mol = Chem.MolFromPDBFile(str(data))
        elif suffix == '.sdf':
            suppl = Chem.SDMolSupplier(str(data))
            mol = suppl[0] if suppl and len(suppl) else None
        elif suffix == '.mol2':
            mol = Chem.MolFromMol2File(str(data))
        elif suffix == '.mol':
            mol = Chem.MolFromMolFile(str(data))
        else:
            print(f"Invalid file extension: {data.suffix}")
            return None
    else:
        print(f"Invalid data type: {type(data)}")
        return None

    if mol is None:
        print(f"Failed to create RDKit molecule from {data}")
        return None

    return mol


### For proteins ###


def _resolve_aa_npz_path(aa_code: str) -> Path:
    target = aa_code if aa_code in STD_AA_ATOMS else 'UNK'
    bundled = REFS_DIR / f'{target}.npz'
    if bundled.exists():
        return bundled
    cached = get_refs_cache_dir() / f'{target}.npz'
    if not cached.exists():
        from .reference import generate_aa_reference_data
        generate_aa_reference_data(target)
    return bundled if bundled.exists() else cached


def get_ref_aa_data(aa_code: str):
    aa_path = _resolve_aa_npz_path(aa_code)
    return np.load(aa_path, allow_pickle=True)


class ExcludeFlags:
    """Flags for filtering atoms during CIF/PDB parsing."""

    def __init__(
        self,
        hetatm: bool = True,
        altloc: bool = True,
        hydrogens: bool = True,
        water: bool = True,
        deuterium: bool = True,
        oxt_oxygen: bool = True,
    ):
        self.hetatm = hetatm
        self.altloc = altloc
        self.hydrogens = hydrogens
        self.water = water
        self.deuterium = deuterium
        self.oxt_oxygen = oxt_oxygen

    WATER_RESIDUES = {'HOH', 'WAT', 'DOD', 'H2O', 'OH2'}

    def should_exclude(
        self,
        group_pdb: str,
        atom_id: str,
        comp_id: str,
        altloc: str = '.',
    ) -> bool:
        """Check non-altloc atom exclusion rules.

        Note: ``self.altloc`` is resolved per residue using occupancy (selecting
        the highest-occupancy conformer rather than dropping all altloc atoms).
        """
        if self.hetatm and group_pdb != 'ATOM':
            return True
        if self.hydrogens and atom_id.strip().startswith('H'):
            return True
        if self.water and comp_id.upper() in self.WATER_RESIDUES:
            return True
        if self.deuterium and atom_id.strip().startswith('D'):
            return True
        if self.oxt_oxygen and atom_id.strip().endswith('OXT'):
            return True
        return False

    @classmethod
    def default(cls) -> 'ExcludeFlags':
        return cls()

    @classmethod
    def keep_all(cls) -> 'ExcludeFlags':
        return cls(
            hetatm=False, altloc=False, hydrogens=False,
            water=False, deuterium=False, oxt_oxygen=False,
        )

    @classmethod
    def protein_only(cls) -> 'ExcludeFlags':
        return cls(
            hetatm=True, altloc=True, hydrogens=True,
            water=True, deuterium=True, oxt_oxygen=True,
        )


def _normalize_altloc(altloc: Optional[str]) -> str:
    if altloc is None:
        return ''
    s = str(altloc).strip()
    return '' if s in ('', '.', '?', '\0') else s


def _resolve_residue_altlocs(atoms: List[Dict], resolve_altloc: bool) -> List[Dict]:
    """Select one consistent conformer per residue weighted by occupancy.

    Atoms without an altloc indicator (``''`` / ``'.'``) are shared across all
    conformers. When split conformers exist (e.g. ``A`` at occupancy 0.35 and
    ``B`` at occupancy 0.65), the conformer with the highest total occupancy in
    the residue wins (ties broken by first appearance, typically ``A``). If any
    duplicate atom names still remain, the highest-occupancy atom is kept.
    """
    if not resolve_altloc or not atoms:
        return atoms

    alt_occ_sum: Dict[str, float] = {}
    alt_order: List[str] = []
    for a in atoms:
        alt = _normalize_altloc(a.get('altloc'))
        if alt:
            if alt not in alt_occ_sum:
                alt_occ_sum[alt] = 0.0
                alt_order.append(alt)
            alt_occ_sum[alt] += float(a.get('occupancy', 1.0))

    winning_alt: Optional[str] = None
    if alt_order:
        winning_alt = max(alt_order, key=lambda k: alt_occ_sum[k])

    kept: List[Dict] = []
    by_name: Dict[str, int] = {}
    for a in atoms:
        alt = _normalize_altloc(a.get('altloc'))
        if alt and winning_alt is not None and alt != winning_alt:
            continue
        name = a['name']
        occ = float(a.get('occupancy', 1.0))
        if name in by_name:
            prev_idx = by_name[name]
            if occ > float(kept[prev_idx].get('occupancy', 1.0)):
                kept[prev_idx] = a
        else:
            by_name[name] = len(kept)
            kept.append(a)
    return kept


def resolve_structure_altlocs(st: gemmi.Structure) -> None:
    """Resolve alternative conformations per residue in *st* by highest occupancy.

    Unlike ``gemmi.Structure.remove_alternative_conformations()`` (which keeps
    the first-seen altloc label regardless of occupancy), this selects the
    conformer label with the highest summed occupancy within each residue, clears
    ``atom.altloc`` to ``'\\0'`` on kept atoms, and deduplicates any remaining
    same-name atoms by highest occupancy.
    """
    for model in st:
        for chain in model:
            for residue in chain:
                alt_occ_sum: Dict[str, float] = {}
                alt_order: List[str] = []
                for atom in residue:
                    alt = _normalize_altloc(atom.altloc)
                    if alt:
                        if alt not in alt_occ_sum:
                            alt_occ_sum[alt] = 0.0
                            alt_order.append(alt)
                        alt_occ_sum[alt] += float(atom.occ)

                winning_alt = (
                    max(alt_order, key=lambda k: alt_occ_sum[k]) if alt_order else None
                )

                kept_indices: List[int] = []
                by_name: Dict[str, int] = {}
                for idx, atom in enumerate(residue):
                    alt = _normalize_altloc(atom.altloc)
                    if alt and winning_alt is not None and alt != winning_alt:
                        continue
                    name = atom.name.strip()
                    if name in by_name:
                        pos_in_kept = by_name[name]
                        prev_atom = residue[kept_indices[pos_in_kept]]
                        if float(atom.occ) > float(prev_atom.occ):
                            kept_indices[pos_in_kept] = idx
                    else:
                        by_name[name] = len(kept_indices)
                        kept_indices.append(idx)

                keep_set = set(kept_indices)
                for idx in range(len(residue) - 1, -1, -1):
                    if idx not in keep_set:
                        del residue[idx]
                    else:
                        residue[idx].altloc = '\0'


def gemmi_parse_protein(block, excludeflags: Optional[ExcludeFlags] = None):
    if excludeflags is None:
        excludeflags = ExcludeFlags.default()

    pdb_group_data = block.find_values('_atom_site.group_PDB')
    atom_type_data = block.find_values('_atom_site.type_symbol')
    atom_id_data = block.find_values('_atom_site.label_atom_id')
    comp_id_data = block.find_values('_atom_site.label_comp_id')
    asym_id_data = block.find_values('_atom_site.label_asym_id')
    entity_id_data = block.find_values('_atom_site.label_entity_id')
    seq_id_data = block.find_values('_atom_site.label_seq_id')
    col_x_data = block.find_values('_atom_site.Cartn_x')
    col_y_data = block.find_values('_atom_site.Cartn_y')
    col_z_data = block.find_values('_atom_site.Cartn_z')
    altloc_data = block.find_values('_atom_site.label_alt_id')
    occ_data = block.find_values('_atom_site.occupancy')
    model_num_data = block.find_values('_atom_site.pdbx_PDB_model_num')
    auth_seq_data = block.find_values('_atom_site.auth_seq_id')
    auth_asym_data = block.find_values('_atom_site.auth_asym_id')
    ins_code_data = block.find_values('_atom_site.pdbx_PDB_ins_code')

    # Map _entity_poly sequences by explicit entity_id (not positional entity_id - 1).
    poly_eids = list(block.find_values('_entity_poly.entity_id'))
    poly_seqs = [
        sanitize_sequence(gemmi.cif.as_string(s))
        for s in block.find_values('_entity_poly.pdbx_seq_one_letter_code_can')
    ]
    seq_by_entity: Dict[int, str] = {}
    for idx, raw_seq in enumerate(poly_seqs):
        if idx < len(poly_eids):
            try:
                seq_by_entity[int(gemmi.cif.as_string(poly_eids[idx]))] = raw_seq
                continue
            except (TypeError, ValueError):
                pass
        seq_by_entity[idx + 1] = raw_seq

    struct_asym_ids = list(block.find_values('_struct_asym.id'))
    struct_asym_eids = list(block.find_values('_struct_asym.entity_id'))
    asym_to_entity: Dict[str, str] = {}
    if len(struct_asym_ids) == len(struct_asym_eids) and struct_asym_ids:
        for aid, eid in zip(struct_asym_ids, struct_asym_eids):
            asym_to_entity[gemmi.cif.as_string(aid)] = gemmi.cif.as_string(eid)
    for aid, eid in zip(asym_id_data, entity_id_data):
        asym_to_entity.setdefault(aid, eid)

    n_rows = len(col_x_data)
    if n_rows == 0:
        return {}
    comp_col = list(comp_id_data) if len(comp_id_data) == n_rows else list(block.find_values('_atom_site.auth_comp_id'))
    atom_col = list(atom_id_data) if len(atom_id_data) == n_rows else list(block.find_values('_atom_site.auth_atom_id'))
    grp_col = list(pdb_group_data) if len(pdb_group_data) == n_rows else ['ATOM'] * n_rows
    type_col = list(atom_type_data) if len(atom_type_data) == n_rows else ['C'] * n_rows
    asym_col = list(asym_id_data) if len(asym_id_data) == n_rows else (list(auth_asym_data) if len(auth_asym_data) == n_rows else ['A'] * n_rows)
    eid_col = list(entity_id_data) if len(entity_id_data) == n_rows else ['1'] * n_rows
    seq_col = list(seq_id_data) if len(seq_id_data) == n_rows else (list(auth_seq_data) if len(auth_seq_data) == n_rows else ['.'] * n_rows)
    auth_seq_col = list(auth_seq_data) if len(auth_seq_data) == n_rows else seq_col
    auth_asym_col = list(auth_asym_data) if len(auth_asym_data) == n_rows else asym_col
    ins_code_col = list(ins_code_data) if len(ins_code_data) == n_rows else [''] * n_rows
    altloc_col = list(altloc_data) if len(altloc_data) == n_rows else ['.'] * n_rows
    model_col = list(model_num_data) if len(model_num_data) == n_rows else ['1'] * n_rows

    occ_floats: List[float] = []
    if len(occ_data) == n_rows:
        for v in occ_data:
            try:
                occ_floats.append(float(v))
            except (TypeError, ValueError):
                occ_floats.append(1.0)
    else:
        occ_floats = [1.0] * n_rows
    has_positive_occ = any(o > 0.0 for o in occ_floats)

    first_model: Optional[str] = None
    structure: Dict = {}

    for (
        group_pdb, atom_type, atom_id, comp_id, asym_id, raw_eid, seq_id,
        col_x, col_y, col_z, altloc, occ, model_num, auth_seq, auth_asym, ins_code,
    ) in zip(
        grp_col, type_col, atom_col, comp_col, asym_col,
        eid_col, seq_col, col_x_data, col_y_data, col_z_data,
        altloc_col, occ_floats, model_col, auth_seq_col, auth_asym_col, ins_code_col,
    ):
        m_str = gemmi.cif.as_string(model_num).strip() or '1'
        if first_model is None:
            first_model = m_str
        elif m_str != first_model:
            continue

        atom_name = gemmi.cif.as_string(atom_id).strip()
        comp_name = gemmi.cif.as_string(comp_id).strip()
        grp_str = gemmi.cif.as_string(group_pdb).strip()

        if excludeflags.should_exclude(
            group_pdb=grp_str,
            atom_id=atom_name,
            comp_id=comp_name,
        ):
            continue
        if comp_name.upper() not in AA_3_TO_1:
            continue

        # Drop zero-occupancy crystallographic dummy coordinates when positive occupancies exist.
        if has_positive_occ and occ <= 0.0:
            continue

        seq_str = gemmi.cif.as_string(seq_id).strip()
        if seq_str in ('', '.', '?'):
            # Fallback for minimal/converted mmCIFs lacking _entity_poly_seq
            seq_str = gemmi.cif.as_string(auth_seq).strip()
        if seq_str in ('', '.', '?'):
            continue
        try:
            seq_num = int(seq_str)
        except ValueError:
            continue

        eid_lookup = asym_to_entity.get(asym_id, raw_eid)
        eid_str = gemmi.cif.as_string(eid_lookup).strip()
        if eid_str in ('', '.', '?'):
            entity_id = 1
        else:
            try:
                entity_id = int(eid_str)
            except ValueError:
                if len(eid_str) == 1 and eid_str.isalpha():
                    entity_id = ord(eid_str.upper()) - ord('A') + 1
                else:
                    entity_id = 1

        asym_clean = gemmi.cif.as_string(asym_id).strip()
        auth_chain_clean = gemmi.cif.as_string(auth_asym).strip()
        if asym_clean in ('', '.', '?'):
            asym_clean = auth_chain_clean
        if not auth_chain_clean or auth_chain_clean in ('.', '?'):
            auth_chain_clean = asym_clean
        if not asym_clean:
            continue
        chain_id = asym_clean.upper()

        if chain_id not in structure:
            structure[chain_id] = {
                (None, 'sequence'): seq_by_entity.get(entity_id, ''),
            }

        aa_1_letter = AA_3_TO_1.get(comp_name.upper(), 'X')
        res_key = (seq_num, aa_1_letter)

        if res_key not in structure[chain_id]:
            icode_s = gemmi.cif.as_string(ins_code).strip()
            icode = '' if icode_s in ('', '.', '?') else icode_s
            try:
                pdb_resnum = int(gemmi.cif.as_string(auth_seq).strip())
            except (TypeError, ValueError):
                pdb_resnum = seq_num
            structure[chain_id][res_key] = {
                'resname': comp_name,
                'resnum': seq_num,
                'pdb_resnum': pdb_resnum,
                'pdb_icode': icode,
                'auth_chain_id': auth_chain_clean,
                'entity_id': entity_id,
                'atoms': [],
            }

        alt_clean = _normalize_altloc(gemmi.cif.as_string(altloc))
        structure[chain_id][res_key]['atoms'].append({
            'name': atom_name,
            'element': gemmi.cif.as_string(atom_type).strip(),
            'coords': [float(col_x), float(col_y), float(col_z)],
            'altloc': alt_clean or '.',
            'occupancy': occ,
        })

    # Resolve altlocs per residue (highest-occupancy conformer) and backfill missing sequences.
    for chain_id in list(structure.keys()):
        chain_dict = structure[chain_id]
        for key in list(chain_dict.keys()):
            if key[0] is None:
                continue
            atoms = _resolve_residue_altlocs(chain_dict[key]['atoms'], excludeflags.altloc)
            if not atoms:
                del chain_dict[key]
            else:
                chain_dict[key]['atoms'] = atoms

        res_entries = sorted(
            ((k[0], k[1]) for k in chain_dict.keys() if k[0] is not None),
            key=lambda x: x[0],
        )
        if not res_entries:
            del structure[chain_id]
            continue
        if not chain_dict.get((None, 'sequence')):
            max_seq = max(sn for sn, _ in res_entries)
            seq_buf = ['X'] * max_seq
            for sn, aa1 in res_entries:
                if 1 <= sn <= max_seq:
                    seq_buf[sn - 1] = aa1
            chain_dict[(None, 'sequence')] = ''.join(seq_buf)

    return structure


def parse_cif(path: Path):
    cif_doc = gemmi.cif.read_file(str(path))
    block = cif_doc.sole_block()
    return gemmi_parse_protein(block)


def gemmi_parse_pdb(structure: gemmi.Structure, excludeflags: Optional[ExcludeFlags] = None):
    """Parse protein structure from a ``gemmi.Structure`` (first model only)."""
    if excludeflags is None:
        excludeflags = ExcludeFlags.default()

    if len(structure) == 0:
        return {}

    # Clone first model only so NMR multi-model PDBs never merge frames.
    st = gemmi.Structure()
    st.name = structure.name
    st.add_model(structure[0].clone())

    # Check if positive occupancies are populated; if so, strip zero-occupancy dummy atoms
    # before conformer resolution so unmodelled 0.00-occ atoms become missing_mask=True.
    has_positive_occ = any(
        atom.occ > 0.0
        for ch in st[0]
        for res in ch
        for atom in res
    )
    if has_positive_occ:
        for ch in st[0]:
            for res in ch:
                for idx in range(len(res) - 1, -1, -1):
                    if res[idx].occ <= 0.0:
                        del res[idx]

    if excludeflags.altloc:
        # Keeps the highest-occupancy conformer consistently per residue.
        resolve_structure_altlocs(st)

    result: Dict = {}
    model = st[0]

    for chain in model:
        chain_id = chain.name
        if chain_id not in result:
            result[chain_id] = {
                (None, 'sequence'): '',
                (None, 'resid_to_seq_idx'): {},
                '_seq_chars': [],
            }

        seq_chars: List[str] = result[chain_id]['_seq_chars']
        resid_to_seq_idx: Dict = result[chain_id][(None, 'resid_to_seq_idx')]

        for residue in chain:
            resname = residue.name.upper()
            resnum = residue.seqid.num
            icode = residue.seqid.icode.strip() if residue.seqid.icode else ''

            if excludeflags.water and resname in ExcludeFlags.WATER_RESIDUES:
                continue
            if excludeflags.hetatm and residue.het_flag == 'H':
                continue
            if resname not in AA_3_TO_1:
                continue

            atoms_out: List[Dict] = []
            seen_names = set()
            for atom in residue:
                atom_name = atom.name.strip()
                if excludeflags.hydrogens and atom_name.startswith('H'):
                    continue
                if excludeflags.deuterium and atom_name.startswith('D'):
                    continue
                if excludeflags.oxt_oxygen and atom_name == 'OXT':
                    continue
                if excludeflags.altloc and atom_name in seen_names:
                    continue
                seen_names.add(atom_name)
                alt = _normalize_altloc(atom.altloc) or '.'
                atoms_out.append({
                    'name': atom_name,
                    'element': atom.element.name,
                    'coords': [atom.pos.x, atom.pos.y, atom.pos.z],
                    'altloc': alt,
                    'occupancy': float(atom.occ),
                })

            if not atoms_out:
                continue

            aa_1_letter = AA_3_TO_1.get(resname, 'X')
            seq_idx = len(seq_chars)
            seq_chars.append(aa_1_letter)
            resid_key = (resnum, icode)
            resid_to_seq_idx.setdefault(resid_key, seq_idx)

            base_key = (resnum, icode, aa_1_letter) if icode else (resnum, aa_1_letter)
            res_key = base_key if base_key not in result[chain_id] else (*base_key, seq_idx + 1)

            result[chain_id][res_key] = {
                'resname': resname,
                'resnum': seq_idx + 1,
                'pdb_resnum': resnum,
                'pdb_icode': icode,
                'auth_chain_id': chain_id,
                'entity_id': 1,
                'atoms': atoms_out,
            }

    for chain_id in list(result.keys()):
        seq_chars = result[chain_id].pop('_seq_chars', [])
        if not seq_chars:
            del result[chain_id]
        else:
            result[chain_id][(None, 'sequence')] = ''.join(seq_chars)

    return result


def parse_pdb(path: Path):
    structure = read_structure_sanitised(path)
    return gemmi_parse_pdb(structure)


def parse_structure(path: Union[str, Path]):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in ('.cif', '.mmcif'):
        return parse_cif(path)
    if suffix in ('.pdb', '.ent'):
        return parse_pdb(path)
    raise ValueError(f"Unsupported file format: {suffix}. Use .cif, .mmcif, .pdb, or .ent")


### For ligands ###


def compute_mol_context(mol: Chem.Mol) -> Dict:
    """Pre-compute molecule-level descriptors needed for per-atom features."""
    AllChem.ComputeGasteigerCharges(mol)
    gasteiger = []
    for atom in mol.GetAtoms():
        q = atom.GetDoubleProp('_GasteigerCharge') if atom.HasProp('_GasteigerCharge') else 0.0
        gasteiger.append(0.0 if (q != q or q in (float('inf'), float('-inf'))) else q)

    donors, acceptors, hydrophobes = set(), set(), set()
    for feat in _FEATURE_FACTORY.GetFeaturesForMol(mol):
        family = feat.GetFamily()
        if family == 'Donor':
            donors.update(feat.GetAtomIds())
        elif family == 'Acceptor':
            acceptors.update(feat.GetAtomIds())
        elif family in ('Hydrophobe', 'LumpedHydrophobe'):
            hydrophobes.update(feat.GetAtomIds())

    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS, fpSize=MORGAN_NBITS,
    )
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    morgan_gen.GetFingerprint(mol, additionalOutput=ao)
    atom_bits = {i: set() for i in range(mol.GetNumAtoms())}
    for bit, envs in ao.GetBitInfoMap().items():
        for center_idx, _radius in envs:
            atom_bits[center_idx].add(bit)

    Chem.AssignStereochemistry(mol, cleanIt=True, force=True, flagPossibleStereoCenters=True)
    rdCIPLabeler.AssignCIPLabels(mol)
    cip_codes = {
        atom.GetIdx(): (atom.GetProp('_CIPCode') if atom.HasProp('_CIPCode') else '')
        for atom in mol.GetAtoms()
    }
    stereocenters = {
        idx for idx, _ in Chem.FindMolChiralCenters(
            mol, includeUnassigned=True, useLegacyImplementation=False,
        )
    }

    return {
        'gasteiger': gasteiger,
        'donors': donors,
        'acceptors': acceptors,
        'hydrophobes': hydrophobes,
        'atom_bits': atom_bits,
        'cip_codes': cip_codes,
        'stereocenters': stereocenters,
    }


def get_neighbor_element_counts(atom: Chem.Atom) -> Dict[str, int]:
    """Count bonded heavy-atom neighbors per element class (hydrogens ignored)."""
    counts = {cls: 0 for cls in NEIGHBOR_ELEMENT_CLASSES}
    for nbr in atom.GetNeighbors():
        sym = nbr.GetSymbol()
        if sym == 'H':
            continue
        if sym in counts:
            counts[sym] += 1
        elif sym in ('F', 'Cl', 'Br', 'I'):
            counts['HALOGEN'] += 1
        else:
            counts['OTHER'] += 1
    return counts


def extract_atom_data(
    atom: Chem.Atom,
    name: Optional[str] = None,
    mol_ctx: Optional[Dict] = None,
) -> Dict:
    if name is None:
        name = atom.GetSymbol()

    atomic_num = atom.GetAtomicNum()
    group, period, pauling_en = _PT_BY_Z.get(atomic_num, (19, None, None))

    data = {
        'name': name,
        'symbol': atom.GetSymbol(),
        'index': atom.GetIdx(),
        'atomic_number': atomic_num,
        'group': group,
        'period': period,
        'pauling_en': pauling_en,
        'formal_charge': atom.GetFormalCharge(),
        'num_radical_electrons': atom.GetNumRadicalElectrons(),
        'hybridization': str(atom.GetHybridization()),
        'total_valence': atom.GetTotalValence(),
        'explicit_valence': atom.GetValence(which=Chem.ValenceType.EXPLICIT),
        'implicit_valence': atom.GetValence(which=Chem.ValenceType.IMPLICIT),
        'total_num_hs': atom.GetTotalNumHs(),
        'num_explicit_hs': atom.GetNumExplicitHs(),
        'num_implicit_hs': atom.GetNumImplicitHs(),
        'degree': atom.GetDegree(),
        'total_degree': atom.GetTotalDegree(),
        'is_aromatic': atom.GetIsAromatic(),
        'is_in_ring': atom.IsInRing(),
        'is_in_ring_size_3': atom.IsInRingSize(3),
        'is_in_ring_size_4': atom.IsInRingSize(4),
        'is_in_ring_size_5': atom.IsInRingSize(5),
        'is_in_ring_size_6': atom.IsInRingSize(6),
        'is_in_ring_size_7': atom.IsInRingSize(7),
        'is_in_ring_size_8': atom.IsInRingSize(8),
        'chiral_tag': str(atom.GetChiralTag().name),
        'neighbor_elements': get_neighbor_element_counts(atom),
    }

    if mol_ctx is not None:
        idx = atom.GetIdx()
        data['gasteiger_charge'] = mol_ctx['gasteiger'][idx]
        data['is_donor'] = idx in mol_ctx['donors']
        data['is_acceptor'] = idx in mol_ctx['acceptors']
        data['is_hydrophobe'] = idx in mol_ctx['hydrophobes']
        data['morgan_bits'] = sorted(mol_ctx['atom_bits'][idx])
        data['cip_code'] = mol_ctx['cip_codes'].get(idx, '')
        data['is_stereocenter'] = idx in mol_ctx['stereocenters']
    else:
        data['gasteiger_charge'] = 0.0
        data['is_donor'] = False
        data['is_acceptor'] = False
        data['is_hydrophobe'] = False
        data['morgan_bits'] = []
        data['cip_code'] = ''
        data['is_stereocenter'] = False

    return data


def extract_bond_data(bond: Chem.Bond) -> Dict:
    return {
        'begin_atom_idx': bond.GetBeginAtomIdx(),
        'end_atom_idx': bond.GetEndAtomIdx(),
        'bond_type': str(bond.GetBondType().name),
        'is_aromatic': bond.GetIsAromatic(),
        'is_conjugated': bond.GetIsConjugated(),
        'is_in_ring': bond.IsInRing(),
        'is_in_ring_size_3': bond.IsInRingSize(3),
        'is_in_ring_size_4': bond.IsInRingSize(4),
        'is_in_ring_size_5': bond.IsInRingSize(5),
        'is_in_ring_size_6': bond.IsInRingSize(6),
        'is_in_ring_size_7': bond.IsInRingSize(7),
        'is_in_ring_size_8': bond.IsInRingSize(8),
        'stereo': str(bond.GetStereo()),
        'bond_dir': str(bond.GetBondDir()),
    }


def extract_coordinates(mol: Chem.Mol) -> Optional[np.ndarray]:
    if mol.GetNumConformers() == 0:
        return None
    return mol.GetConformer(0).GetPositions().astype(np.float32)


def extract_ligand_data(mol_path: Path) -> Optional[Dict]:
    mol_path = Path(mol_path)
    chain = mol_path.stem.split('.')[-1].upper()

    mol = get_rdkit_mol(mol_path)
    if mol is None:
        return None

    mol = Chem.RemoveHs(mol)
    if mol.GetNumConformers() > 0:
        Chem.AssignStereochemistryFrom3D(mol)

    canonical_ranks = AllChem.CanonicalRankAtoms(mol)
    mapping = {i: str(canonical_ranks[i] + 1) for i in range(mol.GetNumAtoms())}
    mol_ctx = compute_mol_context(mol)
    atoms = [
        extract_atom_data(atom, f'{atom.GetSymbol().upper()}{mapping[atom.GetIdx()]}', mol_ctx=mol_ctx)
        for atom in mol.GetAtoms()
    ]
    bonds = [extract_bond_data(bond) for bond in mol.GetBonds()]
    coords = extract_coordinates(mol)

    return {
        'chain': chain,
        'smiles': Chem.MolToSmiles(mol, canonical=True),
        'atoms': atoms,
        'bonds': bonds,
        'coords': coords,
        'mapping': mapping,
        '_mol': mol,
    }


### Torsion & Chirality Index Computation ###


def get_chiral_atom_indices(mol) -> np.ndarray:
    """Improper-dihedral quadruples ``[K, 5]`` ``(a0, a1, a2, centre, is_r)``."""
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True, flagPossibleStereoCenters=True)
    if not all(a.HasProp('_CIPRank') for a in mol.GetAtoms()):
        return np.empty((0, 5), dtype=np.int64)

    out = []
    for centre_idx, orientation in Chem.FindMolChiralCenters(mol, includeUnassigned=False):
        centre = mol.GetAtomWithIdx(centre_idx)
        if centre.GetHybridization() != Chem.HybridizationType.SP3:
            continue
        nbrs = sorted(
            ((n.GetIdx(), int(n.GetProp('_CIPRank'))) for n in centre.GetNeighbors()),
            key=lambda x: x[1],
            reverse=True,
        )
        if not 3 <= len(nbrs) <= 4:
            continue
        nbrs = tuple(i for i, _ in nbrs)
        is_r = int(orientation == 'R')
        out.append((*nbrs[:3], centre_idx, is_r))
        if len(nbrs) == 4:
            for skip in range(3):
                sub = nbrs[:skip] + nbrs[skip + 1:]
                quad = sub[::-1] if skip % 2 == 0 else sub
                out.append((*quad, centre_idx, is_r))

    if not out:
        return np.empty((0, 5), dtype=np.int64)
    return np.asarray(out, dtype=np.int64)


def get_sp2_torsion_indices(atoms: List[Dict], bonds: List[Dict]) -> np.ndarray:
    hybridization = 'SP2'
    num_atoms = len(atoms)

    neighbors = {i: [] for i in range(num_atoms)}
    for bond in bonds:
        src, dst = bond['begin_atom_idx'], bond['end_atom_idx']
        neighbors[src].append(dst)
        neighbors[dst].append(src)

    target_atoms = [i for i, atom in enumerate(atoms) if atom['hybridization'] == hybridization]
    target_set = set(target_atoms)

    torsions = []
    seen_bonds = set()

    for b in target_atoms:
        for c in neighbors[b]:
            if c not in target_set:
                continue
            bond_key = (min(b, c), max(b, c))
            if bond_key in seen_bonds:
                continue
            seen_bonds.add(bond_key)

            a_candidates = [n for n in neighbors[b] if n != c]
            d_candidates = [n for n in neighbors[c] if n != b]
            for a in a_candidates:
                for d in d_candidates:
                    if a != d:
                        torsions.append([a, b, c, d])

    if torsions:
        return np.array(torsions, dtype=np.int32)
    return np.empty((0, 4), dtype=np.int32)


def get_all_torsion_indices(atoms: List[Dict], bonds: List[Dict]) -> Dict[str, np.ndarray]:
    num_atoms = len(atoms)
    neighbors = {i: [] for i in range(num_atoms)}
    for bond in bonds:
        src, dst = bond['begin_atom_idx'], bond['end_atom_idx']
        neighbors[src].append(dst)
        neighbors[dst].append(src)

    sp2_atoms = {i for i, a in enumerate(atoms) if a['hybridization'] == 'SP2'}
    sp3_atoms = {i for i, a in enumerate(atoms) if a['hybridization'] == 'SP3'}

    torsions = {'sp2_sp2': [], 'sp3_sp3': [], 'sp2_sp3': []}
    seen_bonds = set()

    for bond in bonds:
        b, c = bond['begin_atom_idx'], bond['end_atom_idx']
        bond_key = (min(b, c), max(b, c))
        if bond_key in seen_bonds:
            continue
        seen_bonds.add(bond_key)

        b_sp2, c_sp2 = b in sp2_atoms, c in sp2_atoms
        b_sp3, c_sp3 = b in sp3_atoms, c in sp3_atoms

        if b_sp2 and c_sp2:
            torsion_type = 'sp2_sp2'
        elif b_sp3 and c_sp3:
            torsion_type = 'sp3_sp3'
        elif (b_sp2 and c_sp3) or (b_sp3 and c_sp2):
            torsion_type = 'sp2_sp3'
        else:
            continue

        a_candidates = [n for n in neighbors[b] if n != c]
        d_candidates = [n for n in neighbors[c] if n != b]
        for a in a_candidates:
            for d in d_candidates:
                if a != d:
                    torsions[torsion_type].append([a, b, c, d])

    return {
        k: np.array(v, dtype=np.int32) if v else np.empty((0, 4), dtype=np.int32)
        for k, v in torsions.items()
    }


### Complex pocket & ligand selection ###


def is_adjacent(conf_1: np.ndarray, conf_2: np.ndarray, distance_threshold: float = 5.0):
    conf_1 = np.atleast_2d(conf_1)
    conf_2 = np.atleast_2d(conf_2)
    diff = conf_1[:, None, :] - conf_2[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    return np.any(dist < distance_threshold)


def is_clash(conf_1: np.ndarray, conf_2: np.ndarray, clash_threshold: float = 1.0):
    conf_1 = np.atleast_2d(conf_1)
    conf_2 = np.atleast_2d(conf_2)
    diff = conf_1[:, None, :] - conf_2[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    return np.any(dist < clash_threshold)


def get_valid_ligands(
    mol_data_list: List[Dict],
    clash_threshold: float = 1.0,
    distance_threshold: float = 4.0,
):
    if len(mol_data_list) <= 1:
        return list(mol_data_list)

    sorted_ligands = sorted(mol_data_list, key=lambda x: len(x['atoms']), reverse=True)
    valid_ligands = [sorted_ligands[0]]
    valid_coords = sorted_ligands[0]['coords'].copy()
    remaining = list(sorted_ligands[1:])

    changed = True
    while changed and remaining:
        changed = False
        still_remaining = []
        for ligand_data in remaining:
            if (
                is_adjacent(valid_coords, ligand_data['coords'], distance_threshold)
                and not is_clash(valid_coords, ligand_data['coords'], clash_threshold)
            ):
                valid_ligands.append(ligand_data)
                valid_coords = np.vstack([valid_coords, ligand_data['coords']])
                changed = True
            else:
                still_remaining.append(ligand_data)
        remaining = still_remaining

    return valid_ligands


def get_pocket_residues(
    protein_data: Dict,
    ligand_data: List[Dict],
    pocket_cutoff: float = 5.0,
    clash_cutoff: float = 0.1,
):
    """Include residue if any heavy atom is within ``pocket_cutoff`` A of any ligand atom.

    Drops residues that collide (``< clash_cutoff`` A) with any ligand atom.
    """
    total_coords = np.concatenate([lig['coords'] for lig in ligand_data], axis=0)
    pocket_data, sequence_data = {}, {}

    for chain_id, chain_data in protein_data.items():
        per_chain_pocket_residues = []
        for res_key, res_data in chain_data.items():
            if res_key[0] is None:
                if res_key[1] == 'sequence':
                    sequence_data[chain_id] = res_data
                continue

            if not res_data['atoms']:
                continue
            res_atom_coords = np.array([atom['coords'] for atom in res_data['atoms']])
            if is_clash(res_atom_coords, total_coords, clash_cutoff):
                continue
            if is_adjacent(total_coords, res_atom_coords, pocket_cutoff):
                per_chain_pocket_residues.append(res_data)

        pocket_data[chain_id] = per_chain_pocket_residues

    return pocket_data, sequence_data


def load_aa_reference(resname: str) -> Optional[Dict]:
    """Load amino-acid reference template dict (falling back to UNK for non-standard residues)."""
    target_code = resname if resname in STD_AA_ATOMS else 'UNK'
    if target_code not in _AA_REF_CACHE:
        try:
            ref_path = _resolve_aa_npz_path(target_code)
            with np.load(ref_path, allow_pickle=True) as npz_data:
                aa_data = {}
                for key in npz_data.files:
                    val = npz_data[key]
                    if isinstance(val, np.ndarray) and val.ndim == 0:
                        aa_data[key] = val.item()
                    elif isinstance(val, np.ndarray) and val.dtype == object:
                        aa_data[key] = val.tolist()
                    else:
                        aa_data[key] = val.copy() if isinstance(val, np.ndarray) else val
            _AA_REF_CACHE[target_code] = aa_data
        except Exception as e:
            print(f"Failed to load reference data for {resname}: {e}")
            return None

    cached = _AA_REF_CACHE[target_code]
    return {
        k: (v.copy() if isinstance(v, np.ndarray) else list(v) if isinstance(v, list) else v)
        for k, v in cached.items()
    }


def overwrite_coords_on_reference_data(pocket_data: Dict):
    pocket_residues = {}
    for chain_id, residues in pocket_data.items():
        per_chain_data = {}

        for residue in residues:
            resname = residue['resname']
            resnum = residue['resnum']
            entity_id = residue['entity_id']

            aa_data = load_aa_reference(resname)
            if aa_data is None:
                continue

            atom_orders = STD_AA_ATOMS[resname] if resname in STD_AA_ATOMS else NONSTD_AA_ATOMS['UNK']
            per_residue_temp_data = {
                atom_data['name']: atom_data['coords']
                for atom_data in residue['atoms']
            }

            missing_masks = np.zeros(len(atom_orders), dtype=bool)
            ordered_coords = []
            for i, atom_order in enumerate(atom_orders):
                if atom_order in per_residue_temp_data:
                    ordered_coords.append(per_residue_temp_data[atom_order])
                else:
                    missing_masks[i] = True
                    ordered_coords.append([0.0, 0.0, 0.0])

            pocket_residue_key = (resname, resnum, entity_id)
            new_aa_data = aa_data.copy()
            new_aa_data['coords'] = np.array(ordered_coords, dtype=np.float32)
            new_aa_data['missing_masks'] = missing_masks
            if 'pdb_resnum' in residue:
                new_aa_data['pdb_resnum'] = residue['pdb_resnum']
            if 'pdb_icode' in residue:
                new_aa_data['pdb_icode'] = residue['pdb_icode']
            if 'auth_chain_id' in residue:
                new_aa_data['auth_chain_id'] = residue['auth_chain_id']
            per_chain_data[pocket_residue_key] = new_aa_data

        pocket_residues[chain_id] = per_chain_data

    return pocket_residues
