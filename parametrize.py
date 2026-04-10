#!/usr/bin/env python3

import argparse
import os
import re
import sys
import warnings
import warnings
import logging
from pathlib import Path

import numpy as np

# Warning ignorer

def suppress_warnings():
    '''
    Disables minor warnings inherent !!!only!!! to provided dataset & pyTorch dependencies
    '''
    # RDKit C++ logger (2D/3D geometry warnings)
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')

    warnings.filterwarnings('ignore', category=UserWarning,
                            message='.*2D.*')
    warnings.filterwarnings('ignore', category=FutureWarning,
                            message='.*torch.distributed.reduce_op.*')
    logging.getLogger('torch.distributed').setLevel(logging.ERROR)

# Helpers

def sanitize_name(name: str, idx: int) -> str:
    'Filesystem-safe folder name from molecule name; fallback to ligand_NNNN.'
    if not name or not name.strip():
        return f'ligand_{idx:04d}'
    safe = re.sub(r'[^A-Za-z0-9_\-]', '_', name.strip())
    safe = re.sub(r'_+', '_', safe).strip('_')
    return safe if safe else f'ligand_{idx:04d}'


def read_sdf(sdf_path: str) -> list:
    '''
    Reads molecules from SDF via RDKit (removeHs=False preserves 3-D coords).
    Returns list of (rdkit.Mol, name); 
    Unparseable entries are skipped.
    '''
    from rdkit import Chem
    supplier = Chem.SDMolSupplier(sdf_path, removeHs=False, sanitize=True)
    molecules = []
    for i, mol in enumerate(supplier):
        if mol is None:
            print(f'  [WARN] Molecule #{i} could not be parsed -- skipping.', file=sys.stderr)
            continue
        name = ''
        if mol.HasProp('Molecule Name'):
            name = mol.GetProp('Molecule Name')
        elif mol.HasProp('_Name'):
            name = mol.GetProp('_Name')
        molecules.append((mol, name.strip()))
    return molecules


def deduplicate(molecules: list) -> list:
    '''
    Removes duplicates by SMILES; 
    Keeps first occurrence. 
    Warns about each skipped entry.
    '''
    from rdkit.Chem import MolToSmiles, RemoveHs
    seen = {}
    unique = []
    for mol, name in molecules:
        try:
            smi = MolToSmiles(RemoveHs(mol))
        except Exception:
            smi = None
        if smi is None or smi not in seen:
            if smi is not None:
                seen[smi] = name
            unique.append((mol, name))
        else:
            print(f'  [DEL_DUPL] {name!r} is a duplicate of {seen[smi]!r} -- skipped.',
                  file=sys.stderr)
    removed = len(molecules) - len(unique)
    if removed:
        print(f'  [DEL_DUPL] {removed} duplicate(s) removed, {len(unique)} unique remain.\n',
              file=sys.stderr)
    return unique


# Parametrization

def rdkit_to_openff(rdkit_mol):
    '''
    Converts RDKit Mol to openff-toolkit Molecule; 
    Preserves 3-D positions.
    '''
    from openff.toolkit.topology import Molecule
    return Molecule.from_rdkit(rdkit_mol, allow_undefined_stereo=True)


def parametrize(off_mol, forcefield):
    '''
    Applies OpenFF force field; 
    Returns Interchange with params and positions.
    '''
    from openff.toolkit.topology import Topology
    topology = Topology.from_molecules([off_mol])
    return forcefield.create_interchange(topology)


def add_box(interchange, padding_nm: float = 2.0):
    '''
    Adds cubic box = molecule extent + 2*padding.
    Because it's required by GROMACS 2020 and younger versions for non-periodic single-molecule exports.
    '''
    from openff.units import unit
    positions   = interchange.positions.to(unit.nanometer).magnitude
    box_lengths = positions.max(axis=0) - positions.min(axis=0) + 2.0 * padding_nm
    box_lengths = np.maximum(box_lengths, 3.0)
    interchange.box = np.diag(box_lengths) * unit.nanometer


def write_gromacs(interchange, out_dir: Path) -> None:
    '''
    Writes ligand.gro, topol.top, ligand.pdb into out_dir.
    '''
    out_dir.mkdir(parents=True, exist_ok=True)
    interchange.to_gromacs(prefix=str(out_dir / 'ligand'))
    generated_top = out_dir / 'ligand.top'
    if generated_top.exists():
        generated_top.rename(out_dir / 'topol.top')
    try:
        interchange.to_pdb(str(out_dir / 'ligand.pdb'))
    except Exception as exc:
        print(f'  [WARN] PDB export failed ({exc}); ligand.gro is available.', file=sys.stderr)


def process_sdf(sdf_path: str, ff_name: str, out_root: str, padding_nm: float = 2.0) -> None:
    '''
    Full pipeline: reads SDF, delites duplicates, parametrizes and writes .gro files.
    '''
    from openff.toolkit.typing.engines.smirnoff import ForceField
    print(f'Force field : {ff_name}')
    forcefield = ForceField(ff_name)
    print(f'Input SDF   : {sdf_path}')
    molecules = read_sdf(sdf_path)
    print(f'Molecules   : {len(molecules)} total')
    molecules = deduplicate(molecules)
    print(f'{len(molecules)} unique\n')
    out_root_path = Path(out_root)
    out_root_path.mkdir(parents=True, exist_ok=True)
    success = failed = 0
    for idx, (rdkit_mol, mol_name) in enumerate(molecules):
        folder = sanitize_name(mol_name, idx)
        label  = mol_name or f'<unnamed #{idx}>'
        print(f'[{idx + 1}/{len(molecules)}] {label}  ->  {folder}/')
        try:
            off_mol     = rdkit_to_openff(rdkit_mol)
            interchange = parametrize(off_mol, forcefield)
            add_box(interchange, padding_nm=padding_nm)
            write_gromacs(interchange, out_root_path / folder)
            print('  ok  ligand.pdb  ligand.gro  topol.top')
            success += 1
        except Exception as exc:
            print(f'  fail  {exc}', file=sys.stderr)
            failed += 1
    print(f'\nFinished | success: {success}  failed: {failed}')


# Verification

def parse_gro(gro_path: Path):
    '''
    Parses .gro; returns (positions_angstrom ndarray, elements list, box_nm list).
    '''
    lines = gro_path.read_text().splitlines()
    n = int(lines[1].strip())
    positions, elements = [], []
    for line in lines[2:2 + n]:
        parts     = line.split()
        atom_name = parts[1].lstrip('0123456789')
        element   = ''.join(c for c in atom_name if c.isalpha())[:1].upper()
        x, y, z   = float(parts[3]) * 10, float(parts[4]) * 10, float(parts[5]) * 10
        positions.append([x, y, z])
        elements.append(element)
    box_nm = [float(v) for v in lines[2 + n].split()[:3]]
    return np.array(positions), elements, box_nm


def parse_top(top_path: Path):
    '''
    Parses topol.top; returns dict with section flags, atom count and total charge.
    '''
    text     = top_path.read_text()
    sections = re.findall(r'\[ *(\w+) *\]', text)
    in_atoms, charges, atom_lines = False, [], []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith('['):
            in_atoms = '[ atoms ]' in line or '[atoms]' in line
            continue
        if in_atoms and stripped and not stripped.startswith(';'):
            parts = stripped.split()
            if len(parts) >= 7:
                try:
                    charges.append(float(parts[6]))
                    atom_lines.append(parts)
                except ValueError:
                    pass
    return {
        'sections':        sections,
        'n_atoms':         len(atom_lines),
        'total_charge':    sum(charges),
        'has_moleculetype': 'moleculetype' in sections,
        'has_atoms':        'atoms'        in sections,
        'has_bonds':        'bonds'        in sections,
        'has_angles':       'angles'       in sections,
        'has_dihedrals':    'dihedrals'    in sections,
    }


def max_coord_diff(sdf_pos, sdf_elems, gro_pos, gro_elems):
    '''
    Matches SDF atoms to GRO atoms by element; returns max pairwise distance in Angstrom.
    '''
    diffs, used = [], set()
    for sp, se in zip(sdf_pos, sdf_elems):
        best_d, best_j = np.inf, -1
        for j, (gp, ge) in enumerate(zip(gro_pos, gro_elems)):
            if j in used or ge != se:
                continue
            d = np.linalg.norm(sp - gp)
            if d < best_d:
                best_d, best_j = d, j
        if best_j >= 0:
            used.add(best_j)
            diffs.append(best_d)
    return max(diffs) if diffs else np.nan


def check_molecule(mol, mol_name: str, out_root: Path, coord_tol: float):
    '''
    Runs all checks for one molecule; returns (ok: bool, issues: list[str]).
    '''
    folder = out_root / mol_name
    issues = []
    for fname in ('ligand.gro', 'topol.top', 'ligand.pdb'):
        if not (folder / fname).exists():
            issues.append(f'missing {fname}')
    if any('missing' in i for i in issues):
        return False, issues
    try:
        gro_pos, gro_elems, box_nm = parse_gro(folder / 'ligand.gro')
    except Exception as e:
        issues.append(f'gro parse error: {e}')
        return False, issues
    try:
        top = parse_top(folder / 'topol.top')
    except Exception as e:
        issues.append(f'top parse error: {e}')
        return False, issues
    if any(v < 0.5 for v in box_nm):
        issues.append(f'box too small: {box_nm}')
    for key in ('has_moleculetype', 'has_atoms', 'has_bonds', 'has_angles', 'has_dihedrals'):
        if not top[key]:
            section = key[4:]
            issues.append(f'topology missing [{section}]')
    sdf_n = mol.GetNumAtoms()
    if sdf_n != len(gro_pos):
        issues.append(f'atom count mismatch: SDF={sdf_n} GRO={len(gro_pos)}')
    if top['n_atoms'] > 0 and sdf_n != top['n_atoms']:
        top_n = top['n_atoms']
        issues.append(f'atom count mismatch: SDF={sdf_n} TOP={top_n}')
    sdf_pos   = mol.GetConformer().GetPositions()
    sdf_elems = [mol.GetAtomWithIdx(i).GetSymbol() for i in range(mol.GetNumAtoms())]
    diff = max_coord_diff(sdf_pos, sdf_elems, gro_pos, gro_elems)
    if diff > coord_tol:
        issues.append(f'coords changed: max diff = {diff:.4f} A (tol={coord_tol})')
    q = top['total_charge']
    if abs(q - round(q)) > 0.02:
        issues.append(f'non-integer total charge: {q:.4f} e')
    return len(issues) == 0, issues


def verify(sdf_path: str, out_root: str, coord_tol: float) -> None:
    '''
    Verifies all parametrized molecules: files, topology, coordinates, charges.
    '''
    from rdkit import Chem
    from rdkit.Chem import MolToSmiles, RemoveHs
    supplier  = Chem.SDMolSupplier(sdf_path, removeHs=False, sanitize=True)
    molecules = []
    seen_smi  = set()
    for mol in supplier:
        if mol is None:
            continue
        name = ''
        if mol.HasProp('Molecule Name'):
            name = mol.GetProp('Molecule Name')
        elif mol.HasProp('_Name'):
            name = mol.GetProp('_Name')
        name = name.strip()
        try:
            smi = MolToSmiles(RemoveHs(mol))
        except Exception:
            smi = None
        if smi and smi in seen_smi:
            continue
        if smi:
            seen_smi.add(smi)
        molecules.append((mol, name))
    out_root_path = Path(out_root)
    total = len(molecules)
    passed = failed = 0
    col_w  = max((len(n) for _, n in molecules), default=10) + 2
    header = '  ' + 'Molecule'.ljust(col_w) + ' Status   Issues'
    print(header)
    print('  ' + '-' * (len(header) - 2))
    for mol, name in molecules:
        ok, issues = check_molecule(mol, name, out_root_path, coord_tol)
        mark = 'ok' if ok else '✗'
        if ok:
            print(f'  {name:<{col_w}} {mark}')
            passed += 1
        else:
            issues_str = ' | '.join(issues)
            print(f'  {name:<{col_w}} {mark}  {issues_str}')
            failed += 1
    print()
    print(f'Results: {passed}/{total} passed', end='')
    if failed:
        print(f'  |  {failed} FAILED')
    else:
        print('  -- all OK')


# CLI

def main(): #Comment the first line to disable 2D mols & pyTorch warnings
    suppress_warnings() 
    parser = argparse.ArgumentParser(
        description='Parametrize SDF ligands with OpenFF for Gromacs MM.'
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    # run subcommands
    p_run = sub.add_parser('run', help='Parametrize SDF and write Gromacs files.')
    p_run.add_argument('sdf',                          help='Input SDF file')
    p_run.add_argument('--ff',      default='openff-2.2.1.offxml',
                       help='OpenFF force field (default: openff-2.2.1.offxml)')
    p_run.add_argument('--outdir',  default='output',
                       help='Output root directory (default: ./output)')
    p_run.add_argument('--padding', type=float, default=2.0,
                       help='Box padding in nm (default: 2.0)')

    # verify subcommands
    p_ver = sub.add_parser('verify', help='Verify parametrized output against source SDF.')
    p_ver.add_argument('sdf',                          help='Original input SDF file')
    p_ver.add_argument('--outdir',    default='output',
                       help='Output directory used in run (default: ./output)')
    p_ver.add_argument('--coord-tol', type=float, default=0.02,
                       help='Max allowed coord deviation in Angstrom (default: 0.02)')

    args = parser.parse_args()

    if args.cmd == 'run':
        if not os.path.isfile(args.sdf):
            print(f'Error: file not found: {args.sdf}', file=sys.stderr)
            sys.exit(1)
        process_sdf(args.sdf, args.ff, args.outdir, padding_nm=args.padding)

    elif args.cmd == 'verify':
        if not os.path.isfile(args.sdf):
            print(f'Error: file not found: {args.sdf}', file=sys.stderr)
            sys.exit(1)
        verify(args.sdf, args.outdir, coord_tol=args.coord_tol)


if __name__ == '__main__':
    main()
