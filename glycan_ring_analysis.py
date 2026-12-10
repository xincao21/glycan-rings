"""Ring detection, kinematic torsion tree and ring-conformation scans for glycans.
   Usage: python glycan_ring_analysis.py PDB [--ring INDEX] [--output DIR]
"""
import argparse
import os
import re

import numpy as np
from rdkit import Chem

from five_ring.five_ring_closure import proline
from six_ring.construction import chain_tor, chain_xyz_from_angles
from six_ring.drivers import program_Int

CHAIR, BOAT, SKEW_BOAT, HALF_CHAIR, ENVELOPE, INTERMEDIATE = 1, 2, 3, 4, 5, 6
CONFORMATION_NAMES = {CHAIR: 'Chair', BOAT: 'Boat', SKEW_BOAT: 'Skew-boat', HALF_CHAIR: 'Half-chair',
                      ENVELOPE: 'Envelope', INTERMEDIATE: 'Intermediate'}

# Canonical atom order (by PDB atom name) used to reorder sugar rings.
RING_TARGET_ORDERS = {
    5: ('C2', 'C3', 'C4', 'C5', 'O5'),
    6: ('C1', 'C2', 'C3', 'C4', 'C5', 'O5'),
}

SCAN_START = -0.65   # radians, C-ring torsion value at scan step 0
SCAN_STEP = 0.01     # radians per scan step
SCAN_STEPS = 130
SCAN_TORSION_INDEX = 4  # index of the perturbed torsion in the 5-ring torsion array


def _normalize(v):
    return v / np.linalg.norm(v)


def _puckering_theta_phi(xyz):
    """Cremer-Pople theta (degrees) and phi2 (degrees, 0-360) of a 6-membered ring, coordinates in ring order."""
    P = np.asarray(xyz, dtype=float)
    rel = P - P.mean(axis=0)
    normal = _normalize(np.sum(np.cross(rel, np.roll(rel, -1, axis=0)), axis=0))
    z = rel @ normal
    j = np.arange(1, 7)
    c = np.sqrt(2.0 / 6) * np.sum(z * np.cos(2 * np.pi * 2 * j / 6))
    s = -np.sqrt(2.0 / 6) * np.sum(z * np.sin(2 * np.pi * 2 * j / 6))
    q2 = np.hypot(c, s)
    q3 = np.sum((-1.0) ** j * z) / np.sqrt(6)
    theta = np.degrees(np.arctan2(q2, q3))
    phi2 = np.degrees(np.arctan2(s, c)) % 360
    return theta, phi2


def classify_conformation(xyz):
    """Classify a 6-membered ring from its coordinates (ring order) by Cremer-Pople theta and phase.

    The phase u is phi2 folded into 0-60 degrees. Points that match no row are Intermediate.
    """
    theta, phi2 = _puckering_theta_phi(xyz)
    u = phi2 % 60
    if theta <= 10 or theta >= 170:
        return CHAIR
    boat_phase = u <= 10 or 50 <= u < 60
    if 80 <= theta <= 100:
        if boat_phase:
            return BOAT
        if 20 <= u <= 40:
            return SKEW_BOAT
    if 40 <= theta <= 60 or 119 <= theta <= 139:
        if 20 <= u <= 45:
            return HALF_CHAIR
    if 44 <= theta <= 64 or 115 <= theta <= 135:
        if boat_phase:
            return ENVELOPE
    return INTERMEDIATE


def circular_difference(a, b):
    """Element-wise difference of angles in radians, wrapped to [-pi, pi)."""
    return (np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + np.pi) % (2 * np.pi) - np.pi


class GlycanModel:
    """RDKit-backed model of a glycan PDB: coordinates, rings and PDB writing.

    Atom indices are RDKit's 0-based indices. Coordinates are kept in
    ``self.coords`` as an (N, 3) array and copied into the RDKit conformer
    by ``_write_conformer`` before a PDB is saved.

    ``atom_rings`` comes from RDKit. 5- and 6-membered sugar rings are
    reordered to the canonical order in RING_TARGET_ORDERS when the PDB
    atom names are available.
    """

    def __init__(self, mol_file):
        self.mol = Chem.MolFromPDBFile(mol_file, removeHs=False)
        if self.mol is None:
            raise ValueError("RDKit failed to read the PDB. Ensure it has valid connectivity.")
        self.coords = self.mol.GetConformer().GetPositions()
        self.atom_rings = [tuple(int(a) for a in ring) for ring in self.mol.GetRingInfo().AtomRings()]
        self._canonicalize_rings()

    def _canonicalize_rings(self):
        for ri, ring in enumerate(self.atom_rings):
            target = RING_TARGET_ORDERS.get(len(ring))
            if target is None:
                continue
            names = self._pdb_atom_names(ring)
            if names is None or not set(target).issubset(names):
                continue
            new_ring = tuple(ring[names.index(name)] for name in target)
            if self._is_bonded_cycle(new_ring):
                self.atom_rings[ri] = new_ring

    def _pdb_atom_names(self, ring):
        names = []
        for ai in ring:
            info = self.mol.GetAtomWithIdx(int(ai)).GetPDBResidueInfo()
            if info is None:
                return None
            names.append(re.sub(r'[^A-Za-z0-9]', '', info.GetName()).upper())
        return names

    def _is_bonded_cycle(self, ring):
        n = len(ring)
        return all(self.mol.GetBondBetweenAtoms(ring[k], ring[(k + 1) % n]) is not None for k in range(n))

    def _write_conformer(self):
        conf = self.mol.GetConformer()
        for i, xyz in enumerate(self.coords):
            conf.SetAtomPosition(i, tuple(float(x) for x in xyz))

    def save_pdb(self, output_name):
        Chem.MolToPDBFile(self.mol, output_name)


def kabsch(P, Q):
    """Return rotation Rm (proper) and translation t such that Rm @ P_i + t ~ Q_i."""
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    Rm = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return Rm, qc - Rm @ pc


def ring_atom_frames(ring_xyz):
    """Local frame (columns x, y, z) at each ring atom, from its two ring neighbours.

    x bisects the two ring bonds, z is the ring-plane normal, y = z cross x.
    """
    n = len(ring_xyz)
    frames = []
    for i in range(n):
        u = _normalize(ring_xyz[i - 1] - ring_xyz[i])
        w = _normalize(ring_xyz[(i + 1) % n] - ring_xyz[i])
        x = _normalize(u + w)
        z = _normalize(np.cross(u, w))
        frames.append(np.column_stack([x, np.cross(z, x), z]))
    return frames


def ring_branches(tree, ring_atoms):
    """For each ring atom, the sorted atom indices of everything hanging off it (not through the ring)."""
    ring_set = {int(a) for a in ring_atoms}
    mol = tree.mol
    branches = []
    for a in ring_atoms:
        start = [nb.GetIdx() for nb in mol.GetAtomWithIdx(int(a)).GetNeighbors() if nb.GetIdx() not in ring_set]
        seen = set(start)
        stack = list(start)
        while stack:
            k = stack.pop()
            for nb in mol.GetAtomWithIdx(k).GetNeighbors():
                j = nb.GetIdx()
                if j not in ring_set and j not in seen:
                    seen.add(j)
                    stack.append(j)
        branches.append(sorted(seen))
    return branches


def apply_ring_internal_coords(tree, ring_atoms, new_ring_xyz, anchor=None, update_conformer=True):
    """Replace the ring geometry with new_ring_xyz and carry the substituents along.

    The new ring is superposed on the current ring (Kabsch). If `anchor` is a
    position in ring_atoms, it is placed so that anchor's local frame is
    unchanged. Each substituent moves rigidly with the local frame of the ring
    atom it is attached to. Returns a copy of the full coordinate array.
    """
    ring_atoms = [int(a) for a in ring_atoms]
    coords = tree.coords
    old_xyz = coords[ring_atoms].copy()
    new_xyz = np.array(new_ring_xyz, dtype=float)
    old_frames = ring_atom_frames(old_xyz)
    new_frames = ring_atom_frames(new_xyz)

    if anchor is None:
        Rm, t = kabsch(new_xyz, old_xyz)
    else:
        Rm = old_frames[anchor] @ new_frames[anchor].T
        t = old_xyz[anchor] - Rm @ new_xyz[anchor]
    new_xyz = new_xyz @ Rm.T + t
    new_frames = [Rm @ F for F in new_frames]

    for i, atoms in enumerate(ring_branches(tree, ring_atoms)):
        if atoms:
            Rb = new_frames[i] @ old_frames[i].T
            coords[atoms] = (coords[atoms] - old_xyz[i]) @ Rb.T + new_xyz[i]
    coords[ring_atoms] = new_xyz

    if update_conformer:
        tree._write_conformer()
    return coords.copy()


def write_six_membered_solutions(tree, ring_atoms, b_len, b_ang, sols_arr, stem, output_dir):
    """Write each closure solution of a 6-membered ring to its own PDB file.

    Each solution is built from its torsions and checked by recomputing bond
    lengths, bond angles and torsions from the built coordinates. Valid
    solutions are superposed onto the current ring so the rest of the molecule
    stays in place. The tree's coordinates are restored afterwards.
    Returns the list of written file paths.
    """
    ring_atoms = [int(a) for a in ring_atoms]
    os.makedirs(output_dir, exist_ok=True)
    base_coords = tree.coords.copy()
    written = []
    for k, seg in enumerate(sols_arr):
        xyz = chain_xyz_from_angles(b_len, b_ang, seg)
        t_chk, a_chk, l_chk = chain_tor(len(ring_atoms), xyz)
        err = max(np.abs(circular_difference(t_chk, seg)).max(),
                  np.abs(a_chk - b_ang).max(),
                  np.abs(l_chk - b_len).max())
        if err > 1e-6:
            print(f"Solution {k}: rebuilt geometry differs from solution by {err:.2e}, skipping.")
            continue
        tree.coords[:] = base_coords
        apply_ring_internal_coords(tree, ring_atoms, xyz)
        path = os.path.join(output_dir, f"{stem}_six_ring_sol{k}.pdb")
        tree.save_pdb(path)
        written.append(path)
        print(f"Solution {k}: wrote {path}")
    tree.coords[:] = base_coords
    tree._write_conformer()
    return written


def analyze_six_membered_ring(b_len, b_ang, b_tor):
    """Enumerate the closure solutions for a 6-membered ring and report the best match to b_tor.

    Returns the (Nsol, 6) array of solution torsions, or None when there are no solutions.
    """
    nsol, sols = program_Int(6, b_len, b_ang, b_tor, [1, 2, 3, 4, 5, 6])
    print(f"Found {nsol} solutions for 6-membered ring conformation.")
    if nsol == 0:
        return None
    sols_arr = np.asarray(sols, dtype=float).reshape(-1, 6)
    print(f"Solutions (each row is a solution segment of 6 torsion angles):\n{sols_arr}")

    scores = [np.linalg.norm(circular_difference(seg, b_tor)) for seg in sols_arr]
    best = int(np.argmin(scores))
    classes = [classify_conformation(chain_xyz_from_angles(b_len, b_ang, seg)) for seg in sols_arr]
    print(f"Best matching solution index: {best} (0-based). Score: {scores[best]:.6f}")
    print(f"Conformation classification for each solution: {[CONFORMATION_NAMES[c] for c in classes]}")
    print(f"{CONFORMATION_NAMES[classes[best]]} conformation detected!")
    return sols_arr


def plot_five_membered_scan(perturbed_deg, solutions_deg, stem, output_dir):
    """Plot each free torsion of the 5-membered ring against the perturbed torsion, one line per closure branch.

    solutions_deg has shape (n_steps, 2, 5); NaN marks a branch without a closure at that step.
    """
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 8))
    axes = fig.subplots(2, 2).ravel()
    free = [i for i in range(5) if i != SCAN_TORSION_INDEX]
    for ax, i in zip(axes, free):
        for k, color in ((0, 'tab:blue'), (1, 'tab:orange')):
            ax.plot(perturbed_deg, solutions_deg[:, k, i], 'o-', ms=3, color=color, label=f'branch {k}')
        ax.set_xlim(-50, 50)
        ax.set_ylim(-50, 50)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel(rf'$\phi_{{{SCAN_TORSION_INDEX + 1}}}$ (deg)')
        ax.set_ylabel(rf'$\phi_{{{i + 1}}}$ (deg)')
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{stem}_five_ring_scan.png"), dpi=150)


def scan_five_membered_ring(tree, ring_index, b_len, b_ang, b_tor, stem, output_dir):
    """Scan the C-ring torsion of a 5-membered ring and write each closure solution to output_dir."""
    ring = tree.atom_rings[ring_index]
    tor_ref = np.array(b_tor, dtype=float)
    scan_tor = tor_ref.copy()
    os.makedirs(output_dir, exist_ok=True)
    perturbed_deg = []
    solutions_deg = []

    for j in range(SCAN_STEPS):
        scan_tor[SCAN_TORSION_INDEX] = SCAN_START + j * SCAN_STEP
        out = proline(b_len, b_ang, scan_tor, return_coords=True)
        if isinstance(out, dict):
            print(f"Step {j}: {out['reason']}, skipping.")
            continue
        cur, angles, ring_xyz = out
        valid = [k for k in range(2) if np.any(ring_xyz[k])]
        if not valid:
            print(f"Step {j}: no closure solution with coordinates, skipping.")
            continue
        scores = [np.linalg.norm(circular_difference(cur[k], tor_ref)) for k in valid]
        k_best = valid[int(np.argmin(scores))]

        perturbed_deg.append(np.degrees(scan_tor[SCAN_TORSION_INDEX]))
        solutions_deg.append([np.degrees(cur[k]) if k in valid else np.full(5, np.nan) for k in range(2)])

        base_coords = tree.coords.copy()
        for k in valid:
            tree.coords[:] = base_coords
            apply_ring_internal_coords(tree, ring, ring_xyz[k])
            tree.save_pdb(os.path.join(output_dir, f"{stem}_five_ring_step{j}_sol{k}.pdb"))
            print(f"Step {j} (b_tor[4]={scan_tor[4]:.3f} rad), solution {k}: "
                  f"torsions (deg) = {np.degrees(cur[k])}, bond angles (deg) = {np.degrees(angles[k])}")
        # Continue the next step from the closest solution.
        tree.coords[:] = base_coords
        apply_ring_internal_coords(tree, ring, ring_xyz[k_best])

    if solutions_deg:
        plot_five_membered_scan(np.array(perturbed_deg), np.array(solutions_deg), stem, output_dir)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyse one sugar ring of a glycan PDB.")
    parser.add_argument('pdb', help='input PDB file')
    parser.add_argument('--ring', type=int, default=0, help='index into atom_rings to analyse')
    parser.add_argument('--output', help='directory for output PDB files (default: folder of the input file)')
    args = parser.parse_args(argv)
    output_dir = args.output or os.path.dirname(os.path.abspath(args.pdb))

    try:
        tree = GlycanModel(args.pdb)
    except Exception as exc:
        raise SystemExit(f"Failed to load '{args.pdb}': {exc}")
    print(f"RDKit detected {len(tree.atom_rings)} rings.")
    if not 0 <= args.ring < len(tree.atom_rings):
        parser.error(f"--ring must be in [0, {len(tree.atom_rings) - 1}]")

    stem = os.path.splitext(os.path.basename(args.pdb))[0]
    ring = tree.atom_rings[args.ring]
    cur_coord = tree.coords[list(ring)]
    b_tor, b_ang, b_len = chain_tor(len(ring), cur_coord)
    print(f"Computed bond lengths: {b_len}")
    print(f"Computed bond angles (degrees): {b_ang}")
    print(f"Computed torsion angles (degrees): {b_tor}")

    if len(ring) == 6:
        sols_arr = analyze_six_membered_ring(b_len, b_ang, b_tor)
        if sols_arr is not None:
            write_six_membered_solutions(tree, ring, b_len, b_ang, sols_arr, stem, output_dir)
    elif len(ring) == 5:
        print('5-membered ring here!')
        scan_five_membered_ring(tree, args.ring, b_len, b_ang, b_tor, stem, output_dir)
    else:
        print(f"Ring {args.ring} has {len(ring)} atoms, skipping conformation analysis.")


if __name__ == "__main__":
    main()
