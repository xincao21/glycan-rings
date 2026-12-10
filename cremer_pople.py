import csv
import glob
import os
import re
import shutil
import sys
import io
import contextlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from glycan_ring_analysis import GlycanModel


def cremer_pople(coords):
    """Cremer-Pople puckering coordinates for a ring given its atom coordinates in ring order.

    Returns a dict with the total puckering amplitude Q, the amplitudes q_m and the
    phases phi_m (radians) for m = 2..floor((N-1)/2), plus q_{N/2} for even rings.
    """
    P = np.asarray(coords, dtype=float)
    N = len(P)
    centre = P.mean(axis=0)
    rel = P - centre
    # ring-order normal: sum of cross products of consecutive radius vectors
    normal = np.sum(np.cross(rel, np.roll(rel, -1, axis=0)), axis=0)
    normal /= np.linalg.norm(normal)
    z = rel @ normal

    j = np.arange(1, N + 1)
    out = {"Q": np.sqrt(np.sum(z**2)), "z": z}
    amps, phis = {}, {}
    for m in range(2, (N - 1) // 2 + 1):
        c = np.sqrt(2.0 / N) * np.sum(z * np.cos(2 * np.pi * m * j / N))
        s = -np.sqrt(2.0 / N) * np.sum(z * np.sin(2 * np.pi * m * j / N))
        amps[m] = np.hypot(c, s)
        phis[m] = np.arctan2(s, c) % (2 * np.pi)
    if N % 2 == 0:
        amps[N // 2] = np.sum(((-1.0) ** j) * z) / np.sqrt(N)
    out["q"] = amps
    out["phi"] = phis
    return out


def dihedral(p0, p1, p2, p3):
    """IUPAC dihedral angle (degrees, -180..180) for four points."""
    b0 = p0 - p1
    b1 = (p2 - p1) / np.linalg.norm(p2 - p1)
    b2 = p3 - p2
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def ring_torsions(coords):
    """Endocyclic torsions of a ring in ring order; entry k is about the bond between atoms k+1 and k+2."""
    P = np.asarray(coords, dtype=float)
    N = len(P)
    return [dihedral(P[k % N], P[(k + 1) % N], P[(k + 2) % N], P[(k + 3) % N]) for k in range(N)]


def self_test():
    N = 5
    q, phi = 0.4, np.radians(144.0)
    j = np.arange(1, N + 1)
    z = np.sqrt(2.0 / N) * q * np.cos(phi + 2 * np.pi * 2 * j / N)
    res = cremer_pople(np.column_stack([np.cos(2 * np.pi * j / N), np.sin(2 * np.pi * j / N), z]))
    assert abs(res["q"][2] - q) < 1e-10, res["q"]
    assert abs(res["phi"][2] - phi) < 1e-10, np.degrees(res["phi"][2])
    assert abs(dihedral(np.array([1.0, 0, 0]), np.array([0.0, 0, 0]),
                        np.array([0.0, 0, 1]), np.array([0.0, 1, 1]))- 90.0) < 1e-10
    assert abs(abs(dihedral(np.array([1.0, 0, 0]), np.array([0.0, 0, 0]),
                            np.array([0.0, 0, 1]), np.array([-1.0, 0, 1]))) - 180.0) < 1e-10


PDB_RE = re.compile(r"step(\d+)_sol(\d)\.pdb$")


def ring_type_5(phi_rad):
    """Envelope if phi2 is within 9 deg of a multiple of 36 deg (E at 0, 36, ...), else twist."""
    d = np.degrees(phi_rad) % 36.0
    return "envelope" if min(d, 36.0 - d) < 9.0 else "twist"


def furanose_name(coords, labels):
    """Name (e.g. '4TO', '2E', 'E1') and phase distance (deg) of a five-membered ring.

    coords: ring atoms in ring order starting at the ring O; labels: matching position labels.
    Follows the naming in 56rings/double_sugars/cremer_pople.py (furanose_ideals/classify)
    so the names are comparable with pdb_ring_conformations.csv.
    """
    P = np.asarray(coords, dtype=float)
    n = len(P)
    r = P - P.mean(axis=0)
    ang = 2 * np.pi * np.arange(n) / n
    normal = np.cross((r * np.sin(ang)[:, None]).sum(axis=0), (r * np.cos(ang)[:, None]).sum(axis=0))
    z = r @ (normal / np.linalg.norm(normal))
    c = np.sqrt(2 / n) * np.sum(z * np.cos(2 * ang))
    s = -np.sqrt(2 / n) * np.sum(z * np.sin(2 * ang))
    phi = np.degrees(np.arctan2(s, c)) % 360
    best = None
    for m in range(20):
        ideal = 18.0 * m
        zi = np.cos(np.radians(ideal) + 4 * np.pi * np.arange(n) / n)
        order = np.argsort(-np.abs(zi))
        if m % 2 == 0:
            a = order[0]
            name = f"{labels[a]}E" if zi[a] > 0 else f"E{labels[a]}"
        else:
            a, b = order[0], order[1]
            up, dn = (a, b) if zi[a] > 0 else (b, a)
            name = f"{labels[up]}T{labels[dn]}"
        d = abs((phi - ideal + 180) % 360 - 180)
        if best is None or d < best[1]:
            best = (name, d)
    return best


def main():
    self_test()
    here = os.path.dirname(os.path.abspath(__file__))
    fru = os.path.join(here, "fru_path")
    files = sorted(glob.glob(os.path.join(fru, "*.pdb")),
                   key=lambda f: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", os.path.basename(f))])

    rows = []
    csv_rows = []
    furanose_entries = []
    for f in files:
        with contextlib.redirect_stdout(io.StringIO()):
            tree = GlycanModel(f)
        m = PDB_RE.search(os.path.basename(f))
        frame, sol = (int(m.group(1)), int(m.group(2))) if m else (None, None)
        for ri, ring in enumerate(tree.atom_rings):
            cp = cremer_pople(tree.coords[list(ring)])
            rows.append(dict(file=os.path.basename(f), frame=frame, sol=sol, ring=ri,
                             N=len(ring), Q=cp["Q"], q=cp["q"], phi=cp["phi"]))
            qs = ", ".join(f"q{m}={v:.4f}" for m, v in cp["q"].items())
            ph = ", ".join(f"phi{m}={np.degrees(v):.2f}" for m, v in cp["phi"].items())
            print(f"{os.path.basename(f):38s} ring {ri} (N={len(ring)}): Q={cp['Q']:.4f} A, {qs}, {ph}")
            if len(ring) == 5 and frame is not None:
                names = []
                for i in ring:
                    info = tree.mol.GetAtomWithIdx(int(i)).GetPDBResidueInfo()
                    names.append(info.GetName().strip() if info else f"atom{i}")
                tors = ring_torsions(tree.coords[list(ring)])
                row = dict(file=os.path.basename(f), frame=frame, sol=sol,
                           conformation_class=ring_type_5(cp["phi"][2]),
                           Q=round(cp["Q"], 6), q2=round(cp["q"][2], 6),
                           phi2_deg=round(float(np.degrees(cp["phi"][2])), 4))
                for k, t in enumerate(tors):
                    bond = f"{names[(k + 1) % 5]}_{names[(k + 2) % 5]}"
                    row[f"tor_{bond}_deg"] = round(float(t), 4)
                csv_rows.append(row)
                o_pos = next(k for k, nm in enumerate(names) if nm.startswith("O"))
                order = [(o_pos + k) % 5 for k in range(5)]
                # C2..C5 are numbered 1..4 here (fructofuranose), so names such as 2T1 and E1 exist
                labels = ["O"] + [str(int(names[k][1:]) - 1) for k in order[1:]]
                name, dist = furanose_name(tree.coords[[ring[k] for k in order]], labels)
                furanose_entries.append(dict(file=os.path.basename(f), path=f, frame=frame, sol=sol,
                                             name=name, dist=dist, q2=cp["q"][2]))

    five = [r for r in rows if r["N"] == 5]
    if not five:
        print("No 5-membered rings found; nothing to plot.")
        return

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    markers = {0: "o", 1: "^"}
    type_colors = {"envelope": "#8e6fc9", "twist": "#e377c2"}
    for r in five:
        if r["frame"] is None:
            continue
        ax.scatter(r["phi"][2], r["q"][2], color=type_colors[ring_type_5(r["phi"][2])],
                   marker=markers.get(r["sol"], "s"), s=12, zorder=3)
    handles = [Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in type_colors.items()]
    handles += [Line2D([], [], marker=m, ls="", color="gray", label=f"group{k}")
                for k, m in markers.items()]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.15, -0.12), fontsize=8)
    ax.set_rlim(0, 0.7)
    out_png = os.path.join(fru, "cremer_pople_5ring.png")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"Saved plot to {out_png}")

    out_csv = os.path.join(fru, "cremer_pople_5ring.csv")
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Saved {len(csv_rows)} rows to {out_csv}")

    select_representatives(furanose_entries, fru)


REPRESENTATIVE_CLASSES = ["4TO", "4E", "4T3", "E3", "2T3", "2E", "2T1", "E1", "OT1"]


def select_representatives(entries, fru):
    """For each target class, take the group1 conformation closest to its ideal phase and
    copy it and its group0 partner (same frame) into fru/representative/."""
    sub = os.path.join(fru, "representative")
    os.makedirs(sub, exist_ok=True)
    by_key = {(e["frame"], e["sol"]): e for e in entries}
    print("\nRepresentative conformations (group1, with group0 partner):")
    for target in REPRESENTATIVE_CLASSES:
        cands = [e for e in entries if e["sol"] == 1 and e["name"] == target]
        if not cands:
            print(f"{target:5s}: no group1 conformation with this class")
            continue
        g1 = min(cands, key=lambda e: (e["dist"], -e["q2"]))
        g0 = by_key.get((g1["frame"], 0))
        print(f"{target:5s}: group1 {g1['file']} ({g1['name']}, {g1['dist']:.1f} deg from ideal)")
        if g0 is None:
            print("       group0 partner not found")
            continue
        print(f"       group0 {g0['file']} ({g0['name']}, {g0['dist']:.1f} deg from ideal)")
        for e in (g1, g0):
            shutil.copy2(e["path"], sub)
    print(f"Copied representative PDBs to {sub}")


if __name__ == "__main__":
    main()
