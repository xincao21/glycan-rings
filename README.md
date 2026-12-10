# Glycan ring conformation generation

Analyses one sugar ring of a glycan PDB structure. For a 6-membered ring it finds the
alternative solutions that close the ring with the same bond lengths, bond angles and
torsions, and classifies each one. For a 5-membered ring it scans the ring torsion
and writes every closure solution.

## Files

| File | Role |
| --- | --- |
| `glycan_ring_analysis.py` | Main program (CLI entry point) |
| `cremer_pople.py` | Cremer-Pople analysis and plots for 5-membered-ring outputs |
| `requirements.txt` | Python dependencies |
| `six_ring/basics.py` | Small geometry helpers (`cos_sin`, `angle`, `torsion`, `moment`) |
| `six_ring/construction.py` | Chain placement from bond lengths, angles and torsions |
| `six_ring/drivers.py` | 6-membered ring closure solver (`program_Int`) |
| `six_ring/builds.py` | Closure-matrix builders (`buildLeft`, `buildRight`) used by `drivers.py` |
| `six_ring/computing.py` | SVD and eigen elimination routines used by `drivers.py` |
| `six_ring/shifts.py` | Shift and axis/link multiplication helpers used by `builds.py` |
| `five_ring/five_ring_closure.py` | `proline` builder, used by the 5-membered ring scan (imports `six_ring/basics.py` and `six_ring/construction.py`) |

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.13.9, numpy 2.3.1, scipy 1.16.3, RDKit 2025.09.1 and matplotlib 3.10.6.

## Usage

```bash
python glycan_ring_analysis.py INPUT.pdb [--ring INDEX] [--output DIR]
```

- `INPUT.pdb` (required): input structure.
- `--ring INDEX`: index into the rings RDKit finds in the structure (default `0`).
- `--output DIR`: output directory. Default: the folder containing the input file.

Output files are named after the input file stem:

- 6-membered ring: `{stem}_six_ring_sol{k}.pdb`, one file per solution.
- 5-membered ring: `{stem}_five_ring_step{j}_sol{k}.pdb`, one file per scan step `j` and solution `k`. A plot of the solved torsions against the perturbed torsion, one line per branch, is saved as `{stem}_five_ring_scan.png`.

Rings with any other size are reported and skipped. A structure that fails to load prints
a message to stderr and exits with status 1.

Example:

```bash
python glycan_ring_analysis.py 4kyt_carbs_D_1.pdb --ring 0 --output results/
```

## Conformation classes (6-membered rings)

Each 6-membered ring is classified from its Cremer-Pople puckering coordinates $\theta(^{\circ})$ and $\varphi(^{\circ})$, where $\varphi$ is the torsion $\varphi_2$ folded into 0–60°. Classes are checked in this order, and any point that
matches no row is **Intermediate**.

| Class | $\theta(^{\circ})$ range | $\varphi(^{\circ})$ range |
|---|---|---|
| Chair | 0–10 or 170–180 | any |
| Boat | 80–100 | 0–10 or 50–60 |
| Skew-boat | 80–100 | 20–40 |
| Half-chair | 40–60 or 119–139 | 20–45 |
| Envelope | 44–64 or 115–135 | 0–10 or 50–60 |
| Intermediate | anything else | — |

Reference structures: `5gtg_carbs_I_2.pdb` ($\theta = 119.3^{\circ}$, $\varphi = 54.3^{\circ}$) gives Envelope solutions.
`4ret_carbs_I.pdb` ($\theta = 89.3^{\circ}$, $\varphi = 9.8^{\circ}$) gives Boat. `1abr_carbs_C_4.pdb` ($\theta = 88.7^{\circ}$,
$\varphi = 34.0^{\circ}$) gives Skew-boat. `4kyt_carbs_D_1.pdb` ($\theta = 128.8^{\circ}$, $\varphi = 41.6^{\circ}$) is Intermediate,
because its $\varphi$ lies just outside the Half-chair window.

## 5-membered ring scan

The ring torsion is scanned from a fixed absolute start value, in fixed increments:

| Parameter | Value |
| --- | --- |
| `SCAN_START` | -0.65 rad |
| `SCAN_STEP` | 0.01 rad |
| `SCAN_STEPS` | 130 |

Each step's closure solutions are written automatically. Steps that have no solution
are skipped and the scan continues.

## Examples

Each example uses the default ring (`--ring 0`). Commands write to `results/`, so the sample
folder is left unchanged.

| Input (`tests/data/`) | Ring size | Command | Output | Classes |
| --- | --- | --- | --- | --- |
| `1abr_carbs_C_4.pdb` | 6 | `python glycan_ring_analysis.py tests/data/1abr_carbs_C_4.pdb --output results/` | 8 PDBs, `1abr_carbs_C_4_six_ring_sol0.pdb` to `sol7.pdb` | Skew-boat (sol0–3), Boat (sol4, sol6), Chair (sol5, sol7) |
| `4kyt_carbs_D_1.pdb` | 6 | `python glycan_ring_analysis.py tests/data/4kyt_carbs_D_1.pdb --output results/` | 4 PDBs, `sol0` to `sol3` | Half-chair (all 4) |
| `4ret_carbs_I.pdb` | 6 | `python glycan_ring_analysis.py tests/data/4ret_carbs_I.pdb --output results/` | 4 PDBs, `sol0` to `sol3` | Boat (sol0, sol2), Chair (sol1, sol3) |
| `5gtg_carbs_I_2.pdb` | 6 | `python glycan_ring_analysis.py tests/data/5gtg_carbs_I_2.pdb --output results/` | 4 PDBs, `sol0` to `sol3` | Envelope (all 4) |
| `2ny1_carbs_E_2.pdb` | 5 | `python glycan_ring_analysis.py tests/data/2ny1_carbs_E_2.pdb --output results/` | 234 PDBs (117 scan steps × 2 branches) and `2ny1_carbs_E_2_five_ring_scan.png` | Not classified (5-membered ring) |

For the 5-membered ring example, steps 0–6 and 124–129 of the scan have no closure, so they are skipped.

## Limitations

- Changing one ring moves the atoms of the rings that follow it, because substituents
  and downstream residues are moved rigidly with the construction. This is intended.
- The 6-membered ring classification thresholds are not validated against a literature set; the structures listed above are the only checks.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests use the standard library only and the sample structures in `tests/data/`.

## cremer_pople.py

Reads every `*.pdb` in a `fru_path/` folder next to the script, which should contain
5-membered ring outputs from `glycan_ring_analysis.py`. It then:

- computes Cremer-Pople parameters and a furanose label for each structure,
- writes `fru_path/cremer_pople_5ring.csv` and `fru_path/cremer_pople_5ring.png`,
- copies, for each of 9 target furanose puckers (4TO, 4E, 4T3, E3, 2T3, 2E, 2T1, E1, OT1), the closest matching conformation and its partner solution from the same frame into `fru_path/representative/`.

```bash
python cremer_pople.py
```

## Contact information

Xin Cao, Simons Center for Computational Physical Chemistry, New York University, xc3410@nyu.edu
