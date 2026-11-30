"""Can CHGNet stand in for DFT? Relax real vacancies with CHGNet and compare to the DFT result.

For each neutral vacancy: take the pristine supercell, delete the atom, relax with CHGNet
(fixed cell), then compare the displacement of every atom within the crop radius against
the DFT-relaxed structure from the Kumagai database.

  error_ratio = RMS(CHGNet displacement - DFT displacement) / RMS(DFT displacement)

A ratio below 1 means CHGNet recovers part of the relaxation; near 0 means it matches.
A ratio of 1 is what "do nothing, skip relaxation" scores, so it is the line to beat.

Usage: python3 -I scripts/validate_chgnet.py --data-dir D --site-info S --workdir W
           --formulas MgO ZnO ... --max-atoms 130 --csv out.csv
"""
import argparse
import csv
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
warnings.filterwarnings("ignore")

from pymatgen.core import Structure  # noqa: E402

from defectgen.crop import crop_vacancy  # noqa: E402
from defectgen.kumagai import VacancyRecord, load_neutral_vacancies  # noqa: E402


def chgnet_relax(structure, relaxer, fmax, steps):
    result = relaxer.relax(structure, fmax=fmax, steps=steps, relax_cell=False, verbose=False)
    final = result["final_structure"]
    n_steps = len(result["trajectory"].energies)
    return final, n_steps


def mace_relax(structure, calc, fmax, steps):
    """Fixed-cell BFGS relaxation with a MACE-MP-0 calculator through ASE."""
    from ase.optimize import BFGS
    from pymatgen.io.ase import AseAtomsAdaptor

    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calc
    opt = BFGS(atoms, logfile=None)
    opt.run(fmax=fmax, steps=steps)
    return AseAtomsAdaptor.get_structure(atoms), opt.nsteps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--site-info", required=True, type=Path)
    ap.add_argument("--workdir", required=True, type=Path)
    ap.add_argument("--formulas", nargs="+", required=True)
    ap.add_argument("--max-atoms", type=int, default=130)
    ap.add_argument("--radius", type=float, default=5.0)
    ap.add_argument("--fmax", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--potential", choices=["chgnet", "mace"], default="chgnet")
    ap.add_argument("--mace-model", default="small", help="mace_mp model name, e.g. small, medium-omat-0, medium-mpa-0")
    args = ap.parse_args()

    if args.potential == "chgnet":
        from chgnet.model import StructOptimizer

        relaxer = StructOptimizer()
        relax = lambda s: chgnet_relax(s, relaxer, args.fmax, args.steps)  # noqa: E731
    else:
        from mace.calculators import mace_mp

        calc = mace_mp(model=args.mace_model, default_dtype="float32", device="cpu")
        relax = lambda s: mace_relax(s, calc, args.fmax, args.steps)  # noqa: E731
    rows = []
    for formula in args.formulas:
        archive = args.data_dir / f"{formula}.tar.gz"
        records = load_neutral_vacancies(archive, args.site_info, args.workdir)
        for rec in records:
            if len(rec.pristine) > args.max_atoms:
                print(f"{rec.defect_name}: {len(rec.pristine)} atoms, skipped (limit {args.max_atoms})")
                continue
            start = rec.pristine.copy()
            start.remove_sites([rec.vacancy_index])
            t0 = time.time()
            final, n_steps = relax(start)
            secs = time.time() - t0

            keep = [i for i in range(len(rec.pristine)) if i != rec.vacancy_index]
            ml = VacancyRecord(
                rec.formula, rec.defect_name, rec.pristine,
                Structure(rec.pristine.lattice, final.species, final.frac_coords),
                rec.vacancy_index, rec.vacancy_species, rec.vacancy_cart,
                np.array(keep), np.zeros(len(keep)),
            )
            dft_crop = crop_vacancy(rec, args.radius)
            ml_crop = crop_vacancy(ml, args.radius)
            assert dft_crop.species == ml_crop.species
            dft_move = dft_crop.target - dft_crop.start
            ml_move = ml_crop.target - ml_crop.start
            rms = lambda a: float(np.sqrt((a ** 2).sum(axis=1).mean()))
            row = {
                "defect": rec.defect_name,
                "cell_atoms": len(rec.pristine),
                "crop_atoms": len(dft_crop),
                "dft_rms_move_A": round(rms(dft_move), 4),
                "chgnet_rms_move_A": round(rms(ml_move), 4),
                "rms_error_A": round(rms(ml_move - dft_move), 4),
                "error_ratio": round(rms(ml_move - dft_move) / max(rms(dft_move), 1e-9), 3),
                "chgnet_steps": n_steps,
                "seconds": round(secs, 1),
            }
            rows.append(row)
            print(row, flush=True)

    if rows:
        ratios = np.array([r["error_ratio"] for r in rows])
        print(f"\n{len(rows)} vacancies; median error ratio {np.median(ratios):.2f}, "
              f"{(ratios < 1).sum()} of {len(rows)} below 1")
    if args.csv and rows:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
