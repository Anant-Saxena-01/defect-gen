"""Survey neutral oxygen vacancies in chosen oxides and print how big a local crop is.

Usage:
  python3 -I scripts/survey_oxides.py --data-dir <oxygen_vacancies_db_data> \
      --site-info <site_info dir> --workdir <new empty dir> --formulas ZnO MgO ...
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from defectgen.kumagai import (  # noqa: E402
    atoms_within,
    load_neutral_vacancies,
    shell_displacements,
)

RADII = (4.0, 5.0, 6.0, 7.0)
NEIGHBOUR_SHELL = 3.0  # angstrom; first shell of atoms around the vacancy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--site-info", required=True, type=Path)
    ap.add_argument("--workdir", required=True, type=Path)
    ap.add_argument("--formulas", nargs="+", required=True)
    ap.add_argument("--csv", type=Path, help="optional path for a CSV summary")
    args = ap.parse_args()

    rows = []
    for formula in args.formulas:
        archive = args.data_dir / f"{formula}.tar.gz"
        if not archive.exists():
            print(f"{formula}: archive not found, skipped")
            continue
        try:
            records = load_neutral_vacancies(archive, args.site_info, args.workdir)
        except Exception as exc:  # report and continue with the next oxide
            print(f"{formula}: FAILED ({type(exc).__name__}: {exc})")
            continue
        for rec in records:
            counts = atoms_within(rec.relaxed, rec.vacancy_cart, RADII)
            near = shell_displacements(rec, NEIGHBOUR_SHELL)
            row = {
                "formula": formula,
                "defect": rec.defect_name,
                "supercell_atoms": len(rec.pristine),
                **{f"atoms_{int(r)}A": counts[r] for r in RADII},
                "n_atoms_within_3A": len(near),
                "max_shift_within_3A": round(float(near.max()), 3) if len(near) else 0.0,
            }
            rows.append(row)
            print(row)

    if args.csv and rows:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
