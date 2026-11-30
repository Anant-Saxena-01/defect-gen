"""Read neutral oxygen-vacancy structures from the Kumagai oxygen vacancy database.

The database (github.com/kumagai-group/oxygen_vacancies_db) stores, per oxide:
  * oxygen_vacancies_db_data/<formula>.tar.gz  with one nested archive per defect and
    charge state, named <formula>_Va_O<site>_<charge>.tar.gz; each holds the relaxed
    defect supercell as CONTCAR-finish.
  * site_info/<formula>/supercell.cif  the pristine supercell the defects were built in.

This module pairs the pristine supercell with the relaxed neutral-vacancy supercell and
finds which atom was removed. Data files are treated as untrusted: archives are
extracted with the tarfile "data" filter into a directory the caller provides.
"""
from __future__ import annotations

import json
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp import Poscar

NEUTRAL = 0
_DEFECT_ARCHIVE = re.compile(r"^(?P<name>.+_Va_[A-Za-z]+\d+)_(?P<charge>\d+)\.tar\.gz$")


@dataclass
class VacancyRecord:
    """One neutral vacancy: pristine supercell, relaxed defect supercell, removed site."""

    formula: str
    defect_name: str  # e.g. ZnO_Va_O1
    pristine: Structure
    relaxed: Structure
    vacancy_index: int  # index of the removed atom in `pristine`
    vacancy_species: str
    vacancy_cart: np.ndarray  # Cartesian position of the removed atom (angstrom)
    mapping: np.ndarray  # relaxed-atom index -> pristine-atom index
    displacement: np.ndarray  # per relaxed atom, distance moved from its pristine site


def _extract_member(archive: Path, member: str, dest: Path) -> Path:
    """Extract one named file from a tar archive into `dest` and return its path."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tf:
        names = tf.getnames()
        match = [n for n in names if n == member or n.endswith("/" + member)]
        if not match:
            raise FileNotFoundError(f"{member} not found in {archive.name}")
        tf.extract(match[0], dest, filter="data")
    return dest / match[0]


def _extract_all(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tf:
        tf.extractall(dest, filter="data")


def align_to(reference: Structure, structure: Structure) -> Structure:
    """Return `structure` expressed in the lattice orientation of `reference`.

    The pristine CIF and the relaxed POSCAR can describe the same cell in different
    orientations (same lengths and angles, rotated vectors). Atoms are kept at the
    same fractional coordinates, so this only changes the Cartesian frame.
    """
    same_lengths = np.allclose(reference.lattice.abc, structure.lattice.abc, rtol=1e-3)
    same_angles = np.allclose(reference.lattice.angles, structure.lattice.angles, atol=0.05)
    if not (same_lengths and same_angles):
        raise ValueError(
            "cells differ in lengths or angles, not just orientation: "
            f"{reference.lattice.abc} vs {structure.lattice.abc}"
        )
    return Structure(reference.lattice, structure.species, structure.frac_coords)


def locate_vacancy(pristine: Structure, relaxed: Structure, tol: float = 1.0):
    """Find which pristine atom is missing from the relaxed structure.

    Each relaxed atom is matched to the nearest pristine atom of the same species
    (periodic distance). Returns (vacancy_index, mapping, displacement).
    """
    if len(relaxed) != len(pristine) - 1:
        raise ValueError(
            f"expected one atom fewer, got {len(relaxed)} vs {len(pristine)} atoms"
        )
    if not np.allclose(pristine.lattice.matrix, relaxed.lattice.matrix, atol=1e-3):
        raise ValueError("pristine and relaxed lattices differ; cannot match atoms")

    dist = pristine.lattice.get_all_distances(relaxed.frac_coords, pristine.frac_coords)
    p_species = np.array([s.specie.symbol for s in pristine])
    r_species = np.array([s.specie.symbol for s in relaxed])
    dist = np.where(r_species[:, None] == p_species[None, :], dist, np.inf)

    mapping = dist.argmin(axis=1)
    displacement = dist[np.arange(len(relaxed)), mapping]
    if displacement.max() > tol:
        raise ValueError(f"atom moved {displacement.max():.2f} A; matching unreliable")
    if len(set(mapping.tolist())) != len(mapping):
        raise ValueError("two relaxed atoms matched the same pristine atom")

    missing = sorted(set(range(len(pristine))) - set(mapping.tolist()))
    if len(missing) != 1:
        raise ValueError(f"expected exactly one missing atom, found {len(missing)}")
    return missing[0], mapping, displacement


def atoms_within(structure: Structure, center_cart, radii):
    """Count atoms within each radius of a point (periodic images included)."""
    counts = {}
    for r in radii:
        counts[r] = len(structure.get_sites_in_sphere(np.asarray(center_cart), r))
    return counts


def shell_displacements(record: VacancyRecord, radius: float = 3.0) -> np.ndarray:
    """How far each atom within `radius` of the vacancy moved when the structure relaxed."""
    sites = record.relaxed.get_sites_in_sphere(
        record.vacancy_cart, radius, include_index=True
    )
    indices = sorted({s.index for s in sites})
    return record.displacement[indices]


def local_cluster(structure: Structure, center_cart, radius: float):
    """Atoms within `radius` of a point, as (species list, coordinates relative to it)."""
    center = np.asarray(center_cart, dtype=float)
    sites = structure.get_sites_in_sphere(center, radius)
    species = [s.specie.symbol for s in sites]
    coords = np.array([s.coords - center for s in sites])
    return species, coords


def _charge_of(details: dict, defect_key: str, fallback: int) -> int:
    """Charge state recorded in the oxide's metadata, falling back to the file name."""
    entries = details.get(defect_key)
    if entries and isinstance(entries, list) and "charge" in entries[0]:
        return int(entries[0]["charge"])
    return fallback


def load_neutral_vacancies(
    oxide_archive: Path, site_info_dir: Path, workdir: Path
) -> list[VacancyRecord]:
    """Load every neutral oxygen vacancy of one oxide.

    oxide_archive: .../oxygen_vacancies_db_data/<formula>.tar.gz
    site_info_dir: the unpacked site_info directory (contains <formula>/supercell.cif)
    workdir: an empty or new directory to extract into
    """
    oxide_archive = Path(oxide_archive)
    formula = oxide_archive.name.removesuffix(".tar.gz")
    out = Path(workdir) / formula
    _extract_all(oxide_archive, out)
    oxide_dir = out / formula

    pristine = Structure.from_file(Path(site_info_dir) / formula / "supercell.cif")

    meta_path = oxide_dir / "defect_visual_data.json"
    details = {}
    if meta_path.exists():
        details = json.loads(meta_path.read_text()).get("defect_details", {})

    records = []
    for archive in sorted(oxide_dir.glob("*.tar.gz")):
        m = _DEFECT_ARCHIVE.match(archive.name)
        if not m:
            continue
        key = f"{m['name'].removeprefix(formula + '_')}_{m['charge']}"  # e.g. Va_O1_0
        if _charge_of(details, key, int(m["charge"])) != NEUTRAL:
            continue
        contcar = _extract_member(archive, "CONTCAR-finish", out / archive.name[:-7])
        relaxed = align_to(pristine, Poscar.from_file(contcar).structure)
        vac_idx, mapping, disp = locate_vacancy(pristine, relaxed)
        site = pristine[vac_idx]
        records.append(
            VacancyRecord(
                formula=formula,
                defect_name=m["name"],
                pristine=pristine,
                relaxed=relaxed,
                vacancy_index=vac_idx,
                vacancy_species=site.specie.symbol,
                vacancy_cart=np.array(site.coords),
                mapping=mapping,
                displacement=disp,
            )
        )
    return records
