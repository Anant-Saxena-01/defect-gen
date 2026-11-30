"""Cut a local cluster around a point defect out of a (large) supercell.

A crop holds every atom within `radius` of the defect site, with positions relative to
that site, twice: before relaxation (`start`, the pristine positions) and after
(`target`, the relaxed positions). Both lists use the same atoms in the same order, so
they can serve as model input and training target.

Tags per atom: 0 = ordinary atom, 2 = substituted atom (the dopant). A vacancy has no
atom at the site, so its crop records `kind="vacancy"` and `site_species` instead.

Atoms are selected from the pristine positions, so a given defect always gets the same
atom set before and after relaxation. Periodic images are included, so a crop never
depends on where the defect sits relative to the cell boundary.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pymatgen.core import Structure

TAG_NORMAL = 0
TAG_VACANCY = 1  # reserved for a marker atom; current crops record vacancies in `kind`
TAG_SUBSTITUTION = 2


@dataclass
class Crop:
    formula: str
    defect_name: str
    kind: str  # "vacancy" or "substitution"
    site_species: str  # species removed (vacancy) or the host species replaced (substitution)
    dopant: str | None  # new species for a substitution, else None
    species: list[str]  # element of each atom in the crop
    tags: np.ndarray  # (n,) int
    start: np.ndarray  # (n, 3) angstrom, relative to the defect site, before relaxation
    target: np.ndarray  # (n, 3) angstrom, relative to the defect site, after relaxation
    radius: float

    def __len__(self) -> int:
        return len(self.species)

    @property
    def displacement(self) -> np.ndarray:
        """How far each atom moves on relaxation (angstrom)."""
        return np.linalg.norm(self.target - self.start, axis=1)


def _crop(pristine, relaxed_frac, relaxed_to_pristine, site_cart, radius):
    """Shared core. `relaxed_frac[k]` is the relaxed fractional position of the atom that
    sat at pristine index `relaxed_to_pristine[k]`. Returns per-atom data in the crop."""
    n_pris = len(pristine)
    frac_of = np.full((n_pris, 3), np.nan)
    frac_of[relaxed_to_pristine] = relaxed_frac
    present = ~np.isnan(frac_of[:, 0])

    cell = pristine.lattice
    _frac, dist, index, images = cell.get_points_in_sphere(
        pristine.frac_coords, site_cart, radius, zip_results=False
    )
    keep = present[index]  # drop the removed atom (vacancy case)
    index, images = index[keep], images[keep]

    start_cart = cell.get_cartesian_coords(pristine.frac_coords[index] + images)
    shift = frac_of[index] - pristine.frac_coords[index]
    shift -= np.round(shift)  # displacement through the shortest route
    target_cart = start_cart + cell.get_cartesian_coords(shift)

    order = np.lexsort((index, np.round(np.linalg.norm(start_cart - site_cart, axis=1), 6)))
    index, start_cart, target_cart = index[order], start_cart[order], target_cart[order]
    return index, start_cart - site_cart, target_cart - site_cart


def crop_vacancy(record, radius: float = 5.0) -> Crop:
    """Crop around a vacancy loaded by `kumagai.load_neutral_vacancies`."""
    relaxed_frac = record.relaxed.frac_coords
    index, start, target = _crop(
        record.pristine, relaxed_frac, record.mapping, record.vacancy_cart, radius
    )
    species = [record.pristine[i].specie.symbol for i in index]
    return Crop(
        formula=record.formula,
        defect_name=record.defect_name,
        kind="vacancy",
        site_species=record.vacancy_species,
        dopant=None,
        species=species,
        tags=np.zeros(len(index), dtype=int),
        start=start,
        target=target,
        radius=radius,
    )


def crop_substitution(
    formula: str,
    defect_name: str,
    pristine: Structure,
    relaxed: Structure,
    site_index: int,
    dopant: str,
    radius: float = 5.0,
) -> Crop:
    """Crop around a substituted atom. `relaxed` has the same atoms in the same order as
    `pristine`, with the atom at `site_index` replaced by `dopant`."""
    if len(pristine) != len(relaxed):
        raise ValueError("substitution keeps the atom count; got different counts")
    site = pristine[site_index]
    index, start, target = _crop(
        pristine, relaxed.frac_coords, np.arange(len(pristine)), np.array(site.coords), radius
    )
    species = [pristine[i].specie.symbol for i in index]
    tags = np.zeros(len(index), dtype=int)
    center = np.linalg.norm(start, axis=1) < 1e-6
    for k in np.where(center & (index == site_index))[0]:
        species[k] = dopant
        tags[k] = TAG_SUBSTITUTION
    if tags.sum() == 0:
        raise ValueError("substituted atom not found inside its own crop")
    return Crop(
        formula=formula,
        defect_name=defect_name,
        kind="substitution",
        site_species=site.specie.symbol,
        dopant=dopant,
        species=species,
        tags=tags,
        start=start,
        target=target,
        radius=radius,
    )
