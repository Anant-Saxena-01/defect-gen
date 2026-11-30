import sys
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from defectgen.crop import crop_substitution, crop_vacancy  # noqa: E402
from defectgen.kumagai import VacancyRecord, locate_vacancy  # noqa: E402


def mgo(n=3):
    s = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(4.21), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    s.make_supercell([n, n, n])
    return s


def vacancy_record(pristine, o_index, jitter=0.03, seed=1):
    relaxed = pristine.copy()
    relaxed.remove_sites([o_index])
    rng = np.random.default_rng(seed)
    relaxed = Structure(
        relaxed.lattice,
        relaxed.species,
        relaxed.frac_coords + rng.normal(0, jitter, (len(relaxed), 3)) / 12.63,
    )
    vac, mapping, disp = locate_vacancy(pristine, relaxed)
    return VacancyRecord(
        "MgO", "MgO_Va_O1", pristine, relaxed, vac, "O",
        np.array(pristine[vac].coords), mapping, disp,
    )


def first_o(s):
    return [i for i, x in enumerate(s) if x.specie.symbol == "O"][0]


def test_vacancy_crop_excludes_the_missing_atom_and_has_right_size():
    p = mgo()
    rec = vacancy_record(p, first_o(p))
    c = crop_vacancy(rec, 5.0)
    # rocksalt, a=4.21: neighbours of an O site within 5 A, minus the removed atom itself
    expected = len(p.get_sites_in_sphere(rec.vacancy_cart, 5.0)) - 1
    assert len(c) == expected
    assert (np.linalg.norm(c.start, axis=1) > 1e-6).all()  # nothing sits on the vacancy
    assert (np.linalg.norm(c.start, axis=1) <= 5.0 + 1e-6).all()


def test_crop_does_not_depend_on_cell_boundary():
    # the same defect, with the whole lattice shifted so the site sits at a different place
    # relative to the cell edge, must give the same cluster
    p = mgo()
    idx = first_o(p)
    a = crop_vacancy(vacancy_record(p, idx, jitter=0.0), 5.0)
    shifted = Structure(p.lattice, p.species, (p.frac_coords + [0.13, 0.41, 0.77]) % 1.0)
    b = crop_vacancy(vacancy_record(shifted, idx, jitter=0.0), 5.0)
    assert len(a) == len(b)
    key = lambda c: sorted(zip(c.species, map(tuple, np.round(c.start, 3))))
    assert key(a) == key(b)


def test_crop_works_when_supercell_is_smaller_than_twice_the_radius():
    p = mgo(2)  # 8.4 A cell, radius 5 A reaches periodic images
    rec = vacancy_record(p, first_o(p))
    c = crop_vacancy(rec, 5.0)
    assert len(c) == len(p.get_sites_in_sphere(rec.vacancy_cart, 5.0)) - 1


def test_target_differs_from_start_by_the_relaxation_only():
    p = mgo()
    rec = vacancy_record(p, first_o(p), jitter=0.05)
    c = crop_vacancy(rec, 5.0)
    assert c.displacement.max() < 0.5
    assert c.displacement.max() > 0.0
    assert np.isfinite(c.target).all()


def test_substitution_crop_tags_and_species():
    p = mgo()
    mg = [i for i, x in enumerate(p) if x.specie.symbol == "Mg"][4]
    r = p.copy()
    r.replace(mg, "Al")
    c = crop_substitution("MgO", "MgO_Al_Mg", p, r, mg, "Al", 5.0)
    assert c.kind == "substitution" and c.dopant == "Al" and c.site_species == "Mg"
    assert c.tags.sum() == 2 and (c.tags == 2).sum() == 1
    k = int(np.where(c.tags == 2)[0][0])
    assert c.species[k] == "Al"
    assert np.allclose(c.start[k], 0.0)
    assert len(c) == len(p.get_sites_in_sphere(p[mg].coords, 5.0))


def test_substitution_rejects_changed_atom_count():
    p = mgo()
    r = p.copy()
    r.remove_sites([0])
    with pytest.raises(ValueError):
        crop_substitution("MgO", "x", p, r, 1, "Al", 5.0)
