import sys
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from defectgen.kumagai import align_to, atoms_within, locate_vacancy  # noqa: E402


def rocksalt_mgo(n=2):
    s = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(4.21), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    s.make_supercell([n, n, n])
    return s


def make_vacancy(pristine, index, jitter=0.0, seed=0):
    relaxed = pristine.copy()
    relaxed.remove_sites([index])
    if jitter:
        rng = np.random.default_rng(seed)
        for i in range(len(relaxed)):
            relaxed.translate_sites([i], rng.normal(0, jitter, 3), frac_coords=False)
    return relaxed


def test_finds_the_removed_oxygen():
    pristine = rocksalt_mgo()
    o_index = [i for i, s in enumerate(pristine) if s.specie.symbol == "O"][3]
    relaxed = make_vacancy(pristine, o_index, jitter=0.03)
    vac, mapping, disp = locate_vacancy(pristine, relaxed)
    assert vac == o_index
    assert len(mapping) == len(pristine) - 1
    assert disp.max() < 0.2


def test_rejects_wrong_atom_count():
    pristine = rocksalt_mgo()
    with pytest.raises(ValueError):
        locate_vacancy(pristine, pristine.copy())


def test_rejects_different_lattice():
    pristine = rocksalt_mgo()
    relaxed = make_vacancy(pristine, 0)
    relaxed = Structure(
        Lattice.cubic(4.5 * 2), relaxed.species, relaxed.frac_coords
    )
    with pytest.raises(ValueError):
        locate_vacancy(pristine, relaxed)


def test_rotated_cell_is_aligned_then_matched():
    pristine = rocksalt_mgo()
    o_index = [i for i, s in enumerate(pristine) if s.specie.symbol == "O"][5]
    relaxed = make_vacancy(pristine, o_index, jitter=0.02)
    theta = 0.7
    rot = np.array(
        [[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]]
    )
    rotated = Structure(
        Lattice(relaxed.lattice.matrix @ rot), relaxed.species, relaxed.frac_coords
    )
    with pytest.raises(ValueError):
        locate_vacancy(pristine, rotated)  # raw rotated cell is rejected
    aligned = align_to(pristine, rotated)
    vac, _, disp = locate_vacancy(pristine, aligned)
    assert vac == o_index
    assert disp.max() < 0.2


def test_align_rejects_different_cell_shape():
    pristine = rocksalt_mgo()
    other = Structure(Lattice.cubic(9.0), ["Mg"], [[0, 0, 0]])
    with pytest.raises(ValueError):
        align_to(pristine, other)


def test_atom_count_grows_with_radius():
    pristine = rocksalt_mgo()
    counts = atoms_within(pristine, pristine[0].coords, (3.0, 4.0, 5.0))
    assert counts[3.0] <= counts[4.0] <= counts[5.0]
