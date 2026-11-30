import sys
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from defectgen.substitutions import (  # noqa: E402
    candidate_sites, choose_dopants, host_cation, passes_sanity, substitute,
)


def mgo(n=2):
    s = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(4.21), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    s.make_supercell([n, n, n])
    return s


def test_host_cation_oxidation_states():
    assert host_cation("MgO") == ("Mg", 2)
    assert host_cation("Al2O3") == ("Al", 3)
    assert host_cation("SnO2") == ("Sn", 4)


def test_dopants_have_the_right_charge_and_similar_size():
    picks = choose_dopants("ZnO")
    roles = {p["role"]: p for p in picks}
    assert roles["donor"]["dopant_charge"] == 3
    assert roles["acceptor"]["dopant_charge"] == 1
    assert all(p["radius_diff"] <= 0.25 for p in picks)
    assert all(p["dopant"] != "Zn" for p in picks)


def test_one_site_per_symmetry_class_in_a_simple_supercell():
    # every Mg in an MgO supercell is equivalent, so a single site is returned
    assert len(candidate_sites(mgo(), "Mg", max_sites=5)) == 1


def test_substitute_changes_only_one_atom():
    p = mgo()
    i = candidate_sites(p, "Mg")[0]
    s = substitute(p, i, "Al")
    assert s[i].specie.symbol == "Al"
    assert sum(a.specie.symbol != b.specie.symbol for a, b in zip(p, s)) == 1


def test_sanity_rejects_unconverged_and_large_moves():
    p = mgo()
    ok, _ = passes_sanity(p, p.copy(), 10, 300)
    assert ok
    ok, why = passes_sanity(p, p.copy(), 300, 300)
    assert not ok and "converge" in why
    moved = p.copy()
    moved.translate_sites([0], [2.0, 0, 0], frac_coords=False)
    ok, why = passes_sanity(p, moved, 10, 300)
    assert not ok and "moved" in why
