"""Choose dopants and substitution sites for a binary oxide.

Rule (kept simple on purpose, so it can be explained in a thesis):
  * only the cation site of the oxide is substituted;
  * the dopant is taken from a fixed pool of common non-magnetic dopant cations;
  * per host, one DONOR (oxidation state one higher than the host cation) and one
    ACCEPTOR (one lower) are chosen, each the pool element whose ionic radius is closest
    to the host cation's, and only if it is within `max_radius_diff` of it;
  * one site per symmetry-inequivalent cation position, at most `max_sites`.
"""
from __future__ import annotations

import numpy as np
from pymatgen.core import Composition, Element, Species, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

# Non-magnetic pool (closed-shell ions), common dopants in oxide semiconductors and ceramics.
DOPANT_POOL = {
    "Li": 1, "Na": 1, "K": 1,
    "Mg": 2, "Ca": 2, "Sr": 2, "Zn": 2, "Cd": 2,
    "Al": 3, "Ga": 3, "In": 3, "Sc": 3, "Y": 3, "La": 3, "B": 3,
    "Si": 4, "Ge": 4, "Sn": 4, "Ti": 4, "Zr": 4, "Hf": 4,
    "Nb": 5, "Ta": 5, "Sb": 5, "P": 5,
}


def host_cation(formula: str) -> tuple[str, int]:
    """Cation symbol and its likely oxidation state in a binary oxide."""
    comp = Composition(formula)
    guesses = comp.oxi_state_guesses()
    if not guesses:
        raise ValueError(f"no oxidation-state guess for {formula}")
    state = guesses[0]
    cations = [(el, ox) for el, ox in state.items() if el != "O"]
    if len(cations) != 1:
        raise ValueError(f"{formula} is not a binary oxide with one cation")
    return cations[0][0], int(round(cations[0][1]))


def _radius(symbol: str, oxidation: int):
    try:
        r = Species(symbol, oxidation).ionic_radius
    except Exception:
        return None
    return float(r) if r else None


def choose_dopants(formula: str, max_radius_diff: float = 0.25) -> list[dict]:
    """Return up to two dopants: a donor and an acceptor, each with its radius difference."""
    cation, q = host_cation(formula)
    host_r = _radius(cation, q)
    if host_r is None:
        return []
    chosen = []
    for role, target in (("donor", q + 1), ("acceptor", q - 1)):
        best = None
        for sym, ox in DOPANT_POOL.items():
            if ox != target or sym == cation:
                continue
            r = _radius(sym, ox)
            if r is None:
                continue
            diff = abs(r - host_r) / host_r
            if diff <= max_radius_diff and (best is None or diff < best["radius_diff"]):
                best = {
                    "dopant": sym, "role": role, "dopant_charge": ox, "host_cation": cation,
                    "host_charge": q, "radius_diff": round(diff, 3),
                }
        if best:
            chosen.append(best)
    return chosen


def candidate_sites(pristine: Structure, cation: str, max_sites: int = 2) -> list[int]:
    """One site index per symmetry-inequivalent cation position (at most `max_sites`)."""
    sga = SpacegroupAnalyzer(pristine, symprec=0.1)
    equivalent = sga.get_symmetry_dataset().equivalent_atoms
    seen, sites = set(), []
    for i, site in enumerate(pristine):
        if site.specie.symbol != cation:
            continue
        group = int(equivalent[i])
        if group in seen:
            continue
        seen.add(group)
        sites.append(i)
        if len(sites) >= max_sites:
            break
    return sites


def substitute(pristine: Structure, site_index: int, dopant: str) -> Structure:
    """Unrelaxed structure with one atom replaced."""
    s = pristine.copy()
    s.replace(site_index, Element(dopant))
    return s


def passes_sanity(start: Structure, relaxed: Structure, n_steps: int, max_steps: int,
                  max_move: float = 1.5) -> tuple[bool, str]:
    """Reject runs that did not converge or moved atoms implausibly far."""
    if n_steps >= max_steps:
        return False, "did not converge"
    moves = np.linalg.norm(
        start.lattice.get_cartesian_coords(
            (relaxed.frac_coords - start.frac_coords) - np.round(relaxed.frac_coords - start.frac_coords)
        ),
        axis=1,
    )
    if not np.isfinite(moves).all():
        return False, "non-finite positions"
    if moves.max() > max_move:
        return False, f"atom moved {moves.max():.2f} A"
    return True, "ok"
