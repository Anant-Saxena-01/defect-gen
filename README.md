# defectgen

Generative design of neutral point defects (vacancies, later substitutions) in
non-magnetic oxides, by extending the DiffCSP diffusion crystal generator with defect
tags and locally-masked generation. Compared against the baseline: generate a pristine
crystal, insert the defect, relax.

## Layout
- `src/defectgen/kumagai.py`: loads pristine and DFT-relaxed neutral O-vacancy supercells from the Kumagai oxygen vacancy database.
- `src/defectgen/crop.py`: cuts a 5 A cluster around the defect, before and after relaxation.
- `src/defectgen/substitutions.py`: picks donor and acceptor dopants and symmetry-distinct sites.
- `shims/torch_scatter/`: pure-PyTorch stand-in for the few torch_scatter functions DiffCSP uses.
- `scripts/`: survey, CHGNet and MACE validation against DFT, DiffCSP smoke test.
- `results/`: small CSV tables and logs from those scripts.
- `tests/`: run with `python3 -m pytest -q tests`.

## Data and third-party code (not in this repository)
- Kumagai oxygen vacancy database: https://github.com/kumagai-group/oxygen_vacancies_db (clone it, then unpack `site_info.tar.gz`).
- DiffCSP: https://github.com/jiaor17/DiffCSP (clone it next to this repository).

## Status
Data loader, cropper and tests work. DiffCSP runs on current PyTorch (loss and gradients checked on a toy batch). The generator is not trained yet.
