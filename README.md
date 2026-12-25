# Si(111)-Supported Dual-Atom Catalysts for HER (`multisite_HER`)

Public data, relaxed DFT structures, LOBSTER bonding analyses, numerical/stability controls, and universal machine-learning potential (uMLIP) two-start screening code accompanying the manuscript:

> **Multisite First-Principles Screening and Universal-Potential-Accelerated Site Selection for Si(111)-Supported Dual-Atom Catalysts for Hydrogen Evolution**  
> Aminul Islam et al. (2026)

## Repository Contents

| Path | Description |
|---|---|
| `Supplement/` | Complete curated CSV datasets (`train.csv`, `test.csv`, `systems.csv`, `raw_H.csv`, `raw_clean.csv`, `frequencies.csv`, `stability.csv`, `silicide.csv`, `lobster.csv`, `loeo_364_summary.csv`, `table_learning_curve_364.csv`, `provenance.csv`, `reconciled_outcomes.csv`, etc.), optical spectra (`Supplement/optics/`), 1D/2D local potential data (`Supplement/locpot/`), relaxed VASP `CONTCAR`/`INCAR`/`KPOINTS` structures (`Supplement/structures/`), verified Validation Set 2 pre-adsorption geometries (`Supplement/preH/`), **15/15 byte-identical manuscript figures** (`Supplement/figures/`), and reproduction scripts (`screen.py`, `fit.py`, `figures.py`). |
| `controls_tier1_zpe_lobster/` | Input/output summaries for follow-up `4 × 4 × 1` *k*-mesh checks (`Cu–Ag`, `Zr–Fe`, `Zn–Pd`), tight clean-slab `EDIFF = 10⁻⁵ eV` checks (`Mn–Cu`, `Cu–Ce`), explicit harmonic frequency calculations (`Mg–Ni`, `Pd–Cu`, `Zr–Cu`, `Co–Ni`, `Co–Cr`), `LOBSTER 6.0.0` projections (`Cu–Ag`, `Zr–Fe`), and the bottom-H `Zr–Nb` continuation checkpoint. |
| `scripts/` | Extended ML benchmark script (`tier3_ml_upgrades.py`), Top-5/potential/optics figure generator (`plot_v26_top5_and_optics.py`), and archived JSON metrics (`metrics_summary.json`, `ml_upgrades.json`). |
| `requirements.txt` | Python package dependencies. |
| `SHA256SUMS.txt` | SHA-256 checksums for all files in this repository. |
| `CITATION.cff` | Citation metadata (CFF 1.2.0). |
| `LICENSE` | MIT License. |

## Dataset Inventory

- **91 ordered Si(111)-supported dual-metal systems** spanning **84 unordered element pairs** and **32 elements** (76 core systems across 69 pairs and 30 elements; 15 pair-disjoint validation systems).
- **364 H-adsorption DFT relaxations** (4 nominal starting sites per system: Si top, M1 top, M2 top, and bridge) plus **91 clean-slab DFT references** (455 baseline runs).
- **105 harmonic vibrational calculations** (103 accepted), covering all 27/27 core systems within `|ΔG*| ≤ 0.30 eV` explicitly.
- **8 `LOBSTER 6.0.0` orbital-bonding projections** across all baseline `±0.10 eV` systems.
- **32-element leave-one-element-out (LOEO)** and **84-pair grouped learning-curve** benchmarks on all 364 starts.

## Quick Reproduction

No VASP license or uMLIP checkpoint is required to reproduce all tabular screening policies, ML benchmarks, and figures:

```bash
pip install -r requirements.txt
cd Supplement
python screen.py
python fit.py
python figures.py
```

## Licensing & Excluded Proprietary Files

- Code and curated data tables are released under the **MIT License** (`LICENSE`).
- **No licensed VASP `POTCAR` datasets, VASP binaries, or large binary wavefunctions (`WAVECAR`, `CHGCAR`, `CHG`, `AECCAR*`) are included** in this repository. PAW identifiers are recorded in the CSV ledgers.
