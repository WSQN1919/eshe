# Silicone block simulations

All models use a 10 mm cube with a 6 mm through-hole, \(E=3\) MPa, and
\(\nu=0.49\), unless noted otherwise. Results are in millimetres, newtons, and
MPa. Each ParaView result consists of an `.xdmf` file and its matching `.h5`
data file; the `.csv` records the force-displacement history.

## Results

| File base in `results/` | Method | Last converged compression | Reaction at last step |
|---|---|---:|---:|
| `void_p2_coarse` | Empty bore; quadratic tetrahedra; coarser displacement increments | 2.000 mm | 59.82 N |
| `void_p2_fine` | Empty bore; quadratic tetrahedra; 0.25 mm nominal increments with cutbacks | 2.594 mm | 82.01 N |
| `softfill_p2_coarse` | Bore filled with a very soft solid (\(E=0.01\) MPa, \(\nu=0.49\)); quadratic tetrahedra | 2.156 mm | 65.80 N |
| `softfill_p2_fine` | Same soft-solid approximation; finer displacement increments | 2.156 mm | 65.80 N |
| `gas_p2` | Isothermal sealed-gas pressure-volume relation; quadratic tetrahedra | 2.594 mm | 81.39 N |
| `gas_p1_refined` | Isothermal sealed gas; refined first-order tetrahedral mesh | 4.531 mm | 273.66 N |
| `gas_p1_finer` | Same P1 mesh with smaller solver cutbacks | 4.547 mm | 277.28 N |
| `gas_q1p0q1_hex_3p5` | Mixed Q1 displacement / P0 pressure / Q1 log-volume-strain Hex8 model; valid ParaView output | 3.500 mm | 118.04 N |
| `gas_q1p0q1_hex_interrupted.csv` | CSV-only record from the interrupted mixed-hex run; no matching valid ParaView files | 3.625 mm | 121.97 N |

For result bases with matching XDMF output, open the `.xdmf` file in ParaView;
keep its `.h5` companion beside it. Do not treat the interrupted CSV row as a
ParaView result.

The soft-fill model is only a numerical approximation and is not equivalent to
air or a sealed cavity. The gas models assume that both bore openings are
sealed by the loading platens, start at ambient absolute pressure
(0.101325 MPa), and use an isothermal volume-pressure relation. The reported
reaction includes the gas-cap force estimated using the original bore area.
For the mixed-hex result, MUMPS was required by the available PETSc solver
configuration.

The discretizations and convergence endpoints differ, so forces across rows
are not a controlled comparison of geometry or material parameters.

## Run scripts

The scripts write new outputs under `results/`:

```bash
python run_tet.py
python run_mixed_hex.py
```

For the tested software versions and environment setup instructions, see
[`ENVIRONMENT_AND_TRANSFER.md`](ENVIRONMENT_AND_TRANSFER.md).

Verified with DOLFINx 0.11.0, Basix 0.11.0, and Gmsh 4.15.2. The tetrahedral
script's current defaults select the sealed-gas P1 model and write
`gas_p1_refined_run.*`; the mixed script runs the Q1-P0-Q1 Hex8 model and writes
`gas_q1p0q1_hex.*`.
