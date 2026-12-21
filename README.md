# Conformal Prediction for Multivariate Time Series over Graphs

Requires Python 3 with `numpy`, `scipy`, `matplotlib`.

## Data
```
data/  residuals_pemsbay.npy  residuals_metrla.npy  adj_pemsbay.npy  adj_metrla.npy
pyg/   chickenpox.json  wikivital_mathematics.json  montevideo_bus.json
```
PyG files: https://github.com/benedekrozemberczki/pytorch_geometric_temporal (folder `dataset/`).

## Real-data tables
```
JOBS=8 ./run_all.sh
```
Runs all jobs in `jobs.txt` with `run_one.py`, then `make_tables.py` writes `tables.tex`.

A single run: `python3 run_one.py <dataset> <alpha> <split>`, e.g. `python3 run_one.py metrla 0.1 0.1`.

## Low-data experiment (Fig. 4)
```
python3 lowdata.py
python3 lowdata_plot.py
```
Output: `figures/lowdata.pdf`

## Distribution-shift experiment (Fig. 5)
```
python3 drift.py
python3 drift_plot.py
```
Output: `figures/drift.pdf`

`core.py`, `data.py` and `synth_common.py` are shared code and are not run directly.
