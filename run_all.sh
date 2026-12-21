#!/bin/bash
# Runs the 50 jobs in jobs.txt (5 datasets x alpha in {0.1, 0.05} x 5 splits), then builds tables.tex.
# Inputs:  data/  adj_pemsbay.npy adj_metrla.npy residuals_pemsbay.npy residuals_metrla.npy
#          pyg/   chickenpox.json wikivital_mathematics.json montevideo_bus.json
set -e
cd "$(dirname "$0")"
export GCP_DATA=${GCP_DATA:-data} GCP_PYG=${GCP_PYG:-pyg}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
JOBS=${JOBS:-4}
mkdir -p results logs
cat jobs.txt | xargs -P "$JOBS" -I{} bash -c 'n=$(echo {} | tr " ." "__"); python3 run_one.py {} results > logs/$n.log 2>&1'
python3 make_tables.py results
