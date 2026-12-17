"""Convert the METR-LA / PEMS-BAY adjacency pickles (adj_mx.pkl: sensor_ids, id_to_ind, A) to adj_<name>.npy.
Usage: python convert_adj.py <adj_mx.pkl> <out.npy>"""
import sys, pickle, numpy as np
with open(sys.argv[1], "rb") as f:
    _, _, A = pickle.load(f, encoding="latin1")
np.save(sys.argv[2], np.asarray(A, dtype=float)); print("saved", sys.argv[2], np.shape(A))
