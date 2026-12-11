#!/usr/bin/env python
"""Summary of an energy_exchange-*.hdf5 file (phono3gpu analyze energy-exchange) for one temperature.
    python exchange_summary.py out_exchange/energy_exchange-m20x20x20.hdf5 [temperature index, default 0]
For every group of modes (frequency bin, and material class for a layered cell) it prints the heat capacity and the rate
at which the group relaxes towards the others, rate = G_aa / C_a, where G is the symmetrised exchange matrix. For a
layered cell it also prints the total exchange between the classes A, B, X and I."""
import sys
import numpy as np
import h5py

it = int(sys.argv[2]) if len(sys.argv) > 2 else 0
with h5py.File(sys.argv[1], "r") as f:
    T = f["temperature"][it]
    G = f["exchange_matrix"][it]
    C = f["group_heat_capacity"][it]
    ed = f["frequency_bin_edges"][:]
    nf = int(f["nfbin"][()])
    layered = len(f["group_a"][:]) > 0
row = np.abs(G.sum(1)).max() / np.abs(np.diag(G)).max()
asym = np.abs(G - G.T).max() / np.abs(G).max()
G = 0.5 * (G + G.T)
print(f"T = {T:.0f} K, {nf} frequency bins up to {ed[-1]:.2f} THz, total heat capacity {C.sum():.4e} J/m3K")
print(f"largest row sum / largest diagonal = {row:.1e}, asymmetry = {asym:.1e} (before symmetrising)")
print(" class   bin (THz)      heat capacity share   relaxation rate (1/ps)")
for g in np.nonzero(C > 0)[0]:
    c, b = divmod(g, nf)
    print(f"   {'ABXI'[c] if layered else '-'}   {ed[b]:6.2f}-{ed[b + 1]:6.2f}   {C[g] / C.sum():12.4f}   {G[g, g] / C[g] * 1e-12:18.4f}")
if layered:
    cl = np.repeat(np.arange(4), nf)
    print("\nexchange between classes (W/m3K, positive = coupling strength), rows and columns A B X I")
    for a in range(4):
        print("   " + "ABXI"[a] + "".join(f"  {-G[np.ix_(cl == a, cl == b)].sum() if a != b else 0.0:11.3e}" for b in range(4)))
