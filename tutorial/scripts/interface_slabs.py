#!/usr/bin/env python
"""Three-phonon energy exchange between a frequency band and all other modes, resolved by slab along the stacking
direction (needs a file written by `phono3gpu analyze energy-exchange --regions N`).
    python interface_slabs.py out_exchange/energy_exchange-m12x12x2.hdf5 FLO FHI
Band b holds the modes with FLO <= f < FHI (THz). For every slab r
    g_r = 4 pi / (2 V_slab) [ sum_{0 in b} C0 sum_{bins outside b} flow_region[0, r, bin]
                             + sum_{0 outside b} C0 sum_{bins in b} flow_region[0, r, bin] ]      (W m^-3 K^-1)
The first sum assigns a process to the slab by the atoms of the band-b mode, the second by the atoms of the other mode.
A slab next to an interface that exceeds the slabs inside a layer shows exchange that is bound to the interface."""
import sys
import numpy as np
import h5py

KB, H = 1.380649e-23, 6.62607015e-34
fn, flo, fhi = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
with h5py.File(fn, "r") as f:
    T = float(f["temperature"][0])
    fr = f["frequency"][:]
    w = f["weight"][:].astype(float)
    FR = f["flow_region"][:]
    nf = int(f["nfbin"][()])
    ed = f["frequency_bin_edges"][:]
    lat = f["lattice"][:]
    mb = f["mode_bin"][:] % nf
    sym = np.array([s.decode() for s in f["symbols"][:]])
    zf = f["scaled_positions"][:][:, 2] % 1.0
nq, nb, R, NB = FR.shape
V = abs(np.linalg.det(lat)) * 1e-30
c = np.linalg.norm(lat[2])
inb = (ed[:-1] >= flo - 1e-6) & (ed[1:] <= fhi + 1e-6)
binb = np.tile(inb, NB // nf)
isb = inb[mb]
x = H * np.clip(fr, 1e-6, None) * 1e12 / (KB * T)
C0 = np.where(fr > 1e-3, KB * x ** 2 * np.exp(x) / np.expm1(x) ** 2, 0.0) * w[:, None] / w.sum()
rate = 4 * np.pi * 1e12
gb = (C0[isb][:, None] * FR[isb][:, :, ~binb].sum(-1)).sum(0) * rate / (V / R)
gt = (C0[~isb][:, None] * FR[~isb][:, :, binb].sum(-1)).sum(0) * rate / (V / R)
ri = np.minimum((zf * R).astype(int), R - 1)
print(f"T = {T:.0f} K, band {ed[:-1][inb].min():.2f}-{ed[1:][inb].max():.2f} THz, slab thickness {c / R:.2f} angstrom")
print(" slab  centre (A)  atoms            from the band side   from the other side   mean (W/m3K)")
for r in range(R):
    el, n = np.unique(sym[ri == r], return_counts=True)
    comp = " ".join(f"{e}{k}" for e, k in zip(el, n))
    print(f"  {r:2d}   {(r + 0.5) * c / R:7.2f}    {comp:<14}  {gb[r]:14.3e}  {gt[r]:18.3e}  {(gb[r] + gt[r]) / 2:14.3e}")
print(f" cell average {(gb.mean() + gt.mean()) / 2:.3e} W/m3K")
