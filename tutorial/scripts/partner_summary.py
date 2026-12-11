#!/usr/bin/env python
"""Summary of a partner_scatter-*.hdf5 file (phono3gpu analyze partner-scatter), first temperature.
    python partner_summary.py out_partner/partner_scatter-m12x12x4.hdf5
Prints the share of the modes in each class (A, B, X, I) and, for the modes of each class, how their total three-phonon
linewidth is divided over the classes of the two partner phonons (decay plus coalescence)."""
import sys
import numpy as np
import h5py

with h5py.File(sys.argv[1], "r") as f:
    T = f["temperature"][0]
    g = f["gamma_decay"][0] + f["gamma_coalescence"][0]
    cl = f["mode_class"][:]
    w = f["weight"][:][:, None] * np.ones(cl.shape)
    gt = f["gamma_total"][0]
    print(f"T = {T:.0f} K, material A = {[s.decode() for s in f['group_a'][:]]}, boundaries at z = "
          f"{np.round(f['boundary_position'][:], 2).tolist()} angstrom ({[s.decode() for s in f['boundary_species'][:]]})")
    print(f"interface atoms: {np.nonzero(f['atom_interface'][:])[0].tolist()}")
print(f"largest deviation of the class sum from the total linewidth: {np.abs(g.sum((-1, -2)) - gt).max() / gt.max():.1e}")
print("share of the modes in class A, B, X, I: " + "  ".join(f"{w[cl == c].sum() / w.sum():.3f}" for c in range(4)))
print("\nlinewidth share by the classes of the two partners (rows: first partner A B X I, columns: second partner)")
for c in range(4):
    m = cl == c
    if not m.any():
        continue
    s = (g[m] * w[m][:, None, None]).sum(0)
    s /= s.sum()
    print(f" modes of class {'ABXI'[c]}")
    for a in range(4):
        print("   " + "ABXI"[a] + "".join(f"  {s[a, b]:6.3f}" for b in range(4)))
