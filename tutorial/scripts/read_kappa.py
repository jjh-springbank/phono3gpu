#!/usr/bin/env python
"""Print the thermal conductivity stored in a kappa-*.hdf5 file written by phono3gpu.
    python read_kappa.py out_rta/kappa-m20x20x20-rta-wigner-iso.hdf5
Tensor components are stored as xx, yy, zz, yz, xz, xy (W/mK). kappa_P_RTA is the particle term in the relaxation-time
approximation, kappa_C the coherence (Wigner) term and kappa_P_exact the particle term of the direct solution."""
import sys
import h5py

with h5py.File(sys.argv[1], "r") as f:
    T = f["temperature"][:]
    k = {n: f[n][0] for n in ("kappa_P_RTA", "kappa_C", "kappa_P_exact") if n in f}
    print(f"mesh {f['mesh'][:].tolist()}, {f['weight'].shape[0]} irreducible q-points, {f['frequency'].shape[1]} bands")
head = "   T (K)" + "".join(f"  {n + ' ' + c:>18}" for n in k for c in ("xx", "yy", "zz"))
print(head)
for i, t in enumerate(T):
    print(f"{t:8.0f}" + "".join(f"  {k[n][i, c]:18.3f}" for n in k for c in range(3)))
