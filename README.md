# Phono3GPU

GPU-accelerated phonon thermal transport with linear tetrahedron integration.

Phono3GPU computes the lattice thermal conductivity of crystals from second- and third-order force constants on
a single GPU (PyTorch): relaxation-time approximation (RTA), direct solution of the linearised Boltzmann equation,
the Wigner (coherence) term and isotope scattering. It reads the same inputs as phono3py
(`phono3py_disp.yaml`, `fc2.hdf5`, `fc3.hdf5`) and writes the same `kappa-*.hdf5` output, and it is written to
reproduce the phono3py numbers (linear tetrahedron method by default, Gaussian smearing as an option).

This repository is research code that accompanies a manuscript in preparation
("Phono3GPU: GPU-Accelerated Linear Tetrahedron Integration for Phonon Thermal Transport").
From version 0.3.0 the Python package is `phono3gpu` and the command is `phono3gpu` (short form `ph3gpu`). The earlier
command name `pf-run-gpu` still works. The earlier package name `pf_ltc_gpu` is gone: change `import pf_ltc_gpu` to
`import phono3gpu`. Environment variables keep the prefix `PF_GPU_`.
Comments in the source that mention `pf-run` refer to the authors' CPU workflow built on phono3py, which this code replaces.

## What runs on the GPU

- phonon frequencies, eigenvectors and velocity operators on the whole mesh (batched eigensolver);
- third-order force constants in reciprocal space (r0-average transform) and their projection on normal modes
  (batched matrix products);
- linear tetrahedron integration weights for the three-phonon and isotope terms, written without branches and
  restricted to the entries that can be non-zero;
- linewidths, RTA and Wigner conductivities, and the collision matrix of the direct solution.

Reading the inputs, the grid, the symmetry operations and the triplets are prepared on the host with the
phonopy/phono3py Python API. Double precision by default; a mixed-precision mode is available.

## Analysis tools (`phono3gpu analyze ...`)

- `atom-scatter`: three-phonon and isotope linewidths resolved by atom (the per-atom parts add up to the linewidth),
  per-atom scattering of the heat carriers, optional split into scattering channels (`--channels FCUT`), mode weights
  on each atom, participation ratio; grid-point splitting (`--gp-part K/M`, `--gp-merge DIR`).
- `partner-scatter` (layered cells with two materials stacked along the third lattice vector): the linewidth of every
  mode split by where its two partner phonons live (material A, material B, both, or the interface atoms), decay and
  coalescence separately, the share of the released energy that ends on each side, and the decay rate binned by the
  frequency of the lower-frequency product. The parts add up to the total linewidth; same grid-point splitting.
- `energy-exchange`: three-phonon energy exchange between groups of modes. The groups are frequency bins and, for a
  layered cell (`--group-a`), the material and interface classes of `partner-scatter`. Output: the row of the
  linearised collision operator in energy form for every mode, the exchange matrix between the groups
  (W m^-3 K^-1) with the group heat capacities, and the linewidth and phase space of each pair of partner classes
  (the ratio is the mean squared anharmonic matrix element of the channel). `--regions N` also splits the energy
  sums over N slabs along the stacking direction, which separates the exchange next to an interface from the
  exchange inside a layer. `--fmax` gives two crystals the same frequency bins. Same grid-point splitting.
- Added on 2026-11-24 and still experimental (checked on a few test cases only): `gruneisen`, `qpoints`, `elastic`,
  `linewidth`, `attenuation`, `dos`, `tmatrix`, `rotsum`. See `phono3gpu analyze <name> --help`.

## Install

```bash
pip install -e .
```

Requirements: Python >= 3.9, PyTorch with CUDA, numpy, h5py, phono3py 3.12.1 (its Python API is used for the setup).

## Use

```bash
phono3gpu --config ltc_config.py --device cuda:0 --outdir out
phono3gpu analyze atom-scatter --config ltc_config.py --device cuda:0 --outdir out_atom
phono3gpu analyze energy-exchange --config ltc_config.py --device cuda:0 --nfbin 40 --outdir out_exchange
```

A step-by-step tutorial with five example cases (MgO, Si, AlN, CuRhO2 and a Si/Ge superlattice for the interface
tools) is in [`tutorial/`](tutorial/README.md).

`ltc_config.py` defines a dictionary `LTC_CONFIG`, for example

```python
LTC_CONFIG = {
    "phono3py_yaml": "phono3py_disp.yaml",
    "fc2_hdf5": "fc2.hdf5", "fc3_hdf5": "fc3.hdf5",
    "mesh": [19, 19, 19],
    "temperatures": [300.0, 500.0, 800.0],
    "calc_mode": {"base_method": "RTA", "wigner_correction": True},   # or "LBTE"
    "is_isotope": True,
    "precision": "fp64",
    # rules of phono3py >= 4.8 for the tetrahedron weights (omit both for the 3.12.1 behaviour)
    "thm_vertex_limit": True,
    "average_degenerate_weights": True,
}
```

## Status and limits

- One GPU; the memory need grows with the number of bands (cells of a few hundred atoms fit on 48-96 GB cards
  in the RTA with mixed precision).
- Four-phonon scattering is not included.
- The polar (LO-TO) correction is read from a `BORN` file in the working directory. If the file is present
  but cannot be read, the run stops with an error (set `is_nac = False` in the configuration to run without it).
- Every eigendecomposition (dynamical matrices, collision matrix) is checked for finite values, residual and
  orthonormality. A matrix whose GPU result fails the check, or for which the GPU solver stops with an error, is
  solved again on the host with LAPACK and a line starting with `[eigh]` is printed. If the host result fails
  as well the run stops with an error. `PF_GPU_EIGH_CHECK=0` switches the check off, `PF_GPU_EIGH_HOST=1
  PF_GPU_EIGH_HOST_MIN_BANDS=1` sends all dynamical matrices to the host.
  The tolerance is 1e-10 for double precision matrices (`PF_GPU_EIGH_TOL`).
  Background: `torch.linalg.eigh` can return wrong eigenvectors for batches of small matrices with the cuSOLVER
  11.7.1.2 library of the CUDA 12.6 wheels (eigenvalues stay correct). Builds for CUDA 13.0 were not affected
  in the tests reported in [issue 1](https://github.com/jjh-springbank/phono3gpu/issues/1).
- No automated test suite is shipped yet: the tests used during development depend on reference data that are
  not part of this repository.

## Acknowledgement and license

Phono3GPU follows the algorithms of [phonopy](https://github.com/phonopy/phonopy),
[phono3py](https://github.com/phonopy/phono3py) and [phono3py-wte](https://github.com/MSimoncelli/phono3py-wte);
see `NOTICE.md`. Distributed under the BSD 3-Clause license (`LICENSE`).
