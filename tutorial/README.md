# Phono3GPU tutorial

Five small cases that run in about a minute each on one GPU. Every command below was run with version 0.3.0 and the
numbers quoted are the output of those runs (double precision, NVIDIA RTX A6000, 48 GB).

| directory | system | force constants | what it shows |
|---|---|---|---|
| `MgO/` | MgO, 2 atoms | DFT, 2x2x2 supercell | first run, RTA and direct solution, reading the output |
| `Si/` | Si, 2 atoms | machine-learning potential | energy exchange between frequency bins |
| `AlN/` | wurtzite AlN, 4 atoms | DFT, with `BORN` | polar correction, anisotropic tensor, atom-resolved scattering |
| `CuRhO2/` | delafossite CuRhO2, 4 atoms | DFT, 2x2x2 supercell | a layered crystal with a strongly anisotropic tensor |
| `SiGe_superlattice/` | Si/Ge (001) superlattice, 16 atoms | machine-learning potential | heat analysis at an interface |

The cases are examples of how to run the code. The meshes and supercells are small, MgO is run without the polar
correction, and the superlattice uses a short pair cutoff, so the conductivities are not converged values for
comparison with experiment.

## 0. Setup

```bash
pip install -e .            # in the repository root
phono3gpu --help
phono3gpu analyze --help
```

Each case directory holds the three input files that phono3py also uses (`phono3py_disp.yaml`, `fc2.hdf5`,
`fc3.hdf5`) and a configuration file `ltc_config.py`. Run the commands inside the case directory.
The largest case here needs about 10 GB of GPU memory. `--mem-gb` sets the memory budget and
`--precision mixed` lowers the need further.

## 1. Thermal conductivity (MgO)

```bash
cd tutorial/MgO
phono3gpu --config ltc_config.py --device cuda:0 --outdir out_rta
```

`ltc_config.py` asks for a 20x20x20 mesh, 300, 500 and 800 K, the relaxation-time approximation (RTA) with the
coherence (Wigner) term, and isotope scattering. The end of the log:

```
[Kappa] T=300 K  kP(xx,yy,zz)=(138.151, 138.151, 138.151)  kC=(0.203, 0.203, 0.203)  k_iso_avg=138.354 W/mK
[Kappa] T=500 K  kP(xx,yy,zz)=(85.608, 85.608, 85.608)  kC=(0.296, 0.296, 0.296)  k_iso_avg=85.904 W/mK
[Kappa] T=800 K  kP(xx,yy,zz)=(55.797, 55.797, 55.797)  kC=(0.380, 0.380, 0.380)  k_iso_avg=56.177 W/mK
[Save] out_rta/kappa-m20x20x20-rta-wigner-iso.hdf5
```

`kP` is the particle term and `kC` the coherence term. The output file has the layout of the phono3py
`kappa-*.hdf5` (frequencies, group velocities, linewidths `gamma`, heat capacities, `kappa_P_RTA`, `kappa_C`).
A small reader:

```bash
python ../scripts/read_kappa.py out_rta/kappa-m20x20x20-rta-wigner-iso.hdf5
```

Direct solution of the linearised Boltzmann equation. The only change in `ltc_config_lbte.py` is
`"base_method": "LBTE"`:

```bash
phono3gpu --config ltc_config_lbte.py --device cuda:0 --outdir out_lbte
```

```
[Kappa] T=300 K  LBTE kP_exact(xx,yy,zz)=(139.970, 139.970, 139.970)
[Kappa] T=500 K  LBTE kP_exact(xx,yy,zz)=(87.240, 87.240, 87.240)
[Kappa] T=800 K  LBTE kP_exact(xx,yy,zz)=(57.083, 57.083, 57.083)
```

Useful switches in the configuration: `"is_isotope": False`, `"precision": "mixed"`, and the two tetrahedron-rule
flags `thm_vertex_limit` and `average_degenerate_weights` (both on reproduces phono3py 4.8 and later, both off
reproduces 3.12.1).

## 2. More crystals

The same command in the other directories.

```bash
cd ../Si      && phono3gpu --config ltc_config.py --device cuda:0 --outdir out_rta
cd ../AlN     && phono3gpu --config ltc_config.py --device cuda:0 --outdir out_rta
cd ../CuRhO2  && phono3gpu --config ltc_config.py --device cuda:0 --outdir out_rta
```

Conductivity at 300 K (W/mK, particle term in the RTA):

| case | mesh | xx | yy | zz | coherence term (xx, zz) |
|---|---|---|---|---|---|
| Si | 19x19x19 | 124.139 | 124.139 | 124.139 | 0.174, 0.174 |
| AlN | 8x8x5 | 216.782 | 216.782 | 214.787 | 0.083, 0.017 |
| CuRhO2 | 19x19x19 | 28.421 | 28.421 | 20.268 | 0.032, 0.131 |

AlN is polar. The file `BORN` (dielectric tensor and Born effective charges, phonopy format) in the working
directory switches on the LO-TO correction, and the log then contains a line such as
`[NAC] Gonze-Lee: 311 G vectors`. Without the file the run proceeds without the correction, which is what happens
in `MgO/`.

CuRhO2 is a layered delafossite. The conductivity along the stacking axis is lower than in the plane and the
coherence term is larger along that axis.

## 3. Which atoms scatter the heat carriers (AlN)

```bash
cd ../AlN
phono3gpu analyze atom-scatter --config ltc_config.py --device cuda:0 --outdir out_atom
```

The three-phonon linewidth of every mode is split into parts that belong to the atoms of the cell
(`gamma_atom[T, q, band, atom]`, the parts add up to `gamma`, and the log prints the deviation as
`[CHECK] sumrule_*`, here below 1e-15). `gamma_heat_weighted_atom` weights the parts with the heat carried by each
mode. At 300 K the two Al atoms hold 41.3 % each and the two N atoms 8.7 % each. The file also holds the weight of
every mode on every atom, the participation ratio and the projected density of states.

## 4. Energy exchange between frequency bins (Si)

```bash
cd ../Si
phono3gpu analyze energy-exchange --config ltc_config.py --device cuda:0 --nfbin 20 --outdir out_exchange
python ../scripts/exchange_summary.py out_exchange/energy_exchange-m19x19x19.hdf5
```

The modes are grouped into 20 frequency bins. The output holds the exchange matrix between the bins
(`exchange_matrix`, W m^-3 K^-1) and their heat capacities (`group_heat_capacity`, J m^-3 K^-1). With one
temperature per bin, the energy of bin a changes as `dE_a/dt = -sum_b G_ab theta_b`. This is the input of a
multi-temperature or frequency-resolved transport model in which three-phonon scattering moves energy between
frequencies. The script prints, for every bin, the share of the heat capacity and the rate `G_aa / C_a` at which
the bin relaxes towards the others. The matrix is symmetric with zero row sums up to the error of the tetrahedron
integration. Both deviations are printed (here 7e-4 and 1e-2 of the largest element) and the matrix should be
symmetrised before use, as the script does.

## 5. Heat analysis at an interface (Si/Ge superlattice)

`SiGe_superlattice/` is a cell with 8 atomic layers of Si and 8 of Ge stacked along the third lattice vector
(`POSCAR`), so it contains two Si/Ge interfaces. The tools of this section need such a layered cell: two
materials stacked along the third lattice vector, with the species of one material given by `--group-a`.

### 5.1 Conductivity

```bash
cd ../SiGe_superlattice
phono3gpu --config ltc_config.py --device cuda:0 --outdir out_rta
```

```
[Kappa] T=300 K  kP(xx,yy,zz)=(31.288, 31.445, 11.423)  kC=(0.181, 0.113, 0.267)  k_iso_avg=24.905 W/mK
```

The conductivity across the layers (zz) is about one third of the in-plane value. Use at least three mesh points
along the stacking axis. With two points every mode has zero group velocity along that axis and zz is zero.

### 5.2 Where the partner phonons live

```bash
phono3gpu analyze partner-scatter --config ltc_config.py --device cuda:0 --group-a Si --temperatures 300 --outdir out_partner
python ../scripts/partner_summary.py out_partner/partner_scatter-m12x12x4.hdf5
```

Every mode gets a class from the weight of its eigenvector: A (on the Si atoms), B (on the Ge atoms), I (on the
interface atoms, by default the two atoms on each side of a boundary) and X (spread over both materials). The
thresholds are `--side-threshold`, `--interface-threshold` and `--interface-width`. The linewidth of every mode is
then split by the classes of its two partner phonons, for decay and coalescence separately, and the parts add up
to the total linewidth (deviation 5e-16 here).

In this thin superlattice 48.2 % of the modes are interface modes, 19.7 % live in Si, 24.0 % in Ge and 8.1 % are
spread over both. For the modes that live in Si, 25.5 % of the linewidth comes from processes in which both
partners are interface modes and 8.7 % from processes in which both partners live in Si. The file also holds the
share of the released energy that ends on each side (`energy_destination`) and the decay rate binned by the
frequency of the lower-frequency product (`decay_by_low_partner`).

### 5.3 Energy exchange next to the interface

```bash
phono3gpu analyze energy-exchange --config ltc_config.py --device cuda:0 --group-a Si --regions 8 --nfbin 20 --temperatures 300 --outdir out_exchange
python ../scripts/exchange_summary.py out_exchange/energy_exchange-m12x12x4.hdf5
python ../scripts/interface_slabs.py  out_exchange/energy_exchange-m12x12x4.hdf5 9 15
```

With `--group-a` the groups of the exchange matrix are frequency bin times class (group index = class x nfbin +
bin, classes A, B, X, I). `exchange_summary.py` prints the total exchange between the classes:

```
exchange between classes (W/m3K, positive = coupling strength), rows and columns A B X I
   A    0.000e+00    2.505e+15    3.039e+15    2.950e+16
   B    2.505e+15    0.000e+00    9.611e+15    2.144e+16
   X    3.039e+15    9.611e+15    0.000e+00    7.662e+15
   I    2.950e+16    2.144e+16    7.662e+15    0.000e+00
```

The direct three-phonon exchange between Si modes and Ge modes (A and B) is about ten times weaker than the
exchange of either with the interface modes. Energy passes between the two materials mainly through the modes
that sit on the interface atoms.

`--regions 8` also splits the energy sums over 8 slabs along the stacking axis (`flow_region`).
`interface_slabs.py FILE FLO FHI` uses it to print, slab by slab, the exchange between the band FLO to FHI (THz)
and all other modes. Bulk Ge has no phonons above about 9 THz, so the band from 9.4 to 14.4 THz holds the Si phonons that
cannot cross the interface without changing their frequency:

```
T = 300 K, band 9.39-14.44 THz, slab thickness 2.80 angstrom
 slab  centre (A)  atoms            from the band side   from the other side   mean (W/m3K)
   0      1.40    Si3                  2.067e+17           1.061e+17       1.564e+17
   1      4.20    Si2                  1.012e+17           1.267e+17       1.140e+17
   2      7.01    Si2                  1.017e+17           1.249e+17       1.133e+17
   3      9.81    Ge1 Si1              1.313e+17           9.547e+16       1.134e+17
   4     12.61    Ge2                  1.029e+15           2.518e+15       1.773e+15
   5     15.41    Ge2                  1.073e+14           2.731e+14       1.902e+14
   6     18.22    Ge1                  8.677e+13           1.891e+14       1.379e+14
   7     21.02    Ge2                  2.731e+16           1.166e+17       7.196e+16
```

The conversion of these phonons to lower frequencies takes place in the Si slabs and in the slabs at the two
boundaries. Inside the Ge layer it is two to three orders of magnitude weaker. A slab next to a boundary that
exceeds the slabs inside a layer indicates exchange that is bound to the interface. In a cell this thin the
layers have almost no interior, so use thicker layers for a quantitative statement.

### 5.4 Larger interface cells

For cells of a few hundred atoms the grid points can be distributed over several jobs and merged:

```bash
phono3gpu analyze energy-exchange --config ltc_config.py --group-a Si --regions 8 --gp-part 1/4 --outdir parts   # ... 2/4, 3/4, 4/4
phono3gpu analyze energy-exchange --config ltc_config.py --group-a Si --regions 8 --gp-merge parts --outdir out_exchange
```

`--fmax` gives two runs the same frequency bins, which is needed when the exchange matrices of the two bulk
materials and of the interface cell are used in one model. `--precision mixed` and `--mem-gb` reduce the memory
need.

## Files

```
scripts/read_kappa.py         conductivity table from a kappa-*.hdf5 file
scripts/exchange_summary.py   bins, relaxation rates and class exchange from an energy_exchange-*.hdf5 file
scripts/partner_summary.py    mode classes and partner split from a partner_scatter-*.hdf5 file
scripts/interface_slabs.py    slab-resolved exchange of a frequency band (needs --regions)
```

`SiGe_superlattice/fc3.hdf5` is stored with gzip compression (32 MB). The other inputs are below 3 MB each.
