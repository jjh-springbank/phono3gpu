# Tutorial case: Si/Ge (001) superlattice, 8 atomic layers of Si and 8 of Ge, 16 atoms, 3x3x1 supercell, pair cutoff 5.0 angstrom, force constants from a machine-learning interatomic potential. Small settings chosen for a quick example.
LTC_CONFIG = {
    "phono3py_yaml": "phono3py_disp.yaml",      # cell, supercell and primitive matrices
    "fc2_hdf5": "fc2.hdf5", "fc3_hdf5": "fc3.hdf5",
    "mesh": [12, 12, 4],
    "temperatures": [300.0, 500.0, 800.0],
    "calc_mode": {"base_method": "RTA", "wigner_correction": True},   # RTA plus the coherence term
    "is_isotope": True,
    "precision": "fp64",
    # tetrahedron-weight rules of phono3py >= 4.8 (omit both for the 3.12.1 behaviour)
    "thm_vertex_limit": True,
    "average_degenerate_weights": True,
}
