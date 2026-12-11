# Tutorial case: MgO, 2-atom primitive cell, 2x2x2 supercell, force constants from DFT. No BORN file, so no LO-TO splitting.
LTC_CONFIG = {
    "phono3py_yaml": "phono3py_disp.yaml",      # cell, supercell and primitive matrices
    "fc2_hdf5": "fc2.hdf5", "fc3_hdf5": "fc3.hdf5",
    "mesh": [20, 20, 20],
    "temperatures": [300.0, 500.0, 800.0],
    "calc_mode": {"base_method": "LBTE", "wigner_correction": True},  # direct solution plus the coherence term
    "is_isotope": True,
    "precision": "fp64",
    # tetrahedron-weight rules of phono3py >= 4.8 (omit both for the 3.12.1 behaviour)
    "thm_vertex_limit": True,
    "average_degenerate_weights": True,
}
