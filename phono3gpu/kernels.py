# -*- coding: utf-8 -*-
"""Torch kernels (device-agnostic) for RTA + Wigner thermal conductivity.

Each function is a tensor port of the phono3py 3.12.1 C routine named in its
docstring; constants, signs and masks are copied from that code so that results
agree numerically with phono3py.
"""
import math

import numpy as np
import os

import torch

M_2PI = 6.283185307179586
THZTOEVPARKB = 47.992398658977166
THM_EPSILON = 1e-10


# ---------------------------------------------------------------------------
# Phase factors
# ---------------------------------------------------------------------------
def padded_svecs(svecs, multi, device):
    """Pad compact smallest vectors to (n_satom, n_patom, M, 3) + mask.

    multi : (n_satom, n_patom, 2) [count, start].
    """
    n_s, n_p, _ = multi.shape
    M = int(multi[:, :, 0].max())
    idx = multi[:, :, 1][:, :, None] + np.arange(M)[None, None, :]
    mask = np.arange(M)[None, None, :] < multi[:, :, 0][:, :, None]
    idx = np.where(mask, idx, 0)
    v = svecs[idx]  # (n_s, n_p, M, 3)
    return (torch.as_tensor(v, device=device, dtype=torch.float64),
            torch.as_tensor(mask, device=device, dtype=torch.float64),
            torch.as_tensor(multi[:, :, 0], device=device, dtype=torch.float64))


def phase_factors(q, sv, mask, count):
    """get_phase_factor for a batch of q.

    q : (B, 3) reduced.  Returns (B, n_patom, n_satom) complex:
    mean over multiplicity of exp(2 pi i q.svec(s relative to p)).
    """
    ph = M_2PI * torch.einsum("bx,spmx->bspm", q, sv)
    re = (torch.cos(ph) * mask).sum(-1) / count
    im = (torch.sin(ph) * mask).sum(-1) / count
    return torch.complex(re, im).transpose(1, 2).contiguous()  # (B, n_p, n_s)


# ---------------------------------------------------------------------------
# Harmonic phonons
# ---------------------------------------------------------------------------
class DynMat:
    """Dynamical matrix from compact fc2 (phonopy convention, no NAC)."""

    def __init__(self, fc2, svecs, multi, masses, s2pp, device, nac=None):
        self.device = device
        n_p, n_s = fc2.shape[:2]
        self.n_p, self.n_s = n_p, n_s
        self.sv, self.mask, self.count = padded_svecs(svecs, multi, device)
        # gather fc2 into (i, a, s, b) then scatter-sum supercell atoms to primitive j
        self.fc2 = torch.as_tensor(fc2, device=device, dtype=torch.float64)
        self.s2pp = torch.as_tensor(s2pp, device=device, dtype=torch.int64)
        m = torch.as_tensor(masses, device=device, dtype=torch.float64)
        self.inv_sqrt_mm = 1.0 / torch.sqrt(m[:, None] * m[None, :])  # (n_p, n_p)
        # one-hot (n_s, n_p) for s -> primitive j
        self.onehot = torch.zeros((n_s, n_p), device=device, dtype=torch.complex128)
        self.onehot[torch.arange(n_s, device=device), self.s2pp] = 1
        self.nac = None
        if nac is not None:  # Gonze-Lee: fc2 above must be the short-range fc2
            t = lambda a, dt=torch.float64: torch.as_tensor(a, device=device, dtype=dt)
            G = t(nac["G_list"])
            pos = t(nac["positions"])
            dr = pos[:, None, :] - pos[None, :, :]  # (n_p, n_p, 3)
            self.nac = dict(
                G=G, eps=t(nac["dielectric"]), Z=t(nac["born"]), lam=nac["Lambda"],
                factor=nac["factor"], dd_q0=t(nac["dd_q0"], torch.complex128),
                rec=t(nac["rec_lattice"]),
                phase=torch.exp(2j * M_2PI / 2 * torch.einsum("gx,ijx->gij", G, dr).to(torch.complex128)),
            )

    def dipole_dipole(self, q, q_dir=None):
        """Gonze-Lee reciprocal dipole-dipole term (B, nb, nb), mass-scaled.

        Port of phonors get_recip_dipole_dipole (= phonopy C dym_get_recip_dipole_dipole).
        K = q + G with |K|^2 < 1e-10 contributes zero, or d d^T/(d eps d) when the
        approach direction q_dir (reduced, (B, 3)) is given.
        """
        n = self.nac
        qc = q @ n["rec"].T  # cartesian, no 2pi
        K = qc[:, None, :] + n["G"][None]  # (B, nG, 3)
        eps = n["eps"]
        kek = torch.einsum("bga,ac,bgc->bg", K, eps, K)
        zero = (K * K).sum(-1) < 1e-10
        safe = torch.where(zero, torch.ones_like(kek), kek)
        kk = K[..., :, None] * K[..., None, :] / safe[..., None, None] * torch.exp(-safe / (4 * n["lam"] ** 2))[..., None, None]
        if q_dir is not None:
            dc = q_dir @ n["rec"].T
            kd = dc[:, :, None] * dc[:, None, :] / torch.einsum("ba,ac,bc->b", dc, eps, dc)[:, None, None]
            kk = torch.where(zero[..., None, None], kd[:, None], kk)
        else:
            kk = torch.where(zero[..., None, None], torch.zeros_like(kk), kk)
        dd = torch.einsum("bgac,gij->biajc", kk.to(torch.complex128), n["phase"])  # (B, i, a, j, c)
        Zc = n["Z"].to(torch.complex128)
        dd = torch.einsum("imk,jnl,bimjn->bikjl", Zc, Zc, dd)
        ar = torch.arange(self.n_p, device=self.device)
        dd[:, ar, :, ar, :] -= n["dd_q0"][:, None]
        dd = dd * n["factor"] * self.inv_sqrt_mm[None, :, None, :, None]
        nb = 3 * self.n_p
        return dd.reshape(-1, nb, nb)

    def __call__(self, q, q_dir=None):
        """q : (B, 3) reduced coordinates -> (B, 3n_p, 3n_p) complex Hermitian."""
        q = torch.as_tensor(q, device=self.device, dtype=torch.float64).reshape(-1, 3)
        ph = phase_factors(q, self.sv, self.mask, self.count)  # (B, n_p, n_s)
        fcc = self.fc2.to(torch.complex128)
        # D[b, i, a, j, c] = sum_s fc2[i, s, a, c] * ph[b, i, s] * [s2pp[s] == j]
        D = torch.einsum("isac,bis,sj->biajc", fcc, ph, self.onehot)
        D = D * self.inv_sqrt_mm[None, :, None, :, None]
        nb = 3 * self.n_p
        D = D.reshape(-1, nb, nb)
        D = (D + D.conj().transpose(1, 2)) / 2
        if self.nac is not None:
            dd = self.dipole_dipole(q, q_dir)
            D = D + (dd + dd.conj().transpose(1, 2)) / 2
        return D


# PF_GPU_EIGH_HOST=1: Hermitian eigendecompositions of the dynamical matrices (at least EIGH_HOST_MIN_BANDS bands) on the
# host with LAPACK, one matrix per thread. cuSOLVER handles these medium matrices one after another and is several
# times slower. Eigenvectors of degenerate bands and phases may differ from the device result (same freedom as between
# LAPACK builds). Off by default (0 = device): it changes the isotope linewidths of single modes at the level at which they
# already differ between GPU models.
EIGH_HOST = os.environ.get("PF_GPU_EIGH_HOST", "0") != "0"
EIGH_HOST_MIN_BANDS = int(os.environ.get("PF_GPU_EIGH_HOST_MIN_BANDS", "24"))
# Every eigendecomposition is checked (PF_GPU_EIGH_CHECK=0 switches the check off): finite values, residual
# max|H v - v w| <= tol * max|w| and orthonormality max|v^H v - 1| <= tol. A matrix whose device result fails, or for
# which the device solver raises an error, is solved again on the host with LAPACK. If the host result fails as well the
# run stops with an error. Tolerance PF_GPU_EIGH_TOL (default 1e-10 for double, 1e-3 for single precision matrices).
# Correct double precision results stay near 1e-14 up to 6000 x 6000. Wrong results of the affected cuSOLVER build
# (11.7.1.2) range from about 1e-10 to order one, so deviations up to the tolerance can remain.
EIGH_CHECK = os.environ.get("PF_GPU_EIGH_CHECK", "1") != "0"
EIGH_TOL = float(os.environ.get("PF_GPU_EIGH_TOL", "1e-10"))
EIGH_CHECK_ELEMS = 2 ** 25  # elements of one temporary of the check
EIGH_STATS = {"checked": 0, "host_retry": 0, "device_error": 0, "messages": 0}


def _eigh_note(msg):
    EIGH_STATS["messages"] += 1
    if EIGH_STATS["messages"] <= 10:
        print(f"[eigh] {msg}" + (" (further messages of this kind are not printed)" if EIGH_STATS["messages"] == 10 else ""),
              flush=True)


def eigh_defect(A, w, v, UPLO="L"):
    """Residual max|H v - v w| / max|w| and orthonormality max|v^H v - 1| for (n, n) or (B, n, n); (B,) each, inf when
    a value is not finite. H is the Hermitian matrix given by the UPLO triangle of A (what the solver reads)."""
    if A.dim() == 2:
        A, w, v = A[None], w[None], v[None]
    B, n = A.shape[0], A.shape[-1]
    fin = torch.isfinite(w).all(-1) & torch.isfinite(v.abs()).reshape(B, -1).all(-1)
    scale = torch.nan_to_num(w.abs(), nan=0.0, posinf=0.0, neginf=0.0).amax(-1).clamp_min(1e-300)
    blk = max(1, min(n, int(EIGH_CHECK_ELEMS // max(1, B * n))))
    res = torch.zeros(B, dtype=w.dtype, device=A.device)
    orth = torch.zeros_like(res)
    d = torch.diagonal(A, dim1=-2, dim2=-1).real
    vh = v.conj().transpose(1, 2)
    for c0 in range(0, n, blk):
        c1 = min(n, c0 + blk)
        X = v[:, :, c0:c1]
        R = -(X * w[:, None, c0:c1]) - d[:, :, None] * X
        for r0 in range(0, n, blk):
            r1 = min(n, r0 + blk)
            T = torch.tril(A[:, r0:r1, :], diagonal=r0) if UPLO == "L" else torch.triu(A[:, r0:r1, :], diagonal=r0)
            R[:, r0:r1] += T @ X
            R += T.conj().transpose(1, 2) @ X[:, r0:r1]
            del T
        res = torch.maximum(res, torch.nan_to_num(R.abs().amax((1, 2)), nan=float("inf")).to(res.dtype))
        del R
        G = vh @ X
        i = torch.arange(c0, c1, device=A.device)
        G[:, i, i - c0] -= 1
        orth = torch.maximum(orth, torch.nan_to_num(G.abs().amax((1, 2)), nan=float("inf")).to(res.dtype))
        del G
    inf = torch.full_like(res, float("inf"))
    return torch.where(fin, res / scale, inf), torch.where(fin, orth, inf)


def _eigh_host(D, UPLO):
    """LAPACK on the host; a batch with one matrix per thread. Result on the device of D."""
    Dh = D.cpu()
    if D.dim() != 3:
        w, v = torch.linalg.eigh(Dh, UPLO=UPLO)
        return w.to(D.device), v.to(D.device)
    from concurrent.futures import ThreadPoolExecutor
    nthr = max(1, int(os.environ.get("PF_GPU_THREADS", os.environ.get("OMP_NUM_THREADS", "4"))))
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(nthr) as ex:
            r = list(ex.map(lambda i: torch.linalg.eigh(Dh[i], UPLO=UPLO), range(Dh.shape[0])))
    finally:
        torch.set_num_threads(before)
    w = torch.stack([x[0] for x in r]).to(D.device)
    v = torch.stack([x[1] for x in r]).to(D.device)
    return w, v


def eigh_batched(D, UPLO="L", what="matrix"):
    """Checked torch.linalg.eigh for (n, n) or (B, n, n). On the device, or on the host when PF_GPU_EIGH_HOST asks for
    it; device results that fail the check are replaced by host results (see EIGH_CHECK above)."""
    host = (not D.is_cuda) or (EIGH_HOST and D.shape[-1] >= EIGH_HOST_MIN_BANDS and D.dim() == 3)
    if host:
        w, v = _eigh_host(D, UPLO) if D.is_cuda else torch.linalg.eigh(D, UPLO=UPLO)
    else:
        try:
            w, v = torch.linalg.eigh(D, UPLO=UPLO)
        except getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError):
            raise
        except RuntimeError as e:
            EIGH_STATS["device_error"] += 1
            _eigh_note(f"device solver failed for {what} {tuple(D.shape)}: {str(e).splitlines()[0][:200]}; solved on the host")
            w, v = _eigh_host(D, UPLO)
            host = True
    if not EIGH_CHECK:
        return w, v
    tol = EIGH_TOL if w.dtype == torch.float64 else max(EIGH_TOL, 1e-3)
    res, orth = eigh_defect(D, w, v, UPLO)
    bad = ~((res <= tol) & (orth <= tol))
    EIGH_STATS["checked"] += bad.numel()
    if not bad.any():
        return w, v
    nbad = int(bad.sum())
    worst = f"residual {float(res[bad].max()):.1e}, orthonormality {float(orth[bad].max()):.1e}, tolerance {tol:.0e}"
    if host:
        raise RuntimeError(f"eigendecomposition of {what} {tuple(D.shape)} failed the check on the host for {nbad} of "
                           f"{bad.numel()} matrices ({worst})")
    EIGH_STATS["host_retry"] += nbad
    _eigh_note(f"device result rejected for {nbad} of {bad.numel()} matrices, {what} {tuple(D.shape)} ({worst}); solved on the host")
    if D.dim() == 2:
        w, v = _eigh_host(D, UPLO)
        r2, o2 = eigh_defect(D, w, v, UPLO)
    else:
        w2, v2 = _eigh_host(D[bad], UPLO)
        r2, o2 = eigh_defect(D[bad], w2, v2, UPLO)
        w, v = w.clone(), v.clone()
        w[bad], v[bad] = w2, v2
    if not bool(((r2 <= tol) & (o2 <= tol)).all()):
        raise RuntimeError(f"eigendecomposition of {what} {tuple(D.shape)} failed the check on the device and on the host "
                           f"(host: residual {float(r2.max()):.1e}, orthonormality {float(o2.max()):.1e}, tolerance {tol:.0e})")
    return w, v


def solve_phonons(dynmat, qpoints, factor, chunk=None, mem_budget=1e9):
    """Frequencies (THz) and eigenvectors (columns) at qpoints."""
    if chunk is None:
        chunk = max(1, int(mem_budget // (dynmat.n_p * dynmat.n_s * 9 * 16 * 2)))
    freqs, eigvecs = [], []
    for i in range(0, len(qpoints), chunk):
        D = dynmat(qpoints[i:i + chunk])
        w, v = eigh_batched(D, UPLO="L", what="dynamical matrix")
        freqs.append(torch.sqrt(torch.abs(w)) * torch.sign(w) * factor)
        eigvecs.append(v)
    return torch.cat(freqs), torch.cat(eigvecs)


# ---------------------------------------------------------------------------
# Velocity operator (phono3py.phonon.velocity_operator.VelocityOperator)
# ---------------------------------------------------------------------------
def _sqrt_dm(D, flag_gamma):
    w, v = eigh_batched(D)
    if flag_gamma.any():
        v = v.clone()
        v[flag_gamma, :, 0:3] = 0
    om = torch.einsum("bji,bjk,bkl->bil", v.conj(), D, v)
    om = torch.sqrt(torch.diagonal(om, dim1=1, dim2=2))
    return torch.einsum("bij,bj,bkj->bik", v, om, v.conj())


def velocity_operators(dynmat, q, lattice, factor, q_length=5e-6, dynmat0=None):
    """Velocity operators (B, nb, nb, 3) at reduced q (B, 3).

    With NAC (phono3py-wte VelocityOperator + phonopy DynamicalMatrixNAC.run):
    the eigenvectors at q = Gamma come from the dynamical matrix without NAC and
    with the original fc2 (dynmat0); finite differences around Gamma pass the
    approach direction q +- dq.
    """
    dev = dynmat.device
    q = torch.as_tensor(q, device=dev, dtype=torch.float64).reshape(-1, 3)
    lat = torch.as_tensor(lattice, device=dev, dtype=torch.float64)
    nac = dynmat.nac is not None
    D = dynmat(q)
    if nac and dynmat0 is not None:
        at_g = torch.linalg.norm(q @ dynmat.nac["rec"].T, dim=1) < 1e-5
        if at_g.any():
            D[at_g] = dynmat0(q[at_g])
    _, V = eigh_batched(D)
    out = []
    for d in range(3):
        dqc = torch.zeros(3, device=dev, dtype=torch.float64)
        dqc[d] = q_length
        dq = lat @ dqc  # reduced
        flag = torch.linalg.norm(q, dim=1) < torch.linalg.norm(dq)
        if nac:
            s2 = _sqrt_dm(dynmat(q + dq, q_dir=q + dq), flag)
            s1 = _sqrt_dm(dynmat(q - dq, q_dir=q - dq), flag)
        else:
            s2 = _sqrt_dm(dynmat(q + dq), flag)
            s1 = _sqrt_dm(dynmat(q - dq), flag)
        ddm = (s2 - s1) / q_length / 2
        g = torch.einsum("bji,bjk,bkl->bil", V.conj(), ddm, V) * factor
        out.append((g.conj().transpose(1, 2) + g) / 2)
    return torch.stack(out, dim=-1)


# ---------------------------------------------------------------------------
# fc3 -> normal coordinates (real_to_reciprocal.c + reciprocal_to_normal.c)
# ---------------------------------------------------------------------------
class Fc3Normal:
    """|Phi(q0 b0, q1 b1, q2 b2)|^2 for batches of triplets.

    Port of r2r_real_to_reciprocal (legacy and r0-average) followed by
    reciprocal_to_normal_squared.  The supercell atoms are reordered so that
    images of each primitive atom are contiguous: s -> (p, c).
    """

    def __init__(self, fc3, svecs, multi, masses, p2s, s2pp, all_shortest,
                 make_r0_average, cutoff_frequency, device, cdtype=torch.complex128,
                 x_budget=2e9, band_block=None):
        self.device = device
        self.x_budget = x_budget
        self.band_block = band_block
        self.cdtype = cdtype
        self.rdtype = torch.float64 if cdtype == torch.complex128 else torch.float32
        n_p, n_s = fc3.shape[:2]
        self.n_p, self.n_s = n_p, n_s
        n_c = n_s // n_p
        self.n_c = n_c
        order = np.argsort(s2pp, kind="stable")
        assert (np.bincount(s2pp, minlength=n_p) == n_c).all()
        self.order = order
        self.make_r0_average = make_r0_average
        self.cutoff = cutoff_frequency

        ash = all_shortest[:, order][:, :, order].astype("double")
        on_dev = False
        if FC3_PREP_GPU and torch.device(device).type == "cuda":
            on_dev = 4 * fc3.nbytes < 0.8 * torch.cuda.mem_get_info(device)[0]
        if on_dev:  # reordering and the origin-average factors on the device (same values as the host path)
            o = torch.as_tensor(order, device=device)
            f = torch.as_tensor(np.ascontiguousarray(fc3), device=device)[:, o[:, None], o[None, :]]
            a = torch.as_tensor(ash, device=device)[..., None, None, None]
            if make_r0_average:
                self.W = [(f * (1 + 2 * a)).reshape(n_p, n_p, n_c, n_p, n_c, 27).to(self.rdtype),
                          (f * (1 - a)).reshape(n_p, n_p, n_c, n_p, n_c, 27).to(self.rdtype)]
            else:
                self.W = [f.reshape(n_p, n_p, n_c, n_p, n_c, 27).to(self.rdtype)]
            del f, a
        else:
            fc3o = fc3[:, order][:, :, order]  # (n_p, n_s, n_s, 3, 3, 3)
            if make_r0_average:
                w1 = fc3o * (1 + 2 * ash)[..., None, None, None]
                w23 = fc3o * (1 - ash)[..., None, None, None]
                ws = [w1, w23]
            else:
                ws = [fc3o]
            # (p0, p1, c1, p2, c2, 27)
            self.W = [torch.as_tensor(
                w.reshape(n_p, n_p, n_c, n_p, n_c, 27), device=device, dtype=self.rdtype)
                for w in ws]
        sv, mask, count = padded_svecs(svecs, multi, device)
        self.sv = sv[order]
        self.mask = mask[order]
        self.count = count[order]
        # prephase vector: svecs[multi[p2s[i], 0, 1]]
        self.pre_vec = torch.as_tensor(svecs[multi[p2s, 0, 1]], device=device,
                                       dtype=torch.float64)  # (n_p, 3)
        m = torch.as_tensor(masses, device=device, dtype=torch.float64)
        self.inv_sqrt_m = (1.0 / torch.sqrt(m)).repeat_interleave(3)  # (nb,)
        self._gp_key = None
        self._gp_tab = None
        self._w23_zero = make_r0_average and not bool((self.W[1] != 0).any())
        # layout for the double sum over cell images as one real product per origin atom: [i, (j k), x, (c1 c2)]
        self.Wp = (self.W[0].permute(0, 1, 3, 5, 2, 4).reshape(n_p, n_p * n_p, 27, n_c * n_c).contiguous()
                   if FT_PAIR and n_c > 1 else None)

    def _A1(self, phA, phB, pre):
        """pre[b,i] sum_{c1,c2} W[i,j,c1,k,c2,x] phA[b,i,j,c1] phB[b,i,k,c2]  -> (B, n_p, n_p, n_p, 27).

        The products of the two phase factors are formed first, so the sum over both image indices is one real
        matrix product with the force constants (PF_GPU_FT_PAIR=0: two-step sum of _K).
        """
        if not FT_PAIR:
            return self._K(self.W[0], phA, phB) * pre[:, :, None, None, None]
        B = phA.shape[0]
        n_p, n_c = self.n_p, self.n_c
        pa = phA.to(self.cdtype) * pre[:, :, None, None]
        pb = phB.to(self.cdtype)
        if n_c == 1:
            P = pa[:, :, :, None, 0] * pb[:, :, None, :, 0]  # (B, i, j, k)
            return self.W[0].reshape(n_p, n_p, n_p, 27)[None] * P[..., None]
        isz = 8 if self.rdtype == torch.float64 else 4
        out = torch.empty((B, n_p, n_p, n_p, 27), dtype=self.cdtype, device=self.device)
        bs = max(1, int(self.x_budget // max(1, n_p * n_p * n_c * n_c * 2 * isz * 3)))
        for b0 in range(0, B, bs):
            sb = slice(b0, b0 + bs)
            nbt = pa[sb].shape[0]
            for i in range(n_p):
                P = pa[sb, i, :, None, :, None] * pb[sb, i, None, :, None, :]  # (b, j, k, c1, c2)
                Pr = torch.view_as_real(P.reshape(nbt, n_p * n_p, n_c * n_c)).permute(1, 2, 0, 3)
                R = torch.matmul(self.Wp[i], Pr.reshape(n_p * n_p, n_c * n_c, nbt * 2))  # [(j k), x, (b d)]
                out[sb, i] = torch.view_as_complex(R.reshape(n_p, n_p, 27, nbt, 2)).permute(3, 0, 1, 2)
        return out

    def _K(self, W, phA, phB):
        """sum_{c1,c2} W[p0,p1,c1,p2,c2,x] phA[b,p0,p1,c1] phB[b,p0,p2,c2].

        Blocked over p0 so the intermediate X stays bounded:
        X[b, p0, p1, c1, p2, x, re/im] costs B*blk*n_s*n_p*27*2 reals.
        """
        B = phA.shape[0]
        n_p, n_s = self.n_p, self.n_s
        isz = 8 if self.rdtype == torch.float64 else 4
        if self.band_block:
            blk = max(1, min(n_p, self.band_block // 3))
        else:
            blk = max(1, min(n_p, int(self.x_budget // max(1, B * n_s * n_p * 27 * 2 * isz * 2))))
        phB_ri = torch.stack((phB.real, phB.imag), dim=-1).to(self.rdtype)  # (B,p0,p2,c2,2)
        phA = phA.to(self.cdtype)
        out = []
        for i0 in range(0, n_p, blk):
            sl = slice(i0, i0 + blk)
            X = torch.einsum("ijcklx,bikld->bijckxd", W[sl], phB_ri[:, sl])
            Xc = torch.complex(X[..., 0], X[..., 1])  # (B,p0,p1,c1,p2,x)
            del X
            out.append(torch.einsum("bijckx,bijc->bijkx", Xc, phA[:, sl]))
        return torch.cat(out, dim=1) if len(out) > 1 else out[0]

    def _gp_tables(self, q0, ph0):
        """Tables of the two origin-average terms that depend on q0 only.

        ph0 : (n_p, n_p, n_c) phase factors of q0.  Returns
          X3[i,j,c,k,x] = sum_l W23[i,j,c,k,l,x] ph0[i,k,l]   (used with the phases of q1),
          Z2[i,j,k,l,x] = sum_c W23[i,j,c,k,l,x] ph0[i,j,c]   (used with the phases of q2).
        Cached for the last q0, which is the same for all triplets of a grid point.
        """
        key = tuple(float(x) for x in q0.tolist())
        if self._gp_key == key:
            return self._gp_tab
        self._gp_tab = None
        W = self.W[1]
        n_p, n_s = self.n_p, self.n_s
        isz = 8 if self.rdtype == torch.float64 else 4
        blk = max(1, min(n_p, int(self.x_budget // max(1, n_s * n_p * 27 * 2 * isz * 2))))
        ri = torch.stack((ph0.real, ph0.imag), dim=-1).to(self.rdtype)  # (i, p_s, c, 2)
        X3 = torch.empty((n_p, n_p, self.n_c, n_p, 27), device=self.device, dtype=self.cdtype)
        Z2 = torch.empty((n_p, n_p, n_p, self.n_c, 27), device=self.device, dtype=self.cdtype)
        for i0 in range(0, n_p, blk):
            sl = slice(i0, i0 + blk)
            t = torch.einsum("ijcklx,ikld->ijckxd", W[sl], ri[sl])
            X3[sl] = torch.complex(t[..., 0], t[..., 1])
            t = torch.einsum("ijcklx,ijcd->ijklxd", W[sl], ri[sl])
            Z2[sl] = torch.complex(t[..., 0], t[..., 1])
            del t
        self._gp_key, self._gp_tab = key, (X3, Z2)
        return self._gp_tab

    def fc3_reciprocal(self, qv):
        """qv : (B, 3, 3) reduced q of the triplets -> (B, nb, nb, nb) complex."""
        B = qv.shape[0]
        n_p, n_c = self.n_p, self.n_c
        ph = [phase_factors(qv[:, i], self.sv, self.mask, self.count)
              .reshape(B, n_p, n_p, n_c) for i in range(3)]  # (B, p0, p_s, c)
        pre = torch.exp(1j * M_2PI * torch.einsum("px,bx->bp", self.pre_vec,
                                                   qv.sum(dim=1))).to(self.cdtype)
        if self.make_r0_average and self._w23_zero:
            # all shortest vectors unique: the three origin choices coincide (W23 = 0)
            A1 = self._A1(ph[1], ph[2], pre)
            F = A1.reshape(B, n_p, n_p, n_p, 3, 3, 3).permute(0, 1, 4, 2, 5, 3, 6) / 3
        elif self.make_r0_average:
            A1 = self._A1(ph[1], ph[2], pre)
            if FT_GP and bool((qv[:, 0] == qv[0, 0]).all()):
                X3, Z2 = self._gp_tables(qv[0, 0], ph[0][0])
                if FT_PAIR:  # the prefactor goes into the phase factors (small arrays)
                    A2 = torch.einsum("ijklx,bikl->bijkx", Z2, ph[2].to(self.cdtype) * pre[:, :, None, None])
                    A3 = torch.einsum("ijckx,bijc->bijkx", X3, ph[1].to(self.cdtype) * pre[:, :, None, None])
                else:
                    A2 = torch.einsum("ijklx,bikl->bijkx", Z2, ph[2].to(self.cdtype)) * pre[:, :, None, None, None]
                    A3 = torch.einsum("ijckx,bijc->bijkx", X3, ph[1].to(self.cdtype)) * pre[:, :, None, None, None]
            else:
                A2 = self._K(self.W[1], ph[0], ph[2]) * pre[:, :, None, None, None]
                A3 = self._K(self.W[1], ph[1], ph[0]) * pre[:, :, None, None, None]
            A1 = A1.reshape(B, n_p, n_p, n_p, 3, 3, 3)
            A2 = A2.reshape(B, n_p, n_p, n_p, 3, 3, 3)
            A3 = A3.reshape(B, n_p, n_p, n_p, 3, 3, 3)
            # F[b, i, l, j, m, k, n]
            F = A1.permute(0, 1, 4, 2, 5, 3, 6) + A2.permute(0, 2, 5, 1, 4, 3, 6)  # A2[j,i,k,m,l,n]
            del A1, A2
            F += A3.permute(0, 3, 6, 2, 5, 1, 4)  # A3[k,j,i,n,m,l]
            del A3
            F /= 3
        else:
            A1 = self._A1(ph[1], ph[2], pre)
            F = A1.reshape(B, n_p, n_p, n_p, 3, 3, 3).permute(0, 1, 4, 2, 5, 3, 6)
        nb = 3 * n_p
        return F.reshape(B, nb, nb, nb)

    def _last_leg_masked(self, X, E0, mask):
        """|sum_i X[b,i,c,m] E0[b,i,l]|^2 for the (b, l, m, c) of mask only; zero elsewhere."""
        B, nb = X.shape[0], X.shape[1]
        Yp = X.permute(0, 3, 2, 1).contiguous().reshape(-1, nb)  # rows (b, m, c) -> i
        del X
        E0T = E0.transpose(1, 2).contiguous().reshape(-1, nb)  # rows (b, l) -> i
        b, l, m, c = mask.nonzero(as_tuple=True)
        out = torch.zeros(mask.shape, dtype=torch.float64, device=self.device)
        flat = out.view(-1)
        rY = (b * nb + m) * nb + c
        rE = b * nb + l
        pos = ((b * nb + l) * nb + m) * nb + c
        del b, l, m, c
        chunk = max(1, int(self.x_budget // (nb * 16 * 3)))
        for i in range(0, rY.shape[0], chunk):
            v = (Yp[rY[i:i + chunk]] * E0T[rE[i:i + chunk]]).sum(1)
            flat[pos[i:i + chunk]] = v.real ** 2 + v.imag ** 2
        return out

    def _K_prealloc(self, W, phA, phB):
        """Same sum as _K, written block by block into one preallocated array (no list + cat: half the peak)."""
        B = phA.shape[0]
        n_p, n_s = self.n_p, self.n_s
        isz = 8 if self.rdtype == torch.float64 else 4
        if self.band_block:
            blk = max(1, min(n_p, self.band_block // 3))
        else:
            blk = max(1, min(n_p, int(self.x_budget // max(1, B * n_s * n_p * 27 * 2 * isz * 2))))
        phB_ri = torch.stack((phB.real, phB.imag), dim=-1).to(self.rdtype)
        phA = phA.to(self.cdtype)
        out = torch.empty((B, n_p, n_p, n_p, 27), device=self.device, dtype=self.cdtype)
        for i0 in range(0, n_p, blk):
            sl = slice(i0, i0 + blk)
            X = torch.einsum("ijcklx,bikld->bijckxd", W[sl], phB_ri[:, sl])
            Xc = torch.complex(X[..., 0], X[..., 1])
            del X
            out[:, sl] = torch.einsum("bijckx,bijc->bijkx", Xc, phA[:, sl])
            del Xc
        return out

    def contract_partners(self, qv, E):
        """Y[b, cart0, m, n] = sum_{j,k} F[b, cart0, j, k] E[b,1][j, m] E[b,2][k, n] without building F.

        Used by the analysis tools for large cells: fc3_reciprocal holds A1, A2, A3 and F (and temporaries) at once,
        about 7 arrays of nb^3; here each of the three r0-average terms is contracted with the partner eigenvectors
        as soon as it is made, so the peak is about 3-4 arrays. Same result as the F route up to rounding.
        E : (B, 3, nb, nb) mass-scaled eigenvectors [b, t, cart, mode]."""
        B = qv.shape[0]
        n_p, n_c = self.n_p, self.n_c
        nb = 3 * n_p
        ph = [phase_factors(qv[:, i], self.sv, self.mask, self.count)
              .reshape(B, n_p, n_p, n_c) for i in range(3)]
        pre = torch.exp(1j * M_2PI * torch.einsum("px,bx->bp", self.pre_vec,
                                                   qv.sum(dim=1))).to(self.cdtype)
        E1 = E[:, 1].reshape(B, n_p, 3, nb)
        E2 = E[:, 2].reshape(B, n_p, 3, nb)
        if self.make_r0_average:
            # index strings follow fc3_reciprocal: A1[i,j,k,l,m,n], A2[j,i,k,m,l,n], A3[k,j,i,n,m,l] -> F[(i,l),(j,m),(k,n)]
            terms = [(self.W[0], ph[1], ph[2], "bijklmn"), (self.W[1], ph[0], ph[2], "bjikmln"),
                     (self.W[1], ph[1], ph[0], "bkjinml")]
        else:
            terms = [(self.W[0], ph[1], ph[2], "bijklmn")]
        Y = None
        for W, pa, pb, idx in terms:
            A = (self._K_prealloc(W, pa, pb) * pre[:, :, None, None, None]).reshape(B, n_p, n_p, n_p, 3, 3, 3)
            X1 = torch.einsum(f"{idx},bknc->bijlmc", A, E2)  # (B, i, j, l, m, mode2)
            del A
            Yt = torch.einsum("bijlmc,bjmM->bilMc", X1, E1)  # (B, i, l, mode1, mode2)
            del X1
            Y = Yt if Y is None else Y.add_(Yt)
            del Yt
        if len(terms) == 3:
            Y /= 3
        return Y.reshape(B, nb, nb, nb)

    def __call__(self, qv, f, e, mask=None):
        """|Phi|^2 without unit conversion.

        qv : (B, 3, 3) reduced q; f : (B, 3, nb) THz; e : (B, 3, nb, nb) eigvecs.
        mask : optional (B, nb, nb, nb) bool, True where the value is needed (non-zero integration
        weight); elsewhere the result may be returned as zero.
        Returns (B, nb, nb, nb) real.
        """
        F = self.fc3_reciprocal(qv)
        E = (e * self.inv_sqrt_m[None, None, :, None]).to(self.cdtype)  # [b, t, cart, mode]
        B, nb = F.shape[0], F.shape[1]
        big = self.cdtype == torch.complex128 and nb >= MM3_MIN_BANDS
        if big and (MM3 or (MASKED and mask is not None)):
            mm = matmul3 if MM3 else torch.matmul
            X = mm(F.reshape(B, nb * nb, nb), E[:, 2]).reshape(B, nb, nb, nb)  # [b, i, j, c]
            del F
            X = mm(X.permute(0, 1, 3, 2).reshape(B, nb * nb, nb), E[:, 1]).reshape(B, nb, nb, nb)  # [b, i, c, m]
            if MASKED and mask is not None:
                val = self._last_leg_masked(X, E[:, 0], mask)
            else:
                X = mm(X.permute(0, 2, 3, 1).reshape(B, nb * nb, nb), E[:, 0]).reshape(B, nb, nb, nb)  # [b, c, m, l]
                X = X.permute(0, 3, 2, 1)
                val = X.real ** 2 + X.imag ** 2
        else:
            X = torch.einsum("bijk,bkc->bijc", F, E[:, 2])
            X = torch.einsum("bijc,bjm->bimc", X, E[:, 1])
            X = torch.einsum("bimc,bil->blmc", X, E[:, 0])
            val = (X.real.to(torch.float64) ** 2 + X.imag.to(torch.float64) ** 2)
        ok = f > self.cutoff
        f_safe = torch.where(ok, f, torch.ones_like(f))
        fff = f_safe[:, 0, :, None, None] * f_safe[:, 1, None, :, None] * f_safe[:, 2, None, None, :]
        okm = ok[:, 0, :, None, None] & ok[:, 1, None, :, None] & ok[:, 2, None, None, :]
        return torch.where(okm, val / fff, torch.zeros_like(val))


# ---------------------------------------------------------------------------
# Linear tetrahedron method (tetrahedron_method.c), function 'I'
# ---------------------------------------------------------------------------
# Exact reformulations of the weight step (same values to rounding). Set the environment variables to 0 for the
# earlier evaluation: PF_GPU_THM_PER_REGION (formula of each region on its own elements), PF_GPU_DEG_GROUP
# (degenerate averaging as group sums).
THM_PER_REGION = os.environ.get("PF_GPU_THM_PER_REGION", "1") != "0"
DEG_GROUP = os.environ.get("PF_GPU_DEG_GROUP", "1") != "0"
# Exact reformulations of the interaction step (same values to rounding), each with a switch (0 = earlier path):
# PF_GPU_FT_GP   the two origin-average terms of the Fourier transform contract the leg that carries the phase of
#                q0 once per grid point instead of once per triplet;
# PF_GPU_MM3     complex matrix products of the mode projection from three real products (double precision,
#                at least MM3_MIN_BANDS bands);
# PF_GPU_MASKED  last mode contraction only where an integration weight is non-zero (double precision,
#                at least MM3_MIN_BANDS bands, mask supplied by the caller).
FT_GP = os.environ.get("PF_GPU_FT_GP", "1") != "0"
# PF_GPU_FT_PAIR  first term of the Fourier transform: the two phase factors are multiplied first and the sum over
#                 both image indices is one real matrix product (one elementwise product when the supercell is the
#                 primitive cell). 0 = two-step sum.
FT_PAIR = os.environ.get("PF_GPU_FT_PAIR", "1") != "0"
# PF_GPU_FC3_PREP_GPU  reordering of the force constants and the origin-average factors on the device (0 = host).
FC3_PREP_GPU = os.environ.get("PF_GPU_FC3_PREP_GPU", "1") != "0"
MM3 = os.environ.get("PF_GPU_MM3", "1") != "0"
# PF_GPU_MASKED=1 enables the masked last contraction with PyTorch gathers (off by default: about 1.1-1.2 times
# on the interaction step in double precision, a loss in mixed precision).
MASKED = os.environ.get("PF_GPU_MASKED", "0") != "0"
MM3_MIN_BANDS = int(os.environ.get("PF_GPU_MM3_MIN_BANDS", "96"))


def matmul3(A, B):
    """Complex A @ B from three real matrix products instead of four (Karatsuba)."""
    Ar, Ai, Br, Bi = A.real, A.imag, B.real, B.imag
    t1 = Ar @ Br
    t2 = Ai @ Bi
    t3 = (Ar + Ai) @ (Br + Bi)
    t3 -= t1
    t3 -= t2
    t1 -= t2
    return torch.complex(t1, t3)


SORT_MINMAX = os.environ.get("PF_GPU_SORT_MINMAX", "1") != "0"
DEG_RESTRICT_BELOW = float(os.environ.get("PF_GPU_DEG_RESTRICT_BELOW", "0.25"))


def sort_omegas(v):
    """Sorted vertex values (..., 4) and ci, the position of the original vertex 0 after sorting.

    Default: the compare-and-swap network (0,1)(2,3)(0,2)(1,3)(1,2) written with minimum/maximum, and ci as
    the number of vertices below vertex 0. The sorted values are those of the network of phonopy. Among
    exactly equal vertex values ci may name another of the equal vertices than phonopy does; the weights of
    equal vertices are equal, so the result changes by rounding only. PF_GPU_SORT_MINMAX=0 selects the
    literal port (sort_omegas_network).
    """
    if not SORT_MINMAX:
        return sort_omegas_network(v)
    v0, v1, v2, v3 = v.unbind(-1)
    a, b = torch.minimum(v0, v1), torch.maximum(v0, v1)
    c, d = torch.minimum(v2, v3), torch.maximum(v2, v3)
    n0, t = torch.minimum(a, c), torch.maximum(a, c)
    u, n3 = torch.minimum(b, d), torch.maximum(b, d)
    del a, b, c, d
    m1, m2 = torch.minimum(t, u), torch.maximum(t, u)
    ci = (v1 < v0).to(torch.int8)
    ci += v2 < v0
    ci += v3 < v0
    return torch.stack((n0, m1, m2, n3), dim=-1), ci


def sort_omegas_network(v):
    """Exact port of the sorting network of sort_omegas().

    v : (..., 4).  Returns sorted (..., 4) and ci (index of original vertex 0).
    """
    v0, v1, v2, v3 = v.unbind(-1)
    i = torch.zeros(v0.shape, dtype=torch.int8, device=v.device)
    c = v0 > v1
    w0 = torch.where(c, v1, v0)
    w1 = torch.where(c, v0, v1)
    i = torch.where(c, torch.ones_like(i), i)
    c = v2 > v3
    w2 = torch.where(c, v3, v2)
    w3 = torch.where(c, v2, v3)
    c = w0 > w2
    n0 = torch.where(c, w2, w0)
    n1 = torch.where(c, w0, w2)
    i = torch.where(c & (i == 0), torch.full_like(i, 4), i)
    c = w1 > w3
    n3 = torch.where(c, w1, w3)
    n2 = torch.where(c, w3, w1)
    i = torch.where(c & (i == 1), torch.full_like(i, 3), i)
    i = torch.where(~c & (i == 1), torch.full_like(i, 5), i)
    c = n1 > n2
    m1 = torch.where(c, n2, n1)
    m2 = torch.where(c, n1, n2)
    i = torch.where(c & (i == 4), torch.full_like(i, 2), i)
    i = torch.where(c & (i == 5), torch.full_like(i, 1), i)
    i = torch.where(~c & (i == 4), torch.full_like(i, 1), i)
    i = torch.where(~c & (i == 5), torch.full_like(i, 2), i)
    return torch.stack((n0, m1, m2, n3), dim=-1), i


def thm_weight_I(omega, vs, ci, vertex_limit=False):
    """sum over tetrahedra of I*g / 6 for sorted vertices.

    vertex_limit=False: open regions as in phono3py 3.12.1 C (omega equal to an
    interior vertex gets zero).  True: half-open regions [v_{r-1}, v_r) as in
    phono3py >= 4.7 (phonors), i.e. the limit from above.

    omega : broadcastable to vs[..., 0];  vs : (..., 24, 4) sorted;  ci : (..., 24).
    Returns (...) summed over the 24 tetrahedra.
    """
    om = omega
    v0, v1, v2, v3 = vs.unbind(-1)

    def f(n, m):
        vn, vm = (v0, v1, v2, v3)[n], (v0, v1, v2, v3)[m]
        d = vn - vm
        small = torch.abs(d) < THM_EPSILON
        return torch.where(small, torch.zeros_like(d),
                           (om - vm) / torch.where(small, torch.ones_like(d), d))

    span = v3 - v0
    span = torch.where(span == 0, torch.ones_like(span), span)
    if vertex_limit:
        r1 = (v0 <= om) & (om < v1)
        r2 = (v1 <= om) & (om < v2)
        r3 = (v2 <= om) & (om < v3)
    else:
        r1 = (v0 < om) & (om < v1)
        r2 = (v1 < om) & (om < v2)
        r3 = (v2 < om) & (om < v3)

    f10, f20, f30 = f(1, 0), f(2, 0), f(3, 0)
    f01, f02, f03 = f(0, 1), f(0, 2), f(0, 3)
    f12, f13, f21, f23, f31, f32 = f(1, 2), f(1, 3), f(2, 1), f(2, 3), f(3, 1), f(3, 2)

    # region 1
    g1 = 3 * f10 * f20 / span
    I1 = torch.where(ci == 0, (f01 + f02 + f03) / 3,
                     torch.where(ci == 1, f10 / 3, torch.where(ci == 2, f20 / 3, f30 / 3)))
    # region 2
    f12_20 = f12 * f20
    f13_21 = f13 * f21
    gg = f12_20 + f21 * f13  # identical for both branches (same products)
    gsafe = torch.where(gg < THM_EPSILON, torch.ones_like(gg), gg)
    g2 = 3 / span * (f12 * f20 + f21 * f13)
    I20 = (f03 + f02 * f12_20 / gsafe) / 3
    I21 = (f12 + f13 * f13_21 / gsafe) / 3
    I22 = (f21 + f20 * f12_20 / gsafe) / 3
    I23 = (f30 + f31 * f13_21 / gsafe) / 3
    I2 = torch.where(ci == 0, I20, torch.where(ci == 1, I21, torch.where(ci == 2, I22, I23)))
    I2 = torch.where(gg < THM_EPSILON, torch.zeros_like(I2), I2)
    # region 3
    g3 = 3 * f13 * f23 / span
    I3 = torch.where(ci == 0, f03 / 3,
                     torch.where(ci == 1, f13 / 3,
                                 torch.where(ci == 2, f23 / 3, (f30 + f31 + f32) / 3)))
    z = torch.zeros_like(g1)
    w = torch.where(r1, I1 * g1, torch.where(r2, I2 * g2, torch.where(r3, I3 * g3, z)))
    return w.sum(-1) / 6


def thm_weight_elems(om, v, ci, vertex_limit=False):
    """I*g of single (omega, tetrahedron) elements, each evaluated with the formula of its own region.

    Same expressions as thm_weight_I, but the three regions are separated first and every element
    is evaluated once, instead of evaluating the three expressions for all elements and selecting.
    om : (K,), v : (K, 4) sorted vertices, ci : (K,). Returns (K,) (not divided by 6).
    """
    v0, v1, v2, v3 = v.unbind(-1)
    out = torch.zeros_like(om)

    def f(o, vn, vm):
        d = vn - vm
        small = torch.abs(d) < THM_EPSILON
        return torch.where(small, torch.zeros_like(d),
                           (o - vm) / torch.where(small, torch.ones_like(d), d))

    span = v3 - v0
    span = torch.where(span == 0, torch.ones_like(span), span)
    if vertex_limit:
        r1 = (v0 <= om) & (om < v1)
        r2 = (v1 <= om) & (om < v2)
        r3 = (v2 <= om) & (om < v3)
    else:
        r1 = (v0 < om) & (om < v1)
        r2 = (v1 < om) & (om < v2)
        r3 = (v2 < om) & (om < v3)
    i = r1.nonzero(as_tuple=True)[0]
    if i.numel():
        o, a0, a1, a2, a3, cc, sp = om[i], v0[i], v1[i], v2[i], v3[i], ci[i], span[i]
        f10, f20, f30 = f(o, a1, a0), f(o, a2, a0), f(o, a3, a0)
        f01, f02, f03 = f(o, a0, a1), f(o, a0, a2), f(o, a0, a3)
        g = 3 * f10 * f20 / sp
        I = torch.where(cc == 0, (f01 + f02 + f03) / 3,
                        torch.where(cc == 1, f10 / 3, torch.where(cc == 2, f20 / 3, f30 / 3)))
        out[i] = I * g
    i = r2.nonzero(as_tuple=True)[0]
    if i.numel():
        o, a0, a1, a2, a3, cc, sp = om[i], v0[i], v1[i], v2[i], v3[i], ci[i], span[i]
        f12, f20, f13, f21 = f(o, a1, a2), f(o, a2, a0), f(o, a1, a3), f(o, a2, a1)
        f03, f02, f30, f31 = f(o, a0, a3), f(o, a0, a2), f(o, a3, a0), f(o, a3, a1)
        f12_20 = f12 * f20
        f13_21 = f13 * f21
        gg = f12_20 + f21 * f13
        gsafe = torch.where(gg < THM_EPSILON, torch.ones_like(gg), gg)
        g = 3 / sp * (f12 * f20 + f21 * f13)
        I = torch.where(cc == 0, (f03 + f02 * f12_20 / gsafe) / 3,
                        torch.where(cc == 1, (f12 + f13 * f13_21 / gsafe) / 3,
                                    torch.where(cc == 2, (f21 + f20 * f12_20 / gsafe) / 3,
                                                (f30 + f31 * f13_21 / gsafe) / 3)))
        I = torch.where(gg < THM_EPSILON, torch.zeros_like(I), I)
        out[i] = I * g
    i = r3.nonzero(as_tuple=True)[0]
    if i.numel():
        o, a0, a1, a2, a3, cc, sp = om[i], v0[i], v1[i], v2[i], v3[i], ci[i], span[i]
        f13, f23, f03 = f(o, a1, a3), f(o, a2, a3), f(o, a0, a3)
        f30, f31, f32 = f(o, a3, a0), f(o, a3, a1), f(o, a3, a2)
        g = 3 * f13 * f23 / sp
        I = torch.where(cc == 0, f03 / 3,
                        torch.where(cc == 1, f13 / 3,
                                    torch.where(cc == 2, f23 / 3, (f30 + f31 + f32) / 3)))
        out[i] = I * g
    return out


# PF_GPU_W_FUSE=1: the weight formulas of all three regions are written as one elementwise expression and compiled by the
# TorchScript fuser of PyTorch into a few kernels (same formulas, results equal to rounding). 0 = per-region evaluation.
W_FUSE = os.environ.get("PF_GPU_W_FUSE", "1") != "0"
# Compiling the kernels costs about 1 s, so the fused path starts after this many elements have been evaluated
# with the per-region path (about 3 s of work): short runs never compile.
W_FUSE_AFTER_ELEMS = float(os.environ.get("PF_GPU_W_FUSE_AFTER_ELEMS", "1e9"))
_w_elems_done = 0.0


def _thm_f(o, vn, vm):
    d = vn - vm
    small = torch.abs(d) < 1e-10
    return torch.where(small, torch.zeros_like(d), (o - vm) / torch.where(small, torch.ones_like(d), d))


def _thm_w_all(om, v0, v1, v2, v3, cc, vertex_limit: bool):
    """I*g (not divided by 6) of single (omega, tetrahedron) elements; expressions of thm_weight_elems."""
    span = v3 - v0
    span = torch.where(span == 0, torch.ones_like(span), span)
    if vertex_limit:
        r1 = (v0 <= om) & (om < v1)
        r2 = (v1 <= om) & (om < v2)
        r3 = (v2 <= om) & (om < v3)
    else:
        r1 = (v0 < om) & (om < v1)
        r2 = (v1 < om) & (om < v2)
        r3 = (v2 < om) & (om < v3)
    f10 = _thm_f(om, v1, v0)
    f20 = _thm_f(om, v2, v0)
    f30 = _thm_f(om, v3, v0)
    f01 = _thm_f(om, v0, v1)
    f02 = _thm_f(om, v0, v2)
    f03 = _thm_f(om, v0, v3)
    f12 = _thm_f(om, v1, v2)
    f13 = _thm_f(om, v1, v3)
    f21 = _thm_f(om, v2, v1)
    f23 = _thm_f(om, v2, v3)
    f31 = _thm_f(om, v3, v1)
    f32 = _thm_f(om, v3, v2)
    c0 = cc == 0
    c1 = cc == 1
    c2 = cc == 2
    g1 = 3 * f10 * f20 / span
    I1 = torch.where(c0, (f01 + f02 + f03) / 3, torch.where(c1, f10 / 3, torch.where(c2, f20 / 3, f30 / 3)))
    f12_20 = f12 * f20
    f13_21 = f13 * f21
    gg = f12_20 + f21 * f13
    gs = torch.where(gg < 1e-10, torch.ones_like(gg), gg)
    g2 = 3 / span * (f12 * f20 + f21 * f13)
    I2 = torch.where(c0, (f03 + f02 * f12_20 / gs) / 3,
                     torch.where(c1, (f12 + f13 * f13_21 / gs) / 3,
                                 torch.where(c2, (f21 + f20 * f12_20 / gs) / 3, (f30 + f31 * f13_21 / gs) / 3)))
    I2 = torch.where(gg < 1e-10, torch.zeros_like(I2), I2)
    g3 = 3 * f13 * f23 / span
    I3 = torch.where(c0, f03 / 3, torch.where(c1, f13 / 3, torch.where(c2, f23 / 3, (f30 + f31 + f32) / 3)))
    return torch.where(r1, I1 * g1, torch.where(r2, I2 * g2, torch.where(r3, I3 * g3, torch.zeros_like(om))))


_thm_w_all_script = None


def _thm_w_fused(om, v0, v1, v2, v3, cc, vertex_limit):
    """Fused evaluation. Returns None when the compiled function is not usable, and the caller then uses the
    per-region evaluation (same values to rounding)."""
    global _thm_w_all_script, W_FUSE
    try:
        if _thm_w_all_script is None:
            assert THM_EPSILON == 1e-10
            fn = torch.jit.script(_thm_w_all)
            if len(fn.schema.arguments) != 7:
                raise RuntimeError(f"unexpected signature of the compiled weight function: {fn.schema}")
            _thm_w_all_script = fn
        return _thm_w_all_script(om, v0, v1, v2, v3, cc, bool(vertex_limit))
    except Exception as exc:  # fall back for the rest of the run
        print(f"[THM] fused weight kernels switched off ({type(exc).__name__}: {str(exc)[:200]})", flush=True)
        W_FUSE = False
        return None


def thm_weights_pruned(omega, vs, ci, max_elems=2 ** 22, vertex_limit=False):
    """Tetrahedron weights for every (omega_j, n) pair, skipping zeros.

    omega : (J,) sampling points; vs : (N, 24, 4) sorted vertices; ci : (N, 24).
    Returns (J, N).  A tetrahedron contributes only when v0 < omega < v3
    (v0 <= omega < v3 with vertex_limit)
    (otherwise I*g = 0 exactly), so only those (j, n, tet) are evaluated.
    """
    J, N = omega.shape[0], vs.shape[0]
    out = torch.zeros(J * N, dtype=vs.dtype, device=vs.device)
    fmin = vs[..., 0].amin(dim=-1)
    fmax = vs[..., 3].amax(dim=-1)
    act = (fmin[None, :] <= omega[:, None]) & (omega[:, None] <= fmax[None, :])
    jj, nn = act.nonzero(as_tuple=True)
    step = max(1, max_elems // 24)
    if THM_PER_REGION:  # only the lowest and highest vertices are gathered for the test of each tetrahedron
        v_lo = vs[..., 0].contiguous()
        v_hi = vs[..., 3].contiguous()
        vflat = vs.reshape(-1, 4)
        cflat = ci.reshape(-1)
        global _w_elems_done
        fuse = W_FUSE and vs.is_cuda and _w_elems_done >= W_FUSE_AFTER_ELEMS
        if fuse:
            vcol = [v_lo.reshape(-1), vs[..., 1].reshape(-1), vs[..., 2].reshape(-1), v_hi.reshape(-1)]
    for i in range(0, jj.shape[0], step):
        j, n = jj[i:i + step], nn[i:i + step]
        om = omega[j][:, None]
        if THM_PER_REGION:
            lo = v_lo[n]
            # with the vertex rule the lowest region is half-open, so omega == v0 must be kept
            tet = ((lo <= om) if vertex_limit else (lo < om)) & (om < v_hi[n])
            del lo
            kk, tt = tet.nonzero(as_tuple=True)
            idx = n[kk] * 24 + tt
            w6 = None
            if fuse:
                w6 = _thm_w_fused(om[kk, 0], vcol[0][idx], vcol[1][idx], vcol[2][idx], vcol[3][idx], cflat[idx],
                                  vertex_limit)
                fuse = w6 is not None
            if w6 is None:
                w6 = thm_weight_elems(om[kk, 0], vflat[idx], cflat[idx], vertex_limit)
                _w_elems_done += idx.shape[0]
        else:
            v = vs[n]  # (k, 24, 4)
            tet = ((v[..., 0] <= om) if vertex_limit else (v[..., 0] < om)) & (om < v[..., 3])
            kk, tt = tet.nonzero(as_tuple=True)
            w6 = thm_weight_I(om[kk], v[kk, tt][:, None], ci[n][kk, tt][:, None], vertex_limit) * 6
        out.index_add_(0, j[kk] * N + n[kk], w6)
    return (out / 6).reshape(J, N)


# PF_GPU_W_PREFILTER=1: band pairs whose vertex values cannot bracket any sampling frequency are dropped before the
# vertices are built and sorted (bounds from the extreme vertex values of each band, so no contributing pair is lost).
W_PREFILTER = os.environ.get("PF_GPU_W_PREFILTER", "1") != "0"
W_FP32 = os.environ.get("PF_GPU_W_FP32", "0") != "0"
# PF_GPU_ISO_SPARSE=1: isotope overlaps only where the integration weight is non-zero (when fewer than
# ISO_SPARSE_BELOW of the band pairs). PF_GPU_LBTE_REDUCED=1: LBTE solve in the symmetry-allowed subspace.
ISO_SPARSE = os.environ.get("PF_GPU_ISO_SPARSE", "1") != "0"
ISO_SPARSE_BELOW = float(os.environ.get("PF_GPU_ISO_SPARSE_BELOW", "0.2"))
LBTE_REDUCED = os.environ.get("PF_GPU_LBTE_REDUCED", "1") != "0"


def _triplet_integration_weights_prefilter(f0, f1v, f2v, max_elems, vertex_limit, with_g3):
    B, nb = f1v.shape[:2]
    nb0 = f0.shape[0]
    f1 = torch.clamp(f1v, min=0)
    f2 = torch.clamp(f2v, min=0)  # (B, nb, 24, 4)
    a_, A_ = f1.amin(dim=(2, 3))[:, :, None], f1.amax(dim=(2, 3))[:, :, None]
    b_, B_ = f2.amin(dim=(2, 3))[:, None, :], f2.amax(dim=(2, 3))[:, None, :]
    lo = torch.stack((b_ - A_, a_ - B_, a_ + b_), dim=1)  # (B, 3, nb1, nb2), channels f2-f1, f1-f2, f1+f2
    hi = torch.stack((B_ - a_, A_ - b_, A_ + B_), dim=1)
    p = ((hi >= f0.min()) & (lo <= f0.max())).reshape(-1).nonzero(as_tuple=True)[0]
    del lo, hi
    ntot = B * 3 * nb * nb
    j2 = p % nb
    j1 = (p // nb) % nb
    ch = (p // (nb * nb)) % 3
    b = p // (3 * nb * nb)
    va = f1.reshape(B * nb, 24, 4)[b * nb + j1]
    vb = f2.reshape(B * nb, 24, 4)[b * nb + j2]
    va.mul_(torch.where(ch == 0, -1.0, 1.0).to(va.dtype)[:, None, None])
    vb.mul_(torch.where(ch == 1, -1.0, 1.0).to(va.dtype)[:, None, None])
    va.add_(vb)
    del vb
    vs, ci = sort_omegas(va)
    del va
    wk = thm_weights_pruned(f0, vs, ci, max_elems=max_elems, vertex_limit=vertex_limit)  # (nb0, K)
    w = torch.zeros((nb0, ntot), dtype=wk.dtype, device=wk.device)
    w[:, p] = wk
    del wk
    w = w.reshape(nb0, B, 3, nb, nb).permute(1, 2, 0, 3, 4)
    if with_g3:
        return w[:, 2], w[:, 0] - w[:, 1], w.sum(dim=1)
    return w[:, 2], w[:, 0] - w[:, 1]


def triplet_integration_weights(f0, f1v, f2v, max_elems=2 ** 22, vertex_limit=False, with_g3=False):
    """Integration weights for ph-ph (tpi_get_integration_weight, tp_type=2).

    f0 : (nb0,) frequency points at q0.
    f1v, f2v : (B, nb, 24, 4) frequencies at tetrahedron vertices around q1
        (+rel) and q2 (-rel).
    Returns g1 = delta(f0-f1-f2), g2 = delta(f0+f1-f2) - delta(f0-f1+f2) each
    (B, nb0, nb, nb); with_g3 also returns g3 = sum of the three deltas
    (tp_type=3 third channel, used by the LBTE collision matrix).
    """
    B, nb = f1v.shape[:2]
    nb0 = f0.shape[0]
    if W_FP32 and f1v.dtype == torch.float64:  # test switch, off by default: weight step in single precision
        out = triplet_integration_weights(f0.float(), f1v.float(), f2v.float(), max_elems, vertex_limit, with_g3)
        return tuple(o.double() for o in out)
    if W_PREFILTER:
        return _triplet_integration_weights_prefilter(f0, f1v, f2v, max_elems, vertex_limit, with_g3)
    f1 = torch.clamp(f1v, min=0)[:, :, None]  # (B, nb1, 1, 24, 4)
    f2 = torch.clamp(f2v, min=0)[:, None, :]  # (B, 1, nb2, 24, 4)
    fv = torch.stack((f2 - f1, f1 - f2, f1 + f2), dim=1)  # (B, 3, nb1, nb2, 24, 4)
    vs, ci = sort_omegas(fv)
    w = thm_weights_pruned(f0, vs.reshape(-1, 24, 4), ci.reshape(-1, 24), max_elems=max_elems,
                           vertex_limit=vertex_limit)
    w = w.reshape(nb0, B, 3, nb, nb).permute(1, 2, 0, 3, 4)  # (B, 3, nb0, nb1, nb2)
    if with_g3:
        return w[:, 2], w[:, 0] - w[:, 1], w.sum(dim=1)
    return w[:, 2], w[:, 0] - w[:, 1]


def gaussian(x, sigma):
    return 0.3989422804014327 / sigma * torch.exp(-x * x / 2 / sigma / sigma)


def triplet_integration_weights_sigma(f0, f1, f2, sigma, cutoff=-1.0, with_g3=False):
    """tpi_get_integration_weight_with_sigma, tp_type=2.

    f0 : (nb0,), f1, f2 : (B, nb).  Returns (g1, g2) like the tetrahedron version.
    """
    a = f0[None, :, None, None]
    b = f1[:, None, :, None]
    c = f2[:, None, None, :]
    g0 = gaussian(a + b - c, sigma)
    g1 = gaussian(a - b + c, sigma)
    g2 = gaussian(a - b - c, sigma)
    if cutoff > 0:
        zero = ((a + b - c).abs() > cutoff) & ((a - b + c).abs() > cutoff) & \
               ((a - b - c).abs() > cutoff)
        g0 = torch.where(zero, torch.zeros_like(g0), g0)
        g1 = torch.where(zero, torch.zeros_like(g1), g1)
        g2 = torch.where(zero, torch.zeros_like(g2), g2)
    if with_g3:
        return g2, g0 - g1, g0 + g1 + g2
    return g2, g0 - g1


def inv_sinh_occupation(f, temps, cutoff):
    """1/sinh(f/(2 kB T)) for f > cutoff else 0.  f (..., nb) -> (nT, ..., nb)."""
    t = temps.reshape((-1,) + (1,) * f.dim())
    ok = f > cutoff
    fs = torch.where(ok, f, torch.ones_like(f))
    v = 1.0 / torch.sinh(THZTOEVPARKB * fs[None] / (2 * t))
    return torch.where(ok[None], v, torch.zeros_like(v))


def degenerate_ids(freqs, cutoff=1e-4):
    """phonopy get_degenerate_ids: smallest band index of each band's degenerate set.

    freqs (..., nb) ascending.  A new set starts where f[j] - f[j-1] >= cutoff.
    """
    nb = freqs.shape[-1]
    first = torch.ones(freqs.shape, dtype=torch.bool, device=freqs.device)
    first[..., 1:] = (freqs[..., 1:] - freqs[..., :-1]) >= cutoff
    idx = torch.arange(nb, device=freqs.device).expand(freqs.shape)
    return torch.cummax(torch.where(first, idx, torch.zeros_like(idx)), dim=-1).values


def degenerate_average_matrix(ids):
    """Block matrices (..., nb, nb) averaging over each degenerate set given by ids."""
    same = (ids[..., :, None] == ids[..., None, :]).to(torch.float64)
    return same / same.sum(dim=-1, keepdim=True)


def degenerate_average_groups(g, ids1, ids2):
    """Average g (B, nb0, nb, nb) over the degenerate sets of the last two axes.

    Same result as A1 g A2 with the block matrices of degenerate_average_matrix, as sums over
    the sets (ids from degenerate_ids, (B, nb) each) instead of two dense matrix products.
    """
    B, nb = ids1.shape
    one = torch.ones((B, nb), dtype=g.dtype, device=g.device)
    for ids, axis in ((ids2, 3), (ids1, 2)):
        cnt = torch.zeros_like(one).scatter_add_(1, ids, one)
        member = cnt.gather(1, ids) > 1  # bands that belong to a set of more than one band
        frac = float(member.to(g.dtype).mean())
        if frac == 0.0:
            continue
        if frac < DEG_RESTRICT_BELOW:  # few degenerate bands: touch only those
            bi, ki = member.nonzero(as_tuple=True)
            uniq, inv = torch.unique(bi * nb + ids[bi, ki], return_inverse=True)
            sel = g[bi, :, :, ki] if axis == 3 else g[bi, :, ki, :]  # (n_d, nb0, nb)
            mean = torch.zeros((uniq.shape[0],) + sel.shape[1:], dtype=g.dtype, device=g.device).index_add_(0, inv, sel)
            mean /= torch.bincount(inv).to(g.dtype)[:, None, None]
            g = g.clone()
            if axis == 3:
                g[bi, :, :, ki] = mean[inv]
            else:
                g[bi, :, ki, :] = mean[inv]
        else:
            ex = ids[:, None, None, :].expand_as(g) if axis == 3 else ids[:, None, :, None].expand_as(g)
            cc = cnt[:, None, None, :] if axis == 3 else cnt[:, None, :, None]
            g = (torch.zeros_like(g).scatter_add_(axis, ex, g) / cc).gather(axis, ex)
    return g


def bose_einstein(f, t):
    return 1.0 / (torch.exp(THZTOEVPARKB * f / t) - 1)


def occupations(f, temps, cutoff):
    """set_occupations: n(f, T) for f > cutoff else -1.  f (..., nb) -> (nT, ..., nb)."""
    t = temps.reshape((-1,) + (1,) * f.dim())
    ok = f > cutoff
    fs = torch.where(ok, f, torch.ones_like(f))
    n = bose_einstein(fs[None], t)
    return torch.where(ok[None], n, torch.full_like(n, -1.0))


# ---------------------------------------------------------------------------
# Isotope scattering (iso_get_thm_isotope_scattering_strength)
# ---------------------------------------------------------------------------
def isotope_gamma(f0, e0, freqs_g, eig_g, iw, mass_variances, cutoff, num_grid):
    """gamma_iso at one q-point.

    f0 : (nb0,), e0 : (nb, nb0) eigvecs at q0 (columns), freqs_g : (G, nb),
    eig_g : (G, nb, nb) at regular grid points, iw : (G, nb0, nb).
    """
    n_p = mass_variances.shape[0]
    G, nb = freqs_g.shape
    # overlap[g, j, k, l] = sum_m conj(e0[l m, j]) e[g, l m, k]
    ov = torch.einsum("lmj,glmk->gjkl", e0.reshape(n_p, 3, -1).conj(),
                      eig_g.reshape(G, n_p, 3, nb))
    s = (ov.real ** 2 + ov.imag ** 2) @ mass_variances  # (G, nb0, nb)
    okk = (freqs_g >= cutoff)[:, None, :]
    s = torch.where(okk, s * iw, torch.zeros_like(s))
    gamma = s.sum(dim=(0, 2))
    gamma = gamma * (M_2PI / 4 * f0 * f0 / 2)
    gamma = torch.where(f0 < cutoff, torch.zeros_like(gamma), gamma)
    return gamma / num_grid
