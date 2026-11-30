# -*- coding: utf-8 -*-
"""pf-run-gpu analyze partner-scatter: three-phonon linewidth resolved by where the partner phonons live.

For a layered cell made of two materials stacked along the third lattice vector (a superlattice with interfaces),
every phonon mode (q, band) is given a class from the weight of its eigenvector:
  I  more than --interface-threshold (default 0.5) on the interface atoms
  A  more than --side-threshold (default 0.8) on the atoms of material A (--group-a: its chemical species)
  B  less than 1 - side-threshold on the atoms of material A
  X  the rest (modes spread over both materials)
The interface atoms are the two atoms on each side of every species boundary along the stacking direction, or all
atoms within --interface-width (angstrom) of a boundary.

The phonon-phonon linewidth of each mode 0 on the irreducible mesh is then split as
  decay        0 -> 1 + 2        gamma_decay[T, q, band, c1, c2]         weight (n1 + n2 + 1) delta(w0 - w1 - w2)
  coalescence  0 + a -> p        gamma_coalescence[T, q, band, ca, cp]   weight (na - np) delta(w0 + wa - wp)
with a the absorbed partner and p the product. The sum over the classes is the total linewidth (gamma_total; the
relative deviation is written as a check). Further output for each mode 0:
  energy_destination   [.., 0] sum of decay rate x side-A share of the energy of the two products,
                       [.., 1] sum of decay rate x |that share - side-A weight of mode 0|,
                       [.., 2], [.., 3] the same two sums for coalescence (share of the product phonon)
  decay_by_low_partner            decay rate binned by the frequency of the lower-frequency product
  decay_by_low_partner_x_region   the same, each term multiplied by the weight of the higher-frequency product on the
                                  atoms within --region-width (default 10 angstrom) of a boundary
Linewidths are half widths in THz (same convention as the kappa path). Nothing is averaged over degenerate modes.

Grid points are independent: --gp-part K/M writes <outdir>/partner_part-K-of-M.npz, --gp-merge DIR collects them.
Writes <outdir>/partner_scatter-m{mesh}.hdf5. Analysis only; the kappa path is not touched.
"""
import glob
import json
import os
import time

import numpy as np
import torch

from .. import kernels as K
from ..setup_cpu import log, triplets_at_gp
from . import common as C

CLASS_LABELS = ["A", "B", "X", "I"]
MOMENT_LABELS = ["decay: sum rate x side-A share of products", "decay: sum rate x |share - side-A weight of mode 0|",
                 "coalescence: sum rate x side-A weight of product", "coalescence: sum rate x |weight - side-A weight of mode 0|"]


def add_parser(sub):
    import argparse
    a = sub.add_parser("partner-scatter", help="three-phonon linewidth split by the location of the partner phonons",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(a, "out_partner")
    a.add_argument("--group-a", required=True, metavar="El1,El2", help="chemical species of material A")
    a.add_argument("--side-threshold", type=float, default=0.8)
    a.add_argument("--interface-threshold", type=float, default=0.5)
    a.add_argument("--interface-width", type=float, default=None, metavar="ANGSTROM",
                   help="interface atoms = atoms within this distance of a species boundary (default: two atoms each side)")
    a.add_argument("--region-width", type=float, default=10.0, metavar="ANGSTROM")
    a.add_argument("--nbin", type=int, default=24, help="frequency bins of decay_by_low_partner")
    a.add_argument("--gp-part", default=None, metavar="K/M")
    a.add_argument("--gp-merge", default=None, metavar="DIR")
    a.set_defaults(func=main)


def atom_groups(s, species_a, interface_width=None, region_width=10.0):
    """Masks over the primitive atoms: material A, interface atoms, atoms within region_width of a boundary; and the
    boundaries (position along the stacking axis in angstrom, 'El-El')."""
    prim = s.ph3.primitive
    sym = np.array(prim.symbols)
    cc = float(prim.cell[2, 2])
    z = np.array(prim.positions)[:, 2] % cc
    n = len(sym)
    in_a = np.isin(sym, list(species_a))
    if not in_a.any() or in_a.all():
        raise SystemExit(f"[Error] --group-a {','.join(species_a)}: need atoms inside and outside the group "
                         f"(species in the cell: {sorted(set(sym))})")
    o = np.argsort(z)
    zs = z[o]
    iface = np.zeros(n, bool)
    region = np.zeros(n, bool)
    cuts = []
    for k in range(n):
        p, q = o[k], o[(k + 1) % n]
        if in_a[p] != in_a[q]:
            zc = ((zs[k] + zs[(k + 1) % n] + (cc if k == n - 1 else 0.0)) / 2) % cc
            d = np.abs((z - zc + cc / 2) % cc - cc / 2)
            iface |= (d < np.sort(d)[3] + 1e-3) if interface_width is None else (d < interface_width)
            region |= d < region_width
            cuts.append((float(zc), f"{sym[p]}-{sym[q]}"))
    return in_a, iface, region, cuts


class PartnerScatter:
    def __init__(self, c, in_a, iface, region, side_thr=0.8, iface_thr=0.5, nbin=24):
        from .atom_scatter import AtomScatter
        if c.sigma is not None:
            raise SystemExit("[Error] partner-scatter is implemented for the tetrahedron method only")
        self.c, self.s, self.dev = c, c.s, c.device
        self.a = AtomScatter(c, fcut=None)
        self.nb, self.nT = c.nb, len(c.temps)
        rep = lambda m: torch.as_tensor(np.repeat(m, 3), device=self.dev)
        self.mA, self.mI, self.mW = rep(in_a), rep(iface), rep(region)
        self.side_thr, self.iface_thr, self.nbin = side_thr, iface_thr, nbin
        self.fmax = float(c.freqs.max()) * 1.0001

    @staticmethod
    def _w(e, m):
        return (e.real.double() ** 2 + e.imag.double() ** 2)[..., m, :].sum(-2)

    def classes(self, e):
        wa, wi = self._w(e, self.mA), self._w(e, self.mI)
        return torch.where(wi > self.iface_thr, 3,
                           torch.where(wa > self.side_thr, 0, torch.where(wa < 1 - self.side_thr, 1, 2)))

    def at_gp(self, gp):
        """dict of (nT, nb, ...) arrays for the modes at BZ grid point gp (not unit-converted)."""
        c, s, dev, nb, nT, NB = self.c, self.s, self.dev, self.nb, self.nT, self.nbin
        fn = c.fn
        triplets, weights = triplets_at_gp(s, gp)
        tr = torch.as_tensor(triplets, device=dev)
        wt = torch.as_tensor(weights, device=dev, dtype=torch.float64)
        f0 = c.freqs[gp]
        z = lambda *sh: torch.zeros(sh, device=dev, dtype=torch.float64)
        gD, gC, gM, gH, gHW, gt = z(nT, nb, 4, 4), z(nT, nb, 4, 4), z(nT, nb, 4), z(nT, nb, NB), z(nT, nb, NB), z(nT, nb)
        a0 = self._w(c.eigvecs[gp], self.mA)
        B = self.a._triplet_chunk()
        for i0 in range(0, len(triplets), B):
            t, w = tr[i0:i0 + B], wt[i0:i0 + B]
            Bc = len(t)
            qv, f, e = c.qbz[t], c.freqs[t], c.eigvecs[t]
            E = (e * fn.inv_sqrt_m[None, None, :, None]).to(fn.cdtype)
            csz = 8 if fn.cdtype == torch.complex64 else 16
            if 8 * Bc * nb ** 3 * csz > 0.8 * c.mem_budget:
                Y = fn.contract_partners(qv, E)
            else:
                F = fn.fc3_reciprocal(qv)
                X1 = torch.einsum("bijk,bkc->bijc", F, E[:, 2])
                del F
                Y = torch.einsum("bijc,bjm->bimc", X1, E[:, 1])
                del X1
            cl = self.classes(e)
            O1 = torch.nn.functional.one_hot(cl[:, 1], 4).double()
            O2 = torch.nn.functional.one_hot(cl[:, 2], 4).double()
            aw, ww = self._w(e, self.mA), self._w(e, self.mW)
            a1, a2 = aw[:, 1], aw[:, 2]
            fp1 = torch.clamp(f[:, 1], min=0)[:, :, None]
            fp2 = torch.clamp(f[:, 2], min=0)[:, None, :]
            dest_d = (fp1 * a1[:, :, None] + fp2 * a2[:, None, :]) / torch.clamp(fp1 + fp2, min=1e-9)
            binlo = torch.clamp((torch.minimum(fp1, fp2).expand(Bc, nb, nb) / self.fmax * NB).long(), 0, NB - 1)
            binlo = binlo.reshape(Bc, 1, nb * nb)
            whi = torch.where(fp1 <= fp2, ww[:, 2][:, None, :].expand(Bc, nb, nb), ww[:, 1][:, :, None].expand(Bc, nb, nb))
            ok = f > fn.cutoff
            f_safe = torch.where(ok, f, torch.ones_like(f))
            f1v = c.freqs[c.nb_plus[t[:, 1]]].permute(0, 3, 1, 2)
            f2v = c.freqs[c.nb_minus[t[:, 2]]].permute(0, 3, 1, 2)
            f1c = torch.clamp(f1v, min=0)[:, :, None]
            f2c = torch.clamp(f2v, min=0)[:, None, :]
            vs, ci = K.sort_omegas(torch.stack((f2c - f1c, f1c - f2c, f1c + f2c), dim=1))
            vs, ci = vs.reshape(-1, 24, 4), ci.reshape(-1, 24)
            del f1v, f2v, f1c, f2c
            if c.average_degenerate_weights:
                Dg = c.degenerate_average_matrices()
                A1, A2 = Dg[t[:, 1]], Dg[t[:, 2]]
            n1 = K.occupations(f[:, 1], c.temps, s.cutoff_frequency)
            n2 = K.occupations(f[:, 2], c.temps, s.cutoff_frequency)
            lb = self.a._l_block(Bc)
            for l0 in range(0, nb, lb):
                ls = slice(l0, min(l0 + lb, nb))
                nl = ls.stop - ls.start
                X = torch.einsum("bimc,bil->blmc", Y, E[:, 0][:, :, ls])
                fff = f_safe[:, 0, ls, None, None] * f_safe[:, 1, None, :, None] * f_safe[:, 2, None, None, :]
                okm = ok[:, 0, ls, None, None] & ok[:, 1, None, :, None] & ok[:, 2, None, None, :]
                inv = torch.where(okm, 1.0 / fff, torch.zeros_like(fff))
                del fff, okm
                pp = (X.real.to(torch.float64) ** 2 + X.imag.to(torch.float64) ** 2) * inv
                del X, inv
                wgt = K.thm_weights_pruned(f0[ls], vs, ci, max_elems=c.thm_elems, vertex_limit=c.thm_vertex_limit)
                wgt = wgt.reshape(nl, Bc, 3, nb, nb).permute(1, 2, 0, 3, 4)
                gs = [wgt[:, 2], wgt[:, 0], wgt[:, 1]]  # decay; 0 + 1 -> 2; 0 + 2 -> 1
                del wgt
                if c.average_degenerate_weights:
                    gs = [torch.einsum("bjJ,biJK,bkK->bijk", A1, g, A2) for g in gs]
                al = a0[ls][None, :, None, None]
                ix = binlo.expand(Bc, nl, nb * nb)
                for it in range(nT):
                    N1, N2 = n1[it][:, None, :, None], n2[it][:, None, None, :]
                    Pd = pp * gs[0] * (N1 + N2 + 1)
                    Pa = pp * gs[1] * (N1 - N2)
                    Pb = pp * gs[2] * (N2 - N1)
                    gt[it, ls] += torch.einsum("b,bijk->i", w, Pd + Pa + Pb)
                    gD[it, ls] += torch.einsum("b,bijk,bjc,bkd->icd", w, Pd, O1, O2)
                    gC[it, ls] += (torch.einsum("b,bijk,bjc,bkd->icd", w, Pa, O1, O2)
                                   + torch.einsum("b,bijk,bjc,bkd->idc", w, Pb, O1, O2))
                    gM[it, ls, 0] += torch.einsum("b,bijk->i", w, Pd * dest_d[:, None])
                    gM[it, ls, 1] += torch.einsum("b,bijk->i", w, Pd * (dest_d[:, None] - al).abs())
                    gM[it, ls, 2] += torch.einsum("b,bijk->i", w, Pa * a2[:, None, None, :] + Pb * a1[:, None, :, None])
                    gM[it, ls, 3] += torch.einsum("b,bijk->i", w, Pa * (a2[:, None, None, :] - al).abs()
                                                  + Pb * (a1[:, None, :, None] - al).abs())
                    Pw = (Pd * w[:, None, None, None]).reshape(Bc, nl, nb * nb)
                    gH[it, ls] += z(Bc, nl, NB).scatter_add_(2, ix, Pw).sum(0)
                    gHW[it, ls] += z(Bc, nl, NB).scatter_add_(2, ix, Pw * whi.reshape(Bc, 1, nb * nb)).sum(0)
                    del Pd, Pa, Pb, Pw
                del pp, gs
            del Y
        unit = s.pp_unit_conversion * s.ise_unit_conversion
        e0 = c.eigvecs[gp]
        return dict(gamma_decay=gD * unit, gamma_coalescence=gC * unit, gamma_total=gt * unit,
                    energy_destination=gM * unit, decay_by_low_partner=gH * unit,
                    decay_by_low_partner_x_region=gHW * unit, mode_class=self.classes(e0), frequency=f0,
                    side_a_weight=a0, interface_weight=self._w(e0, self.mI), region_weight=self._w(e0, self.mW))

    def run(self, indices, progress=True):
        gps = np.array(self.s.ir_grid_points)
        out, t0 = {}, time.time()
        for n, i in enumerate(indices):
            r = self.at_gp(int(gps[i]))
            for k, v in r.items():
                out.setdefault(k, []).append(v.cpu().numpy())
            if progress:
                tot = r["gamma_total"]
                dev = (r["gamma_decay"].sum((-1, -2)) + r["gamma_coalescence"].sum((-1, -2)) - tot).abs().max() / tot.abs().max()
                log(f"[PARTNER] gp {n + 1}/{len(indices)} ({time.time() - t0:.0f} s) class sum vs total {float(dev):.1e}")
        res = {}
        for k, v in out.items():
            v = np.stack(v)  # (n_q, [nT], nb, ...)
            res[k] = np.moveaxis(v, 0, 1) if k.startswith(("gamma_", "energy_", "decay_")) else v
        return res


def main(args):
    total0 = time.time()
    C.resolve_config(args)
    ctx = C.make_context(args, "partner-scatter", mesh="config", need_conductivity=True)
    c, s = ctx.c, ctx.s
    species = [x for x in args.group_a.split(",") if x]
    in_a, iface, region, cuts = atom_groups(s, species, args.interface_width, args.region_width)
    sym = np.array(s.ph3.primitive.symbols)
    log(f"[PARTNER] material A = {','.join(species)}: {int(in_a.sum())} of {len(sym)} atoms; boundaries {cuts}")
    log(f"[PARTNER] interface atoms {int(iface.sum())} ({iface.mean():.3f}), threshold {args.interface_threshold}; "
        f"region +-{args.region_width} A: {int(region.sum())} atoms ({region.mean():.3f})")
    n_ir = len(s.ir_grid_points)
    m = np.array(s.bz_grid.D_diag, dtype="int64")
    meta = dict(temperature=c.temps.cpu().numpy(), class_labels=np.array(CLASS_LABELS, dtype="S1"),
                moment_labels=np.array(MOMENT_LABELS, dtype="S80"), group_a=np.array(species, dtype="S3"),
                atom_in_a=in_a, atom_interface=iface, atom_region=region,
                boundary_position=np.array([x[0] for x in cuts]), boundary_species=np.array([x[1] for x in cuts], dtype="S8"),
                side_threshold=args.side_threshold, interface_threshold=args.interface_threshold,
                region_width=args.region_width, mesh=m)
    if args.gp_merge:
        files = sorted(glob.glob(os.path.join(args.gp_merge, "partner_part-*-of-*.npz")))
        if not files:
            raise SystemExit(f"[Error] no partner_part-*.npz in {args.gp_merge}")
        parts = [np.load(f) for f in files]
        idx = np.concatenate([p["ir_index"] for p in parts])
        if sorted(idx.tolist()) != list(range(n_ir)):
            raise SystemExit(f"[Error] parts cover {len(idx)} of {n_ir} grid points (or overlap)")
        order = np.argsort(idx)
        res = {}
        for k in parts[0].files:
            if k in ("ir_index", "low_partner_fmax"):
                continue
            ax = 1 if k.startswith(("gamma_", "energy_", "decay_")) else 0
            res[k] = np.take(np.concatenate([p[k] for p in parts], axis=ax), order, axis=ax)
        fmax = float(parts[0]["low_partner_fmax"])
    else:
        idx = np.arange(n_ir)
        if args.gp_part:
            k_, m_ = (int(v) for v in args.gp_part.split("/"))
            idx = idx[idx % m_ == k_]
        ps = PartnerScatter(c, in_a, iface, region, args.side_threshold, args.interface_threshold, args.nbin)
        res = ps.run(idx)
        fmax = ps.fmax
        ctx.sync()
        if args.gp_part:
            os.makedirs(args.outdir, exist_ok=True)
            fn = os.path.join(args.outdir, f"partner_part-{k_}-of-{m_}.npz")
            np.savez(fn + ".tmp.npz", ir_index=idx, low_partner_fmax=fmax, **res)
            os.replace(fn + ".tmp.npz", fn)
            log(f"[Save] {fn}")
            log(f"=== [FINISH] analyze partner-scatter (part) total {time.time() - total0:.2f} s peak {ctx.peak_gb():.1f} GB")
            return 0
    tot = res["gamma_total"]
    chk = dict(class_sum_vs_total_max_rel=float(np.abs(res["gamma_decay"].sum((-1, -2)) + res["gamma_coalescence"].sum((-1, -2)) - tot).max() / np.abs(tot).max()),
               low_partner_sum_vs_decay_max_rel=float(np.abs(res["decay_by_low_partner"].sum(-1) - res["gamma_decay"].sum((-1, -2))).max() / np.abs(tot).max()),
               t_total_s=time.time() - total0, gpu_peak_GB=ctx.peak_gb())
    for k, v in chk.items():
        log(f"[CHECK] {k} = {v}")
    data = dict(C.structure_datasets(s))
    data.update(meta)
    data.update(res)
    data.update(weight=np.array(s.grid_weights, dtype="int64"), qpoint=np.array(s.qpoints_bz)[np.array(s.ir_grid_points)],
                low_partner_frequency_edges=np.linspace(0.0, fmax, res["decay_by_low_partner"].shape[-1] + 1))
    thz = "THz (half width)"
    units = dict(gamma_decay=thz, gamma_coalescence=thz, gamma_total=thz, energy_destination=thz,
                 decay_by_low_partner=thz, decay_by_low_partner_x_region=thz, frequency="THz",
                 low_partner_frequency_edges="THz", temperature="K", boundary_position="angstrom")
    C.write_hdf5(f"{args.outdir}/partner_scatter-m{m[0]}x{m[1]}x{m[2]}.hdf5", data, units=units,
                 attrs=dict(checks_json=json.dumps(chk), config=str(args.config)))
    log(f"=== [FINISH] analyze partner-scatter total {time.time() - total0:.2f} s")
    return 0
