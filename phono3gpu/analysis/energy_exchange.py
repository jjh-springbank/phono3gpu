# -*- coding: utf-8 -*-
"""phono3gpu analyze energy-exchange: three-phonon energy exchange between groups of phonon modes.

The phonon modes are put into groups: frequency bins (--nfbin, from 0 to --fmax) and, for a layered cell made of two
materials stacked along the third lattice vector (--group-a El1,El2), the classes A / B / X / I of
`analyze partner-scatter` (material A, material B, spread over both, interface). Without --group-a the crystal is
treated as one material and the groups are the frequency bins alone.

For every mode 0 on the irreducible mesh the tool writes

1) the row of the linearised collision operator in energy form, summed over the groups of the partner phonons,
     flow[T, q, band, group] = sum over processes of rate x (signed partner frequency / f0)
   decay 0 -> 1 + 2: +f1/f0 in the group of 1 and +f2/f0 in the group of 2; coalescence 0 + a -> p: -fa/f0 and +fp/f0.
   With a temperature theta for every group, the energy of mode 0 changes as
     dE0/dt = -4 pi C0 (gamma0 theta0 - sum_group flow[group] theta_group)     (gamma in THz, C0 mode heat capacity)
   and the sum over the groups equals gamma_total when energy is conserved (written as a check).

2) the exchange matrix between the groups and their heat capacities, for every temperature,
     exchange_matrix[T, a, b]   W m^-3 K^-1     dE_a/dt = -sum_b exchange_matrix[a, b] theta_b   per unit volume
     group_heat_capacity[T, a]  J m^-3 K^-1
   The matrix is written as computed. It is symmetric with zero row sums up to the error of the tetrahedron
   integration (both deviations are written as checks); symmetrise it before using it in a transport model.

3) the linewidth and the phase space of each pair of partner classes (decay / coalescence, shape [T, q, band, 4, 4])
     gamma_*   linewidth                                     (sum over the classes = gamma_total)
     ps_*      weight x delta x occupation factor, squared matrix element set to 1
     psf_*     the same with the factor 1/(f0 f1 f2) that the linewidth carries
     pso_*     psf x spatial overlap of the three modes, N^2 sum_atoms p0 p1 p2
   gamma / psf is the mean squared anharmonic matrix element of a channel.

4) with --regions N: flow_region[q, band, slab, group], the sum of 1) split over N slabs of equal thickness along
   the third lattice vector, by the atoms on which the displacement of mode 0 sits (first temperature only; the sum
   over the slabs equals flow, written as a check). Comparing the slabs next to an interface with the slabs inside a
   layer gives the exchange that is bound to the interface.

Group index = class x nfbin + frequency bin (class 0..3 = A, B, X, I; one material: class 0). mode_bin holds the
group of every mode. Linewidths are half widths in THz. Nothing is averaged over degenerate modes. The group
velocities of the modes are written too (THz angstrom).

Grid points are independent: --gp-part K/M writes <outdir>/exchange_part-K-of-M.npz, --gp-merge DIR collects them.
Writes <outdir>/energy_exchange-m{mesh}.hdf5. Analysis only; the kappa path is not touched.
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
from .partner_scatter import PartnerScatter, atom_groups

KB, H = 1.380649e-23, 6.62607015e-34

PER_T = ("gamma_", "ps_", "psf_", "pso_", "flow")  # flow_region is stored for the first temperature only (q first)


class EnergyExchange(PartnerScatter):
    def __init__(self, *a, nfbin=20, region_index=None, **k):
        super().__init__(*a, **k)
        self.nfbin = nfbin
        # region_index: slab number of every atom along the stacking axis (None = no spatial split)
        self.nreg = 0 if region_index is None else int(region_index.max()) + 1
        if self.nreg:
            ri = torch.as_tensor(np.repeat(region_index, 3), device=self.dev)
            self.reg_rows = [torch.nonzero(ri == r).flatten() for r in range(self.nreg)]

    def bins(self, f, cl):
        fb = torch.clamp((torch.clamp(f, min=0) / self.fmax * self.nfbin).long(), 0, self.nfbin - 1)
        return cl * self.nfbin + fb

    @staticmethod
    def atom_w(e):
        """(…, n_atom, nb) -> (…, nb, n_atom) weight of each mode on each atom."""
        p = e.real.double() ** 2 + e.imag.double() ** 2
        sh = p.shape
        return p.reshape(*sh[:-2], sh[-2] // 3, 3, sh[-1]).sum(-2).transpose(-1, -2)

    def at_gp(self, gp):
        c, s, dev, nb, nT = self.c, self.s, self.dev, self.nb, self.nT
        NBIN = 4 * self.nfbin
        fn = c.fn
        triplets, weights = triplets_at_gp(s, gp)
        tr = torch.as_tensor(triplets, device=dev)
        wt = torch.as_tensor(weights, device=dev, dtype=torch.float64)
        f0 = c.freqs[gp]
        z = lambda *sh: torch.zeros(sh, device=dev, dtype=torch.float64)
        names = ["gamma", "ps", "psf", "pso"]
        acc = {n + k: z(nT, nb, 4, 4) for n in names for k in ("_decay", "_coalescence")}
        gt, fl = z(nT, nb), z(nT, nb, NBIN)
        flr = z(nb, max(self.nreg, 1), NBIN)
        e0 = c.eigvecs[gp]
        p0 = self.atom_w(e0)  # (nb, na)
        na = p0.shape[-1]
        f0ok = f0 > fn.cutoff
        invf0 = torch.where(f0ok, 1.0 / torch.where(f0ok, f0, torch.ones_like(f0)), torch.zeros_like(f0))
        B = max(1, self.a._triplet_chunk() // 2)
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
            fp1, fp2 = torch.clamp(f[:, 1], min=0), torch.clamp(f[:, 2], min=0)
            Q1 = torch.nn.functional.one_hot(self.bins(f[:, 1], cl[:, 1]), NBIN).double()
            Q2 = torch.nn.functional.one_hot(self.bins(f[:, 2], cl[:, 2]), NBIN).double()
            p1, p2 = self.atom_w(e[:, 1]), self.atom_w(e[:, 2])  # (Bc, nb, na)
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
            lb = max(1, self.a._l_block(Bc) // 2)
            for l0 in range(0, nb, lb):
                ls = slice(l0, min(l0 + lb, nb))
                nl = ls.stop - ls.start
                X = torch.einsum("bimc,bil->blmc", Y, E[:, 0][:, :, ls])
                fff = f_safe[:, 0, ls, None, None] * f_safe[:, 1, None, :, None] * f_safe[:, 2, None, None, :]
                okm = (ok[:, 0, ls, None, None] & ok[:, 1, None, :, None] & ok[:, 2, None, None, :]).double()
                inv = okm / fff
                del fff
                x2 = X.real.to(torch.float64) ** 2 + X.imag.to(torch.float64) ** 2
                if not self.nreg:
                    del X
                ovl = torch.einsum("bljx,bkx->bljk", p0[ls][None, :, None, :] * p1[:, None, :, :], p2) * float(na) ** 2
                kern = [x2 * inv, okm, inv, inv * ovl]  # gamma, ps, psf, pso
                del x2, ovl, okm
                wgt = K.thm_weights_pruned(f0[ls], vs, ci, max_elems=c.thm_elems, vertex_limit=c.thm_vertex_limit)
                wgt = wgt.reshape(nl, Bc, 3, nb, nb).permute(1, 2, 0, 3, 4)
                gs = [wgt[:, 2], wgt[:, 0], wgt[:, 1]]  # decay; 0 + 1 -> 2; 0 + 2 -> 1
                del wgt
                if c.average_degenerate_weights:
                    gs = [torch.einsum("bjJ,biJK,bkK->bijk", A1, g, A2) for g in gs]
                for it in range(nT):
                    N1, N2 = n1[it][:, None, :, None], n2[it][:, None, None, :]
                    Wd, Wa, Wb = gs[0] * (N1 + N2 + 1), gs[1] * (N1 - N2), gs[2] * (N2 - N1)
                    for n, kr in zip(names, kern):
                        Pd, Pa, Pb = kr * Wd, kr * Wa, kr * Wb
                        acc[n + "_decay"][it, ls] += torch.einsum("b,bijk,bjc,bkd->icd", w, Pd, O1, O2)
                        acc[n + "_coalescence"][it, ls] += (torch.einsum("b,bijk,bjc,bkd->icd", w, Pa, O1, O2)
                                                           + torch.einsum("b,bijk,bjc,bkd->idc", w, Pb, O1, O2))
                        if n == "gamma":
                            gt[it, ls] += torch.einsum("b,bijk->i", w, Pd + Pa + Pb)
                            s1 = (Pd - Pa + Pb).sum(3) * fp1[:, None, :]  # coefficient of partner 1, x f1
                            s2 = (Pd + Pa - Pb).sum(2) * fp2[:, None, :]  # coefficient of partner 2, x f2
                            fl[it, ls] += (torch.einsum("b,bij,bjc->ic", w, s1, Q1)
                                           + torch.einsum("b,bik,bkc->ic", w, s2, Q2)) * invf0[ls, None]
                            del s1, s2
                        del Pd, Pa, Pb
                    if it == 0 and self.nreg:
                        # same energy sums with |Phi|^2 = sum over regions of Re(conj(Phi) Phi_r), Phi_r = the part of
                        # Phi in which the displacement of mode 0 sits on the atoms of region r
                        Xc = X.conj()
                        for r, rows in enumerate(self.reg_rows):
                            Xr = torch.einsum("bimc,bil->blmc", Y[:, rows], E[:, 0][:, rows][:, :, ls])
                            kr = (Xc * Xr).real.to(torch.float64) * inv
                            del Xr
                            s1 = (kr * (Wd - Wa + Wb)).sum(3) * fp1[:, None, :]
                            s2 = (kr * (Wd + Wa - Wb)).sum(2) * fp2[:, None, :]
                            flr[ls, r] += (torch.einsum("b,bij,bjc->ic", w, s1, Q1)
                                           + torch.einsum("b,bik,bkc->ic", w, s2, Q2)) * invf0[ls, None]
                            del kr, s1, s2
                        del Xc, X
                    del Wd, Wa, Wb
                del inv
                del kern, gs
            del Y
        unit = s.pp_unit_conversion * s.ise_unit_conversion
        out = {k: v * unit for k, v in acc.items()}
        if self.nreg:
            out["flow_region"] = flr * unit
        out.update(gamma_total=gt * unit, flow=fl * unit, mode_class=self.classes(e0), frequency=f0,
                   mode_bin=self.bins(f0, self.classes(e0)), side_a_weight=self._w(e0, self.mA),
                   interface_weight=self._w(e0, self.mI))
        return out

    def run(self, indices, progress=True):
        gps = np.array(self.s.ir_grid_points)
        out, t0 = {}, time.time()
        for n, i in enumerate(indices):
            r = self.at_gp(int(gps[i]))
            for k, v in r.items():
                out.setdefault(k, []).append(v.cpu().numpy())
            if progress:
                tot = r["gamma_total"]
                m = tot.abs().max()
                d1 = (r["gamma_decay"].sum((-1, -2)) + r["gamma_coalescence"].sum((-1, -2)) - tot).abs().max() / m
                d2 = (r["flow"].sum(-1) - tot).abs().max() / m
                d3 = float((r["flow_region"].sum(1) - r["flow"][0]).abs().max() / m) if "flow_region" in r else 0.0
                log(f"[EXCHANGE] gp {n + 1}/{len(indices)} ({time.time() - t0:.0f} s) class sum {float(d1):.1e} "
                    f"energy sum {float(d2):.1e} region sum {d3:.1e}")
        res = {}
        for k, v in out.items():
            v = np.stack(v)
            res[k] = np.moveaxis(v, 0, 1) if (k.startswith(PER_T) and k != "flow_region") else v
        return res


def mode_heat_capacity(fr, T):
    """Heat capacity of a mode in J/K (frequency in THz)."""
    x = H * np.clip(fr, 1e-6, None) * 1e12 / (KB * T)
    return np.where(fr > 1e-3, KB * x ** 2 * np.exp(x) / np.expm1(x) ** 2, 0.0)


def exchange_matrix(flow, gamma_total, frequency, weight, mode_bin, volume, temperature):
    """Exchange matrix (W m^-3 K^-1) and group heat capacities (J m^-3 K^-1) for one temperature.
    flow (q, band, group), gamma_total (q, band) in THz, volume in angstrom^3."""
    ng = flow.shape[-1]
    w = np.asarray(weight, float)
    c0 = mode_heat_capacity(frequency, temperature) * w[:, None] / w.sum()
    G, Cg = np.zeros((ng, ng)), np.zeros(ng)
    rate = 4 * np.pi * 1e12
    for a in range(ng):
        m = mode_bin == a
        if not m.any():
            continue
        Cg[a] = c0[m].sum()
        G[a] = -(c0[m][:, None] * flow[m]).sum(0) * rate
        G[a, a] += (c0[m] * gamma_total[m]).sum() * rate
    v = volume * 1e-30
    return G / v, Cg / v


def add_parser(sub):
    import argparse
    a = sub.add_parser("energy-exchange", help="three-phonon energy exchange between groups of modes",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(a, "out_exchange")
    a.add_argument("--group-a", default="", metavar="El1,El2",
                   help="chemical species of material A of a layered cell (default: one material, frequency bins only)")
    a.add_argument("--side-threshold", type=float, default=0.8)
    a.add_argument("--interface-threshold", type=float, default=0.5)
    a.add_argument("--interface-width", type=float, default=None, metavar="ANGSTROM",
                   help="interface atoms = atoms within this distance of a species boundary (default: two atoms each side)")
    a.add_argument("--nfbin", type=int, default=20, help="number of frequency bins")
    a.add_argument("--fmax", type=float, default=None, metavar="THZ",
                   help="top of the frequency bins (default: highest frequency x 1.0001); give the same value to "
                        "two crystals to get the same bins")
    a.add_argument("--regions", type=int, default=0, metavar="N",
                   help="also split the energy sums over N slabs along the third lattice vector")
    a.add_argument("--gp-part", default=None, metavar="K/M")
    a.add_argument("--gp-merge", default=None, metavar="DIR")
    a.add_argument("--gp-limit", type=int, default=None, metavar="N", help="test: only the first N grid points")
    a.set_defaults(func=main)


def main(args):
    total0 = time.time()
    C.resolve_config(args)
    ctx = C.make_context(args, "energy-exchange", mesh="config", need_conductivity=True)
    c, s = ctx.c, ctx.s
    species = [x for x in args.group_a.split(",") if x]
    n_at = len(s.ph3.primitive.symbols)
    if species:
        in_a, iface, region, cuts = atom_groups(s, species, args.interface_width, 10.0)
    else:
        in_a, iface, region, cuts = np.ones(n_at, bool), np.zeros(n_at, bool), np.zeros(n_at, bool), []
    reg_idx = None
    if args.regions:
        zf = np.array(s.ph3.primitive.scaled_positions)[:, 2] % 1.0
        reg_idx = np.minimum((zf * args.regions).astype(int), args.regions - 1)
    if species:
        log(f"[EXCHANGE] material A = {','.join(species)}: {int(in_a.sum())} of {n_at} atoms; boundaries {cuts}; "
            f"interface atoms {int(iface.sum())}")
    else:
        log(f"[EXCHANGE] one material ({n_at} atoms): groups are the frequency bins")
    n_ir = len(s.ir_grid_points)
    m = np.array(s.bz_grid.D_diag, dtype="int64")
    if args.gp_merge:
        files = sorted(glob.glob(os.path.join(args.gp_merge, "exchange_part-*-of-*.npz")))
        if not files:
            raise SystemExit(f"[Error] no exchange_part-*.npz in {args.gp_merge}")
        parts = [np.load(f) for f in files]
        idx = np.concatenate([p["ir_index"] for p in parts])
        if sorted(idx.tolist()) != list(range(n_ir)):
            raise SystemExit(f"[Error] parts cover {len(idx)} of {n_ir} grid points (or overlap)")
        if len({(int(p["nfbin"]), float(p["fmax"]), int(p["nregion"])) for p in parts}) != 1:
            raise SystemExit("[Error] the parts were written with different --nfbin, --fmax or --regions")
        if int(parts[0]["nfbin"]) != args.nfbin or int(parts[0]["nregion"]) != args.regions:
            raise SystemExit(f"[Error] the parts have nfbin {int(parts[0]['nfbin'])}, regions {int(parts[0]['nregion'])}: "
                             "give the same --nfbin and --regions to --gp-merge")
        order = np.argsort(idx)
        res = {}
        for k in parts[0].files:
            if k in ("ir_index", "fmax", "nfbin", "nregion"):
                continue
            ax = 1 if (k.startswith(PER_T) and k != "flow_region") else 0
            res[k] = np.take(np.concatenate([p[k] for p in parts], axis=ax), order, axis=ax)
        fmax = float(parts[0]["fmax"])
        idx = np.arange(n_ir)
    else:
        idx = np.arange(n_ir)
        if args.gp_part:
            k_, m_ = (int(v) for v in args.gp_part.split("/"))
            idx = idx[idx % m_ == k_]
        if args.gp_limit:
            idx = idx[:args.gp_limit]
        ee = EnergyExchange(c, in_a, iface, region, args.side_threshold, args.interface_threshold, nfbin=args.nfbin,
                            region_index=reg_idx)
        if args.fmax:
            if args.fmax < ee.fmax / 1.0001:
                raise SystemExit(f"[Error] --fmax {args.fmax} is below the highest frequency {ee.fmax / 1.0001:.3f} THz")
            ee.fmax = float(args.fmax)
        res = ee.run(idx)
        gv = c.velocities(np.array(s.ir_grid_points)[idx])[1]
        res["group_velocity"] = gv.cpu().numpy() if hasattr(gv, "cpu") else np.asarray(gv)
        fmax = ee.fmax
        ctx.sync()
        if args.gp_part:
            os.makedirs(args.outdir, exist_ok=True)
            fn = os.path.join(args.outdir, f"exchange_part-{k_}-of-{m_}.npz")
            np.savez(fn + ".tmp.npz", ir_index=idx, fmax=fmax, nfbin=args.nfbin, nregion=args.regions, **res)
            os.replace(fn + ".tmp.npz", fn)
            log(f"[Save] {fn}")
            log(f"=== [FINISH] analyze energy-exchange (part) total {time.time() - total0:.2f} s peak {ctx.peak_gb():.1f} GB")
            return 0
    tot = res["gamma_total"]
    scale = np.abs(tot).max()
    chk = dict(class_sum_vs_total_max_rel=float(np.abs(res["gamma_decay"].sum((-1, -2)) + res["gamma_coalescence"].sum((-1, -2)) - tot).max() / scale),
               energy_sum_vs_total_max_rel=float(np.abs(res["flow"].sum(-1) - tot).max() / scale))
    if "flow_region" in res:
        chk["region_sum_vs_flow_max_rel"] = float(np.abs(res["flow_region"].sum(2) - res["flow"][0]).max() / scale)
    weight = np.array(s.grid_weights, dtype="int64")[idx]
    temps = c.temps.cpu().numpy()
    vol = float(s.ph3.primitive.volume)
    Gm, Cg = [], []
    for it, T in enumerate(temps):
        g_, c_ = exchange_matrix(res["flow"][it], tot[it], res["frequency"], weight, res["mode_bin"], vol, float(T))
        Gm.append(g_)
        Cg.append(c_)
    Gm, Cg = np.array(Gm), np.array(Cg)
    dg = np.abs(np.einsum("taa->ta", Gm)).sum(1)
    chk["exchange_row_sum_rel"] = float((np.abs(Gm.sum(2)).sum(1) / dg).max())
    chk["exchange_asymmetry_rel"] = float((np.abs(Gm - Gm.transpose(0, 2, 1)).sum((1, 2)) / np.abs(Gm + Gm.transpose(0, 2, 1)).sum((1, 2))).max())
    chk.update(t_total_s=time.time() - total0, gpu_peak_GB=ctx.peak_gb())
    for k, v in chk.items():
        log(f"[CHECK] {k} = {v}")
    if args.gp_limit:
        log("[Warn] --gp-limit: the sums over the mesh (exchange_matrix, group_heat_capacity) cover only part of the mesh")
    data = dict(C.structure_datasets(s))
    data.update(res)
    data.update(temperature=temps, weight=weight, mesh=m, qpoint=np.array(s.qpoints_bz)[np.array(s.ir_grid_points)[idx]],
                exchange_matrix=Gm, group_heat_capacity=Cg, atom_in_a=in_a, atom_interface=iface,
                atom_region_index=(reg_idx if reg_idx is not None else np.zeros(0, int)), nfbin=args.nfbin, fmax=fmax,
                frequency_bin_edges=np.linspace(0.0, fmax, args.nfbin + 1), group_a=np.array(species, dtype="S3"),
                class_labels=np.array(["A", "B", "X", "I"], dtype="S1"),
                side_threshold=args.side_threshold, interface_threshold=args.interface_threshold)
    thz = "THz (half width)"
    units = dict(frequency="THz", temperature="K", frequency_bin_edges="THz", fmax="THz", gamma_total=thz, flow=thz,
                 flow_region=thz, gamma_decay=thz, gamma_coalescence=thz, exchange_matrix="W m^-3 K^-1",
                 group_heat_capacity="J m^-3 K^-1", group_velocity="THz angstrom")
    units = {k: v for k, v in units.items() if k in data}
    C.write_hdf5(f"{args.outdir}/energy_exchange-m{m[0]}x{m[1]}x{m[2]}.hdf5", data, units=units,
                 attrs=dict(checks_json=json.dumps(chk), config=str(args.config)))
    log(f"=== [FINISH] analyze energy-exchange total {time.time() - total0:.2f} s")
    return 0
