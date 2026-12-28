#!/usr/bin/env python3
'''
Description: Diagnostics of an offline VarBC estimate (mpas_jedi_satbias_offline.py): O-B
             before and after bias correction.
Usage:       python post_bc_analysis.py post_bc_analysis.yaml

The YAML names the offline config (offline_config); the obsout files, data_selection,
predictors, obs error, groups and tlapmean are taken from it. The observations of each plot:
data_selection of the plot, else the top-level one; `fit` (default) = the offline
data_selection, or e.g. qc_pass / a list of criteria ([] = all valid values). The coefficients
beta are read from the satbias h5 the offline run wrote (or another one, `satbias`). With beta
known, every plot needs a single reading of the files (a mask per data_selection):
  B before BC = hofx - ObsBias (or hofx, hofx_includes_bias: false),  d = O - B
  after BC    : B + sum beta_k p_k,  O-B after BC = d - sum beta_k p_k

Plots: switched on / off in the `plots` block of the YAML (a plot left out there is drawn if
its block is there); settings in the block of the same name. Written to output_dir (default
satbias_output.dir of the offline config, i.e. the expname_tag folder):
  cloud_correction  correction of a predictor group with powers (<name>, <name>_order_2, ...)
                    or of tents: sum beta_k p^k (sum beta_j T_j(p)) vs p, the binned mean of O-B
                    minus the other predictors' correction (what the group fits), histogram of p
  density           2-D histogram of (cloud amount, O-B), before / after BC (Okamoto 2017)
  omb_pdf           PDF of O-B (or O-B / obs error) before and after BC
  omb_pdf_normalized  the same for (O-B) / obs error of the offline config, with N(0, 1)
  boxplot           O, B before / after BC, O-B before / after BC (Okamoto 2017, Fig. 11)
  omb_vs_x          binned mean O-B before / after BC vs any variable (obsout variable,
                    predictor or cloud amount): what is left for another predictor
  spatial           maps for selected cycles in output_dir/spatial/<cycle>/: model BT before /
                    after BC and observed BT; O-B before / after BC and |O-B after| - |O-B
                    before|; per predictor (group) O-B before, value, beta*p and total. The
                    files and samples of the fit by default, or another experiment
                    (e.g. forecasts, spatial.data) and another data_selection
                    (replaces plot_bias_spatial.py)
'''
import os
import sys
import time

import h5py
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mpas_jedi_satbias_offline as off   # noqa: E402  (files, selection, predictors, satbias)

OKAMOTO_COLORS = [                                   # as plot_omb_binned (Okamoto 2017)
    "#1b1d5e", "#262f86", "#2e45a8", "#3560c4", "#3d7ad6", "#4b94df",
    "#5aaee0", "#6cc5d4", "#86d2a6", "#a8d86c", "#cbdc3c", "#ecd82a",
    "#f6ad25", "#f07b20", "#e2441c", "#b51d1d", "#7a1010",
]
C_BEFORE, C_AFTER = 'tab:blue', 'tab:red'


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def opt(spec, key, default):
    '''spec[key], or default when it is left out or null (yaml `key: null` = default)'''
    v = (spec or {}).get(key)
    return default if v is None else v


def selection(sel, ocfg):
    '''(key, criteria, text) of a data_selection setting: fit / null = the offline config's;
       a criterion name (e.g. qc_pass) or a list (as data_selection; [] = all valid values)'''
    if sel is None or sel == 'fit':
        crit = ocfg['criteria']
        return 'fit', crit, "used in the fit (" + (", ".join(n for n, _ in crit) or "all valid") + ")"
    crit = off.build_criteria([sel] if isinstance(sel, (str, dict)) else sel)
    return repr(crit), crit, ", ".join(n for n, _ in crit) or "all valid"


def _off(spec):
    return spec is None or off._none_if_null((spec or {}).get('file')) is None


def per_ch(v, ch):
    '''v or v[channel] (int or str key) of a {channel: value} setting'''
    return v.get(ch, v.get(str(ch))) if isinstance(v, dict) else v


def lo_hi(v, where):
    if v is None:
        return None
    lo, hi = float(v[0]), float(v[1])
    if not hi > lo:
        raise ValueError(f"{where}: [lo, hi] with hi > lo, not {v}")
    return lo, hi


def ca_default(reader):
    '''CA settings of obs_error.ca (source: ramp), else {} (O14 defaults); cloud both'''
    om = reader.obs_error
    if getattr(om, 'method', None) is not None:
        xp = dict(method=om.method, clear_sky_group=om.clear_sky_group, fixed_bclr=om.fixed_bclr,
                  s26_bclr=om.bclr if om.method == 'S26' else 'clear_sky_hofx')
    else:
        xp = {}
    xp.setdefault('cloud', 'both')
    return xp


def check_ca(xp, where):
    unknown = set(xp) - {'method', 'cloud', 's26_bclr', 'clear_sky_group', 'fixed_bclr'}
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)} (method, cloud, s26_bclr, "
                         "clear_sky_group, fixed_bclr)")
    off.ca_settings(xp, where)
    return xp


def ca_label(xp):
    return (f"{off._ca_name(dict(xp))} ({off.ca_text(*off.ca_settings(dict(xp), 'ca')[:3])}, "
            f"cloud {xp.get('cloud', 'both')})")


def as2d(v, shape):
    v = np.asarray(v, np.float64)
    return np.broadcast_to(v[:, None], shape) if v.ndim == 1 else v


def stats_text(n, s, ss, label=''):
    if n == 0:
        return f"{label}N=0"
    m = s/n
    return (f"{label}N={int(n):,}  mean={m:.3f}  SD={np.sqrt(max(ss/n - m*m, 0.0)):.3f}  "
            f"RMS={np.sqrt(ss/n):.3f}")


def count_axis(ax, centre, n, width):
    """grey histogram of the counts on a log twin axis behind ax"""
    ax2 = ax.twinx()
    ax2.bar(centre, n, width=width, color='0.85', zorder=0)
    ax2.set_yscale('log')
    if (n > 0).any():                                # at least a decade, for readable ticks
        ax2.set_ylim(min(0.8, n[n > 0].min()*0.3), max(n.max()*1.5, 10.0))
    ax2.set_ylabel('count (log)', fontsize=7, color='0.5')
    ax2.tick_params(labelsize=7, colors='0.5', which='both')
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)


class Sample():
    '''the observations of one channel in one file (of one data_selection)'''
    def __init__(self, ich, o, d, P, beta, err, extra):
        self.ich, self.o, self.d, self.P, self.err, self.extra = ich, o, d, P, err, extra
        self.corr = beta @ P
        self.r = d - self.corr                       # O-B after BC


class BinnedX():
    '''sums per bin of floor(x / w) (open-ended), w fixed or about 40 bins over the first data'''
    def __init__(self, width, nkeys):
        self.w, self.nkeys, self.bins = width, nkeys, {}
        self.lo, self.hi = np.inf, -np.inf

    def add(self, x, cols):
        if x.size == 0:
            return
        if self.w is None:                           # auto: about 40 bins over the first file
            lo, hi = np.percentile(x, [0.5, 99.9])
            if not hi > lo:
                lo, hi = x.min(), x.max()
            self.w = (hi - lo)/40.0 if hi > lo else (abs(hi) or 1.0)/40.0
        self.w = float(self.w)
        self.lo, self.hi = min(self.lo, x.min()), max(self.hi, x.max())
        keys, inv = np.unique(np.floor(x/self.w).astype(np.int64), return_inverse=True)
        sums = np.vstack([np.bincount(inv, minlength=keys.size)] +
                         [np.bincount(inv, weights=c, minlength=keys.size) for c in cols])
        for j, k in enumerate(keys):
            b = self.bins.setdefault(int(k), np.zeros(self.nkeys + 1))
            b += sums[:, j]

    def arrays(self):
        '''(bin centres, sums (nkeys + 1, nbins)) sorted by x; row 0 = count'''
        keys = sorted(self.bins)
        return ((np.array(keys) + 0.5)*self.w,
                np.array([self.bins[k] for k in keys]).T if keys else np.zeros((self.nkeys + 1, 0)))


# =========================================================
# cloud_correction: correction of a predictor group with powers or tents
# =========================================================
class CloudCorrection():
    def __init__(self, spec, reader, beta, beta0):
        self.spec, self.reader, self.beta, self.beta0 = spec, reader, beta, beta0
        self.groups, self.tent = [], {}
        names = reader.predictorNames
        for base, members, kind in off.order_groups(names, tents=True):
            if kind == 'tent':
                src = reader.predictorVars[members[0][1]]
                k, params = reader.computed.get(src, (None, None))
                if k != 'tent':
                    continue
                n, mx = off.tent_settings(params, 'predictors[tent]')
                self.tent[base] = (off.tent_cloud_params(params), n, mx)
                self.groups.append((base, members))
                continue
            if len(members) < 2:
                continue
            if members[0][2] != 1:
                print(f"Note: cloud_correction of {base} needs {base} itself (order 1); skipped")
                continue
            self.groups.append((base, members))
        if not self.groups:
            print("Note: cloud_correction: no predictor group with powers or tents")
        else:
            print("cloud_correction (sum beta_k p^k or sum beta_j T_j(p) vs p) for: " +
                  ", ".join(f"{b} {[o for _, _, o in m]}" for b, m in self.groups))
        self.acc = {}                                # (base, ich) -> BinnedX of (target)

    def extras(self, ctx, shape):
        return {'__proxy__' + b: as2d(off.tent_proxy(ctx, q), shape)
                for b, (q, _, _) in self.tent.items()}

    def add(self, s):
        beta = self.beta[s.ich]
        for base, members in self.groups:
            idx = [k for k, _, _ in members]
            other = [j for j in range(len(beta)) if j not in idx]
            x = s.extra['__proxy__' + base] if base in self.tent else s.P[idx[0]]
            target = s.d - beta[other] @ s.P[other]
            w = self.spec.get('bin_width')
            w = w.get(base) if isinstance(w, dict) else w
            self.acc.setdefault((base, s.ich), BinnedX(w, 1)).add(x, [target])

    def plot(self, outname, instrument):
        plt = _plt()
        min_count = int(opt(self.spec, 'min_count', 20))
        chs = self.reader.channels
        for base, members in self.groups:
            idx = [k for k, _, _ in members]
            orders = [o for _, _, o in members]
            chans = [ich for ich in range(len(chs)) if (base, ich) in self.acc]
            if not chans:
                continue
            ncol = min(4, len(chans))
            nrow = int(np.ceil(len(chans)/ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(4.4*ncol, 3.6*nrow), squeeze=False)
            for ax in axes.flat[len(chans):]:
                ax.set_visible(False)
            tent = self.tent.get(base)
            for ax, ich in zip(axes.flat, chans):
                st = self.acc[(base, ich)]
                beta = self.beta[ich]
                centre, S = st.arrays()
                n = S[0]
                with np.errstate(invalid='ignore', divide='ignore'):
                    target = S[1]/n
                count_axis(ax, centre, n, st.w)
                ok = n >= min_count
                ax.plot(centre[ok], target[ok], 'o', ms=3, color='C1',
                        label=f'binned mean O−B − other predictors (n ≥ {min_count})')
                if tent is None:
                    p = np.linspace(st.lo, st.hi, 400)
                    curve = lambda b: sum(b[k]*p**o for k, o in zip(idx, orders))  # noqa: E731
                    lab = 'Σ β·p^k'
                else:
                    _, nt, mx = tent
                    xmax = float(off.tent_max(mx, [chs[ich]])[0, 0])
                    p = np.linspace(min(st.lo, 0.0), max(st.hi, xmax), 600)
                    curve = lambda b: sum(b[k]*off.tent_basis(p, o, nt, xmax)   # noqa: E731
                                          for k, o in zip(idx, orders))
                    lab = 'Σ β_j T_j(p)'
                    nodes = xmax*np.arange(1, nt + 1)/nt
                    for c in nodes:
                        ax.axvline(c, color='0.6', lw=0.4, ls=':')
                    ax.plot(nodes, [beta[k] for k in idx], 's', ms=4, color='C0', mfc='none',
                            label='nodes (c_j, β_j)')
                ax.plot(p, curve(beta), '-', color='C0', lw=1.8, label=f'{lab} (satbias)')
                if self.beta0 is not None:
                    ax.plot(p, curve(np.asarray(self.beta0[ich])), '--', color='C0', lw=1.2,
                            alpha=0.6, label=f'{lab} (beta0)')
                ax.axhline(0, color='k', lw=0.5)
                ax.set_xlim(p[0], p[-1])
                ax.set_title(f"ch{chs[ich]}  N={int(n.sum()):,}", fontsize=9)
                ax.set_xlabel(base if tent is None else
                              f"{off._ca_name(tent[0])}  (cloud effect [K])", fontsize=8)
                ax.set_ylabel('correction [K]', fontsize=8)
                ax.tick_params(labelsize=7)
            axes.flat[0].legend(fontsize=6.5, loc='best')
            if tent is not None:
                fig.suptitle(f"{instrument}: correction of {base} ({len(orders)} tents, max per "
                             f"channel {tent[2]}) = Σ β_j T_j(p) vs cloud effect p; grey: "
                             f"histogram of p\nobservations {self.sel_txt}", fontsize=10)
            else:
                fig.suptitle(f"{instrument}: correction of {base} (orders {orders}) = "
                             + " + ".join(f"β{o}·p" + (f"^{o}" if o != 1 else "") for o in orders)
                             + f" vs p; grey: histogram of p\nobservations {self.sel_txt}", fontsize=10)
            fig.tight_layout()
            fname = outname.replace('{group}', base)
            fig.savefig(fname, dpi=130)
            plt.close(fig)
            print("Saved cloud correction curve to", fname)


# =========================================================
# density: (cloud amount, O-B) before / after BC
# =========================================================
def _smooth(H, passes=1):
    '''3x3 box average repeated `passes` times (for the contours)'''
    A = np.asarray(H, dtype=float)
    for _ in range(int(passes)):
        Q = np.pad(A, 1, mode='edge')
        A = sum(Q[i:i + A.shape[0], j:j + A.shape[1]] for i in range(3) for j in range(3))/9.0
    return A


class Density():
    def __init__(self, spec, reader):
        self.spec, self.reader = spec, reader
        self.x = check_ca(dict(spec['x']) if spec.get('x') is not None else ca_default(reader),
                          'density.x')
        self.x.setdefault('cloud', 'both')
        self.bw = float(opt(spec, 'bin_width', 1.0))
        self.min_count = int(opt(spec, 'min_count', 20))
        self.after = bool(opt(spec, 'after_bc', True))
        self.ch = {}
        for ich, ch in enumerate(reader.channels):
            xr = lo_hi(per_ch(opt(spec, 'x_range', [0.0, 60.0]), ch), 'density.x_range')
            if xr is None:
                continue
            om = opt(spec, 'omb_range', 'x')
            yr = None if om in (None, 'x') else lo_hi(per_ch(om, ch), 'density.omb_range')
            yr = yr or (-xr[1], xr[1])
            xe = np.arange(xr[0], xr[1] + 0.5*self.bw, self.bw)
            ye = np.arange(yr[0], yr[1] + 0.5*self.bw, self.bw)
            nx, ny = len(xe) - 1, len(ye) - 1
            self.ch[ich] = dict(xe=xe, ye=ye, H=np.zeros((nx, ny)), Ha=np.zeros((nx, ny)),
                                n=np.zeros(nx), sd=np.zeros(nx), sc=np.zeros(nx), nmiss=0)
        print(f"density: O-B vs {ca_label(self.x)}, {self.bw:g} K bins")

    def extras(self, ctx, shape):
        return {'__density_x__': as2d(off.predictor_ca(ctx, **self.x), shape)}

    def add(self, s):
        st = self.ch.get(s.ich)
        if st is None:
            return
        x = s.extra['__density_x__']
        ok = np.isfinite(x)
        st['nmiss'] += int((~ok).sum())
        x, d, r, c = x[ok], s.d[ok], s.r[ok], s.corr[ok]
        st['H'] += np.histogram2d(x, d, bins=[st['xe'], st['ye']])[0]
        st['Ha'] += np.histogram2d(x, r, bins=[st['xe'], st['ye']])[0]
        xe = st['xe']
        k = np.floor((x - xe[0])/self.bw).astype(np.int64)
        inb = (k >= 0) & (k < len(xe) - 1)
        k, nx = k[inb], len(xe) - 1
        st['n'] += np.bincount(k, minlength=nx)
        st['sd'] += np.bincount(k, weights=d[inb], minlength=nx)
        st['sc'] += np.bincount(k, weights=c[inb], minlength=nx)

    def plot(self, outname, instrument, nfiles, stats):
        plt = _plt()
        import matplotlib.patheffects as pe
        from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
        chans = [ich for ich, st in self.ch.items() if st['H'].sum() > 0]
        if not chans:
            print("Note: no observations in the density bins: density plot skipped")
            return
        rows = ['before'] + (['after'] if self.after else [])
        cmap = LinearSegmentedColormap.from_list('okamoto', OKAMOTO_COLORS)
        vmax = max(max(self.ch[i]['H'].max(), self.ch[i]['Ha'].max()) for i in chans)
        lhi = max(np.ceil(np.log10(max(vmax, 10.0))), 1.0)
        levels = np.arange(0.0, lhi + 0.125, 0.25)
        norm = BoundaryNorm(levels, ncolors=cmap.N, clip=True)
        clev = [float(v) for v in range(1, int(lhi))]
        xq = off._ca_name(dict(self.x))
        halo = [pe.Stroke(linewidth=3.2, foreground='w'), pe.Normal()]
        ncol = len(chans)
        fig, axes = plt.subplots(len(rows), ncol, figsize=(3.6*ncol + 0.8, 3.1*len(rows) + 1.2),
                                 squeeze=False, constrained_layout=True)
        mesh = None
        for ir, row in enumerate(rows):
            for ic, ich in enumerate(chans):
                ax, st = axes[ir][ic], self.ch[ich]
                H = st['H'] if row == 'before' else st['Ha']
                with np.errstate(divide='ignore'):
                    L = np.where(H > 0, np.log10(np.where(H > 0, H, 1.0)), np.nan)
                xe, ye = st['xe'], st['ye']
                mesh = ax.pcolormesh(xe, ye, L.T, cmap=cmap, norm=norm, rasterized=True)
                if clev:
                    Hs = _smooth(H, 1)
                    Ls = np.where(Hs > 0, np.log10(np.where(Hs > 0, Hs, 1.0)), -1.0)
                    cs = ax.contour(0.5*(xe[:-1] + xe[1:]), 0.5*(ye[:-1] + ye[1:]), Ls.T,
                                    levels=clev, colors='k', linewidths=0.6, zorder=3.5)
                    if cs.levels.size:
                        ax.clabel(cs, fmt=lambda v: f"{v:g}", fontsize=6, inline=True)
                ax.axhline(0.0, ls=(0, (4, 3)), color='0.35', lw=0.7, zorder=3)
                xc = 0.5*(xe[:-1] + xe[1:])
                ok = st['n'] >= self.min_count
                with np.errstate(invalid='ignore', divide='ignore'):
                    mb = np.where(ok, st['sd']/st['n'], np.nan)
                    corr = np.where(ok, st['sc']/st['n'], np.nan)
                n, sd, sdd, sr, srr = stats[ich]
                if row == 'before':
                    ax.plot(xc, mb, color='k', lw=1.6, zorder=4, path_effects=halo,
                            label='conditional mean O−B')
                    ax.plot(xc, corr, color='tab:red', lw=1.4, ls=(0, (5, 2)), zorder=4,
                            path_effects=halo, label='mean correction Σβp')
                    s, ss = sd, sdd
                else:
                    ax.plot(xc, mb - corr, color='k', lw=1.6, zorder=4, path_effects=halo,
                            label='conditional mean O−B after BC')
                    s, ss = sr, srr
                m = s/n if n else np.nan
                sdv = np.sqrt(max(ss/n - m*m, 0.0)) if n else np.nan
                txt = (f"N={int(n):,} (in plot {int(H.sum()):,})\nO−B mean={m:.2f}\n"
                       f"O−B SD={sdv:.2f}")
                if st['nmiss']:
                    txt += f"\n(no {xq}: {st['nmiss']:,})"
                ax.text(0.97, 0.03, txt, transform=ax.transAxes, va='bottom', ha='right',
                        fontsize=7, zorder=5,
                        bbox=dict(boxstyle='round', fc='white', ec='0.7', alpha=0.85))
                ax.set_xlim(xe[0], xe[-1])
                ax.set_ylim(ye[0], ye[-1])
                ax.set_title(f"ch{self.reader.channels[ich]}  O−B {row} BC", loc='left',
                             fontsize=10)
                ax.set_xlabel(f"{xq} [K]" if ir == len(rows) - 1 else '')
                ax.set_ylabel('O−B [K]' if ic == 0 else '')
                if ic == 0:
                    ax.legend(fontsize=6.5, loc='upper left', framealpha=0.85)
        cb = fig.colorbar(mesh, ax=axes, shrink=0.85, pad=0.01)
        cb.set_label(f"log10 number per {self.bw:g} K × {self.bw:g} K bin")
        fig.suptitle(f"{instrument}: O−B vs {ca_label(self.x)} (O, B without BC), observations "
                     f"{self.sel_txt} (unweighted counts), {nfiles} files", fontsize=10)
        fig.savefig(outname, dpi=130)
        plt.close(fig)
        print("Saved density plot to", outname)


# =========================================================
# omb_pdf, omb_pdf_normalized: PDF of O-B, (O-B) / err before / after BC
# =========================================================
class OmbPdf():
    def __init__(self, spec, reader, key='omb_pdf'):
        self.spec, self.reader, self.key = spec, reader, key
        self.norm = key == 'omb_pdf_normalized' or bool(opt(spec, 'normalized', False))
        self.bw = float(opt(spec, 'bin_width', 0.1 if self.norm else 0.5))
        self.ch = {}
        for ich, ch in enumerate(reader.channels):
            r = lo_hi(per_ch(spec.get('range') or ([-8.0, 8.0] if self.norm else [-40.0, 40.0]),
                             ch), f'{key}.range')
            if r is None:
                continue
            e = np.arange(r[0], r[1] + 0.5*self.bw, self.bw)
            self.ch[ich] = {k: dict(edges=e, cnt=np.zeros(len(e) - 1), under=0, over=0, n=0,
                                    s=0.0, ss=0.0) for k in ('before', 'after')}
        print(f"{key}: " + ("(O-B) / obs error of the fit" if self.norm else "O-B") +
              f", {self.bw:g} bins")

    def add(self, s):
        if s.ich not in self.ch:
            return
        for key, v in (('before', s.d), ('after', s.r)):
            a = self.ch[s.ich][key]
            v = v/s.err if self.norm else v
            e = a['edges']
            a['cnt'] += np.histogram(v, bins=e)[0]
            a['under'] += int((v < e[0]).sum())
            a['over'] += int((v > e[-1]).sum())
            a['n'] += v.size
            a['s'] += v.sum()
            a['ss'] += v @ v

    def plot(self, outname, instrument, nfiles):
        plt = _plt()
        chans = [ich for ich in self.ch if self.ch[ich]['before']['n'] > 0]
        if not chans:
            print(f"Note: no observations for {self.key}: skipped")
            return
        log_y = bool(opt(self.spec, 'log_y', True))
        clip = bool(opt(self.spec, 'clip_to_edges', False))
        ncol = int(opt(self.spec, 'ncols', min(4, len(chans))))
        nrow = int(np.ceil(len(chans)/ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.6*ncol, 3.9*nrow), squeeze=False)
        for ax in axes.flat[len(chans):]:
            ax.set_visible(False)
        for ax, ich in zip(axes.flat, chans):
            lines = []
            for key, col in (('before', C_BEFORE), ('after', C_AFTER)):
                a = self.ch[ich][key]
                e = a['edges']
                cnt = a['cnt'].copy()
                if clip:
                    cnt[0] += a['under']
                    cnt[-1] += a['over']
                y = cnt/(a['n']*np.diff(e))                # PDF over all samples
                ax.plot(0.5*(e[:-1] + e[1:]), y, color=col, lw=1.5, label=f"{key} BC")
                lines.append(stats_text(a['n'], a['s'], a['ss'], f"{key}: "))
            ymin = min(y[y > 0].min() for y in [a['cnt']/(a['n']*np.diff(a['edges']))
                                                  for a in self.ch[ich].values()] if (y > 0).any())
            if self.norm:
                xg = np.linspace(e[0], e[-1], 400)
                ax.plot(xg, np.exp(-0.5*xg**2)/np.sqrt(2*np.pi), 'k--', lw=1.0, label='N(0,1)')
            if log_y:                                # the data, not the N(0,1) tails
                ax.set_ylim(bottom=ymin/3.0)
            ax.axvline(0.0, color='gray', lw=0.8)
            ax.set_xlim(e[0], e[-1])
            if log_y:
                ax.set_yscale('log')
            ax.set_title(f"ch{self.reader.channels[ich]}", loc='left', fontsize=10)
            ax.set_xlabel('(O−B) / σ' if self.norm else 'O−B [K]')
            ax.set_ylabel('PDF')
            ax.text(0.5, 0.03, "\n".join(lines), transform=ax.transAxes, va='bottom',
                    ha='center', fontsize=6.5, zorder=5,
                    bbox=dict(boxstyle='round', fc='white', ec='0.7', alpha=0.85))
            ax.legend(loc='upper right', fontsize=7.5)
            ax.grid(alpha=0.3)
        out = sum(self.ch[i][k]['under'] + self.ch[i][k]['over'] for i in chans
                  for k in ('before', 'after'))
        fig.suptitle(f"{instrument}: PDF of " + ("(O−B) / obs error of the fit" if self.norm
                                                   else "O−B") +
                     f" before / after BC, observations {self.sel_txt}, {nfiles} files"
                     + ("" if not out else
                        f"\nstats over all; {out:,} values outside the range "
                        + ("piled into the edge bins" if clip else "not drawn")), fontsize=10)
        fig.tight_layout()
        fig.savefig(outname, dpi=130)
        plt.close(fig)
        print("Saved O-B PDF to", outname)


# =========================================================
# boxplot: O, B before / after BC, O-B before / after BC
# =========================================================
class Boxplot():
    KEYS = ('O', 'B', 'Ba', 'd', 'da')

    def __init__(self, spec, reader):
        self.spec, self.reader = spec, reader
        self.bw = float(opt(spec, 'bin_width', 0.05))
        if not self.bw > 0:
            raise ValueError("boxplot.bin_width must be > 0")
        bt = lo_hi(spec.get('bt_hist_range') or [100.0, 350.0], 'boxplot.bt_hist_range')
        om = lo_hi(spec.get('omb_hist_range') or [-150.0, 150.0], 'boxplot.omb_hist_range')
        self.lims = dict(O=bt, B=bt, Ba=bt, d=om, da=om)
        self.ch = {ich: {k: dict(h=np.zeros(int(np.ceil((self.lims[k][1] - self.lims[k][0])/self.bw))),
                                 n=0, s=0.0, ss=0.0, lo=np.inf, hi=-np.inf, out=0)
                         for k in self.KEYS} for ich in range(len(reader.channels))}
        print(f"boxplot: O, B and O-B before / after BC (quartiles from {self.bw:g} K bins)")

    def add(self, s):
        for key, x in (('O', s.o), ('B', s.o - s.d), ('Ba', s.o - s.r), ('d', s.d), ('da', s.r)):
            st = self.ch[s.ich][key]
            if x.size == 0:
                continue
            lo = self.lims[key][0]
            nb = st['h'].size
            k = np.floor((x - lo)/self.bw).astype(np.int64)
            st['out'] += int(((k < 0) | (k >= nb)).sum())
            st['h'] += np.bincount(np.clip(k, 0, nb - 1), minlength=nb)   # outside: end bins
            st['n'] += x.size
            st['s'] += x.sum()
            st['ss'] += x @ x
            st['lo'], st['hi'] = min(st['lo'], x.min()), max(st['hi'], x.max())

    def stats(self, ich, key, whis=1.5):
        '''matplotlib bxp stats from the histogram: quartiles interpolated in the bin (well
           within a bin), whiskers at the last non-empty bin inside whis * IQR (two bins)'''
        st = self.ch[ich][key]
        n = st['n']
        if n == 0:
            return None
        h, bw = st['h'], self.bw
        lo0 = self.lims[key][0]
        c = np.cumsum(h)

        def quant(q):
            t = q*n
            i = min(int(np.searchsorted(c, t)), h.size - 1)
            prev = c[i - 1] if i > 0 else 0.0
            v = lo0 + bw*((i + (t - prev)/h[i]) if h[i] > 0 else i)
            return float(np.clip(v, st['lo'], st['hi']))
        q1, med, q3 = quant(0.25), quant(0.5), quant(0.75)
        iqr = q3 - q1
        lo_lim, hi_lim = q1 - whis*iqr, q3 + whis*iqr
        left = lo0 + bw*np.arange(h.size)
        nz = h > 0
        a = nz & (left + bw > lo_lim)
        b = nz & (left < hi_lim)
        whislo = max(left[np.argmax(a)], lo_lim, st['lo']) if a.any() else q1
        whishi = min(left[h.size - 1 - np.argmax(b[::-1])] + bw, hi_lim, st['hi']) if b.any() else q3
        whislo, whishi = min(whislo, q1), max(whishi, q3)
        m = st['s']/n
        fl = [v for v in (st['lo'], st['hi']) if v < whislo or v > whishi]
        return dict(q1=q1, med=med, q3=q3, whislo=whislo, whishi=whishi, mean=m,
                    sd=float(np.sqrt(max(st['ss']/n - m*m, 0.0))), n=int(n), out=st['out'],
                    fliers=np.array(fl))

    def plot(self, outname, instrument, nfiles):
        plt = _plt()
        spec = self.spec
        whis = float(opt(spec, 'whis', 1.5))
        minmax = bool(opt(spec, 'show_minmax', False))
        chs = self.reader.channels
        chans = [ich for ich in range(len(chs)) if self.ch[ich]['O']['n'] > 0]
        if spec.get('channels') is not None:
            want = [int(c) for c in spec['channels']]
            chans = [ich for ich in chans if chs[ich] in want]
        if not chans:
            print("Note: no observations for the boxplot: skipped")
            return
        rows = [(('O', 'O', '0.6'), ('B', 'B before BC', C_BEFORE), ('Ba', 'B after BC', C_AFTER)),
                (('d', 'O−B before BC', C_BEFORE), ('da', 'O−B after BC', C_AFTER))]
        ncol = len(chans)
        fig, axes = plt.subplots(2, ncol, figsize=spec.get('figsize') or (max(3.0*ncol + 0.6, 9.0), 8.2),
                                 squeeze=False, constrained_layout=True)
        for ic, ich in enumerate(chans):
            ch = chs[ich]
            for ir, row in enumerate(rows):
                ax = axes[ir][ic]
                stats, cols = [], []
                for key, label, col in row:
                    s = self.stats(ich, key, whis)
                    if s is None:
                        continue
                    s['label'] = f"{label}\nmean {s['mean']:.2f}\nSD {s['sd']:.2f}"
                    stats.append(s)
                    cols.append(col)
                bp = ax.bxp(stats, widths=0.6, showmeans=True, showfliers=minmax, patch_artist=True,
                            medianprops=dict(color='k', lw=2.0),
                            meanprops=dict(marker='x', markeredgecolor='k', markersize=7),
                            flierprops=dict(marker='.', markersize=4, markeredgecolor='0.35',
                                            markerfacecolor='0.35'))
                for patch, c in zip(bp['boxes'], cols):
                    patch.set_facecolor(c)
                    patch.set_alpha(0.55)
                    patch.set_edgecolor('k')
                ax.tick_params(axis='x', labelsize=7.5)
                ax.grid(axis='y', alpha=0.3)
                if ir == 1:
                    ax.axhline(0.0, color='gray', lw=0.8, zorder=0)
                lim = lo_hi(per_ch(spec.get('bt_ylim' if ir == 0 else 'omb_ylim'), ch), 'boxplot ylim')
                if lim:
                    ax.set_ylim(*lim)
                out = sum(s['out'] for s in stats)
                ax.set_title(f"ch{ch}  {'O / B' if ir == 0 else 'O−B'}  (N={stats[0]['n']:,})"
                             + (f"\n{out:,} values beyond the histogram range" if out else ''),
                             loc='left', fontsize=9.5)
                if ic == 0:
                    ax.set_ylabel('BT [K]' if ir == 0 else 'O−B [K]')
        fig.suptitle(f"{instrument}: O, B and O−B before / after BC, observations "
                     f"{self.sel_txt}, {nfiles} files\nbox: Q1–Q3, whiskers: {whis:g}×IQR, line: "
                     f"median, ×: mean" + (", dots: min / max beyond the whiskers" if minmax else "")
                     + f" (quantiles from {self.bw:g} K bins)", fontsize=10)
        fig.savefig(outname, dpi=130)
        plt.close(fig)
        print("Saved boxplot to", outname)


# =========================================================
# omb_vs_x: binned mean O-B before / after BC vs any variable
# =========================================================
class OmbVsX():
    def __init__(self, spec, reader):
        self.spec, self.reader = spec, reader
        self.vars = []
        for i, v in enumerate(spec.get('variables') or []):
            v = dict(v)
            kinds = [k for k in ('var', 'predictor', 'ca', 'compute') if k in v]
            if len(kinds) != 1:
                raise ValueError(f"omb_vs_x.variables[{i}]: exactly one of var, predictor, ca, compute")
            kind = kinds[0]
            if kind == 'compute':                    # a computed predictor of the offline tool,
                ck = str(v['compute']).lower()       # computed here (need not be in the fit)
                if ck not in off.COMPUTED_PREDICTORS or ck == 'tent':
                    raise ValueError(f"omb_vs_x.variables[{i}]: compute {ck}: one of "
                                     f"{sorted(k for k in off.COMPUTED_PREDICTORS if k != 'tent')}")
                v['params'] = {k: x for k, x in v.items()
                               if k not in ('compute', 'name', 'bin_width', 'range', 'omb_ylim')}
                v['compute'] = ck
                for k in list(v['params']):
                    del v[k]
                if ck == 'ca':
                    v['params'] = check_ca(dict(v['params'] or ca_default(reader)),
                                           f"omb_vs_x.variables[{i}]")
            if kind == 'predictor' and v['predictor'] not in reader.predictorNames:
                raise ValueError(f"omb_vs_x.variables[{i}]: predictor {v['predictor']} not in "
                                 f"{reader.predictorNames}")
            if kind == 'ca':
                v['ca'] = check_ca(dict(v['ca'] or ca_default(reader)), f"omb_vs_x.variables[{i}].ca")
                v['ca'].setdefault('cloud', 'both')
            name = v.get('name') or (str(v['var']).split('/')[-1] if kind == 'var' else
                                     v['predictor'] if kind == 'predictor' else
                                     off.COMPUTED_PREDICTORS[v['compute']][1](v['params'])
                                     if kind == 'compute' else off._ca_name(v['ca']))
            v.update(kind=kind, name=name, key=f"__x_{i}__",
                     range=lo_hi(v.get('range'), f"omb_vs_x.variables[{i}].range"))
            self.vars.append(v)
        self.acc = {}                                # (i, ich) -> BinnedX of (d, d^2, r, r^2)
        self.nout = {}
        print("omb_vs_x: " + ", ".join(f"{v['name']} ({v['kind']})" for v in self.vars))

    def extras(self, ctx, shape):
        out = {}
        for v in self.vars:
            if v['kind'] == 'var':
                x = as2d(ctx.read2d(v['var']), shape).astype(np.float64)
                out[v['key']] = np.where(np.abs(x) < off.FILL_ABS_MAX, x, np.nan)
            elif v['kind'] == 'ca':
                out[v['key']] = as2d(off.predictor_ca(ctx, **v['ca']), shape)
            elif v['kind'] == 'compute':
                x = off.COMPUTED_PREDICTORS[v['compute']][0](ctx, **v['params'])
                out[v['key']] = as2d(np.asarray(x, np.float64), shape)
        return out

    def add(self, s):
        for i, v in enumerate(self.vars):
            x = (s.P[self.reader.predictorNames.index(v['predictor'])] if v['kind'] == 'predictor'
                 else s.extra[v['key']])
            ok = np.isfinite(x)
            if v['range'] is not None:
                ok &= (x >= v['range'][0]) & (x <= v['range'][1])
            self.nout[(i, s.ich)] = self.nout.get((i, s.ich), 0) + int((~ok).sum())
            w = per_ch(v.get('bin_width'), self.reader.channels[s.ich])
            d, r = s.d[ok], s.r[ok]
            self.acc.setdefault((i, s.ich), BinnedX(w, 4)).add(x[ok], [d, d*d, r, r*r])

    def plot(self, outname, instrument, nfiles):
        plt = _plt()
        min_count = int(opt(self.spec, 'min_count', 20))
        show_sd = bool(opt(self.spec, 'show_sd', False))
        chs = self.reader.channels
        for i, v in enumerate(self.vars):
            chans = [ich for ich in range(len(chs)) if (i, ich) in self.acc]
            if not chans:
                continue
            ncol = min(4, len(chans))
            nrow = int(np.ceil(len(chans)/ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(4.4*ncol, 3.6*nrow), squeeze=False)
            for ax in axes.flat[len(chans):]:
                ax.set_visible(False)
            for ax, ich in zip(axes.flat, chans):
                st = self.acc[(i, ich)]
                xc, S = st.arrays()
                n = S[0]
                count_axis(ax, xc, n, st.w)
                ok = n >= min_count
                tot = []
                for j, (lab, col) in enumerate((('before BC', C_BEFORE), ('after BC', C_AFTER))):
                    s, ss = S[1 + 2*j], S[2 + 2*j]
                    with np.errstate(invalid='ignore', divide='ignore'):
                        m = s/n
                        sd = np.sqrt(np.maximum(ss/n - m*m, 0.0))
                    ax.plot(xc[ok], m[ok], 'o-', ms=2.5, lw=1.3, color=col, label=f'mean O−B {lab}')
                    if show_sd:
                        ax.fill_between(xc[ok], (m - sd)[ok], (m + sd)[ok], color=col, alpha=0.12,
                                        lw=0)
                    tot.append(stats_text(n.sum(), s.sum(), ss.sum(), f"{lab}: "))
                ax.axhline(0, color='k', lw=0.5)
                ax.set_title(f"ch{chs[ich]}  N={int(n.sum()):,}" +
                             (f"  (not used: {self.nout[(i, ich)]:,})" if self.nout.get((i, ich)) else ''),
                             fontsize=9)
                ax.set_xlabel(v['name'] + (' [K]' if 'ca' in (v['kind'], v.get('compute')) else ''),
                              fontsize=8)
                ax.set_ylabel('O−B [K]', fontsize=8)
                ax.tick_params(labelsize=7)
                lim = lo_hi(per_ch(v.get('omb_ylim'), chs[ich]), 'omb_vs_x omb_ylim')
                if lim:
                    ax.set_ylim(*lim)
                ax.text(0.5, 0.03, "\n".join(tot), transform=ax.transAxes, va='bottom', ha='center',
                        fontsize=6, zorder=5, bbox=dict(boxstyle='round', fc='white', ec='0.7',
                                                        alpha=0.85))
            axes.flat[0].legend(fontsize=7, loc='upper left')
            src = {'var': f"obsout {v.get('var')}", 'predictor': f"predictor {v.get('predictor')}",
                   'ca': ca_label(v.get('ca') or {}),
                   'compute': off.computed_text(v.get('compute'), v.get('params') or {}).replace(
                       ' [computed]', '') + ' (computed)'}[v['kind']]
            fig.suptitle(f"{instrument}: mean O−B before / after BC vs {v['name']} ({src}), bins "
                         f"of {st.w:.3g}, n ≥ {min_count}; observations {self.sel_txt}, "
                         f"{nfiles} files; grey: histogram", fontsize=10)
            fig.tight_layout()
            fname = outname.replace('{name}', v['name'])
            fig.savefig(fname, dpi=130)
            plt.close(fig)
            print(f"Saved O-B vs {v['name']} to", fname)


# =========================================================
# spatial: maps of BT, O-B and the correction terms for selected cycles
# =========================================================
def load_cartopy(want):
    '''(ccrs, cfeature) or None; want: auto | true | false'''
    want = str(want).lower()
    if want in ('false', 'no', '0'):
        return None
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        return ccrs, cfeature
    except ImportError as e:
        if want in ('true', 'yes', '1'):
            raise ImportError(f"spatial.plot.cartopy: true but cartopy cannot be imported ({e})")
        print("Note: cartopy not available, maps without coastlines")
        return None


def map_auto_range(arrays, pct, symmetric):
    a = np.concatenate([np.asarray(x)[np.isfinite(x)] for x in arrays] or [np.zeros(0)])
    if a.size == 0:
        return (-1.0, 1.0) if symmetric else (0.0, 1.0)
    if symmetric:
        v = float(np.percentile(np.abs(a), pct)) or float(np.abs(a).max()) or 1.0
        return -v, v
    lo, hi = np.percentile(a, [100 - pct, pct])
    return (float(lo), float(hi)) if hi > lo else (float(lo) - 1, float(hi) + 1)


def map_color_range(pcfg, key, ch, arrays, symmetric):
    '''key: yaml key under plot, or ("pred_range", predictor name) for a predictor value'''
    if isinstance(key, tuple):
        spec = (pcfg.get(key[0]) or {}).get(key[1]) if isinstance(pcfg.get(key[0]), dict) else None
        v = per_ch(spec, ch)
    else:
        v = per_ch(pcfg.get(key), ch)
    if v is None:
        return map_auto_range(arrays, float(opt(pcfg, 'auto_pct', 99)), symmetric)
    if symmetric and np.isscalar(v):
        return -float(v), float(v)
    return float(v[0]), float(v[1])


def map_groups(names):
    '''[(base, [(index, name, order)])] in order of first appearance: <name>_order_<N> powers and
       <base>_tent_<j> tents form one group each, sorted by order'''
    import re
    groups = {}
    for k, n in enumerate(names):
        mt = re.fullmatch(r"(.+_tent)_(\d+)", n)
        m = re.fullmatch(r"(.+)_order_(\d+)", n)
        base, order = ((mt.group(1), int(mt.group(2))) if mt else
                       (m.group(1), int(m.group(2))) if m else (n, 1))
        groups.setdefault(base, []).append((k, n, order))
    return [(b, sorted(v, key=lambda t: t[2])) for b, v in groups.items()]


def map_stats(x):
    x = x[np.isfinite(x)]
    if x.size == 0:
        return "N=0"
    return f"N={x.size:,}  mean={x.mean():.2f}  std={x.std():.2f}"


def map_extent(pcfg, chans_data):
    lonr, latr = pcfg.get('lon_range'), pcfg.get('lat_range')
    if lonr and latr:
        return [float(lonr[0]), float(lonr[1]), float(latr[0]), float(latr[1])]
    lon = np.concatenate([d['lon'] for d in chans_data.values()] or [np.zeros(1)])
    lat = np.concatenate([d['lat'] for d in chans_data.values()] or [np.zeros(1)])
    e = [lon.min(), lon.max(), lat.min(), lat.max()] if lon.size else [0, 1, 0, 1]
    lonr = lonr or [e[0] - 0.5, e[1] + 0.5]
    latr = latr or [e[2] - 0.5, e[3] + 0.5]
    return [float(lonr[0]), float(lonr[1]), float(latr[0]), float(latr[1])]


def map_draw(plt, ax, d, values, vr, cmap, title, pcfg, carto, extent, unit='K'):
    if carto:
        ccrs, cfeature = carto
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax.add_feature(cfeature.BORDERS, linewidth=0.3)
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.3,
                          linestyle='--', alpha=0.5)
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {'size': 7}
        kw = {'transform': ccrs.PlateCarree()}
    else:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect('equal')
        ax.tick_params(labelsize=7)
        kw = {}
    ok = np.isfinite(values)
    sc = ax.scatter(d['lon'][ok], d['lat'][ok], c=values[ok], s=float(opt(pcfg, 'marker_size', 0.3)),
                    marker='s', linewidths=0, cmap=cmap, vmin=vr[0], vmax=vr[1], **kw)
    ax.set_title(f"{title}\n{map_stats(values)}", fontsize=8.5)
    cb = plt.colorbar(sc, ax=ax, orientation='horizontal', fraction=0.05, pad=0.04, extend='both')
    cb.ax.tick_params(labelsize=7)
    cb.set_label(unit, fontsize=7)


def map_figure(plt, data, channels, columns, title, pcfg, carto):
    '''columns: {ch: [(label, func(d) -> values, colour group)]}; a colour group shares one
       range per channel: (group name, symmetric, yaml key, cmap[, unit])'''
    ncols = max(len(cols) for cols in columns.values())
    pw, ph = opt(pcfg, 'panel_size', [4.2, 3.6])
    kw = {'projection': carto[0].PlateCarree()} if carto else {}
    fig, axes = plt.subplots(len(channels), ncols, figsize=(pw*ncols, ph*len(channels) + 0.8),
                             squeeze=False, layout='constrained', subplot_kw=kw)
    extent = map_extent(pcfg, data)
    for ir, ch in enumerate(channels):
        d, cols = data[ch], columns[ch]
        ranges = {}
        for label, fn, grp in cols:
            ranges.setdefault(grp, []).append(fn(d))
        for grp, arrs in list(ranges.items()):
            ranges[grp] = map_color_range(pcfg, grp[2], ch, arrs, grp[1])
        for ic in range(ncols):
            ax = axes[ir][ic]
            if ic >= len(cols):
                ax.set_visible(False)
                continue
            label, fn, grp = cols[ic]
            map_draw(plt, ax, d, fn(d), ranges[grp], grp[3], f"Band{ch}  {label}", pcfg, carto,
                     extent, unit=grp[4] if len(grp) > 4 else 'K')
    fig.suptitle(title, fontsize=11)
    return fig


class Spatial():
    '''maps of selected cycles, one folder per cycle: <output_dir>/spatial/<cycle>/
         BT    model BT before BC | after BC | observed BT
         OmB   O-B before BC | after BC | |O-B after| - |O-B before|
         term-<group>  O-B before BC | predictor value | beta*p (sum over powers / tents) | total
       The files are those of the fit (data: fit) or another experiment (data: {...}); the
       samples are those of the fit (data_selection: fit) or another selection'''
    FIGS = ('BT', 'OmB', 'terms')

    def __init__(self, spec, ocfg, reader, beta, fmt, satbias):
        self.spec, self.ocfg, self.fmt, self.satbias = spec, ocfg, fmt, satbias
        if spec.get('cycles') is None:
            raise KeyError("spatial.cycles is required (a list, or {start, end, interval_hours})")
        self.cycles = off.build_cycles(spec['cycles'])
        figs = spec.get('figures') or {}
        unknown = set(figs) - set(self.FIGS)
        if unknown:
            raise ValueError(f"spatial.figures: unknown {sorted(unknown)} (BT, OmB, terms)")
        self.figs = {k: bool(figs.get(k, True)) for k in self.FIGS}
        data = opt(spec, 'data', 'fit')
        cfg = dict(ocfg)
        groups = dict(ocfg['groups'])
        if data not in (None, 'fit'):
            unknown = set(data) - {'root', 'path_template', 'experiment', 'lead', 'templates',
                                   'hofx_includes_bias'}
            if unknown:
                raise ValueError(f"spatial.data: unknown keys {sorted(unknown)} (root, path_template, "
                                 "experiment, lead, templates, hofx_includes_bias)")
            cfg.update({k: v for k, v in data.items() if k != 'hofx_includes_bias'})
            if isinstance(cfg['experiment'], dict):
                cfg['experiment'] = cfg['experiment']['name']
            incl = bool(data.get('hofx_includes_bias', ocfg['hofx_includes_bias']))
            groups['bias'] = groups['bias_file'] if incl else off.NO_BIAS
        self.cfg, self.incl = cfg, groups['bias'] != off.NO_BIAS
        key, criteria, self.sel_txt = selection(spec.get('data_selection'), ocfg)
        if groups == reader.groups and key == 'fit':
            self.reader = reader
        else:
            self.reader = off.ObsoutReader(reader_file(cfg, fmt, self.cycles), groups,
                                           ocfg['predictors'], criteria, ocfg['obs_error_model'])
            self.reader.lapse_shift = reader.lapse_shift
        self.beta = beta
        self.channels = spec.get('channels')
        print(f"spatial: cycles {self.cycles}, experiment {cfg['experiment']}, samples {self.sel_txt}, "
              f"figures {[k for k, v in self.figs.items() if v]}")

    def read(self, path):
        '''{ch: dict(lat, lon, obs, raw, bc, total, terms, preds)} of the samples of one file'''
        r, g = self.reader, self.reader.groups
        with h5py.File(path, 'r') as f:
            values, err, mask = r._select(path, f)
            lat = np.asarray(f['MetaData/latitude'][:], np.float64)
            lon = np.asarray(f['MetaData/longitude'][:], np.float64)
            ctx = off.FileContext(f, r.groups, r.channels)
            proxy = {}                               # cloud effect of each tent group
            for base, _ in map_groups(r.predictorNames):
                q = self.tent_proxy_name(base) if base.endswith('_tent') else None
                if q is not None:
                    proxy[base] = as2d(off.tent_proxy(ctx, q), err.shape)
        chans = ([int(c) for c in self.channels] if self.channels is not None else
                 [ch for i, ch in enumerate(r.channels) if mask[:, i].any()])
        out = {}
        for ch in chans:
            if ch not in r.channels:
                raise KeyError(f"spatial.channels: {ch} not in {path} (has {r.channels})")
            i = r.channels.index(ch)
            m = mask[:, i]
            P = r._predictors(values, m, i)
            terms = self.beta[i][:, None]*P
            o = values[g['obs']][m, i]
            raw = values[g['hofx']][m, i] - values[g['bias']][m, i]
            total = terms.sum(axis=0)
            out[ch] = dict(lat=lat[m], lon=lon[m], obs=o, raw=raw, total=total, bc=raw + total,
                           terms=[(n, terms[k]) for k, n in enumerate(r.predictorNames)],
                           preds=[(n, P[k]) for k, n in enumerate(r.predictorNames)],
                           proxy={b: np.asarray(v)[m, i] for b, v in proxy.items()})
        return out

    def run(self, odir, instrument):
        plt = _plt()
        pcfg = self.spec.get('plot') or {}
        carto = load_cartopy(opt(pcfg, 'cartopy', 'auto'))
        fmt_out, dpi = opt(self.spec, 'format', 'png'), int(opt(self.spec, 'dpi', 150))
        bias_grp = self.reader.groups['bias_file']
        raw_txt = f"hofx − {bias_grp}" if self.incl else "hofx"
        BT = ('bt', False, 'bt_range', opt(pcfg, 'cmap_bt', 'turbo'))
        OMB = ('omb', True, 'omb_range', opt(pcfg, 'cmap_diff', 'RdBu_r'))
        TERM = ('term', True, 'term_range', opt(pcfg, 'cmap_diff', 'RdBu_r'))
        OMB3 = ('omb3', True, 'omb_range', opt(pcfg, 'cmap_diff', 'RdBu_r'))
        DABS = ('dabs', True, 'dabs_range', opt(pcfg, 'cmap_dabs', 'RdBu_r'))

        def dabs(d):
            return np.abs(d['obs'] - d['bc']) - np.abs(d['obs'] - d['raw'])

        def dabs_label(d):
            x = dabs(d)
            x = x[np.isfinite(x)]
            if x.size == 0:
                return "|O−B after| − |O−B before|"
            return (f"|O−B after|−|O−B before| ({np.mean(x < 0):.0%} smaller, "
                    f"{np.mean(x > 0):.0%} larger)")
        for cycle in self.cycles:
            path = off.obsout_path(self.cfg, self.fmt, cycle)
            if not os.path.isfile(path):
                print(f"Warning: spatial: no obsout file for {cycle}: {path}")
                continue
            data = self.read(path)
            channels = list(data)
            if not channels:
                print(f"Warning: spatial: no selected observations in {path}")
                continue
            cdir = os.path.join(odir, 'spatial', str(cycle))
            os.makedirs(cdir, exist_ok=True)
            print(f"spatial {cycle}: {path}")
            head = (f"{instrument}  {self.cfg['experiment']}  {cycle}  (lead {self.cfg.get('lead', 0)}h; "
                    f"samples: {self.sel_txt})\nbias: offline {os.path.basename(self.satbias)};  "
                    f"before BC: {raw_txt}")
            figs = {}
            if self.figs['BT']:
                figs['BT'] = map_figure(plt, data, channels, {ch: [
                    ("model BT before BC", lambda d: d['raw'], BT),
                    ("model BT after BC", lambda d: d['bc'], BT),
                    ("observed BT", lambda d: d['obs'], BT)] for ch in channels},
                    f"{head}\nmodel and observed BT", pcfg, carto)
            if self.figs['OmB']:
                figs['OmB'] = map_figure(plt, data, channels, {ch: [
                    ("O−B before BC", lambda d: d['obs'] - d['raw'], OMB),
                    ("O−B after BC", lambda d: d['obs'] - d['bc'], OMB),
                    (dabs_label(data[ch]), dabs, DABS)] for ch in channels},
                    f"{head}\nO−B before and after bias correction;  |O−B after| − |O−B before| "
                    "< 0 (blue): |O−B| smaller after BC", pcfg, carto)
            note = "β·p is added to the model BT; O−B after = O−B before − total"
            names = self.reader.predictorNames if self.figs['terms'] else []
            for base, members in map_groups(names):
                k0, name0, _ = members[0]
                ks = [k for k, _, _ in members]
                PRED = ('pred', False, ('pred_range', name0), opt(pcfg, 'cmap_pred', 'viridis'), '')
                if base.endswith('_tent'):
                    tlabel = f"Σ β·T  {base} ({len(members)} tents)"
                    ttitle = f"{len(members)} tents {base}: cloud effect p and correction Σ β_j T_j(p)"
                    PRED = ('pred', False, ('pred_range', base), opt(pcfg, 'cmap_pred', 'viridis'), '')
                    pred_fn = ((lambda d, b=base: d['proxy'][b]) if base in data[channels[0]]['proxy']
                               else (lambda d, k=k0: d['preds'][k][1]))
                    name0 = base[:-len('_tent')] + " (cloud effect of the tents)"
                elif len(members) == 1:
                    tlabel, ttitle = f"β·p  {name0}", f"predictor {name0}: value p and correction β·p"
                    pred_fn = lambda d, k=k0: d['preds'][k][1]   # noqa: E731
                else:
                    orders = " + ".join(f"β{o}·p{'' if o == 1 else '^' + str(o)}" for _, _, o in members)
                    tlabel = f"Σ β·p  {base} ({len(members)} orders)"
                    ttitle = (f"predictor {base}, orders {[o for _, _, o in members]}: value {name0} "
                              f"and correction {orders}")
                    pred_fn = lambda d, k=k0: d['preds'][k][1]   # noqa: E731
                figs[f"term-{base}"] = map_figure(plt, data, channels, {ch: [
                    ("O−B before BC", lambda d: d['obs'] - d['raw'], OMB3),
                    (f"predictor {name0}", pred_fn, PRED),
                    (tlabel, lambda d, ks=ks: sum(d['terms'][k][1] for k in ks), TERM),
                    ("total correction", lambda d: d['total'], TERM)] for ch in channels},
                    f"{head}\n{ttitle} ({note})", pcfg, carto)
            for kind, fig in figs.items():
                out = os.path.join(cdir, f"{kind}_{instrument}_{cycle}.{fmt_out}")
                fig.savefig(out, dpi=dpi)
                plt.close(fig)
                print(f"  saved {out}")

    def tent_proxy_name(self, base):
        '''CA settings of tent group base (its cloud effect, for the value panel), or None'''
        r = self.reader
        for n in r.predictorNames:
            if n.startswith(base + '_'):
                k, params = r.computed.get(r.predictorVars[n], (None, None))
                return off.tent_cloud_params(params) if k == 'tent' else None
        return None


def reader_file(cfg, fmt, cycles):
    '''the first existing obsout file of the cycles (for the predictor / channel setup)'''
    for c in cycles:
        p = off.obsout_path(cfg, fmt, c)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"spatial: no obsout file for any of the cycles {cycles}")


# =========================================================
# driver
# =========================================================
def read_tlapmean(fname, channels):
    t = np.zeros(len(channels))
    with open(fname) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3 and int(parts[1]) in channels:
                t[channels.index(int(parts[1]))] = float(parts[2])
    return t


def read_beta(fname, reader, where):
    '''(nch, npred) coefficients of the fitted predictors from a satbias h5'''
    with h5py.File(fname, 'r') as f:
        have = set(f['BiasCoefficients'].keys())
    missing = [p for p in reader.predictorNames
               if p not in have and off.LEGACY_NAMES.get(p) not in have]
    if missing:
        raise KeyError(f"{where} {fname}: no coefficients for predictors {missing}")
    sat = off.SatbiasIO(reader.predictorNames, reader.channels, off.DEFAULT_PRIOR_VARIANCE)
    sat.read(fname, 1.0)
    return [np.asarray(sat.getBeta(ich), np.float64) for ich in range(len(reader.channels))]


def load_config(fname):
    with open(fname) as f:
        cfg = yaml.safe_load(f)
    if 'offline_config' not in cfg:
        raise KeyError(f"'offline_config' (the mpas_jedi_satbias_offline yaml) is required in {fname}")
    oc = cfg['offline_config']
    if not os.path.isabs(oc):
        oc = os.path.join(os.path.dirname(os.path.abspath(fname)), oc)
    print("offline config:", oc)
    return cfg, off.load_config(oc)


PLOT_KEYS = ('cloud_correction', 'density', 'omb_pdf', 'omb_pdf_normalized', 'boxplot', 'omb_vs_x',
             'spatial')


def enabled(cfg, key):
    '''settings of plot `key` if it is drawn, else None: plots.<key> (true / false) switches it;
       left out of `plots`, a plot is drawn if its block is there'''
    sw = cfg.get('plots') or {}
    unknown = set(sw) - set(PLOT_KEYS)
    if unknown:
        raise ValueError(f"plots: unknown {sorted(unknown)} (known: {', '.join(PLOT_KEYS)})")
    spec = cfg.get(key)
    on = sw.get(key, spec is not None)
    if not on:
        return None
    return dict(spec or {})


def run_instrument(cfg, ocfg, instrument):
    print("=================================")
    print(instrument)
    fmt = dict(expname_tag=ocfg['expname_tag'], instrument=instrument, type=ocfg['obsout']['type'])
    out = ocfg['satbias_output']
    fmt['output_dir'] = out['dir'].format(**fmt)
    satbias = off._none_if_null(cfg.get('satbias'))
    satbias = (satbias.format(**fmt) if satbias else
               os.path.join(fmt['output_dir'], out.get('h5', 'satbias_{instrument}.h5').format(**fmt)))
    odir = off._none_if_null(cfg.get('output_dir'))
    odir = odir.format(**fmt) if odir else fmt['output_dir']
    os.makedirs(odir, exist_ok=True)

    fnames, _ = off.find_obsout_files(ocfg, fmt)
    if not fnames:
        print(f"Warning: no obsout files for {instrument}, skipped")
        return
    reader = off.ObsoutReader(fnames[0], ocfg['groups'], ocfg['predictors'], ocfg['criteria'],
                              ocfg['obs_error_model'])
    tl = ocfg.get('tlapmean') or {}
    if tl.get('update', False):                      # lapseRate as in the fit: file value + shift
        tin, tout = off._none_if_null(tl.get('input')), tl['output'].format(**fmt)
        if not os.path.exists(tout):
            raise FileNotFoundError(f"tlapmean.update is on but {tout} (written by the offline "
                                    "run) does not exist")
        t_in = (read_tlapmean(tin.format(**fmt), reader.channels)
                if tin and os.path.exists(tin.format(**fmt)) else np.zeros(len(reader.channels)))
        reader.lapse_shift = t_in - read_tlapmean(tout, reader.channels)
        print("lapseRate shifted by the tlapmean update of the offline run:", tout)
    print("coefficients (satbias):", satbias)
    beta = read_beta(satbias, reader, 'satbias')
    b0 = cfg.get('beta0')
    if b0 is None:                                   # default: satbias_input of the offline run
        b0 = ocfg.get('satbias_input')
        b0 = b0.format(**fmt) if b0 and os.path.exists(b0.format(**fmt)) else None
    elif b0 is False or off._none_if_null(b0) is None:
        b0 = None
    else:
        b0 = b0.format(**fmt)
    beta0 = read_beta(b0, reader, 'beta0') if b0 else None
    if b0:
        print("beta0 (dashed curves):", b0)

    plots = []                                       # (module, file name, key)
    sel0 = cfg.get('data_selection')                 # default of every plot (null: fit)
    blocks = (('cloud_correction', lambda s: CloudCorrection(s, reader, beta, beta0),
               'cloud_correction_{group}_{instrument}.png'),
              ('density', lambda s: Density(s, reader), 'omb_density_{instrument}.png'),
              ('omb_pdf', lambda s: OmbPdf(s, reader), 'omb_pdf_{instrument}.png'),
              ('omb_pdf_normalized', lambda s: OmbPdf(s, reader, 'omb_pdf_normalized'),
               'omb_pdf_normalized_{instrument}.png'),
              ('boxplot', lambda s: Boxplot(s, reader), 'omb_boxplot_{instrument}.png'),
              ('omb_vs_x', lambda s: OmbVsX(s, reader), 'omb_vs_{name}_{instrument}.png'))
    for key, make, default in blocks:
        spec = enabled(cfg, key)
        if spec is None or off._none_if_null(spec.get('file', default)) is None:
            continue
        name = spec.get('file', default).format(**dict(fmt, group='{group}', name='{name}'))
        m = make(spec)
        m.sel_key, m.criteria, m.sel_txt = selection(opt(spec, 'data_selection', sel0), ocfg)
        print(f"  {key}: observations {m.sel_txt}")
        plots.append((m, os.path.join(odir, name), key))
    sspec = enabled(cfg, 'spatial')
    if sspec is not None and sspec.get('data_selection') is None:
        sspec['data_selection'] = sel0
    spatial = Spatial(sspec, ocfg, reader, beta, fmt, satbias) if sspec is not None else None
    if not plots and spatial is None:
        print("Note: no plot enabled")
        return
    stats = None
    if plots:
        stats = one_pass(plots, reader, beta, fnames, instrument)
    if spatial is not None:
        spatial.run(odir, instrument)
    return plots, stats


def one_pass(plots, reader, beta, fnames, instrument):
    '''one reading of the files feeding every plot (a mask per data_selection), then the
       plots; returns {selection key: (nch, 5) n, sum d, sum d^2, sum r, sum r^2}'''
    g = reader.groups
    nch = len(reader.channels)
    sels = {'fit': (reader.criteria, selection(None, {'criteria': reader.criteria})[2])}
    for m, _, _ in plots:                            # fit always: stats as the offline csv
        sels.setdefault(m.sel_key, (m.criteria, m.sel_txt))
    stats = {k: np.zeros((nch, 5)) for k in sels}
    for ifile, fname in enumerate(fnames):
        t0 = time.time()
        with h5py.File(fname, 'r') as f:
            values, err, valid = reader._select(fname, f, criteria=[])
            ctx = off.FileContext(f, reader.groups, reader.channels)
            masks = {k: valid & off.criteria_mask(ctx, c) for k, (c, _) in sels.items()}
            extra = {}
            for m, _, _ in plots:
                if hasattr(m, 'extras'):
                    extra.update(m.extras(ctx, err.shape))
        for key, mask in masks.items():
            users = [m for m, _, _ in plots if m.sel_key == key]
            for ich in range(nch):
                sel = mask[:, ich]
                if not sel.any():
                    continue
                o = values[g['obs']][sel, ich]
                d = o - values[g['hofx']][sel, ich] + values[g['bias']][sel, ich]
                s = Sample(ich, o, d, reader._predictors(values, sel, ich), beta[ich], err[sel, ich],
                           {k: np.asarray(v)[sel, ich] for k, v in extra.items()})
                stats[key][ich] += (d.size, d.sum(), d @ d, s.r.sum(), s.r @ s.r)
                for m in users:
                    m.add(s)
        print(f"[{time.strftime('%H:%M:%S')}] file {ifile + 1}: {time.time() - t0:.1f} s, kept "
              + ", ".join(f"{int(mk.sum())} {'fit' if k == 'fit' else sels[k][1]}"
                          for k, mk in masks.items())
              + f" (location x channel): {fname}", flush=True)
    for key, st in stats.items():                    # fit: same as the offline csv omb_* columns
        print(f"observations {sels[key][1]}:")
        for ich, ch in enumerate(reader.channels):
            n = st[ich, 0]
            if n:
                print(f"  ch{ch}  N={int(n)}  MEAN(omb) {st[ich, 1]/n:8.4f} -> {st[ich, 3]/n:8.4f}"
                      f"  RMS(omb) {np.sqrt(st[ich, 2]/n):.4f} -> {np.sqrt(st[ich, 4]/n):.4f}")
    for m, name, key in plots:
        if key == 'density':
            m.plot(name, instrument, len(fnames), stats[m.sel_key])
        elif key == 'cloud_correction':
            m.plot(name, instrument)
        else:
            m.plot(name, instrument, len(fnames))
    return stats


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    cfg, ocfg = load_config(sys.argv[1])
    insts = cfg.get('instruments') or ocfg['instruments']
    for inst in ([insts] if isinstance(insts, str) else insts):
        run_instrument(cfg, ocfg, inst)
