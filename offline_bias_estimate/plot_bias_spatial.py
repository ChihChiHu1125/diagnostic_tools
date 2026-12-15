#!/usr/bin/env python
"""
Spatial distribution of the bias correction for selected cycles (one obsout file each).
Rows = channels; per cycle three figures:

  <prefix>_BT_<tag>_<cycle>      model BT before BC | model BT after BC | observed BT
                                 (one colour range per channel)
  <prefix>_OmB_<tag>_<cycle>     O-B before BC | O-B after BC (one colour range per channel)
                                 | |O-B after| - |O-B before| (own range; < 0: BC brought
                                 the model closer to the observation)
  (tents <base>_tent_<j>: one figure, cloud effect p | sum beta_j T_j(p) | total)
  <prefix>_term-<name>_<tag>_<cycle>   one figure per predictor <name>:
                                 O-B before BC | predictor value p | beta * p | total
                                 correction (beta * p and total share one colour range);
                                 powers of one predictor (<name>, <name>_order_2, ...) form
                                 one figure: value of the lowest order | sum of their beta*p
  all in <output.dir>/<tag>/ (tag = bias.offline.tag, or "file" for bias.source file)
  (bias.source file without bias.file_terms: <prefix>_total_<tag>_<cycle> with
   O-B before BC | total correction)

Model BT before BC = hofx - ObsBias (hofx_includes_bias) and after BC = before + bias.
bias.source:
  file    -> bias = obsout ObsBias (as applied in the run that wrote the file); the
             per-predictor terms need the coefficients of that run (bias.file_terms), else
             only the total is drawn
  offline -> bias = sum beta_k * p_k with the satbias h5 of offline_bias_estimate
             (bias.offline, same settings as in plot_omb_binned.yaml)
A term beta_k * p_k is added to the model BT, so O-B after = O-B before - total.

Samples: data_selection, same syntax as mpas_jedi_satbias_offline.yaml (default qc_pass;
[] = every valid observation). Maps use cartopy (coastlines) if it can be imported,
otherwise plain longitude / latitude axes (plot.cartopy: auto | true | false).

Usage:
  python plot_bias_spatial.py plot_bias_spatial.yaml
"""
import os
import re
import sys

import numpy as np
import yaml
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "plot_omb_binned"))
import mpas_jedi_satbias_offline as off   # data selection criteria, obsout groups
import plot_omb_binned as pob             # bias.offline: coefficients x predictors

GROUP_VAR = "brightnessTemperature"


def load_cartopy(want):
    """(ccrs, cfeature) or None; want: auto | true | false"""
    want = str(want).lower()
    if want in ("false", "no", "0"):
        return None
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        return ccrs, cfeature
    except ImportError as e:
        if want in ("true", "yes", "1"):
            raise ImportError(f"plot.cartopy: true but cartopy cannot be imported ({e})")
        print("Note: cartopy not available, maps without coastlines")
        return None


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------
def bias_mode(cfg):
    b = cfg.get("bias", {}) or {}
    source = str(b.get("source", "file")).lower()
    if source not in ("file", "offline"):
        raise ValueError(f"bias.source must be file or offline, not {source!r}")
    return source


def terms_cfg(cfg):
    """cfg whose bias.offline block holds the coefficients used for the terms, or None"""
    b = cfg.get("bias", {}) or {}
    if bias_mode(cfg) == "offline":
        return cfg
    if b.get("file_terms") and (b["file_terms"] or {}).get("satbias"):
        return dict(cfg, bias=dict(b, offline=b["file_terms"]))
    return None


def read_cycle(cfg, cycle, channels, criteria, groups):
    """{ch: dict(lat, lon, obs, raw, bc, total, terms=[(name, values)])} for the
    selected observations of one cycle, plus the obsout path"""
    path = cfg["path_template"].format(root=cfg.get("root", ""), experiment=cfg["experiment"],
                                       cycle=cycle, lead=cfg.get("lead", 0),
                                       **dict(cfg.get("templates") or {}))
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    _, bgroup, incl, _ = pob.bias_settings(dict(cfg, bias=dict(cfg.get("bias") or {},
                                                               source="file")))
    tcfg = terms_cfg(cfg)
    if tcfg is not None:
        tcfg = dict(tcfg, _experiment=cfg["experiment"], _cycle=cycle)
    with h5py.File(path, "r") as f:
        chan_list = [int(c) for c in f["Channel"][:]]
        lat = np.asarray(f["MetaData/latitude"][:], dtype=np.float64)
        lon = np.asarray(f["MetaData/longitude"][:], dtype=np.float64)
        o = pob._read_group(f, groups["obs"])
        h = pob._read_group(f, groups["hofx"])
        fb = pob._read_group(f, bgroup)
        if fb is None:
            if bias_mode(cfg) == "file" or incl:
                raise KeyError(f"{bgroup}/{GROUP_VAR} not in {path}")
            fb = np.zeros_like(h)
        fb = np.where(pob._ok(fb), fb, np.nan)
        raw = h - fb if incl else h
        terms = pob.offline_terms(f, tcfg, with_values=True) if tcfg is not None else []
        total = fb if bias_mode(cfg) == "file" else sum(t for _, t, _ in terms)
        ctx = off.FileContext(f, groups, chan_list)
        mask = np.ones(o.shape, dtype=bool)
        for name, params in criteria:
            sel = np.asarray(off.CRITERIA[name](ctx, **params), dtype=bool)
            mask &= sel[:, None] if sel.ndim == 1 else sel
    mask &= pob._ok(o) & pob._ok(h) & np.isfinite(raw)
    out = {}
    for ch in channels:
        if ch not in chan_list:
            raise KeyError(f"channel {ch} not in {path} (has {chan_list})")
        i = chan_list.index(ch)
        m = mask[:, i]
        d = {"lat": lat[m], "lon": lon[m], "obs": o[m, i], "raw": raw[m, i],
             "total": total[m, i], "terms": [(n, t[m, i]) for n, t, _ in terms],
             "preds": [(n, p[m, i]) for n, _, p in terms]}
        d["bc"] = d["raw"] + d["total"]
        if bias_mode(cfg) == "file" and terms:
            # the terms should add up to the file bias, if file_terms is the right satbias
            ssum = sum(t for _, t in d["terms"])
            diff = np.nanmax(np.abs(ssum - d["total"])) if d["total"].size else 0.0
            if diff > 0.01:
                print(f"WARNING: cycle {cycle} ch{ch}: sum of bias.file_terms differs from "
                      f"{bgroup} by up to {diff:.3g} K (other coefficients than the run?)")
        out[ch] = d
    return out, path


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------
def per_channel(value, ch, default=None):
    if isinstance(value, dict):
        return value.get(ch, value.get(str(ch), default))
    return default if value is None else value


def auto_range(arrays, pct, symmetric):
    a = np.concatenate([np.asarray(x)[np.isfinite(x)] for x in arrays] or [np.zeros(0)])
    if a.size == 0:
        return (-1.0, 1.0) if symmetric else (0.0, 1.0)
    if symmetric:
        v = float(np.percentile(np.abs(a), pct)) or float(np.abs(a).max()) or 1.0
        return -v, v
    lo, hi = np.percentile(a, [100 - pct, pct])
    return (float(lo), float(hi)) if hi > lo else (float(lo) - 1, float(hi) + 1)


def color_range(pcfg, key, ch, arrays, symmetric):
    """key: yaml key under plot, or ("pred_range", predictor name) for a predictor value"""
    if isinstance(key, tuple):
        spec = (pcfg.get(key[0]) or {}).get(key[1]) if isinstance(pcfg.get(key[0]), dict) else None
        v = per_channel(spec, ch)
    else:
        v = per_channel(pcfg.get(key), ch)
    if v is None:
        return auto_range(arrays, float(pcfg.get("auto_pct", 99)), symmetric)
    if symmetric and np.isscalar(v):
        return -float(v), float(v)
    return float(v[0]), float(v[1])


def group_orders(names):
    """[(base, [(index, name, order)])] in order of first appearance: names that differ only in
    a trailing _order_<N> (UFO / VarBC naming of powers) form one group, sorted by order"""
    groups = {}
    for k, n in enumerate(names):
        mt = re.fullmatch(r"(.+_tent)_(\d+)", n)        # tents <base>_tent_<j>: one group
        m = re.fullmatch(r"(.+)_order_(\d+)", n)
        base, order = ((mt.group(1), int(mt.group(2))) if mt else
                       (m.group(1), int(m.group(2))) if m else (n, 1))
        groups.setdefault(base, []).append((k, n, order))
    return [(b, sorted(v, key=lambda t: t[2])) for b, v in groups.items()]


def stats_text(x):
    x = x[np.isfinite(x)]
    if x.size == 0:
        return "N=0"
    return f"N={x.size:,}  mean={x.mean():.2f}  std={x.std():.2f}"


def extent_of(pcfg, chans_data):
    lonr, latr = pcfg.get("lon_range"), pcfg.get("lat_range")
    if lonr and latr:
        return [float(lonr[0]), float(lonr[1]), float(latr[0]), float(latr[1])]
    lon = np.concatenate([d["lon"] for d in chans_data.values()] or [np.zeros(1)])
    lat = np.concatenate([d["lat"] for d in chans_data.values()] or [np.zeros(1)])
    e = [lon.min(), lon.max(), lat.min(), lat.max()] if lon.size else [0, 1, 0, 1]
    lonr = lonr or [e[0] - 0.5, e[1] + 0.5]
    latr = latr or [e[2] - 0.5, e[3] + 0.5]
    return [float(lonr[0]), float(lonr[1]), float(latr[0]), float(latr[1])]


def make_axes(nrows, ncols, pcfg, carto):
    pw, ph = pcfg.get("panel_size", [4.2, 3.6])
    kw = {"projection": carto[0].PlateCarree()} if carto else {}
    return plt.subplots(nrows, ncols, figsize=(pw * ncols, ph * nrows + 0.8), squeeze=False,
                        layout="constrained", subplot_kw=kw)


def draw(ax, d, values, vr, cmap, title, pcfg, carto, extent, unit="K"):
    if carto:
        ccrs, cfeature = carto
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax.add_feature(cfeature.BORDERS, linewidth=0.3)
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.3,
                          linestyle="--", alpha=0.5)
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 7}
        kw = {"transform": ccrs.PlateCarree()}
    else:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        kw = {}
    ok = np.isfinite(values)
    sc = ax.scatter(d["lon"][ok], d["lat"][ok], c=values[ok], s=float(pcfg.get("marker_size", 0.3)),
                    marker="s", linewidths=0, cmap=cmap, vmin=vr[0], vmax=vr[1], **kw)
    ax.set_title(f"{title}\n{stats_text(values)}", fontsize=8.5)
    cb = plt.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04,
                      extend="both")
    cb.ax.tick_params(labelsize=7)
    cb.set_label(unit, fontsize=7)


def figure(data, channels, columns, title, pcfg, carto):
    """columns: [(label, func(d) -> values, colour group)]; groups share the colour range
    per channel: (group name, symmetric, yaml key, cmap)"""
    ncols = max(len(cols) for cols in columns.values())
    fig, axes = make_axes(len(channels), ncols, pcfg, carto)
    extent = extent_of(pcfg, data)
    for ir, ch in enumerate(channels):
        d = data[ch]
        cols = columns[ch]
        ranges = {}
        for label, fn, grp in cols:
            ranges.setdefault(grp, []).append(fn(d))
        for grp, arrs in list(ranges.items()):
            ranges[grp] = color_range(pcfg, grp[2], ch, arrs, grp[1])
        for ic in range(ncols):
            ax = axes[ir][ic]
            if ic >= len(cols):
                ax.set_visible(False)
                continue
            label, fn, grp = cols[ic]
            draw(ax, d, fn(d), ranges[grp], grp[3], f"Band{ch}  {label}", pcfg, carto, extent,
                 unit=grp[4] if len(grp) > 4 else "K")
    fig.suptitle(title, fontsize=11)
    return fig


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    sys.stdout.reconfigure(line_buffering=True)
    with open(sys.argv[1]) as fh:
        cfg = yaml.safe_load(fh)
    for key in ("path_template", "experiment", "cycles"):
        if key not in cfg:
            raise KeyError(f"'{key}' is required in {sys.argv[1]}")
    if isinstance(cfg["experiment"], dict):
        cfg["experiment"] = cfg["experiment"]["name"]
    otype = str((cfg.get("obsout") or {}).get("type", "hofx"))
    groups = dict(off.DEFAULT_GROUPS[otype])
    groups.update(cfg.get("groups") or {})
    groups["bias"] = (cfg.get("bias") or {}).get("group", groups["bias"])
    criteria = off.build_criteria(cfg.get("data_selection", ["qc_pass"]) or [])
    channels = [int(c) for c in cfg.get("channels", [8, 9, 10, 13])]
    cycles = off.build_cycles(cfg["cycles"])
    pcfg = cfg.get("plot", {}) or {}
    carto = load_cartopy(pcfg.get("cartopy", "auto"))
    ocfg = cfg.get("output", {}) or {}
    odir = ocfg.get("dir", "./figs")
    prefix = ocfg.get("prefix", "ahi")
    fmt = ocfg.get("format", "png")
    dpi = int(ocfg.get("dpi", 150))

    source = bias_mode(cfg)
    b = cfg.get("bias", {}) or {}
    if source == "offline":
        subdir = str((b.get("offline") or {}).get("tag", "offline"))
        tag = "BC-" + subdir
        btxt = pob.offline_text(cfg)
    else:
        subdir = "file"
        tag = "BC"
        btxt = f"obsout {groups['bias']}" + (" (terms from bias.file_terms)"
                                              if terms_cfg(cfg) is not None else "")
    if terms_cfg(cfg) is None:
        print("Note: bias.source file without bias.file_terms.satbias: only the total "
              "correction is drawn in the terms figure")
    odir = os.path.join(odir, subdir)          # one folder per bias setting
    os.makedirs(odir, exist_ok=True)
    raw_txt = f"hofx − {groups['bias']}" if b.get("hofx_includes_bias", True) else "hofx"
    sel_txt = ", ".join(n for n, _ in criteria) or "all valid observations"
    print(f"experiment: {cfg['experiment']}\nbias: {btxt}\ndata selection: {sel_txt}")

    BT = ("bt", False, "bt_range", pcfg.get("cmap_bt", "turbo"))
    OMB = ("omb", True, "omb_range", pcfg.get("cmap_diff", "RdBu_r"))
    TERM = ("term", True, "term_range", pcfg.get("cmap_diff", "RdBu_r"))
    OMB3 = ("omb3", True, "omb_range", pcfg.get("cmap_diff", "RdBu_r"))
    DABS = ("dabs", True, "dabs_range", pcfg.get("cmap_dabs", "RdBu_r"))

    def dabs(d):
        return np.abs(d["obs"] - d["bc"]) - np.abs(d["obs"] - d["raw"])

    def dabs_label(d):
        x = dabs(d)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return "|O−B after| − |O−B before|"
        return (f"|O−B after|−|O−B before| ({np.mean(x < 0):.0%} smaller, "
                f"{np.mean(x > 0):.0%} larger)")
    for cycle in cycles:
        data, path = read_cycle(cfg, cycle, channels, criteria, groups)
        print(f"cycle {cycle}: {path}")
        head = (f"AHI Himawari-9  {cfg['experiment']}  {cycle}  (lead {cfg.get('lead', 0)}h; "
                f"samples: {sel_txt})\nbias: {btxt};  before BC: {raw_txt}")
        figs = {
            "BT": (figure(data, channels, {ch: [
                ("model BT before BC", lambda d: d["raw"], BT),
                ("model BT after BC", lambda d: d["bc"], BT),
                ("observed BT", lambda d: d["obs"], BT)] for ch in channels},
                f"{head}\nmodel and observed BT", pcfg, carto)),
            "OmB": (figure(data, channels, {ch: [
                ("O−B before BC", lambda d: d["obs"] - d["raw"], OMB),
                ("O−B after BC", lambda d: d["obs"] - d["bc"], OMB),
                (dabs_label(data[ch]), dabs, DABS)] for ch in channels},
                f"{head}\nO−B before and after bias correction;  |O−B after| − |O−B before| "
                f"< 0 (blue): |O−B| smaller after BC", pcfg, carto)),
        }
        names = [n for n, _ in data[channels[0]]["terms"]]
        note = "β·p is added to the model BT; O−B after = O−B before − total"
        for base, members in group_orders(names):
            # members: [(index, name, order)] sorted by order; the value panel shows the lowest
            k0, name0, _ = members[0]
            ks = [k for k, _, _ in members]
            PRED = ("pred", False, ("pred_range", name0), pcfg.get("cmap_pred", "viridis"), "")
            if base.endswith("_tent"):
                tlabel = f"Σ β·T  {base} ({len(members)} tents)"
                ttitle = (f"{len(members)} tents {base}: cloud effect p and correction "
                          "Σ β_j T_j(p)")
                PRED = ("pred", False, ("pred_range", base), pcfg.get("cmap_pred", "viridis"), "")
                name0 = base[:-len("_tent")] + " (cloud effect of the tents)"
            elif len(members) == 1:
                tlabel, ttitle = f"β·p  {name0}", f"predictor {name0}: value p and correction β·p"
            else:
                orders = " + ".join(f"β{o}·p{'' if o == 1 else '^' + str(o)}" for _, _, o in members)
                tlabel = f"Σ β·p  {base} ({len(members)} orders)"
                ttitle = (f"predictor {base}, orders {[o for _, _, o in members]}: value {name0} and "
                          f"correction {orders}")
            figs[f"term-{base}"] = figure(data, channels, {ch: [
                ("O−B before BC", lambda d: d["obs"] - d["raw"], OMB3),
                (f"predictor {name0}", lambda d, k=k0: d["preds"][k][1], PRED),
                (tlabel, lambda d, ks=ks: sum(d["terms"][k][1] for k in ks), TERM),
                ("total correction", lambda d: d["total"], TERM)] for ch in channels},
                f"{head}\n{ttitle} ({note})", pcfg, carto)
        if not names:
            figs["total"] = figure(data, channels, {ch: [
                ("O−B before BC", lambda d: d["obs"] - d["raw"], OMB3),
                ("total correction", lambda d: d["total"], TERM)] for ch in channels},
                f"{head}\ntotal bias correction ({note})", pcfg, carto)
        for kind, fig in figs.items():
            out = os.path.join(odir, f"{prefix}_{kind}_{tag}_{cycle}.{fmt}")
            fig.savefig(out, dpi=dpi)
            plt.close(fig)
            print(f"  saved {out}")


if __name__ == "__main__":
    main()
