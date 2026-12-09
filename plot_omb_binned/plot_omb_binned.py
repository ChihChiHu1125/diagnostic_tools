#!/usr/bin/env python
"""
O-B statistics (SD, mean, ...) as a function of a binned x variable, in the style of
Okamoto et al. (2017, QJRMS 143:1517, Fig. 5): one curve per statistic and per sample
filter on the left axis, and the log10 number of samples per bin as grey bars on the
right axis. Default x variable: cloud effect CA (B, O, Bclr without bias correction),
ca.method (file names get "-O14" / "-H16" / "-S26"):
    O14 (default): CA = [max(Bclr-B,0) + max(Bclr-O,0)]/2, Bclr = ClearSkyHofX
    H16:           same, Bclr = fixed value per channel (ca.fixed_bclr)
    S26:           CA = max(max(Bclr-B,0), max(Bclr-O,0)), Bclr = ca.s26_bclr
                   (clear_sky_hofx | fixed; "-S26-fixedBclr" for fixed)

Inputs: IODA obsout files (ObsValue, hofx, EffectiveQC, EffectiveError, ObsBias,
ClearSkyHofX groups of brightnessTemperature), many cycles, one or more experiments.
Statistics are accumulated bin by bin per file (count, sum, sum of squares), so the
memory use does not grow with the number of cycles.

Output (<tag> = BC|noBC_<first cycle>-<last cycle>_<lead>hr):
  <prefix>_OmB-vs-<xvar>_<tag>.<fmt>   rows = experiments, columns = channels
  <prefix>_OmB-vs-<xvar>_<tag>.txt     the binned numbers behind the figure (and the
                                       fitted error model, if any)

Black line (plot.error_model): piecewise-linear error model (Okamoto 2017 Eq. 4, UFO
ObsErrorModelRamp) from the 4 values in the yaml (mode: manual), fitted to the
binned O-B SD of each panel (mode: auto, see fit_ramp), or both.

Fast re-plotting (input.from_table: true): instead of the obsout files, read the .txt
table of an earlier run (default: the table this yaml writes) and rebuild the per-bin
statistics from it; plot settings, curves and the error model / fit can be changed
freely, x.range / x.bin_width / filters must stay as in that run. The table is not
rewritten; new fitted values go to <...>_fit.txt.

Extending:
  * a new x variable / filter variable -> add a function with @register_var
  * a new sample filter type           -> add a function with @register_filter
  * a new statistic                    -> add a function with @register_stat
  The yaml refers to them by the registered name.

Usage:
  python plot_omb_binned.py plot_omb_binned.yaml
"""
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import yaml
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GROUP_VAR = "brightnessTemperature"
FILL_THRESH = 1.0e30   # float fill is -3.368795e+38


# ---------------------------------------------------------------------------
# Registries
# ---------------------------------------------------------------------------
VARS = {}      # name -> (func(d) -> array, label, needs)
FILTERS = {}   # type -> func(d, spec) -> bool mask
STATS = {}     # name -> func(n, s, ss) -> array


def register_var(name, label, needs=()):
    """Variable computed from one channel's arrays d (see read_file for the keys).
    `needs` lists optional inputs that must be read for it (e.g. "clr")."""
    def deco(f):
        VARS[name] = (f, label, tuple(needs))
        return f
    return deco


def register_filter(kind):
    """Sample filter: f(d, spec) -> boolean mask (True = keep). `spec` is one entry of
    `conditions` in the yaml, e.g. {type: qc, value: 0}."""
    def deco(f):
        FILTERS[kind] = f
        return f
    return deco


def register_stat(name):
    """Statistic of O-B from per-bin count n, sum s and sum of squares ss."""
    def deco(f):
        STATS[name] = f
        return f
    return deco


# ---- variables (all in K) ---------------------------------------------------
# d keys: obs, hofx (bias-corrected or not, following bias_correction),
#         hofx_raw (never bias-corrected), clr (clear-sky H(x), raw), err, qc
@register_var("CA", "CA (K)", needs=("clr",))
def _v_ca(d):
    """cloud effect without bias correction, ca.method O14 | H16 | S26 (compute_ca)"""
    return compute_ca(d["hofx_raw"], d["obs"], d["clr"], CA_METHOD)


@register_var("cloud_obs", "Bclr − O (K)", needs=("clr",))
def _v_cobs(d):
    return d["clr"] - d["obs"]


@register_var("cloud_model", "Bclr − B (K)", needs=("clr",))
def _v_cmod(d):
    return d["clr"] - d["hofx_raw"]


@register_var("obs", "observed BT (K)")
def _v_obs(d):
    return d["obs"]


@register_var("hofx", "model BT (K)")
def _v_hofx(d):
    return d["hofx"]


@register_var("omb", "O−B (K)")
def _v_omb(d):
    return d["obs"] - d["hofx"]


# ---- filters ----------------------------------------------------------------
@register_filter("qc")
def _f_qc(d, spec):
    """{type: qc, value: 0} -> EffectiveQC == value (value may be a list)"""
    v = spec.get("value", 0)
    return np.isin(d["qc"], np.atleast_1d(v))


@register_filter("range")
def _f_range(d, spec):
    """{type: range, var: obs, min: 230, max: 330} -> keep min <= var <= max
    (either bound optional; var = any registered variable)"""
    x = get_var(d, spec["var"])
    m = np.isfinite(x)
    if spec.get("min") is not None:
        m &= x >= float(spec["min"])
    if spec.get("max") is not None:
        m &= x <= float(spec["max"])
    return m


# ---- statistics -------------------------------------------------------------
@register_stat("mean")
def _s_mean(n, s, ss):
    return s / n


@register_stat("std")
def _s_std(n, s, ss):
    m = s / n
    return np.sqrt(np.maximum(ss / n - m * m, 0.0))


@register_stat("rms")
def _s_rms(n, s, ss):
    return np.sqrt(ss / n)


def get_var(d, name):
    if name not in VARS:
        raise KeyError(f"unknown variable '{name}' (known: {', '.join(VARS)})")
    return VARS[name][0](d)


def filter_mask(d, conditions):
    m = np.ones(d["obs"].shape, dtype=bool)
    for spec in conditions or []:
        kind = spec.get("type")
        if kind not in FILTERS:
            raise KeyError(f"unknown filter type '{kind}' (known: {', '.join(FILTERS)})")
        m &= FILTERS[kind](d, spec)
    return m


def needed_inputs(cfg):
    """optional inputs (e.g. clr) needed by the x variable and all filters"""
    names = [cfg["x"]["var"]]
    for f in (cfg.get("filters") or {}).values():
        names += [c["var"] for c in f.get("conditions") or [] if "var" in c]
    need = set()
    for n in names:
        if n not in VARS:
            raise KeyError(f"unknown variable '{n}' (known: {', '.join(VARS)})")
        need.update(VARS[n][2])
    return need


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------
def build_cycles(spec):
    if isinstance(spec, (list, tuple)):
        return [str(c) for c in spec]
    t0 = datetime.strptime(str(spec["start"]), "%Y%m%d%H")
    t1 = datetime.strptime(str(spec["end"]), "%Y%m%d%H")
    dt = timedelta(hours=int(spec.get("interval_hours", 6)))
    out, t = [], t0
    while t <= t1:
        out.append(t.strftime("%Y%m%d%H"))
        t += dt
    return out


def normalize_experiments(cfg):
    out = []
    for e in cfg["experiments"]:
        if isinstance(e, str):
            out.append({"name": e, "label": e})
        else:
            out.append({"name": e["name"], "label": e.get("label", e["name"])})
    return out


def bias_settings(cfg):
    b = cfg.get("bias", {}) or {}
    return (bool(cfg.get("bias_correction", True)), b.get("group", "ObsBias"),
            bool(b.get("hofx_includes_bias", True)))


def bias_text(cfg):
    bc, group, incl = bias_settings(cfg)
    if bc:
        return f"model BT bias-corrected ({'hofx' if incl else 'hofx + ' + group})", "BC"
    return f"model BT NOT bias-corrected ({'hofx − ' + group if incl else 'hofx'})", "noBC"


DEFAULT_FIXED_BCLR = {8: 234.0, 9: 246.0, 10: 258.8, 13: 292.0}   # K (btlim of SymmCldImpact)

# ca.method -> (how model and observation cloud effects are combined, default Bclr source)
#   O14: mean, Bclr = ClearSkyHofX   (one-sided variant of Okamoto et al. 2014)
#   H16: mean, Bclr = fixed_bclr     (Harnisch et al. 2016, BT_lim per channel)
#   S26: max,  Bclr = ca.s26_bclr    (Shi et al. 2026; clear_sky_hofx or fixed)
CA_METHODS = {"O14": "mean", "H16": "mean", "S26": "max"}


def ca_method(cfg):
    """ca.method: O14 (default) | H16 | S26"""
    m = str((cfg.get("ca", {}) or {}).get("method", "O14")).upper()
    if m not in CA_METHODS:
        raise ValueError(f"ca.method must be one of {list(CA_METHODS)}, not {m}")
    return m


def clr_settings(cfg):
    """(source, {ch: Bclr}) of the clear-sky BT used for CA:
    clear_sky_hofx -> Bclr = <clear_sky_group>/brightnessTemperature from the file
    fixed          -> Bclr = one fixed value per channel (ca.fixed_bclr)"""
    c = cfg.get("ca", {}) or {}
    m = ca_method(cfg)
    if m == "O14":
        source = "clear_sky_hofx"
    elif m == "H16":
        source = "fixed"
    else:
        source = str(c.get("s26_bclr", "clear_sky_hofx")).lower()
        if source not in ("clear_sky_hofx", "fixed"):
            raise ValueError(f"ca.s26_bclr must be clear_sky_hofx or fixed, not {source}")
    fixed = c.get("fixed_bclr") or DEFAULT_FIXED_BCLR
    return source, {int(k): float(v) for k, v in fixed.items()}


def compute_ca(b, o, c, method):
    """cloud effect from model BT b, observed BT o and clear-sky BT c (all without bias
    correction); only BT colder than Bclr counts:
      mean (O14, H16): [max(c - b, 0) + max(c - o, 0)] / 2
      max  (S26):       max(max(c - b, 0), max(c - o, 0))"""
    cm, co = np.maximum(c - b, 0.0), np.maximum(c - o, 0.0)
    if CA_METHODS[method] == "max":
        return np.maximum(cm, co)
    return 0.5 * (cm + co)


def _ca_text(cfg, channels):
    """(title text, file-name suffix) describing ca.method and Bclr"""
    m = ca_method(cfg)
    form = ("max[max(Bclr−B,0), max(Bclr−O,0)]" if CA_METHODS[m] == "max"
            else "[max(Bclr−B,0) + max(Bclr−O,0)]/2")
    source, fixed = clr_settings(cfg)
    if source == "fixed":
        vals = ", ".join(f"ch{ch} {fixed[ch]:g}" for ch in channels if ch in fixed)
        btxt = f"Bclr fixed ({vals} K)"
    else:
        btxt = f"Bclr = {cfg.get('clear_sky_group', 'ClearSkyHofX')}"
    tag = f"-{m}" + ("-fixedBclr" if m == "S26" and source == "fixed" else "")
    return f"CA ({m}) = {form}, {btxt}", tag


CA_METHOD = "O14"    # set from ca.method in main()


def uses_ca(cfg):
    names = [cfg["x"]["var"]]
    for f in (cfg.get("filters") or {}).values():
        names += [c.get("var") for c in f.get("conditions") or []]
    return "CA" in names


def clr_text(cfg, channels):
    """(title text, file-name suffix): ca.method and Bclr if CA is used, else Bclr only"""
    if uses_ca(cfg):
        return _ca_text(cfg, channels)
    source, fixed = clr_settings(cfg)
    if source == "fixed":
        vals = ", ".join(f"ch{ch} {fixed[ch]:g}" for ch in channels if ch in fixed)
        return f"Bclr fixed ({vals} K)", "-fixedBclr"
    return f"Bclr = {cfg.get('clear_sky_group', 'ClearSkyHofX')}", ""


def per_channel(value, ch, default=None):
    """value may be one setting for all channels or a {channel: setting} dict"""
    if isinstance(value, dict):
        return value.get(ch, value.get(str(ch), default))
    return default if value is None else value


def x_edges(cfg, ch):
    xc = cfg["x"]
    lo, hi = per_channel(xc.get("range"), ch, [0.0, 60.0])
    bw = float(per_channel(xc.get("bin_width"), ch, 1.0))
    return np.arange(float(lo), float(hi) + 0.5 * bw, bw)


# ---------------------------------------------------------------------------
# Reading + accumulation
# ---------------------------------------------------------------------------
def _ok(a):
    return np.isfinite(a) & (np.abs(a) < FILL_THRESH)


def read_file(path, channels, cfg, need):
    """{ch: d} with d = obs, hofx, hofx_raw, err, qc[, clr] for every location with
    valid obs and model BT (missing clr -> NaN)."""
    bc, bgroup, incl = bias_settings(cfg)
    with h5py.File(path, "r") as f:
        chan_list = np.asarray(f["Channel"][:]).astype(int)
        obs = np.asarray(f["ObsValue/" + GROUP_VAR][:], dtype=np.float64)
        hofx = np.asarray(f["hofx/" + GROUP_VAR][:], dtype=np.float64)
        err = np.asarray(f["EffectiveError/" + GROUP_VAR][:], dtype=np.float64)
        qc = np.asarray(f["EffectiveQC/" + GROUP_VAR][:])
        bkey = f"{bgroup}/{GROUP_VAR}"
        bias = np.asarray(f[bkey][:], dtype=np.float64) if bkey in f else None
        if bias is None:
            if bc and not incl:
                raise KeyError(f"bias_correction: true needs {bkey} in {path} "
                               f"(or set bias_correction: false)")
            if not getattr(read_file, "_warned", False):
                print(f"WARNING: no {bkey} in {path}: bias taken as 0")
                read_file._warned = True
        clr = None
        method, fixed = clr_settings(cfg)
        if "clr" in need and method == "clear_sky_hofx":
            ckey = f"{cfg.get('clear_sky_group', 'ClearSkyHofX')}/{GROUP_VAR}"
            if ckey not in f:
                raise KeyError(f"{ckey} (clear-sky BT) not in {path}")
            clr = np.asarray(f[ckey][:], dtype=np.float64)

    out = {}
    for ch in channels:
        idx = np.where(chan_list == ch)[0]
        if idx.size == 0:
            raise KeyError(f"channel {ch} not in {path} (has {chan_list.tolist()})")
        i = idx[0]
        o, h = obs[:, i], hofx[:, i]
        b = np.zeros_like(h) if bias is None else np.where(_ok(bias[:, i]), bias[:, i], np.nan)
        h_raw = h - b if incl else h
        h_bc = h if incl else h + b
        hm = h_bc if bc else h_raw
        v = _ok(o) & _ok(h) & np.isfinite(hm)
        d = {"obs": o[v], "hofx": hm[v], "hofx_raw": h_raw[v], "err": err[v, i],
             "qc": qc[v, i]}
        if clr is not None:
            c = clr[:, i]
            d["clr"] = np.where(_ok(c), c, np.nan)[v]
        elif "clr" in need:                       # ca.method: fixed
            d["clr"] = np.full(int(v.sum()), fixed[ch])
        out[ch] = d
    return out


def new_acc(nb):
    return {"n": np.zeros(nb), "s": np.zeros(nb), "ss": np.zeros(nb)}


def accumulate(acc, xbin, omb, mask):
    """add O-B of the masked points to the per-bin count / sum / sum of squares"""
    k = xbin[mask]
    y = omb[mask]
    nb = acc["n"].size
    acc["n"] += np.bincount(k, minlength=nb)
    acc["s"] += np.bincount(k, weights=y, minlength=nb)
    acc["ss"] += np.bincount(k, weights=y * y, minlength=nb)


def collect(cfg, exp, cycles, channels, filters, need):
    """{ch: {filter: acc}} for one experiment over all cycles"""
    templates = dict(cfg.get("templates", {}) or {})
    xvar = cfg["x"]["var"]
    edges = {ch: x_edges(cfg, ch) for ch in channels}
    acc = {ch: {fn: new_acc(edges[ch].size - 1) for fn in filters} for ch in channels}
    used, missing = [], []
    for cyc in cycles:
        path = cfg["path_template"].format(root=cfg.get("root", ""), experiment=exp["name"],
                                           cycle=cyc, lead=cfg.get("lead", 0), **templates)
        if not os.path.isfile(path):
            if cfg.get("skip_missing", True):
                missing.append(cyc)
                continue
            raise FileNotFoundError(path)
        for ch, d in read_file(path, channels, cfg, need).items():
            x = get_var(d, xvar)
            e = edges[ch]
            inside = np.isfinite(x) & (x >= e[0]) & (x <= e[-1])
            xbin = np.clip(np.searchsorted(e, x, side="right") - 1, 0, e.size - 2)
            omb = d["obs"] - d["hofx"]
            for fn, fspec in filters.items():
                accumulate(acc[ch][fn], xbin, omb, inside & filter_mask(d, fspec.get("conditions")))
        used.append(cyc)
    print(f"[{exp['label']}] cycles used: {len(used)}, missing: {len(missing)}")
    if missing:
        print(f"[{exp['label']}]   missing: {' '.join(missing)}")
    return acc, edges, len(used)


def stat_values(acc, name, min_count):
    n = acc["n"]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = STATS[name](n, acc["s"], acc["ss"])
    v[n < max(min_count, 1)] = np.nan
    return v


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def ramp(x, spec):
    """piecewise-linear error model (UFO ObsErrorModelRamp / Okamoto 2017 Eq. 4):
    err0 for x <= x0, err1 for x >= x1, linear in between"""
    x0, x1 = float(spec["x0"]), float(spec["x1"])
    e0, e1 = float(spec["err0"]), float(spec["err1"])
    return np.interp(x, [x0, x1], [e0, e1])


RAMP_KEYS = ("x0", "x1", "err0", "err1")


def fixed_params(fcfg, ch):
    """fit.fixed: {x0: 0.5} or per channel {x0: {8: 0.5, 13: 1.5}} -> {key: value} for ch"""
    fx = fcfg.get("fixed") or {}
    bad = [k for k in fx if k not in RAMP_KEYS]
    if bad:
        raise ValueError(f"error_model.fit.fixed: unknown keys {bad}; use {list(RAMP_KEYS)}")
    out = {}
    for k, v in fx.items():
        v = per_channel(v, ch)
        if v is not None:
            out[k] = float(v)
    if "x0" in out and "x1" in out and out["x1"] <= out["x0"]:
        raise ValueError(f"error_model.fit.fixed: x1 ({out['x1']}) must be > x0 ({out['x0']})")
    return out


def _ls_errs(a, t, y, w, fixed):
    """weighted least squares of y = err0 a + err1 t for the free ones of err0, err1"""
    if "err0" in fixed and "err1" in fixed:
        return fixed["err0"], fixed["err1"]
    if "err0" in fixed:
        e0 = fixed["err0"]
        den = np.sum(w * t * t)
        return e0, (np.sum(w * t * (y - e0 * a)) / den if den > 0 else e0)
    if "err1" in fixed:
        e1 = fixed["err1"]
        den = np.sum(w * a * a)
        return (np.sum(w * a * (y - e1 * t)) / den if den > 0 else e1), e1
    A = np.stack([a, t], axis=1) * np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)
    return float(coef[0]), float(coef[1])


def _weights(x0, x1, x):
    return np.clip((x - x0) / (x1 - x0), 0.0, 1.0)


def fit_ramp(xc, y, n, fcfg, ch=None):
    """Rough automatic fit of the ramp to binned statistic y (e.g. O-B SD) at bin
    centres xc with counts n. For every pair x0 < x1 of bin centres the model
    y = err0 (1 - w) + err1 w,  w = clip((x - x0) / (x1 - x0), 0, 1)
    is linear in (err0, err1), so they come from weighted least squares; the pair
    with the smallest weighted squared error wins.
      weight: sqrt (default) | count | equal   (per-bin weight)
      min_count: bins with fewer samples are ignored
      x_max: ignore bins above this x (optional)
      plateau: fit (default) -> err1 and x1 fitted as above (err1 ~ mean of the tail)
               peak          -> x1, err1 = position and value of the highest bin;
                                only x0, err0 are fitted, to the bins up to x1
               envelope      -> upper envelope: the line lies on or above every bin
                                (y <= ramp + envelope_tol), and within that the
                                weighted squared error is smallest, so the plateau
                                touches the top of the curve and the slope follows
                                the rising part
      envelope_tol: allowed excess of a bin over the line (default 0, same unit as y)
      fixed: {x0: 0.5, ...} keeps these parameters (any of x0 x1 err0 err1, one value
             or a {channel: value} dict) and fits only the others
    Returns {x0, x1, err0, err1, rmse, fixed} or None."""
    ok = np.isfinite(y) & (n >= max(int(fcfg.get("min_count", 100)), 1))
    if fcfg.get("x_max") is not None:
        ok &= xc <= float(fcfg["x_max"])
    if ok.sum() < 4:
        return None
    x, y, n = xc[ok], y[ok], n[ok]
    w = {"count": n, "equal": np.ones_like(n)}.get(fcfg.get("weight", "sqrt"), np.sqrt(n))
    plateau = str(fcfg.get("plateau", "fit")).lower()
    if plateau not in ("fit", "peak", "envelope"):
        raise ValueError("error_model.fit.plateau must be fit, peak or envelope, "
                         f"got {plateau!r}")
    fixed = fixed_params(fcfg, ch)
    if plateau == "peak":
        res = _fit_ramp_peak(x, y, w, fixed)
    elif plateau == "envelope":
        res = _fit_ramp_envelope(x, y, w, fixed, float(fcfg.get("envelope_tol", 0.0)))
    else:
        res = _fit_ramp_lsq(x, y, w, fixed)
    if res is None:
        print(f"WARNING: no {plateau} fit for ch{ch} with fixed {fixed}")
        return None
    res["fixed"] = sorted(fixed, key=RAMP_KEYS.index)
    return res


def _candidates(x, fixed):
    """(x0, x1) pairs: bin centres, or the fixed value"""
    c0 = [fixed["x0"]] if "x0" in fixed else list(x[:-1])
    c1 = [fixed["x1"]] if "x1" in fixed else list(x[1:])
    return [(a, b) for a in c0 for b in c1 if b > a]


def _rmse(x, y, w, spec):
    r = ramp(x, spec) - y
    return float(np.sqrt(np.sum(w * r * r) / w.sum()))


def _fit_ramp_lsq(x, y, w, fixed):
    best = None
    for x0, x1 in _candidates(x, fixed):
        t = _weights(x0, x1, x)
        e0, e1 = _ls_errs(1.0 - t, t, y, w, fixed)
        r = e0 * (1.0 - t) + e1 * t - y
        sse = float(np.sum(w * r * r))
        if best is None or sse < best[0]:
            best = (sse, x0, x1, e0, e1)
    if best is None:
        return None
    sse, x0, x1, e0, e1 = best
    return {"x0": float(x0), "x1": float(x1), "err0": float(e0), "err1": float(e1),
            "rmse": float(np.sqrt(sse / w.sum()))}


def _fit_ramp_peak(x, y, w, fixed):
    """ramp that rises to the highest bin and stays flat there: x1, err1 = argmax, max
    of y (unless fixed); for every x0 < x1, err0 = weighted least squares of
    y - err1 t = err0 (1 - t) over the bins x <= x1; the x0 with smallest error wins.
    rmse is over all bins used (the tail too)."""
    k = int(np.argmax(y))
    x1 = fixed.get("x1", float(x[k]))
    e1 = fixed.get("err1", float(y[k]))
    up = x <= x1
    xu, yu, wu = x[up], y[up], w[up]
    c0 = [fixed["x0"]] if "x0" in fixed else [v for v in xu if v < x1]
    best = None
    for x0 in c0:
        if x0 >= x1:
            continue
        t = _weights(x0, x1, xu)
        e0, _ = _ls_errs(1.0 - t, t, yu, wu, dict(fixed, err1=e1))
        r = e0 * (1.0 - t) + e1 * t - yu
        sse = float(np.sum(wu * r * r))
        if best is None or sse < best[0]:
            best = (sse, float(x0), float(e0))
    if best is None:                              # peak in the first bin -> flat line
        x0, e0 = fixed.get("x0", x1), fixed.get("err0", e1)
    else:
        _, x0, e0 = best
    spec = {"x0": x0, "x1": x1, "err0": e0, "err1": e1}
    return dict(spec, rmse=_rmse(x, y, w, spec))


def _fit_ramp_envelope(x, y, w, fixed, tol=0.0):
    """ramp with every bin on or below it (y_i <= ramp(x_i) + tol) and the smallest
    weighted squared error. For a pair (x0, x1) and a value of err1 the constraints
    give a lower bound on err0, so err0 = max(least-squares err0, bound) (a fixed
    err0 below the bound is infeasible); err1 is scanned on a grid (refined around
    the best value) unless fixed, and the best pair wins."""
    lo = y - tol
    span = max(float(y.max() - y.min()), 1e-6)

    def scan(x0, x1, E):
        t = _weights(x0, x1, x)
        a = 1.0 - t
        E = E[:, None]
        tail = a <= 0                                   # bins on the plateau
        feas = np.all((E >= lo) | ~tail, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            bnd = np.where(tail, -np.inf, (lo - E * t) / np.where(tail, 1.0, a))
        L = bnd.max(axis=1)
        if "err0" in fixed:
            e0 = np.full(L.shape, fixed["err0"])
            feas &= e0 >= L - 1e-9
        else:
            den = np.sum(w * a * a)
            e0 = (np.sum(w * a * (y - E * t), axis=1) / den) if den > 0 else L
            e0 = np.maximum(e0, L)
        r = e0[:, None] * a + E * t - y
        sse = np.where(feas, np.sum(w * r * r, axis=1), np.inf)
        k = int(np.argmin(sse))
        return float(sse[k]), float(E[k, 0]), float(e0[k])

    if "err1" in fixed:
        grid = np.array([fixed["err1"]])
    else:
        grid = np.linspace(lo.max(), lo.max() + 0.5 * span, 121)
    best = None
    for x0, x1 in _candidates(x, fixed):
        sse, e1, e0 = scan(x0, x1, grid)
        if np.isfinite(sse) and (best is None or sse < best[0]):
            best = (sse, x0, x1, e1, e0)
    if best is None:
        return None
    _, x0, x1, e1, e0 = best
    if grid.size > 1:
        step = grid[1] - grid[0]
        sse, e1, e0 = scan(x0, x1, np.linspace(max(e1 - step, lo.min()), e1 + step, 201))
    else:
        sse = best[0]
    return {"x0": float(x0), "x1": float(x1), "err0": e0, "err1": e1,
            "rmse": float(np.sqrt(sse / w.sum()))}


def error_models(results, exps, channels, cfg):
    """{(label, ch): {"manual": spec|None, "auto": spec|None}} following
    plot.error_model.mode = manual | auto | both"""
    em = (cfg.get("plot", {}) or {}).get("error_model") or {}
    mode = str(em.get("mode", "manual")).lower() if em.get("enabled") else "off"
    fcfg = em.get("fit", {}) or {}
    filters = cfg.get("filters") or {}
    curves = (cfg.get("plot", {}) or {}).get("curves") or [{"filter": f} for f in filters]
    ffilter = fcfg.get("filter", curves[-1]["filter"] if curves else "all")
    fstat = fcfg.get("stat", "std")
    out = {}
    for exp in exps:
        acc, edges = results[exp["label"]]
        for ch in channels:
            e = edges[ch]
            xc = 0.5 * (e[:-1] + e[1:])
            man = per_channel(em.get("channels"), ch) if mode in ("manual", "both") else None
            auto = None
            if mode in ("auto", "both"):
                a = acc[ch][ffilter]
                auto = fit_ramp(xc, stat_values(a, fstat, 1), a["n"], fcfg, ch)
                if auto:
                    auto.update(filter=ffilter, stat=fstat,
                                plateau=str(fcfg.get("plateau", "fit")).lower())
            out[(exp["label"], ch)] = {"manual": man, "auto": auto}
    return out


def plot(results, exps, channels, cfg, filters, ncyc, models):
    pcfg = cfg.get("plot", {}) or {}
    xvar = cfg["x"]["var"]
    xlabel = cfg["x"].get("label", VARS[xvar][1])
    stats = pcfg.get("stats") or [{"name": "std"}, {"name": "mean"}]
    curves = pcfg.get("curves") or [{"filter": fn} for fn in filters]
    min_count = int(pcfg.get("min_count", 10))
    show_bars = bool(pcfg.get("count_bars", True))
    ylim = pcfg.get("ylim")
    em = pcfg.get("error_model") or {}
    nrows, ncols = len(exps), len(channels)
    figsize = pcfg.get("figsize", [3.9 * ncols + 0.6, 3.4 * nrows + 1.6])
    default_colors = {"std": "tab:red", "mean": "tab:blue", "rms": "tab:green"}
    default_bars = ["0.85", "0.6", "0.4", "0.25"]
    lws = [1.0, 2.5, 1.8, 3.5]

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False,
                             constrained_layout=True)
    letters = "abcdefghijklmnopqrstuvwxyz"
    handles = {}
    for ie, exp in enumerate(exps):
        acc, edges = results[exp["label"]]
        for ic, ch in enumerate(channels):
            ax = axes[ie][ic]
            e = edges[ch]
            xc = 0.5 * (e[:-1] + e[1:])
            if show_bars:
                ax2 = ax.twinx()
                ax2.set_zorder(ax.get_zorder() - 1)   # bars behind the curves
                ax.patch.set_visible(False)
                for k, cv in enumerate(curves):
                    n = acc[ch][cv["filter"]]["n"]
                    with np.errstate(divide="ignore"):
                        ln = np.where(n > 0, np.log10(np.maximum(n, 1)), np.nan)
                    bar = ax2.bar(xc, ln, width=np.diff(e), align="center", lw=0,
                                  color=cv.get("bar_color", default_bars[k % 4]))
                    handles.setdefault(f"N: {filters[cv['filter']].get('label', cv['filter'])}",
                                       bar)
                ax2.set_ylim(*pcfg.get("count_ylim", [0, 7]))
                if ic == ncols - 1:
                    ax2.set_ylabel("log10(number)")
                else:
                    ax2.set_yticklabels([])
            for k, cv in enumerate(curves):
                fl = filters[cv["filter"]].get("label", cv["filter"])
                for st in stats:
                    name = st["name"]
                    if name not in STATS:
                        raise KeyError(f"unknown stat '{name}' (known: {', '.join(STATS)})")
                    y = stat_values(acc[ch][cv["filter"]], name, min_count)
                    (line,) = ax.plot(xc, y, color=st.get("color", default_colors.get(name, "k")),
                                      lw=cv.get("linewidth", lws[k % 4]),
                                      ls=cv.get("linestyle", "-"))
                    handles.setdefault(f"{st.get('label', name)}: {fl}", line)
            mods = models[(exp["label"], ch)]
            xx = np.linspace(e[0], e[-1], 400)
            if mods["manual"]:
                (line,) = ax.plot(xx, ramp(xx, mods["manual"]), color="k", lw=1.6)
                handles.setdefault(em.get("label", "error model (yaml)"), line)
            a = mods["auto"]
            if a:
                (line,) = ax.plot(xx, ramp(xx, a), color="k", lw=1.6,
                                  ls="-" if not mods["manual"] else (0, (5, 2)))
                handles.setdefault(f"piecewise-linear fit to {a['stat']} "
                                   f"({filters[a['filter']].get('label', a['filter'])})"
                                   + {"peak": ", flat at peak", "envelope": ", upper envelope"}.get(a.get("plateau"), ""), line)
                if em.get("show_fit_values", True):
                    fx = a.get("fixed") or []
                    v = {k: (f"{a[k]:.1f}" if k[0] == "x" else f"{a[k]:.2f}")
                         + ("*" if k in fx else "") for k in RAMP_KEYS}
                    ax.text(0.03, 0.97, f"fit: x0={v['x0']} x1={v['x1']}\n"
                            f"err0={v['err0']} err1={v['err1']}"
                            + ("\n(* fixed)" if fx else ""),
                            transform=ax.transAxes, va="top", ha="left", fontsize=7,
                            zorder=6, bbox=dict(boxstyle="round", fc="white", ec="0.7",
                                                alpha=0.85))
            ax.axhline(0.0, color="0.5", lw=0.6, zorder=0)
            ax.set_xlim(e[0], e[-1])
            if ylim:
                ax.set_ylim(*per_channel(ylim, ch, ylim))
            ax.grid(ls=":", alpha=0.6)
            k = ie * ncols + ic
            ax.set_title(f"({letters[k % 26]})  {exp['label']}  Band{ch}", loc="left",
                         fontsize=10)
            ax.set_xlabel(xlabel if ie == nrows - 1 else "")
            if ic == 0:
                ax.set_ylabel(pcfg.get("ylabel", "SD and Mean of O−B (K)"))

    leg = dict(ncol=min(4, len(handles)), fontsize=8, frameon=False)
    try:                                   # matplotlib >= 3.7
        fig.legend(list(handles.values()), list(handles.keys()),
                   loc="outside lower center", **leg)
    except ValueError:                     # older matplotlib
        fig.legend(list(handles.values()), list(handles.keys()), loc="lower center",
                   bbox_to_anchor=(0.5, -0.06), **leg)
    bw = per_channel(cfg["x"].get("bin_width"), channels[0], 1.0)
    ctxt = (f"\n{clr_text(cfg, channels)[0]}, no bias correction"
            if "clr" in needed_inputs(cfg) else "")
    fig.suptitle(f"AHI Himawari-9 O−B statistics vs {xvar}  ({ncyc} cycles, lead "
                 f"{cfg.get('lead', 0)}h)\n{bias_text(cfg)[0]};  {xvar} bins {bw:g} K;  "
                 f"stats shown where N ≥ {min_count}{ctxt}", fontsize=10.5)
    return fig


def fit_summary(models, exps, channels):
    """yaml-ready text of the automatic fits (same keys as plot.error_model.channels
    and UFO ObsErrorModelRamp x0/x1/err0/err1)"""
    lines = []
    for exp in exps:
        fits = [(ch, models[(exp["label"], ch)]["auto"]) for ch in channels]
        fits = [(ch, a) for ch, a in fits if a]
        if not fits:
            continue
        a0 = fits[0][1]
        lines.append(f"# {exp['label']}: piecewise-linear fit to O-B {a0['stat']} "
                     f"({a0['filter']})"
                     + {"peak": ", plateau = peak value",
                        "envelope": ", upper envelope"}.get(a0.get("plateau"), ""))
        for ch, a in fits:
            lines.append(f"#   {ch:>3d}: {{x0: {a['x0']:.2f}, x1: {a['x1']:.2f}, "
                         f"err0: {a['err0']:.2f}, err1: {a['err1']:.2f}}}"
                         f"   # weighted rmse {a['rmse']:.2f}"
                         + (f", fixed: {', '.join(a['fixed'])}" if a.get("fixed") else ""))
        lines.append(f"#   ObsErrorModelRamp, channels {[ch for ch, _ in fits]}:")
        for k in ("x0", "x1", "err0", "err1"):
            lines.append(f"#     {k}: [{', '.join(f'{a[k]:.2f}' for _, a in fits)}]")
    return "\n".join(lines)


def write_table(path, results, exps, channels, cfg, filters, models, ncyc):
    stat_names = list(STATS)
    xvar = cfg["x"]["var"]
    with open(path, "w") as f:
        f.write(f"# O-B statistics binned by {xvar}; {bias_text(cfg)[0]}\n")
        if "clr" in needed_inputs(cfg):
            f.write(f"# {clr_text(cfg, channels)[0]}\n")
        f.write(f"# cycles used: {ncyc}\n")
        fs = fit_summary(models, exps, channels)
        if fs:
            f.write(fs + "\n")
        for fn, fs in filters.items():
            f.write(f"# filter {fn}: {fs.get('label', fn)}  conditions={fs.get('conditions')}\n")
        f.write(f"{'experiment':<16s}{'ch':>4s} {'filter':<12s}{'x_lo':>8s}{'x_hi':>8s}"
                f"{'N':>12s}" + "".join(f"{s:>10s}" for s in stat_names) + "\n")
        for exp in exps:
            acc, edges = results[exp["label"]]
            for ch in channels:
                e = edges[ch]
                for fn in filters:
                    a = acc[ch][fn]
                    vals = {s: stat_values(a, s, 1) for s in stat_names}
                    for j in range(e.size - 1):
                        if a["n"][j] == 0:
                            continue
                        f.write(f"{exp['label']:<16s}{ch:>4d} {fn:<12s}{e[j]:>8.2f}"
                                f"{e[j + 1]:>8.2f}{int(a['n'][j]):>12d}"
                                + "".join(f" {vals[s][j]:>9.6g}" for s in stat_names) + "\n")


def read_table(path, cfg, exps, channels, filters):
    """Rebuild the per-bin accumulators (n, sum, sum of squares) from a table written by
    write_table, instead of reading the obsout files. Bins are matched to the edges of
    the current x settings (x.range / x.bin_width must be the same as in the run that
    wrote the table). Returns ({label: (acc, edges)}, number of cycles or None)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"input table {path} not found (run once with "
                                f"input.from_table: false to create it)")
    header, stat_names, rows, ncyc = [], None, [], None
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                header.append(line[1:].strip())
                if line.startswith("# cycles used:"):
                    ncyc = int(line.split(":", 1)[1])
            elif line.startswith("experiment"):
                stat_names = line.split()[6:]          # after experiment ch filter x_lo x_hi N
            elif line.strip():
                rows.append(line.split())
    if stat_names is None:
        raise ValueError(f"{path}: no column header line (experiment ch filter ...)")
    if "mean" not in stat_names or not ({"std", "rms"} & set(stat_names)):
        raise ValueError(f"{path}: needs mean and std or rms columns, has {stat_names}")

    # the table must describe the same quantity as the current yaml
    xvar = cfg["x"]["var"]
    want = [f"O-B statistics binned by {xvar}; {bias_text(cfg)[0]}"]
    if "clr" in needed_inputs(cfg):
        want.append(clr_text(cfg, channels)[0])
    for w in want:
        if w not in header:
            print(f"WARNING: {path} header has no line '{w}': the table may come from "
                  f"other settings (x.var, bias_correction, ca) than this yaml")

    edges = {ch: x_edges(cfg, ch) for ch in channels}
    labels = [e["label"] for e in exps]
    acc = {lab: {ch: {fn: new_acc(edges[ch].size - 1) for fn in filters} for ch in channels}
           for lab in labels}
    ns = len(stat_names)
    seen = set()
    for t in rows:
        label = " ".join(t[:-(5 + ns)])
        ch, fn = int(t[-(5 + ns)]), t[-(4 + ns)]
        x_lo, n = float(t[-(3 + ns)]), float(t[-(1 + ns)])
        st = dict(zip(stat_names, (float(v) for v in t[-ns:])))
        seen.add((label, ch, fn))
        if label not in acc or ch not in edges or fn not in filters:
            continue
        e = edges[ch]
        j = int(round((x_lo - e[0]) / (e[1] - e[0])))
        if not (0 <= j < e.size - 1 and abs(e[j] - x_lo) < 1e-3):
            raise ValueError(f"{path}: bin x_lo={x_lo} of {label} ch{ch} does not match the "
                             f"current x.range / x.bin_width; use the settings of the run "
                             f"that wrote the table")
        m = st["mean"]
        ss = n * st["rms"] ** 2 if "rms" in st else n * (st["std"] ** 2 + m * m)
        a = acc[label][ch][fn]
        a["n"][j], a["s"][j], a["ss"][j] = n, n * m, ss
    for lab in labels:                          # everything asked for must be in the table
        for ch in channels:
            for fn in filters:
                if (lab, ch, fn) not in seen:
                    have = sorted({(l, c) for l, c, _ in seen})
                    raise KeyError(f"{path}: no rows for experiment '{lab}', ch{ch}, "
                                   f"filter '{fn}' (table has experiment/channel {have})")
    print(f"read {len(rows)} bins from {path}")
    return {lab: (acc[lab], edges) for lab in labels}, ncyc


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1]) as f:
        cfg = yaml.safe_load(f)

    channels = [int(c) for c in cfg.get("channels", [8, 9, 10, 13])]
    filters = cfg.get("filters") or {"all": {"label": "all valid obs", "conditions": []}}
    for cv in (cfg.get("plot", {}) or {}).get("curves") or []:
        if cv["filter"] not in filters:
            raise KeyError(f"curve filter '{cv['filter']}' not defined under filters")
    need = needed_inputs(cfg)
    global CA_METHOD
    CA_METHOD = ca_method(cfg)
    method, fixed = clr_settings(cfg)
    ctxt, ctag = clr_text(cfg, channels) if "clr" in need else ("", "")
    if "clr" in need and method == "fixed":
        miss = [ch for ch in channels if ch not in fixed]
        if miss:
            raise KeyError(f"ca.fixed_bclr has no value for channel(s) {miss}")
    cycles = build_cycles(cfg["cycles"])
    exps = normalize_experiments(cfg)
    btxt, btag = bias_text(cfg)
    print(f"cycles requested: {len(cycles)} ({cycles[0]} -> {cycles[-1]})\n{btxt}")
    if ctxt:
        print(ctxt)

    ocfg = cfg.get("output", {}) or {}
    odir = ocfg.get("dir", "./figs")
    os.makedirs(odir, exist_ok=True)
    base = os.path.join(odir, f"{ocfg.get('prefix', 'ahi')}_OmB-vs-{cfg['x']['var']}{ctag}_{btag}_"
                              f"{cycles[0]}-{cycles[-1]}_{cfg.get('lead', 0)}hr")

    icfg = cfg.get("input", {}) or {}
    from_table = bool(icfg.get("from_table", False))
    if from_table:
        # fast path: the binned numbers of an earlier run, no obsout files are read
        table = icfg.get("table") or f"{base}.txt"
        results, ncyc = read_table(table, cfg, exps, channels, filters)
        ncyc = "?" if ncyc is None else ncyc
    else:
        results, ncyc = {}, 0
        for exp in exps:
            acc, edges, nused = collect(cfg, exp, cycles, channels, filters, need)
            results[exp["label"]] = (acc, edges)
            ncyc = max(ncyc, nused)

    models = error_models(results, exps, channels, cfg)
    fs = fit_summary(models, exps, channels)
    if fs:
        print(fs)
    fig = plot(results, exps, channels, cfg, filters, ncyc, models)
    out = f"{base}.{ocfg.get('format', 'png')}"
    fig.savefig(out, dpi=int(ocfg.get("dpi", 150)))
    plt.close(fig)
    print(f"saved {out}")
    if from_table:
        # keep the input table untouched; new fitted values go to a separate file
        if fs:
            with open(f"{base}_fit.txt", "w") as f:
                f.write(f"# error-model fit from {table}\n{fs}\n")
            print(f"saved {base}_fit.txt")
    elif ocfg.get("table", True):
        write_table(f"{base}.txt", results, exps, channels, cfg, filters, models, ncyc)
        print(f"saved {base}.txt")


if __name__ == "__main__":
    main()
