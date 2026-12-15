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

Output (<tag> = BC|noBC|BC-<source tag>_<first cycle>-<last cycle>_<lead>hr):
  <prefix>_OmB-vs-<xvar>_<tag>.<fmt>   rows = experiments, columns = channels
  <prefix>_OmB-vs-<xvar>_<tag>.txt     the binned numbers behind the figure (and the
                                       fitted error model, if any)

Density plot (plot.density.enabled), after Okamoto (2017, Figs 3-4):
  <prefix>_<xvar><ca tag>-OmB_<tag>.<fmt>   x variable (x.var, default CA) vs O-B for
                                           the samples of one filter (plot.density.filter),
                                           coloured by log10(number per bin); its 2-D
                                           counts go to <...>.npz for re-plotting

Normalized O-B histogram (plot.normalized_omb.enabled), moved from plot_omb_dist:
  <prefix>_NormOmB-<err>_<BC|noBC>_<cycles>_<lead>hr.<fmt>   PDF of O-B / sigma for the
                                           samples of one filter, one panel per channel,
                                           experiments overlaid, N(0,1) for reference;
                                           sigma (normalized_omb.error): EffectiveError
                                           of the file (-EffErr), or the ramp error model
                                           in x.var: yaml values (-ramp-<x>) or fitted
                                           (-rampfit-<x>, second pass over the files);
                                           counts go to <...>.npz

Black line (plot.error_model): piecewise-linear error model (Okamoto 2017 Eq. 4, UFO
ObsErrorModelRamp) from the 4 values in the yaml (mode: manual), fitted to the
binned O-B SD of each panel (mode: auto, see fit_ramp), or both.

Fast re-plotting (input.from_table: true): instead of the obsout files, read the .txt
table of an earlier run (default: the table this yaml writes) and rebuild the per-bin
statistics from it (the density and normalized O-B plots from their .npz, if any); plot settings, curves and the error model / fit can be changed
freely, x.range / x.bin_width / filters must stay as in that run. The table is not
rewritten; new fitted values go to <...>_fit.txt.

Extending:
  * a new x variable / filter variable -> add a function with @register_var
  * a new sample filter type           -> add a function with @register_filter
  * a new statistic                    -> add a function with @register_stat
  * a new bias source (bias.source)    -> add a function with @register_bias_source
  The yaml refers to them by the registered name.

Usage:
  python plot_omb_binned.py plot_omb_binned.yaml
"""
import copy
import os
import re
import sys
import textwrap
import time
from datetime import datetime, timedelta

import numpy as np
import yaml
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap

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


# ---- bias correction --------------------------------------------------------
# Model BT without bias correction (raw) always removes the bias already in the file:
#   raw = hofx - <bias.group>  if bias.hofx_includes_bias, else hofx.
# The bias-corrected model BT adds the bias of bias.source to raw:
#   file    -> the file's <bias.group> (as applied in the run that wrote the obsout)
#   offline -> coefficients of offline_bias_estimate (satbias h5) x predictors of the
#              file (bias.offline; file names BC-<bias.offline.tag, default offline>)
# New sources -> add a function with @register_bias_source.
BIAS_SOURCES = {}   # name -> (func(f, path, cfg) -> (nlocs, nchans) bias or None,
#                              text: str with {group} or func(cfg) -> str)


def register_bias_source(name, text):
    def deco(fn):
        BIAS_SOURCES[name] = (fn, text)
        return fn
    return deco


def _read_group(f, group):
    key = f"{group}/{GROUP_VAR}"
    return np.asarray(f[key][:], dtype=np.float64) if key in f else None


@register_bias_source("file", "obsout {group}")
def _bias_file(f, path, cfg):
    """the bias stored in the obsout file (bias.group, default ObsBias)"""
    return _read_group(f, bias_settings(cfg)[1])


# ---- bias.source: offline ---------------------------------------------------
# bias = sum_k beta_k(channel) * p_k, with beta from a satbias h5 written by
# offline_bias_estimate (BiasCoefficients/<name>) and the predictors p_k from the obsout
# file. bias.offline.predictors has the syntax of offline_bias_estimate's `predictors`:
#   constantPredictor | lapseRate | MetaData/sensorZenithAngle    (group or variable path)
#   {var: ..., name: ...}
#   {compute: ca, method, s26_bclr, clear_sky_group, fixed_bclr, power, name}
# and gives the same coefficient names. Left out: every coefficient of the satbias file,
# read from the obsout group <name>Predictor.
_OFFLINE_CACHE = {}
_OFFLINE_WARNED = set()


def offline_settings(cfg):
    o = (cfg.get("bias", {}) or {}).get("offline") or {}
    if not o.get("satbias"):
        raise KeyError("bias.source: offline needs bias.offline.satbias (the satbias h5 "
                       "written by offline_bias_estimate)")
    return o


def offline_path(cfg, template, experiment):
    """placeholders {root} {experiment} {lead} {cycle} and the keys under `templates`"""
    return str(template).format(root=cfg.get("root", ""), experiment=experiment,
                                lead=cfg.get("lead", 0), cycle=cfg.get("_cycle", ""),
                                **dict(cfg.get("templates") or {}))


def read_satbias(path):
    """(channels, {coefficient name: beta per channel}) of a satbias h5, read once"""
    if path not in _OFFLINE_CACHE:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"bias.offline.satbias: no file {path}")
        with h5py.File(path, "r") as f:
            chans = [int(c) for c in f["Channel"][:]]
            beta = {k: np.asarray(f["BiasCoefficients"][k][0, :], dtype=np.float64)
                    for k in f["BiasCoefficients"]}
        _OFFLINE_CACHE[path] = (chans, beta)
        print(f"offline bias coefficients from {path}: {', '.join(beta)}")
    return _OFFLINE_CACHE[path]


def read_tlapmean(path):
    """{channel: tlapmean} from lines '<instrument> <channel> <value>'; {} if no file"""
    out = {}
    if path and os.path.isfile(path):
        with open(path) as f:
            for line in f:
                p = line.split()
                if len(p) >= 3:
                    out[int(p[1])] = float(p[2])
    elif path:
        print(f"WARNING: tlapmean file {path} not found, taken as 0")
    return out


def _offline_var_name(var):
    base = var.rstrip("/").split("/")[-1]
    return base[:-len("Predictor")] if base.endswith("Predictor") and base != "Predictor" else base


def _offline_ca_bclr(p):
    """(method, bclr source) of a computed CA predictor (as ca.method / ca.s26_bclr)"""
    m = str(p.get("method", "O14")).upper()
    if m not in CA_METHODS:
        raise ValueError(f"bias.offline.predictors: ca method must be one of "
                         f"{list(CA_METHODS)}, not {m}")
    if m == "O14":
        return m, "clear_sky_hofx"
    if m == "H16":
        return m, "fixed"
    s = str(p.get("s26_bclr", "clear_sky_hofx")).lower()
    if s not in ("clear_sky_hofx", "fixed"):
        raise ValueError(f"bias.offline.predictors: s26_bclr must be clear_sky_hofx or fixed, not {s}")
    return m, s


# default name of a computed predictor -> its name before the UFO names (older satbias files)
_OFFLINE_LEGACY = {}


def _offline_ca_cloud(p):
    """cloud of a computed CA predictor: both (combined by the method) | model | obs"""
    cloud = str(p.get("cloud", "both")).lower()
    if cloud not in ("both", "model", "obs"):
        raise ValueError(f"bias.offline.predictors: ca cloud must be both, model or obs, not {cloud}")
    return cloud


_TENT_KEYS = ("n", "max", "_j", "power")


def _offline_tent_cloud(p):
    """CA settings of a tent predictor (cloud defaults to model, as offline_bias_estimate)"""
    q = {k: v for k, v in p.items() if k not in _TENT_KEYS}
    q.setdefault("cloud", "model")
    return q


def _offline_ca_name(q):
    """default name of a computed CA predictor (as offline_bias_estimate)"""
    m, bclr = _offline_ca_bclr(q)
    power = int(q.get("power", 1))
    cloud = _offline_ca_cloud(q)
    order = f"_order_{power}" if power != 1 else ""
    legacy = (f"ca_{m}" + ("_fixedBclr" if m == "S26" and bclr == "fixed" else "")
              + (f"_{cloud}" if cloud != "both" else "") + order)
    name = ("SymmCldImpact" + order if cloud == "both" and m in ("O14", "H16") else
            "ModelCldImpact" + order if cloud == "model" else legacy)
    return name, legacy


def _offline_tent_items(p, name=None):
    """[(name_j, ("tent", params_j))] of one tent item: n tents <cloud name>_tent_<j>"""
    if "n" not in p or "max" not in p:
        raise ValueError("bias.offline.predictors: tent needs n and max (per channel)")
    if "power" in p:
        raise ValueError("bias.offline.predictors: no power for tents")
    base = name or _offline_ca_name(_offline_tent_cloud(p))[0] + "_tent"
    return [(f"{base}_{j}", ("tent", dict(p, _j=j))) for j in range(1, int(p["n"]) + 1)]


def _offline_tent_max(p, chan_list):
    mx = p["max"]
    if isinstance(mx, dict):
        mx = {int(k): float(v) for k, v in mx.items()}
        return np.array([mx.get(ch, np.nan) for ch in chan_list])[None, :]
    return np.full((1, len(chan_list)), float(mx))


def tent_basis(x, j, n, xmax):
    """tent j (1..n): 1 - |x - c_j| / d, c_j = j d, d = xmax / n; the last tent rises from
    c_(n-1) to xmax and stays 1 above (Hu & Tong 2026, eqs. 11-13; as offline_bias_estimate)"""
    d = xmax / n
    if j < n:
        return np.maximum(0.0, 1.0 - np.abs(x - j * d) / d)
    return np.clip((x - (n - 1) * d) / d, 0.0, 1.0)


def offline_predictors(cfg, coef_names):
    """[(coefficient name, source)]; source = obsout variable (str) or ('ca', params)"""
    spec = offline_settings(cfg).get("predictors")
    if spec is None:
        return [(n, n + "Predictor") for n in coef_names]
    out = []
    for item in spec:
        if isinstance(item, dict) and "compute" in item:
            p = dict(item)
            kind = str(p.pop("compute")).lower()
            name = p.pop("name", None)
            if kind == "tent":
                out += _offline_tent_items(p, name)
                continue
            if kind != "ca":
                raise ValueError(f"bias.offline.predictors: unknown computed predictor '{kind}' "
                                 "(available: ca, tent)")
            m, bclr = _offline_ca_bclr(p)
            power = int(p.get("power", 1))
            default, legacy = _offline_ca_name(p)
            if name is None:
                # as offline_bias_estimate: UFO names SymmCldImpact / ModelCldImpact
                name = default
                if name != legacy:
                    _OFFLINE_LEGACY[str(name)] = legacy
            out.append((str(name), ("ca", p)))
        elif isinstance(item, dict):
            var = str(item["var"])
            out.append((str(item.get("name") or _offline_var_name(var)), var))
        else:
            out.append((_offline_var_name(str(item)), str(item)))
    names = [n for n, _ in out]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"bias.offline.predictors: names {dup} appear more than once; set `name`")
    return out


def _offline_read_var(f, var, nch):
    """(nlocs, nchans) values of an obsout group (its first variable) or variable path"""
    if var not in f and var + "Predictor" in f:
        var += "Predictor"
    if var not in f:
        raise KeyError(f"bias.offline predictor {var} not in {f.filename}")
    obj = f[var]
    if isinstance(obj, h5py.Group):
        obj = obj[list(obj.keys())[0]]
    v = np.asarray(obj[...], dtype=np.float64)
    if v.ndim == 1:
        v = np.broadcast_to(v[:, None], (v.shape[0], nch))
    return np.where(_ok(v), v, np.nan)


def _offline_ca(f, p, cfg, chan_list):
    """computed CA predictor, from O, B = raw model BT and Bclr (as offline_bias_estimate)"""
    m, bclr = _offline_ca_bclr(p)
    _, group, incl, _ = bias_settings(cfg)
    o = _read_group(f, "ObsValue")
    b = _read_group(f, "hofx")
    bias = _read_group(f, group)
    if incl and bias is not None:
        b = b - bias
    if bclr == "clear_sky_hofx":
        c = _read_group(f, p.get("clear_sky_group", "ClearSkyHofX"))
        if c is None:
            raise KeyError(f"{p.get('clear_sky_group', 'ClearSkyHofX')} (clear-sky BT) not in "
                           f"{f.filename}")
    else:
        fixed = {int(k): float(v) for k, v in (p.get("fixed_bclr") or DEFAULT_FIXED_BCLR).items()}
        c = np.array([fixed.get(ch, np.nan) for ch in chan_list])[None, :]
    o, b, c = (np.where(_ok(a), a, np.nan) for a in (o, b, c))
    cloud = _offline_ca_cloud(p)
    ca = (np.maximum(c - b, 0.0) if cloud == "model" else
          np.maximum(c - o, 0.0) if cloud == "obs" else compute_ca(b, o, c, m))
    return ca ** int(p.get("power", 1))


def offline_check(cfg, experiment, channels):
    """satbias path, coefficients and lapseRate shift for one experiment; checks that
    every predictor has a coefficient and every plotted channel is in the satbias file"""
    o = offline_settings(cfg)
    path = offline_path(cfg, o["satbias"], experiment)
    chans, beta = read_satbias(path)
    preds = offline_predictors(cfg, list(beta))
    for n, _ in preds:
        old = _OFFLINE_LEGACY.get(n)
        if n not in beta and old in beta:
            if (path, n) not in _OFFLINE_WARNED:
                _OFFLINE_WARNED.add((path, n))
                print(f"Note: {n} not in {path}, use its coefficients under the earlier name {old}")
            beta = dict(beta)
            beta[n] = beta.pop(old)
    missing = [n for n, _ in preds if n not in beta]
    if missing:
        raise KeyError(f"bias.offline: no coefficients for predictors {missing} in {path} "
                       f"(has {list(beta)})")
    unused = [k for k in beta if k not in [n for n, _ in preds]]
    if unused and (path, "unused") not in _OFFLINE_WARNED:
        _OFFLINE_WARNED.add((path, "unused"))
        print(f"WARNING: coefficients {unused} of {path} not used (not in bias.offline.predictors)")
    nochan = [ch for ch in channels if ch not in chans]
    if nochan:
        raise KeyError(f"bias.offline: channels {nochan} not in {path} (has {chans})")
    tl = o.get("tlapmean") or {}
    shift = None
    if tl.get("output"):
        names = [n for n, _ in preds]
        if "lapseRate_order_2" in names and "lapseRate" not in names:
            raise KeyError("bias.offline.tlapmean: lapseRate_order_2 needs lapseRate in predictors")
        tin = read_tlapmean(offline_path(cfg, tl["input"], experiment) if tl.get("input") else None)
        tout = read_tlapmean(offline_path(cfg, tl["output"], experiment))
        shift = {ch: tin.get(ch, 0.0) - tout.get(ch, 0.0) for ch in chans}
    return path, chans, beta, preds, shift


def _short_names(names):
    """tents <base>_tent_1 ... _tent_n shown as <base>_tent_1…n"""
    out, tents = [], {}
    for n in names:
        m = re.fullmatch(r"(.+_tent)_(\d+)", n)
        if m:
            if m.group(1) not in tents:
                tents[m.group(1)] = []
                out.append(m.group(1))
            tents[m.group(1)].append(int(m.group(2)))
        else:
            out.append(n)
    return [f"{n}_{min(tents[n])}…{max(tents[n])}" if n in tents else n for n in out]


def offline_text(cfg):
    o = offline_settings(cfg)
    names = _short_names([n for n, _ in offline_predictors(cfg, [])]) \
        if o.get("predictors") is not None else ["all in file"]
    tl = ", tlapmean updated" if (o.get("tlapmean") or {}).get("output") else ""
    return f"offline β ({os.path.basename(str(o['satbias']))}) × predictors ({', '.join(names)}){tl}"


def offline_terms(f, cfg, with_values=False):
    """[(coefficient name, beta_k * p_k as (nlocs, nchans) in obsout channel order)] with
    the coefficients of bias.offline (experiment / cycle from cfg _experiment / _cycle);
    with_values: [(name, beta_k * p_k, p_k)], for a tent the cloud effect instead of p_k"""
    sb, chans, beta, preds, shift = offline_check(cfg, cfg.get("_experiment", ""), [])
    chan_list = [int(c) for c in f["Channel"][:]]
    nch = len(chan_list)
    idx = [chans.index(ch) if ch in chans else None for ch in chan_list]

    def coef(name):     # per obsout channel; NaN for channels not in the satbias file
        return np.array([beta[name][j] if j is not None else np.nan for j in idx])

    values, proxy, cache = {}, {}, {}
    for name, src in preds:
        if isinstance(src, tuple) and src[0] == "tent":
            q = _offline_tent_cloud(src[1])
            key = tuple(sorted((k, str(v)) for k, v in q.items()))
            if key not in cache:                    # the cloud effect once for all tents
                cache[key] = _offline_ca(f, q, cfg, chan_list)
            proxy[name] = cache[key]
            values[name] = tent_basis(cache[key], int(src[1]["_j"]), int(src[1]["n"]),
                                      _offline_tent_max(src[1], chan_list))
        elif isinstance(src, tuple):
            values[name] = _offline_ca(f, src[1], cfg, chan_list)
        else:
            values[name] = _offline_read_var(f, src, nch)
    if shift is not None:
        # obsout lapseRate = tlapse - tlapmean input; the coefficients were fitted with
        # tlapse - tlapmean output (tlapmean.update of offline_bias_estimate)
        s = np.array([shift.get(ch, 0.0) for ch in chan_list])[None, :]
        if "lapseRate" in values:
            t = values["lapseRate"] + s
            values["lapseRate"] = t
            if "lapseRate_order_2" in values:
                values["lapseRate_order_2"] = t ** 2
    if with_values:
        return [(name, values[name] * coef(name)[None, :], proxy.get(name, values[name]))
                for name, _ in preds]
    return [(name, values[name] * coef(name)[None, :]) for name, _ in preds]


@register_bias_source("offline", offline_text)
def _bias_offline(f, path, cfg):
    """sum_k beta_k * p_k with offline_bias_estimate coefficients (bias.offline)"""
    terms = offline_terms(f, cfg)
    return sum(t for _, t in terms) if terms else None


def bias_settings(cfg):
    """(bias_correction, file bias group, hofx_includes_bias, bias source)"""
    b = cfg.get("bias", {}) or {}
    source = str(b.get("source", "file"))
    if source not in BIAS_SOURCES:
        raise ValueError(f"bias.source must be one of {list(BIAS_SOURCES)}, not {source!r}")
    return (bool(cfg.get("bias_correction", True)), b.get("group", "ObsBias"),
            bool(b.get("hofx_includes_bias", True)), source)


def compare_nobc(cfg):
    """bias.compare_nobc (only with bias_correction: true): also draw the O-B without
    bias correction (dashed, lighter) in all figures"""
    bc = bool(cfg.get("bias_correction", True))
    return bc and bool((cfg.get("bias", {}) or {}).get("compare_nobc", False))


def nobc_text(cfg, prefix="dashed (lighter): "):
    """title note for the dashed noBC lines ("" without bias.compare_nobc)"""
    if not compare_nobc(cfg):
        return ""
    _, group, incl, _ = bias_settings(cfg)
    return f"{prefix}without bias correction ({'hofx − ' + group if incl else 'hofx'})"


def bias_text(cfg):
    """(title text, file-name tag): BC (file bias), BC-<source> (other source) or noBC"""
    bc, group, incl, source = bias_settings(cfg)
    if not bc:
        return f"model BT NOT bias-corrected ({'hofx − ' + group if incl else 'hofx'})", "noBC"
    if source == "file":
        return f"model BT bias-corrected ({'hofx' if incl else 'hofx + ' + group})", "BC"
    raw = f"hofx − {group}" if incl else "hofx"
    text = BIAS_SOURCES[source][1]
    btxt = text(cfg) if callable(text) else text.format(group=group)
    tag = (cfg.get("bias", {}) or {}).get(source, {}) or {}
    tag = tag.get("tag", source) if isinstance(tag, dict) else source
    return f"model BT bias-corrected ({raw} + bias from {btxt})", f"BC-{tag}"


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
    bc, bgroup, incl, source = bias_settings(cfg)
    with h5py.File(path, "r") as f:
        chan_list = np.asarray(f["Channel"][:]).astype(int)
        obs = np.asarray(f["ObsValue/" + GROUP_VAR][:], dtype=np.float64)
        hofx = np.asarray(f["hofx/" + GROUP_VAR][:], dtype=np.float64)
        err = np.asarray(f["EffectiveError/" + GROUP_VAR][:], dtype=np.float64)
        qc = np.asarray(f["EffectiveQC/" + GROUP_VAR][:])
        bkey = f"{bgroup}/{GROUP_VAR}"
        bias = _read_group(f, bgroup)               # bias already in the file
        if bias is None:
            if bc and not incl and source == "file":
                raise KeyError(f"bias_correction: true needs {bkey} in {path} "
                               f"(or set bias_correction: false)")
            if not getattr(read_file, "_warned", False):
                print(f"WARNING: no {bkey} in {path}: bias taken as 0")
                read_file._warned = True
        # bias to apply for the bias-corrected model BT (bias.source)
        bsrc = None
        if bc and source != "file":
            bsrc = BIAS_SOURCES[source][0](f, path, cfg)
            if bsrc is None:
                raise KeyError(f"bias.source {source}: no bias for {path}")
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
        h_raw = h - b if incl else h                # without bias correction
        if bsrc is None:                            # bias.source: file
            h_bc = h if incl else h + b
        else:
            h_bc = h_raw + np.where(_ok(bsrc[:, i]), bsrc[:, i], np.nan)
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


def new_dacc(dens, ch):
    """2-D counts of (x, O-B) plus totals for the panel statistics"""
    return {"H": np.zeros((dens["xe"][ch].size - 1, dens["ye"][ch].size - 1)),
            "n": 0.0, "s": 0.0, "ss": 0.0, "sx": 0.0, "nmiss": 0.0}


def accumulate_density(dacc, dens, ch, x, omb, mask):
    fin = mask & np.isfinite(x)
    dacc["H"] += np.histogram2d(x[fin], omb[fin], bins=[dens["xe"][ch], dens["ye"][ch]])[0]
    dacc["n"] += fin.sum()
    dacc["s"] += omb[fin].sum()
    dacc["ss"] += (omb[fin] ** 2).sum()
    dacc["sx"] += x[fin].sum()
    dacc["nmiss"] += (mask & ~np.isfinite(x)).sum()     # e.g. no Bclr


def new_nacc(nspec):
    """normalized O-B histogram: counts inside hist_range, below / above it, totals"""
    return {"cnt": np.zeros(nspec["edges"].size - 1), "under": 0.0, "over": 0.0,
            "n": 0.0, "s": 0.0, "ss": 0.0, "ramp": np.full(4, np.nan)}


def nomb_sigma(nspec, d, x, ch):
    """sigma for O-B / sigma: EffectiveError (error: file) or ramp(x) with the
    parameters in nspec["params"][ch] (error: manual, or auto after the fit)"""
    if nspec["error"] == "file":
        return d["err"]
    spec = (nspec.get("params") or {}).get(ch)
    if not spec:
        return np.full(x.shape, np.nan)
    return ramp(x, spec)


def accumulate_nomb(nacc, nspec, omb, err, mask):
    """O-B / sigma of the masked points with a valid sigma > 0"""
    m = mask & _ok(err) & (err > 0.0)
    z = omb[m] / err[m]
    e = nspec["edges"]
    nacc["cnt"] += np.histogram(z, bins=e)[0]
    nacc["under"] += (z < e[0]).sum()
    nacc["over"] += (z > e[-1]).sum()
    nacc["n"] += z.size
    nacc["s"] += z.sum()
    nacc["ss"] += (z * z).sum()


def collect(cfg, exp, cycles, channels, filters, need, dens=None, nspec=None, note=""):
    """{ch: {filter: acc}} for one experiment over all cycles (+ {ch: dacc} for the
    density plot if dens, {ch: nacc} for the normalized O-B histogram if nspec, and the
    same binned / normalized O-B accumulators without bias correction if
    bias.compare_nobc); one log line per file (time stamp, read / binning seconds)"""
    cfg = dict(cfg, _experiment=exp["name"])      # e.g. {experiment} in bias.offline paths
    templates = dict(cfg.get("templates", {}) or {})
    xvar = cfg["x"]["var"]
    edges = {ch: x_edges(cfg, ch) for ch in channels}
    acc = {ch: {fn: new_acc(edges[ch].size - 1) for fn in filters} for ch in channels}
    dacc = {ch: new_dacc(dens, ch) for ch in channels} if dens else None
    do_n = bool(nspec) and (nspec["error"] == "file" or nspec.get("params") is not None)
    nacc = {ch: new_nacc(nspec) for ch in channels} if do_n else None
    if do_n and nspec["error"] != "file":
        for ch in channels:
            spec = nspec["params"].get(ch)
            if spec:
                nacc[ch]["ramp"] = np.array([float(spec[k]) for k in RAMP_KEYS])
    nobc = compare_nobc(cfg)       # same samples, O-B with the raw model BT
    acc_nb = ({ch: {fn: new_acc(edges[ch].size - 1) for fn in filters} for ch in channels}
              if nobc else None)
    nacc_nb = ({ch: new_nacc(nspec) for ch in channels}
               if nobc and nacc is not None else None)
    used, missing = [], []
    for cyc in cycles:
        path = cfg["path_template"].format(root=cfg.get("root", ""), experiment=exp["name"],
                                           cycle=cyc, lead=cfg.get("lead", 0), **templates)
        if not os.path.isfile(path):
            if cfg.get("skip_missing", True):
                missing.append(cyc)
                continue
            raise FileNotFoundError(path)
        t0 = time.time()
        cfg["_cycle"] = cyc                        # e.g. {cycle} in bias.offline.satbias
        data = read_file(path, channels, cfg, need)
        t1 = time.time()
        for ch, d in data.items():
            x = get_var(d, xvar)
            e = edges[ch]
            inside = np.isfinite(x) & (x >= e[0]) & (x <= e[-1])
            xbin = np.clip(np.searchsorted(e, x, side="right") - 1, 0, e.size - 2)
            omb = d["obs"] - d["hofx"]
            omb_nb = d["obs"] - d["hofx_raw"] if nobc else None
            for fn, fspec in filters.items():
                m = filter_mask(d, fspec.get("conditions"))
                accumulate(acc[ch][fn], xbin, omb, inside & m)
                if acc_nb is not None:
                    accumulate(acc_nb[ch][fn], xbin, omb_nb, inside & m)
                if dacc is not None and fn == dens["filter"]:
                    accumulate_density(dacc[ch], dens, ch, x, omb, m)
                if nacc is not None and fn == nspec["filter"]:
                    sig = nomb_sigma(nspec, d, x, ch)
                    accumulate_nomb(nacc[ch], nspec, omb, sig, m)
                    if nacc_nb is not None:
                        accumulate_nomb(nacc_nb[ch], nspec, omb_nb, sig, m)
        used.append(cyc)
        nvalid = sum(d["obs"].size for d in data.values())
        print(f"[{time.strftime('%H:%M:%S')}] [{exp['label']}]{note} file {len(used)}: "
              f"read {t1 - t0:.1f} s, bins {time.time() - t1:.1f} s, valid {nvalid} "
              f"(location x channel): {path}", flush=True)
    print(f"[{exp['label']}] cycles used: {len(used)}, missing: {len(missing)}")
    if missing:
        print(f"[{exp['label']}]   missing: {' '.join(missing)}")
    return acc, edges, len(used), dacc, nacc, acc_nb, nacc_nb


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


def wrapped_suptitle(fig, text, fontsize=10.5):
    """suptitle with every line wrapped to the figure width (long bias / CA texts)"""
    width = max(40, int(fig.get_figwidth() * 72.0 / (0.55 * fontsize)))
    lines = [textwrap.fill(ln, width, break_on_hyphens=False, break_long_words=False)
             for ln in text.split("\n")]
    return fig.suptitle("\n".join(lines), fontsize=fontsize)


NOBC_DASH = (0, (4, 2))   # dashed noBC lines (bias.compare_nobc)
NOBC_ALPHA = 0.5


def plot(results, exps, channels, cfg, filters, ncyc, models, results_nb=None):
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
                if results_nb is not None:        # conditional mean without BC
                    st = next((t for t in stats if t["name"] == "mean"), {"name": "mean"})
                    y = stat_values(results_nb[exp["label"]][ch][cv["filter"]], "mean", min_count)
                    (line,) = ax.plot(xc, y, color=st.get("color", default_colors["mean"]),
                                      lw=cv.get("linewidth", lws[k % 4]), ls=NOBC_DASH,
                                      alpha=NOBC_ALPHA)
                    handles.setdefault(f"{st.get('label', 'mean')} noBC: {fl}", line)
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
    wrapped_suptitle(fig, f"AHI Himawari-9 O−B statistics vs {xvar}  ({ncyc} cycles, lead "
                 f"{cfg.get('lead', 0)}h)\n{bias_text(cfg)[0]};  {xvar} bins {bw:g} K;  "
                 f"stats shown where N ≥ {min_count}{ctxt}"
                 + (f"\n{nobc_text(cfg)}" if results_nb is not None else ""), fontsize=10.5)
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


NOBC_SUFFIX = "_noBC"     # filter column of the noBC rows in the .txt table


def write_table(path, results, exps, channels, cfg, filters, models, ncyc, results_nb=None):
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
        if results_nb is not None:
            f.write(f"# rows with filter <name>{NOBC_SUFFIX}: same samples, O−B {nobc_text(cfg, '')}\n")
        f.write(f"{'experiment':<16s}{'ch':>4s} {'filter':<12s}{'x_lo':>8s}{'x_hi':>8s}"
                f"{'N':>12s}" + "".join(f"{s:>10s}" for s in stat_names) + "\n")
        for exp in exps:
            acc, edges = results[exp["label"]]
            for ch in channels:
                e = edges[ch]
                rows = [(fn, acc[ch][fn]) for fn in filters]
                if results_nb is not None:
                    rows += [(fn + NOBC_SUFFIX, results_nb[exp["label"]][ch][fn]) for fn in filters]
                for fn, a in rows:
                    vals = {s: stat_values(a, s, 1) for s in stat_names}
                    for j in range(e.size - 1):
                        if a["n"][j] == 0:
                            continue
                        f.write(f"{exp['label']:<16s}{ch:>4d} {fn:<12s}{e[j]:>8.2f}"
                                f"{e[j + 1]:>8.2f}{int(a['n'][j]):>12d}"
                                + "".join(f" {vals[s][j]:>9.6g}" for s in stat_names) + "\n")


def read_table(path, cfg, exps, channels, filters, want_nb=False):
    """Rebuild the per-bin accumulators (n, sum, sum of squares) from a table written by
    write_table, instead of reading the obsout files. Bins are matched to the edges of
    the current x settings (x.range / x.bin_width must be the same as in the run that
    wrote the table). Returns ({label: (acc, edges)}, number of cycles or None,
    {label: acc without BC} or None if not wanted / not in the table)."""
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
    acc_nb = {lab: {ch: {fn: new_acc(edges[ch].size - 1) for fn in filters} for ch in channels}
              for lab in labels}
    ns = len(stat_names)
    seen = set()
    for t in rows:
        label = " ".join(t[:-(5 + ns)])
        ch, fn = int(t[-(5 + ns)]), t[-(4 + ns)]
        x_lo, n = float(t[-(3 + ns)]), float(t[-(1 + ns)])
        st = dict(zip(stat_names, (float(v) for v in t[-ns:])))
        seen.add((label, ch, fn))
        target = acc
        if fn.endswith(NOBC_SUFFIX) and fn[:-len(NOBC_SUFFIX)] in filters:
            target, fn = acc_nb, fn[:-len(NOBC_SUFFIX)]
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
        a = target[label][ch][fn]
        a["n"][j], a["s"][j], a["ss"][j] = n, n * m, ss
    for lab in labels:                          # everything asked for must be in the table
        for ch in channels:
            for fn in filters:
                if (lab, ch, fn) not in seen:
                    have = sorted({(l, c) for l, c, _ in seen})
                    raise KeyError(f"{path}: no rows for experiment '{lab}', ch{ch}, "
                                   f"filter '{fn}' (table has experiment/channel {have})")
    print(f"read {len(rows)} bins from {path}")
    nb = None
    if want_nb:
        if any(fn.endswith(NOBC_SUFFIX) for _, _, fn in seen):
            nb = acc_nb
        else:
            print(f"WARNING: {path} has no noBC rows (written without bias.compare_nobc): "
                  "noBC lines skipped")
    return {lab: (acc[lab], edges) for lab in labels}, ncyc, nb


# ---------------------------------------------------------------------------
# Density plot of x (default CA) and O-B (Okamoto 2017, Figs 3-4)
# ---------------------------------------------------------------------------
# dark navy -> blue -> light blue -> cyan -> green -> yellow -> orange -> red -> dark red
OKAMOTO_COLORS = [
    "#1b1d5e", "#262f86", "#2e45a8", "#3560c4", "#3d7ad6", "#4b94df",
    "#5aaee0", "#6cc5d4", "#86d2a6", "#a8d86c", "#cbdc3c", "#ecd82a",
    "#f6ad25", "#f07b20", "#e2441c", "#b51d1d", "#7a1010",
]


def density_cmap(name):
    if name in (None, "okamoto"):
        return LinearSegmentedColormap.from_list("okamoto", OKAMOTO_COLORS)
    return plt.get_cmap(name)


def density_norm(dcfg, vmax, vmin_pos, normalize, cmap, step):
    """Discrete log10 colour levels, whole decades at both ends (0..4 in Okamoto).
    vmax / vmin_pos: largest / smallest non-empty bin over all panels."""
    vmin = dcfg.get("vmin", vmin_pos if normalize else 1.0)
    vmax = dcfg.get("vmax", vmax)
    if not np.isfinite(vmin) or vmax <= 0:
        vmin, vmax = 1.0, 10.0
    llo, lhi = np.floor(np.log10(vmin)), np.ceil(np.log10(vmax))
    if lhi <= llo:
        lhi = llo + 1.0
    levels = np.arange(llo, lhi + 0.5 * step, step)
    return llo, lhi, BoundaryNorm(levels, ncolors=cmap.N, clip=True)


def _smooth(H, passes):
    """3x3 box average repeated `passes` times (empty bins count as 0)"""
    A = np.nan_to_num(H, nan=0.0)
    for _ in range(int(passes)):
        P = np.pad(A, 1, mode="edge")
        A = sum(P[i:i + A.shape[0], j:j + A.shape[1]] for i in range(3) for j in range(3)) / 9.0
    return A


def contour_levels(dcfg, llo, lhi):
    """plot.density.contours: true -> every whole decade strictly between the colour-scale
    ends; a list -> these log10 values; false / [] -> none"""
    c = dcfg.get("contours", True)
    if c is True:
        return list(np.arange(llo + 1.0, lhi))
    if not c:
        return []
    return [float(v) for v in c]


def density_settings(cfg, filters, channels):
    """plot.density -> {cfg, filter, xe: {ch: edges}, ye: {ch: edges}, bw} or None if
    disabled. x range = x.range (one range or per channel); y (O-B) range =
    omb_range: [lo, hi] | {ch: [lo, hi]} | x (-> [-max|x|, +max|x|] of x.range per
    channel); bin_width on both axes"""
    dcfg = (cfg.get("plot", {}) or {}).get("density") or {}
    if not dcfg.get("enabled", False):
        return None
    fn = dcfg.get("filter", list(filters)[-1])
    if fn not in filters:
        raise KeyError(f"plot.density.filter '{fn}' not defined under filters")
    bw = float(dcfg.get("bin_width", 1.0))
    density_lines(dcfg)                         # check plot.density.lines early
    if "x_range" in dcfg:
        print("NOTE: plot.density.x_range is no longer used; the x range is x.range")
    xe, ye = {}, {}
    yr = dcfg.get("omb_range", [-50.0, 50.0])
    for ch in channels:
        xlo, xhi = [float(v) for v in per_channel(cfg["x"].get("range"), ch, [0.0, 60.0])]
        xe[ch] = np.arange(xlo, xhi + 0.5 * bw, bw)
        if isinstance(yr, str):
            if yr.lower() != "x":
                raise ValueError(f"plot.density.omb_range: [lo, hi], {{ch: [lo, hi]}} or x, "
                                 f"not {yr!r}")
            m = max(abs(xlo), abs(xhi))
            ylo, yhi = -m, m
        else:
            ylo, yhi = [float(v) for v in per_channel(yr, ch, [-50.0, 50.0])]
        ye[ch] = np.arange(ylo, yhi + 0.5 * bw, bw)
    return {"cfg": dcfg, "filter": fn, "bw": bw, "xe": xe, "ye": ye}


def save_counts(path, res, exps, channels, meta):
    """{label: {ch: {key: array}}} + meta arrays -> .npz"""
    arrays = dict(meta, labels=np.array([e["label"] for e in exps]),
                  channels=np.array(channels))
    for ie, exp in enumerate(exps):
        for ch in channels:
            for k, v in res[exp["label"]][ch].items():
                arrays[f"e{ie}_ch{ch}_{k}"] = np.asarray(v)
    np.savez_compressed(path, **arrays)


def load_counts(path, exps, channels, keys):
    z = np.load(path)
    labels = [str(v) for v in z["labels"]]
    out = {}
    for exp in exps:
        if exp["label"] not in labels:
            raise KeyError(f"{path}: no experiment '{exp['label']}' (has {labels})")
        ie = labels.index(exp["label"])
        out[exp["label"]] = {}
        for ch in channels:
            if f"e{ie}_ch{ch}_{keys[0]}" not in z:
                raise KeyError(f"{path}: no channel {ch}")
            out[exp["label"]][ch] = {k: z[f"e{ie}_ch{ch}_{k}"] for k in keys}
    return z, out


def save_density(path, dres, dens, exps, channels):
    arrays = {"filter": np.array(dens["filter"]),
              "labels": np.array([e["label"] for e in exps]), "channels": np.array(channels)}
    for ch in channels:
        arrays[f"xe_ch{ch}"] = dens["xe"][ch]
        arrays[f"ye_ch{ch}"] = dens["ye"][ch]
    for ie, exp in enumerate(exps):
        for ch in channels:
            for k, v in dres[exp["label"]][ch].items():
                arrays[f"e{ie}_ch{ch}_{k}"] = np.asarray(v)
    np.savez_compressed(path, **arrays)


def load_density(path, dens, exps, channels):
    """dres from a .npz of an earlier run; bins and filter must match the yaml"""
    z = np.load(path)
    same = lambda a, b: a.shape == b.shape and np.allclose(a, b)
    if any(f"{k}_ch{ch}" not in z or not same(z[f"{k}_ch{ch}"], dens[k][ch])
           for ch in channels for k in ("xe", "ye")):
        raise ValueError(f"{path}: density bins differ from x.range / plot.density omb_range "
                         "/ bin_width; use the settings of the run that wrote it")
    if str(z["filter"]) != dens["filter"]:
        raise ValueError(f"{path}: written for filter '{z['filter']}', not "
                         f"'{dens['filter']}' (plot.density.filter)")
    labels = [str(v) for v in z["labels"]]
    out = {}
    for exp in exps:
        if exp["label"] not in labels:
            raise KeyError(f"{path}: no experiment '{exp['label']}' (has {labels})")
        ie = labels.index(exp["label"])
        out[exp["label"]] = {}
        for ch in channels:
            if f"e{ie}_ch{ch}_H" not in z:
                raise KeyError(f"{path}: no channel {ch}")
            out[exp["label"]][ch] = {k: z[f"e{ie}_ch{ch}_{k}"] for k in new_dacc(dens, ch)}
    return out


def density_lines(dcfg):
    """plot.density.lines: statistics of O-B per x bin drawn on the density plot, e.g.
    [mean] or [{name: mean, color: k, label: conditional mean}, {name: std, color: m}]"""
    out = []
    for item in dcfg.get("lines", ["mean"]) or []:
        d = {"name": item} if isinstance(item, str) else dict(item)
        if d["name"] not in STATS:
            raise KeyError(f"plot.density.lines: unknown statistic '{d['name']}' "
                           f"(known: {', '.join(STATS)})")
        out.append(d)
    return out


def plot_density(dres, exps, channels, cfg, dens, filters, ncyc, results=None,
                 results_nb=None):
    """Density plot of x (x.var, default CA) and O-B after Okamoto (2017, QJRMS
    143:1517, Figs 3-4); colour = log10(number per bin). CA (ca.method) is computed
    without bias correction; O-B follows `bias_correction`. Rows = experiments,
    columns = channels; samples = filter plot.density.filter."""
    dcfg = dens["cfg"]
    xvar = cfg["x"]["var"]
    xname = cfg["x"].get("label", VARS[xvar][1]).replace(" (K)", "")
    bw = dens["bw"]
    normalize = bool(dcfg.get("normalize", False))
    cmap = density_cmap(dcfg.get("cmap", "okamoto"))
    step = float(dcfg.get("level_step", 0.25))
    bust = bool(dcfg.get("bust_lines", False))
    bfac = float(dcfg.get("bust_factor", 1.8))
    bca = float(dcfg.get("bust_ca_min", 3.0))
    show_stats = bool(dcfg.get("show_stats", True))
    nrows, ncols = len(exps), len(channels)
    figsize = dcfg.get("figsize", [3.6 * ncols + 0.4, 3.0 * nrows + 1.5])

    panels, vmax, vmin_pos = {}, 0.0, np.inf
    for exp in exps:
        for ch in channels:
            a = dres[exp["label"]][ch]
            H = np.array(a["H"], dtype=float)
            if normalize and a["n"] > 0:
                H = H / float(a["n"])
            H[H == 0] = np.nan
            if np.isfinite(H).any():
                vmax = max(vmax, np.nanmax(H))
                vmin_pos = min(vmin_pos, np.nanmin(H))
            panels[(exp["label"], ch)] = H
    llo, lhi, norm = density_norm(dcfg, vmax, vmin_pos, normalize, cmap, step)
    clev = contour_levels(dcfg, llo, lhi)
    ccol = dcfg.get("contour_color", "k")
    clw = float(dcfg.get("contour_linewidth", 0.7))
    csm = int(dcfg.get("contour_smooth", 1))
    lines = density_lines(dcfg) if results is not None else []
    min_count = int((cfg.get("plot", {}) or {}).get("min_count", 10))
    lcolors = {"mean": "k", "std": "m", "rms": "0.3"}
    handles = {}

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False,
                             constrained_layout=True)
    mesh = None
    letters = "abcdefghijklmnopqrstuvwxyz"
    for ie, exp in enumerate(exps):
        for ic, ch in enumerate(channels):
            ax = axes[ie][ic]
            a = dres[exp["label"]][ch]
            with np.errstate(divide="ignore", invalid="ignore"):
                logH = np.log10(panels[(exp["label"], ch)])
            xe, ye = dens["xe"][ch], dens["ye"][ch]
            xlo, xhi, ylo, yhi = xe[0], xe[-1], ye[0], ye[-1]
            mesh = ax.pcolormesh(xe, ye, logH.T, cmap=cmap, norm=norm, rasterized=True)
            if clev:                               # log10 contours, lightly smoothed
                Hs = _smooth(panels[(exp["label"], ch)], csm)
                with np.errstate(divide="ignore"):
                    Ls = np.where(Hs > 0, np.log10(np.where(Hs > 0, Hs, 1.0)), llo - 1.0)
                cs = ax.contour(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), Ls.T,
                                levels=clev, colors=ccol, linewidths=clw, zorder=3.5)
                if dcfg.get("contour_labels", True) and cs.levels.size:
                    ax.clabel(cs, fmt=lambda v: f"{v:g}", fontsize=6, inline=True)
            ax.axhline(0.0, ls=(0, (4, 3)), color="0.35", lw=0.7, zorder=3)
            if bust:                               # |O-B| = bfac * x for x > bca
                xx = np.array([bca, xhi])
                for sgn in (1, -1):
                    ax.plot(xx, sgn * bfac * xx, ls=(0, (8, 4)), color="0.2", lw=0.9,
                            zorder=3)
            # conditional statistics of O-B per x bin (x.bin_width, same numbers as the
            # line plot) for the same filter
            for ln in lines:
                acc_f = results[exp["label"]][0][ch][dens["filter"]]
                eb = results[exp["label"]][1][ch]
                v = stat_values(acc_f, ln["name"], min_count)
                (h,) = ax.plot(0.5 * (eb[:-1] + eb[1:]), v,
                               color=ln.get("color", lcolors.get(ln["name"], "k")),
                               lw=float(ln.get("linewidth", 1.6)), zorder=4,
                               path_effects=[pe.Stroke(linewidth=float(ln.get("linewidth", 1.6))
                                                       + 1.6, foreground="w"), pe.Normal()])
                handles.setdefault(ln.get("label", f"conditional {ln['name']}"), h)
                if results_nb is not None and ln["name"] == "mean":   # without BC
                    v = stat_values(results_nb[exp["label"]][ch][dens["filter"]], "mean",
                                    min_count)
                    lw = float(ln.get("linewidth", 1.6))
                    (h,) = ax.plot(0.5 * (eb[:-1] + eb[1:]), v,
                                   color=ln.get("color", lcolors["mean"]), lw=lw, ls=NOBC_DASH,
                                   alpha=NOBC_ALPHA, zorder=4,
                                   path_effects=[pe.Stroke(linewidth=lw + 1.2, foreground="w",
                                                           alpha=NOBC_ALPHA), pe.Normal()])
                    handles.setdefault(ln.get("label", "conditional mean") + " (noBC)", h)
            ax.set_xlim(xlo, xhi)
            ax.set_ylim(ylo, yhi)
            if show_stats:
                n = float(a["n"])
                if n > 0:
                    m = float(a["s"]) / n
                    sd = np.sqrt(max(float(a["ss"]) / n - m * m, 0.0))
                    txt = (f"N={int(n):,}\nO-B mean={m:.2f}\nO-B SD={sd:.2f}\n"
                           f"{xvar} mean={float(a['sx']) / n:.2f}")
                else:
                    txt = "N=0"
                if float(a["nmiss"]):
                    txt += f"\n(no {xvar}: {int(a['nmiss']):,})"
                ax.text(0.97, 0.03, txt, transform=ax.transAxes, va="bottom", ha="right",
                        fontsize=7, zorder=4,
                        bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.8))
            k = ie * ncols + ic
            ax.set_title(f"({letters[k % 26]})  {exp['label']}  Band{ch}",
                         loc="left", fontsize=10)
            ax.set_xlabel(f"{xname} (K)" if ie == nrows - 1 else "")
            ax.set_ylabel("O−B (K)" if ic == 0 else "")
            ax.tick_params(direction="out")

    if handles:
        axes[0][0].legend(list(handles.values()), list(handles.keys()), loc="upper left",
                          fontsize=7, framealpha=0.85)
    flabel = filters[dens["filter"]].get("label", dens["filter"])
    ctxt = clr_text(cfg, channels)[0] if "clr" in VARS[xvar][2] else ""
    extra = (f";  long dashed: |O−B| = {bfac:g} {xvar} for {xvar} > {bca:g} K" if bust else "")
    wrapped_suptitle(fig, f"AHI Himawari-9 {xname} vs O−B  ({flabel}, {ncyc} cycles, "
                 f"lead {cfg.get('lead', 0)}h)\n"
                 f"O−B: {bias_text(cfg)[0]}"
                 + (f";  {ctxt}, without bias correction" if ctxt else "")
                 + (f"\n{nobc_text(cfg)}" if results_nb is not None and
                    any(ln["name"] == "mean" for ln in lines) else "")
                 + f"\ncolour: log10 number in {bw:g} K bins{extra}"
                 + (f";  contours: log10 = {', '.join(f'{v:g}' for v in clev)}" if clev else ""),
                 fontsize=10.5)
    cb = fig.colorbar(mesh, ax=axes, orientation="horizontal",
                      shrink=min(0.6, 0.25 * ncols + 0.1), aspect=35, pad=0.02,
                      ticks=np.arange(llo, lhi + 0.5, 1.0))
    cb.set_label("log10(fraction of points per bin)" if normalize
                 else "log10(number per bin)")
    cb.ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%g"))
    return fig


# ---------------------------------------------------------------------------
# Normalized O-B histogram (moved from plot_omb_dist)
# ---------------------------------------------------------------------------
def nomb_settings(cfg, filters, channels, ctag=""):
    """plot.normalized_omb -> {cfg, filter, edges, lo, hi, bw, error, params, tag, text}
    or None if disabled. error: file (EffectiveError) | manual (ramp in x.var with
    plot.error_model.channels) | auto (ramp fitted like error_model.fit, per experiment
    and channel; params filled in after the first pass)"""
    ncfg = (cfg.get("plot", {}) or {}).get("normalized_omb") or {}
    if not ncfg.get("enabled", False):
        return None
    fn = ncfg.get("filter", list(filters)[-1])
    if fn not in filters:
        raise KeyError(f"plot.normalized_omb.filter '{fn}' not defined under filters")
    lo, hi = [float(v) for v in ncfg.get("hist_range", [-6.0, 6.0])]
    bw = float(ncfg.get("bin_width", 0.1))
    err = str(ncfg.get("error", "file")).lower()
    if err not in ("file", "manual", "auto"):
        raise ValueError(f"plot.normalized_omb.error must be file, manual or auto, not {err!r}")
    xvar = cfg["x"]["var"]
    params = None
    if err == "manual":
        em = (cfg.get("plot", {}) or {}).get("error_model") or {}
        params = {ch: per_channel(em.get("channels"), ch) for ch in channels}
        miss = [ch for ch, v in params.items() if not v]
        if miss:
            raise KeyError(f"plot.normalized_omb.error: manual needs plot.error_model.channels "
                           f"for channel(s) {miss}")
    tag = {"file": "-EffErr", "manual": f"-ramp-{xvar}{ctag}",
           "auto": f"-rampfit-{xvar}{ctag}"}[err]
    text = {"file": "σ = EffectiveError",
            "manual": f"σ = ramp({xvar}), error_model.channels",
            "auto": f"σ = ramp({xvar}) fitted to O−B "
                    f"{((cfg.get('plot', {}) or {}).get('error_model') or {}).get('fit', {}).get('stat', 'std')}"
                    " per experiment and channel"}[err]
    return {"cfg": ncfg, "filter": fn, "lo": lo, "hi": hi, "bw": bw,
            "edges": np.arange(lo, hi + 0.5 * bw, bw), "error": err, "params": params,
            "tag": tag, "text": text}


def auto_ramp_params(results, exps, channels, cfg):
    """{label: {ch: fitted ramp or None}} with the error_model.fit settings, whatever
    error_model.mode is"""
    c = copy.deepcopy(cfg)
    em = c.setdefault("plot", {}).setdefault("error_model", {}) or {}
    em.update(enabled=True, mode="auto")
    c["plot"]["error_model"] = em
    models = error_models(results, exps, channels, c)
    return {e["label"]: {ch: models[(e["label"], ch)]["auto"] for ch in channels} for e in exps}


def plot_nomb(nres, exps, channels, cfg, nspec, filters, ncyc, nres_nb=None):
    """PDF (or counts) of O-B / EffectiveError, one panel per channel, experiments
    overlaid; stats (mean / std / rms) over all samples of the filter, also outside
    hist_range. clip_to_edges: values outside hist_range piled into the edge bins."""
    ncfg = nspec["cfg"]
    lo, hi, bw, bins = nspec["lo"], nspec["hi"], nspec["bw"], nspec["edges"]
    xlo, xhi = ncfg.get("xlim", [lo, hi])
    clip = bool(ncfg.get("clip_to_edges", True))
    density = bool(ncfg.get("density", True))
    log_y = bool(ncfg.get("log_y", True))
    stats_loc = ncfg.get("stats_loc", "lower center")
    style = ncfg.get("style", "line")   # line | hist
    ncols = int(ncfg.get("ncols", 2))
    nrows = int(np.ceil(len(channels) / ncols))
    figsize = ncfg.get("figsize", [5.5 * ncols, 4.0 * nrows])

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ip, ch in enumerate(channels):
        ax = axes[ip // ncols][ip % ncols]
        lines = []
        for ie, exp in enumerate(exps):
            c = colors[ie % len(colors)]
            sets = [(nres[exp["label"]][ch], exp["label"], {})]
            if nres_nb is not None:              # without BC: dashed, lighter
                sets.append((nres_nb[exp["label"]][ch], f"{exp['label']} noBC",
                             {"ls": NOBC_DASH, "alpha": NOBC_ALPHA}))
            for a, lab, sty in sets:
                cnt = np.array(a["cnt"], dtype=float)
                if clip:
                    cnt[0] += float(a["under"])
                    cnt[-1] += float(a["over"])
                n = float(a["n"])
                if cnt.sum() > 0:
                    y = cnt / (cnt.sum() * np.diff(bins)) if density else cnt
                    if style == "line" or sty:
                        ax.plot(0.5 * (bins[:-1] + bins[1:]), y, color=c, lw=1.5,
                                label=lab, **sty)
                    else:
                        ax.stairs(y, bins, fill=len(exps) == 1 and nres_nb is None, color=c,
                                  alpha=1.0 if len(exps) > 1 or nres_nb is not None else 0.6,
                                  lw=1.5, label=lab)
                if n > 0:
                    m = float(a["s"]) / n
                    ms = float(a["ss"]) / n
                    lines.append(f"{lab}: N={int(n):,}  mean={m:.3f}  "
                                 f"std={np.sqrt(max(ms - m * m, 0.0)):.3f}  rms={np.sqrt(ms):.3f}")
                    rp = np.asarray(a.get("ramp", np.full(4, np.nan)), float)
                    if not sty and nspec["error"] != "file" and np.isfinite(rp).all():
                        lines.append(f"   σ: x0={rp[0]:.1f} x1={rp[1]:.1f} "
                                     f"err0={rp[2]:.2f} err1={rp[3]:.2f}")
                else:
                    lines.append(f"{lab}: N=0")
        if ncfg.get("gaussian", True) and density:
            xg = np.linspace(min(lo, xlo), max(hi, xhi), 400)
            ax.plot(xg, np.exp(-0.5 * xg ** 2) / np.sqrt(2 * np.pi), "k--", lw=1.0,
                    label="N(0,1)")
        ax.axvline(0.0, color="gray", lw=0.8)
        ax.set_xlim(xlo, xhi)
        if log_y:
            ax.set_yscale("log")
        ax.set_title(f"Channel {ch}")
        ax.set_xlabel("O−B / σ")
        ax.set_ylabel("PDF" if density else "Count")
        sx, sha = {"lower left": (0.02, "left"), "lower center": (0.5, "center"),
                   "lower right": (0.98, "right")}[stats_loc]
        ax.text(sx, 0.03, "\n".join(lines), transform=ax.transAxes, va="bottom", ha=sha,
                fontsize=7.5, zorder=5,
                bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85))
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
    for ip in range(len(channels), nrows * ncols):
        axes[ip // ncols][ip % ncols].set_visible(False)

    flabel = filters[nspec["filter"]].get("label", nspec["filter"])
    sub = (f"histogram range [{lo:g}, {hi:g}]"
           + (", outside values clipped into edge bins" if clip else ", outside values dropped"))
    wrapped_suptitle(fig, f"AHI Himawari-9 Normalized OmB, {nspec['text']}  ({flabel}, {ncyc} cycles, "
                 f"lead {cfg.get('lead', 0)}h)\n{bias_text(cfg)[0]};  {sub}"
                 + (f"\n{nobc_text(cfg)}, same σ" if nres_nb is not None else ""), fontsize=11)
    fig.tight_layout()
    return fig


def merge_nobc(nres, nres_nb):
    """normalized O-B counts with the noBC ones as nb_<key> (one .npz)"""
    if not nres_nb:
        return nres
    return {lab: {ch: dict(v, **{"nb_" + k: x for k, x in nres_nb[lab][ch].items()})
                  for ch, v in chans.items()} for lab, chans in nres.items()}


def split_nobc(nres):
    """inverse of merge_nobc -> (nres, nres_nb or None)"""
    if not any(k.startswith("nb_") for chans in nres.values() for v in chans.values() for k in v):
        return nres, None
    bc = {lab: {ch: {k: x for k, x in v.items() if not k.startswith("nb_")}
                for ch, v in chans.items()} for lab, chans in nres.items()}
    nb = {lab: {ch: {k[3:]: x for k, x in v.items() if k.startswith("nb_")}
                for ch, v in chans.items()} for lab, chans in nres.items()}
    return bc, nb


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
    bc, _, _, bsource = bias_settings(cfg)
    if bc and bsource == "offline" and not (cfg.get("input", {}) or {}).get("from_table"):
        for exp in exps:                         # check the satbias files before reading
            offline_check(dict(cfg, _cycle=cycles[0]), exp["name"], channels)
    if ctxt:
        print(ctxt)

    ocfg = cfg.get("output", {}) or {}
    odir = ocfg.get("dir", "./figs")
    os.makedirs(odir, exist_ok=True)
    stamp = f"{btag}_{cycles[0]}-{cycles[-1]}_{cfg.get('lead', 0)}hr"
    prefix = ocfg.get("prefix", "ahi")
    base = os.path.join(odir, f"{prefix}_OmB-vs-{cfg['x']['var']}{ctag}_{stamp}")
    dens = density_settings(cfg, filters, channels)
    dbase = os.path.join(odir, f"{prefix}_{cfg['x']['var']}{ctag}-OmB_{stamp}")
    dres = None
    nspec = nomb_settings(cfg, filters, channels, ctag if "clr" in need else "")
    nbase = os.path.join(odir, f"{prefix}_NormOmB{nspec['tag'] if nspec else ''}_{stamp}")
    nres = None

    icfg = cfg.get("input", {}) or {}
    from_table = bool(icfg.get("from_table", False))
    if from_table:
        # fast path: the binned numbers of an earlier run, no obsout files are read
        table = icfg.get("table") or f"{base}.txt"
        results, ncyc, results_nb = read_table(table, cfg, exps, channels, filters,
                                               compare_nobc(cfg))
        nres_nb = None
        ncyc = "?" if ncyc is None else ncyc
        if dens:
            npz = (dens["cfg"].get("npz") or f"{dbase}.npz")
            if os.path.isfile(npz):
                dres = load_density(npz, dens, exps, channels)
                print(f"read density counts from {npz}")
            else:
                print(f"WARNING: no {npz}: density plot skipped (run once from the obsout "
                      "files with plot.density.enabled: true)")
        if nspec:
            npz = nspec["cfg"].get("npz") or f"{nbase}.npz"
            if os.path.isfile(npz):
                z = np.load(npz)
                keys = list(new_nacc(nspec))
                has_nb = f"e0_ch{channels[0]}_nb_cnt" in z
                if compare_nobc(cfg) and has_nb:
                    keys += ["nb_" + k for k in keys]
                elif compare_nobc(cfg):
                    print(f"WARNING: {npz} has no noBC counts (written without "
                          "bias.compare_nobc): noBC lines skipped")
                z, nres = load_counts(npz, exps, channels, keys)
                nres, nres_nb = split_nobc(nres)
                if (z["edges"].shape != nspec["edges"].shape
                        or not np.allclose(z["edges"], nspec["edges"])):
                    raise ValueError(f"{npz}: bins differ from plot.normalized_omb hist_range "
                                     "/ bin_width; use the settings of the run that wrote it")
                if str(z["filter"]) != nspec["filter"]:
                    raise ValueError(f"{npz}: written for filter '{z['filter']}', not "
                                     f"'{nspec['filter']}'")
                if "error" in z and str(z["error"]) != nspec["error"]:
                    raise ValueError(f"{npz}: written for normalized_omb.error "
                                     f"'{z['error']}', not '{nspec['error']}'")
                print(f"read normalized O-B counts from {npz}")
            else:
                print(f"WARNING: no {npz}: normalized O-B plot skipped (run once from the "
                      "obsout files with plot.normalized_omb.enabled: true)")
    else:
        results, ncyc = {}, 0
        dres = {} if dens else None
        nres = {} if nspec else None
        results_nb = {} if compare_nobc(cfg) else None
        nres_nb = {} if compare_nobc(cfg) and nspec else None
        for exp in exps:
            acc, edges, nused, dacc, nacc, acc_nb, nacc_nb = collect(
                cfg, exp, cycles, channels, filters, need, dens, nspec)
            results[exp["label"]] = (acc, edges)
            if results_nb is not None:
                results_nb[exp["label"]] = acc_nb
            if nres_nb is not None and nacc_nb is not None:
                nres_nb[exp["label"]] = nacc_nb
            if dens:
                dres[exp["label"]] = dacc
            if nspec and nacc is not None:
                nres[exp["label"]] = nacc
            ncyc = max(ncyc, nused)
        if nspec and nspec["error"] == "auto":
            # sigma = ramp fitted to the binned statistics just collected -> second pass
            fits = auto_ramp_params(results, exps, channels, cfg)
            print("normalized O-B: second pass over the files with the fitted ramp")
            for exp in exps:
                ns = dict(nspec, params=fits[exp["label"]])
                bad = [ch for ch, v in ns["params"].items() if not v]
                if bad:
                    print(f"WARNING: [{exp['label']}] no fitted ramp for ch{bad}: "
                          "normalized O-B left empty there")
                out = collect(cfg, exp, cycles, channels, filters, need, None, ns,
                              note=" pass 2")
                nres[exp["label"]] = out[4]
                if nres_nb is not None:
                    nres_nb[exp["label"]] = out[6]
        if dens and ocfg.get("table", True):
            save_density(f"{dbase}.npz", dres, dens, exps, channels)
            print(f"saved {dbase}.npz")
        if nspec and ocfg.get("table", True):
            save_counts(f"{nbase}.npz", merge_nobc(nres, nres_nb), exps, channels,
                        {"edges": nspec["edges"], "filter": np.array(nspec["filter"]),
                         "error": np.array(nspec["error"])})
            print(f"saved {nbase}.npz")

    models = error_models(results, exps, channels, cfg)
    fs = fit_summary(models, exps, channels)
    if fs:
        print(fs)
    fig = plot(results, exps, channels, cfg, filters, ncyc, models, results_nb)
    out = f"{base}.{ocfg.get('format', 'png')}"
    fig.savefig(out, dpi=int(ocfg.get("dpi", 150)))
    plt.close(fig)
    print(f"saved {out}")
    if dres is not None:
        fig = plot_density(dres, exps, channels, cfg, dens, filters, ncyc, results,
                           results_nb)
        out = f"{dbase}.{ocfg.get('format', 'png')}"
        fig.savefig(out, dpi=int(ocfg.get("dpi", 150)))
        plt.close(fig)
        print(f"saved {out}")
    if nres is not None:
        fig = plot_nomb(nres, exps, channels, cfg, nspec, filters, ncyc,
                        nres_nb if nres_nb else None)
        out = f"{nbase}.{ocfg.get('format', 'png')}"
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
        write_table(f"{base}.txt", results, exps, channels, cfg, filters, models, ncyc,
                    results_nb)
        print(f"saved {base}.txt")


if __name__ == "__main__":
    # print each line at once, also when the output goes to a file, a pipe or a batch log
    sys.stdout.reconfigure(line_buffering=True)
    main()
