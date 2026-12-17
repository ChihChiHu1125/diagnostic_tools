#!/usr/bin/env python3
'''
Description: Offline estimator of the VarBC coefficients and their error variances for the MPAS-JEDI
             radiance DA. YAML-driven version of mpas_jedi_satbias_estimator.py and its PBS shell driver.
Usage:       python mpas_jedi_satbias_offline.py config.yaml
Date:        Oct. 2026

For each instrument listed in the YAML:
  (1) collect the obsout files of every cycle: path_template with {root} {experiment}
      {cycle}=YYYYMMDDHH {lead} {instrument} {type} {expname_tag} and any key under
      `templates` (same layout as plot_omb_binned.yaml); cycles: {start, end,
      interval_hours} or a list, or left out -> every cycle found on disk
  (2) keep the observations that pass all data selection criteria
  (3) solve  beta = [B^-1 + P R^-1 P^T]^-1 [B^-1 beta0 + P R^-1 d],  d = O - B (without BC)
      R is diagonal, from the obsout error group (obs_error.source: file) or from a
      piecewise-linear error model in the cloud effect CA (obs_error.source: ramp)
  (4) write satbias_{instrument}.h5 (MPAS-JEDI format) and, optionally, a csv summary

Adding a data selection criterion:
  write a function f(ctx, **params) that returns a bool array of shape (nlocs, nchans)
  (or (nlocs,), applied to all channels), decorate it with @register_criterion("my_name"),
  then use it in the YAML as  data_selection: [{name: my_name, param1: ...}]
  ctx.read2d(name) reads a group (its first variable) or a full path such as "MetaData/cloudType";
  ctx.groups holds the group names (qc, obs, hofx, bias, err) set in the YAML.

Predictors, two kinds (mixed freely in the `predictors` list):
  read from the file: obsout variables by their full name (a group such as constantPredictor,
    or a path such as MetaData/sensorZenithAngle), optionally {var: ..., name: ...} with the
    coefficient name in satbias; the default name is the last path element without a
    trailing "Predictor". "all" takes every *Predictor group.
  computed from file variables: {compute: <kind>, name: ..., <parameters>}
    ca  cloud effect CA (O14 | H16 | S26, s26_bclr clear_sky_hofx | fixed; the same CA as
        obs_error and plot_omb_binned), raised to `power` (default 1); cloud: both (default,
        model and observation combined by the method) | model | obs (one side only,
        max(Bclr - B, 0) or max(Bclr - O, 0), Bclr of the method)
        default coefficient names as in UFO: SymmCldImpact (cloud both, O14 / H16),
        ModelCldImpact (cloud model), + _order_<power>; others ca_<method>...
    tent  piecewise tent functions of the cloud effect (Hu & Tong 2026, JAMES, Part II,
        eqs. 11-13): n tents, centres c_j = j * max / n (j = 1..n), half width max / n; the
        last one rises from c_(n-1) to max and stays 1 above. One YAML item gives n predictors
        <cloud name>_tent_<j> (ModelCldImpact_tent_1 ...). Same CA settings as ca, but
        cloud defaults to model; max per channel ({channel: value} or one value).
  Adding a computed predictor: write f(ctx, **params) -> (nlocs, nchans) array, decorate it
  with @register_predictor("my_kind", default_name), use {compute: my_kind, ...} in the YAML.
  Observations with a non-finite predictor value are not used (for that channel).
'''
import csv
import glob
import os
import re
import sys
import time
from datetime import datetime, timedelta

import h5py
import numpy as np
import yaml

DEFAULT_GROUPS = {
    'hofx': dict(qc='EffectiveQC',  obs='ObsValue', hofx='hofx',  bias='ObsBias',  err='EffectiveError'),
    'da':   dict(qc='EffectiveQC0', obs='ObsValue', hofx='hofx0', bias='ObsBias0', err='EffectiveError0'),
}
DEFAULT_PRIOR_VARIANCE = 1.0e20


# =========================================================
# data selection criteria
# =========================================================
CRITERIA = {}

def register_criterion(name):
    def decorator(func):
        CRITERIA[name] = func
        return func
    return decorator

NO_BIAS = '__no_bias__'      # groups['bias'] when hofx_includes_bias is false: zeros

class FileContext():
    '''Read access to one obsout file, handed to every data selection criterion.'''
    def __init__(self, hdf5, groups, channels):
        self.hdf5     = hdf5
        self.groups   = groups
        self.channels = channels
        self._cache   = {}

    def read(self, name):
        # name is a group (its first variable is read, as each obsout group holds one variable)
        # or a full variable path, e.g. "MetaData/cloudType"
        if name == NO_BIAS:                 # hofx without bias: B = hofx (bias 0)
            if name not in self._cache:
                self._cache[name] = np.zeros_like(self.read(self.groups['obs']), dtype=np.float64)
            return self._cache[name]
        if name not in self._cache:
            obj = self.hdf5[name]
            if isinstance(obj, h5py.Group):
                obj = obj[list(obj.keys())[0]]
            self._cache[name] = obj[...]
        return self._cache[name]

    def read2d(self, name):
        # (location, channel); 1-D variables are broadcast to all channels
        var = self.read(name)
        if var.ndim == 1:
            var = np.broadcast_to(var[:, None], (var.shape[0], len(self.channels)))
        return var

@register_criterion('qc_pass')
def qc_pass(ctx):
    '''Observations that passed all UFO QC (QC flag == 0).'''
    return ctx.read2d(ctx.groups['qc']) == 0

# Clear-sky BT for the cloud criteria (independent of obs_error.ca). Both the observed and
# the model cloud are needed, so only the methods that keep them apart are allowed:
#   O14: Bclr from the obsout group clear_sky_group
#   H16: Bclr = fixed_bclr per channel
CRITERION_CLOUD_METHODS = ('O14', 'H16')
CRITERION_CLEAR_SKY_GROUP = 'clearBkgBrightnessTemperaturePredictor'
VALID_BT_MAX = 1.0e10    # larger |BT| is an IODA fill value
FILL_ABS_MAX = 1.0e30    # larger |value| of any variable is an IODA fill value

_CRITERION_WARNED = set()

def warn_missing_channels(where, missing):
    '''print once per setting and channel list: those channels get no observations'''
    key = (where, tuple(missing))
    if missing and key not in _CRITERION_WARNED:
        _CRITERION_WARNED.add(key)
        print(f"Warning: no {where} for channels {missing}: no observations used")

def per_channel(value, channels, where):
    '''a scalar, or {channel: value} -> array (channel,); NaN (no observations) for
       channels missing from the dict'''
    if not isinstance(value, dict):
        return np.full(len(channels), float(value))
    value = {int(k): float(v) for k, v in value.items()}
    warn_missing_channels(where, [ch for ch in channels if ch not in value])
    return np.array([value.get(ch, np.nan) for ch in channels])

def criterion_bt(ctx, method, clear_sky_group, fixed_bclr, where):
    '''(obsBT, modelBT, Bclr, valid) as (location, channel); modelBT = hofx - bias (without BC);
       valid is False where any of them is missing'''
    method = str(method).upper()
    if method not in CRITERION_CLOUD_METHODS:
        raise ValueError(f"{where}.method must be one of {list(CRITERION_CLOUD_METHODS)}, not {method}"
                         + (" (S26 combines the observed and model clouds into one CA)"
                            if method == 'S26' else ''))
    g = ctx.groups
    o = ctx.read2d(g['obs']).astype(np.float64)
    b = ctx.read2d(g['hofx']).astype(np.float64) - ctx.read2d(g['bias'])
    if method == 'O14':
        c = ctx.read2d(clear_sky_group).astype(np.float64)
    else:
        fixed = {int(k): float(v) for k, v in (fixed_bclr or DEFAULT_FIXED_BCLR).items()}
        warn_missing_channels(f"{where}.fixed_bclr", [ch for ch in ctx.channels if ch not in fixed])
        c = np.broadcast_to(np.array([fixed.get(ch, np.nan) for ch in ctx.channels])[None, :], o.shape)
    valid = np.ones(o.shape, dtype=bool)
    for x in (o, b, c):
        valid &= np.isfinite(x) & (np.abs(x) < VALID_BT_MAX)
    return o, b, c, valid

@register_criterion('cloud_consistent')
def cloud_consistent(ctx, threshold=5.0, method='O14', clear_sky_group=CRITERION_CLEAR_SKY_GROUP,
                     fixed_bclr=None, require_clear_warmest=None, clear_bt_group=None):
    '''Observation and model agree on the cloud impact: |cld_obs - cld_model| < threshold,
       cld = max(Bclr - BT, 0); optionally also Bclr >= max(obsBT, modelBT).
       threshold: one value or {channel: value}; Bclr follows method (O14 | H16).
       require_clear_warmest defaults to true for O14 (BT warmer than the clear-sky BT is
       not cloud) and false for H16 (Bclr is the fixed btlim: BT warmer than it has no cloud
       effect, and requiring Bclr >= BT would drop every clear point).
       clear_bt_group is the old name of clear_sky_group.'''
    if clear_bt_group is not None:
        clear_sky_group = clear_bt_group
    o, b, c, valid = criterion_bt(ctx, method, clear_sky_group, fixed_bclr, 'cloud_consistent')
    thr = per_channel(threshold, ctx.channels, 'cloud_consistent.threshold')
    if require_clear_warmest is None:
        require_clear_warmest = str(method).upper() != 'H16'
    with np.errstate(invalid='ignore'):
        cld_obs   = np.maximum(c - o, 0)
        cld_model = np.maximum(c - b, 0)
        mask = valid & (np.abs(cld_obs - cld_model) < thr[None, :])
        if require_clear_warmest:
            mask &= c >= np.maximum(o, b)
    return mask

@register_criterion('only_clear_clear')
def only_clear_clear(ctx, threshold, method='O14', clear_sky_group=CRITERION_CLEAR_SKY_GROUP,
                     fixed_bclr=None):
    '''Clear in both observation and model: |obsBT - Bclr| < threshold and
       |modelBT - Bclr| < threshold. threshold: one value or {channel: value};
       Bclr follows method (O14 | H16).'''
    o, b, c, valid = criterion_bt(ctx, method, clear_sky_group, fixed_bclr, 'only_clear_clear')
    thr = per_channel(threshold, ctx.channels, 'only_clear_clear.threshold')[None, :]
    with np.errstate(invalid='ignore'):
        return valid & (np.abs(o - c) < thr) & (np.abs(b - c) < thr)

@register_criterion('variable_range')
def variable_range(ctx, var, min=None, max=None):
    '''min <= var <= max; either bound may be omitted.'''
    values = ctx.read2d(var)
    mask = np.ones(values.shape, dtype=bool)
    if min is not None:
        mask &= values >= min
    if max is not None:
        mask &= values <= max
    return mask

@register_criterion('variable_in')
def variable_in(ctx, var, values):
    '''var is one of values, e.g. MetaData/cloudType in [6].'''
    return np.isin(ctx.read2d(var), values)

def build_criteria(items):
    criteria = []
    for item in items:
        if isinstance(item, str):
            item = {'name': item}
        params = dict(item)
        name   = params.pop('name')
        if name not in CRITERIA:
            raise ValueError(f"Unknown data selection criterion '{name}'; available: {sorted(CRITERIA)}")
        criteria.append((name, params))
    return criteria


# =========================================================
# observation error model (R)
# =========================================================
DEFAULT_FIXED_BCLR = {8: 234.0, 9: 246.0, 10: 258.8, 13: 292.0}   # K (btlim of SymmCldImpact)

# ca.method -> how model and observation cloud effects are combined (same as plot_omb_*)
#   O14: mean, Bclr = ClearSkyHofX   (one-sided variant of Okamoto et al. 2014)
#   H16: mean, Bclr = fixed_bclr     (Harnisch et al. 2016, BT_lim per channel)
#   S26: max,  Bclr = ca.s26_bclr    (Shi et al. 2026; clear_sky_hofx or fixed)
CA_METHODS = {'O14': 'mean', 'H16': 'mean', 'S26': 'max'}

def compute_ca(b, o, c, method):
    '''cloud effect from model BT b, observed BT o and clear-sky BT c (all without bias
       correction); only BT colder than Bclr counts:
         mean (O14, H16): [max(c - b, 0) + max(c - o, 0)] / 2
         max  (S26):       max(max(c - b, 0), max(c - o, 0))'''
    cm, co = np.maximum(c - b, 0.0), np.maximum(c - o, 0.0)
    if CA_METHODS[method] == 'max':
        return np.maximum(cm, co)
    return 0.5*(cm + co)

def ca_settings(ca, where):
    '''(method, bclr, clear_sky_group, fixed_bclr) from a ca block {method, s26_bclr,
       clear_sky_group, fixed_bclr}; `where` names the YAML block in error messages'''
    ca = ca or {}
    method = str(ca.get('method', 'O14')).upper()
    if method not in CA_METHODS:
        raise ValueError(f"{where}.method must be one of {list(CA_METHODS)}, not {method}")
    if method == 'O14':
        bclr = 'clear_sky_hofx'
    elif method == 'H16':
        bclr = 'fixed'
    else:
        bclr = str(ca.get('s26_bclr', 'clear_sky_hofx')).lower()
        if bclr not in ('clear_sky_hofx', 'fixed'):
            raise ValueError(f"{where}.s26_bclr must be clear_sky_hofx or fixed, not {bclr}")
    fixed = {int(k): float(v) for k, v in (ca.get('fixed_bclr') or DEFAULT_FIXED_BCLR).items()}
    return method, bclr, ca.get('clear_sky_group', 'ClearSkyHofX'), fixed

CA_CLOUD = ('both', 'model', 'obs')

def one_sided_cloud(b, o, c, method, cloud='both'):
    '''cloud effect of `cloud`: both -> compute_ca (model and observation combined by the
       method), model -> max(c - b, 0), obs -> max(c - o, 0)'''
    if cloud == 'model':
        return np.maximum(c - b, 0.0)
    if cloud == 'obs':
        return np.maximum(c - o, 0.0)
    return compute_ca(b, o, c, method)

def ca_cloud(p, where):
    cloud = str(p.get('cloud', 'both')).lower()
    if cloud not in CA_CLOUD:
        raise ValueError(f"{where}.cloud must be one of {list(CA_CLOUD)}, not {cloud}")
    return cloud

def ca_from_file(ctx, method, bclr, clear_sky_group, fixed_bclr, cloud='both'):
    '''CA (location, channel) from O, B = hofx - bias (without BC) and Bclr'''
    g = ctx.groups
    o = ctx.read2d(g['obs']).astype(np.float64)
    b = ctx.read2d(g['hofx']).astype(np.float64) - ctx.read2d(g['bias'])
    if bclr == 'clear_sky_hofx':
        c = ctx.read2d(clear_sky_group).astype(np.float64)
    else:
        c = np.array([fixed_bclr.get(ch, np.nan) for ch in ctx.channels])[None, :]
    return one_sided_cloud(b, o, c, method, cloud)

def ca_text(method, bclr, clear_sky_group):
    form = 'max' if CA_METHODS[method] == 'max' else 'mean'
    return (f"CA {method} ({form} of one-sided cloud effects, Bclr = "
            f"{clear_sky_group if bclr == 'clear_sky_hofx' else 'fixed_bclr'})")

def ramp(x, spec):
    '''piecewise-linear error model (UFO ObsErrorModelRamp / Okamoto 2017 Eq. 4):
       err0 for x <= x0, err1 for x >= x1, linear in between'''
    return np.interp(x, [float(spec['x0']), float(spec['x1'])],
                     [float(spec['err0']), float(spec['err1'])])

class ObsErrorModel():
    '''Observation error (location, channel) used for R = diag(err^2).
         source: file -> the obsout error group (groups.err)
                 ramp -> ramp(CA) with the user parameters per channel; CA from O,
                         B = hofx - bias (without BC) and Bclr following ca.method'''
    def __init__(self, cfg, groups):
        cfg = cfg or {}
        self.groups = groups
        self.source = str(cfg.get('source', 'file')).lower()
        if self.source not in ('file', 'ramp'):
            raise ValueError(f"obs_error.source must be file or ramp, not {self.source}")
        if self.source == 'file':
            return
        (self.method, self.bclr, self.clear_sky_group,
         self.fixed_bclr) = ca_settings(cfg.get('ca'), 'obs_error.ca')
        self.params = {int(k): v for k, v in (cfg.get('ramp') or {}).items()}
        if not self.params:
            raise ValueError("obs_error.source: ramp needs obs_error.ramp {channel: {x0, x1, err0, err1}}")
        for ch, spec in self.params.items():
            missing = [k for k in ('x0', 'x1', 'err0', 'err1') if k not in spec]
            if missing:
                raise ValueError(f"obs_error.ramp channel {ch} misses {missing}")
        self._warned = False

    def describe(self):
        if self.source == 'file':
            return f"R from obsout group {self.groups['err']}"
        return (f"R from ramp(CA), {ca_text(self.method, self.bclr, self.clear_sky_group)}, "
                f"ramp = {self.params}")

    def check_channels(self, channels):
        if self.source == 'file':
            return
        no_ramp = [ch for ch in channels if ch not in self.params]
        no_bclr = [ch for ch in channels if self.bclr == 'fixed' and ch not in self.fixed_bclr]
        if no_ramp:
            print(f"Warning: no obs_error.ramp for channels {no_ramp}: no observations used, "
                  "their coefficients stay at the prior")
        if no_bclr:
            print(f"Warning: no fixed_bclr for channels {no_bclr}: no observations used")

    def compute(self, ctx):
        g = self.groups
        if self.source == 'file':
            return ctx.read2d(g['err']).astype(np.float64)
        cld = ca_from_file(ctx, self.method, self.bclr, self.clear_sky_group, self.fixed_bclr)
        err = np.full(cld.shape, np.nan)
        for ich, ch in enumerate(ctx.channels):
            if ch in self.params:
                err[:, ich] = ramp(cld[:, ich], self.params[ch])
        return err


# =========================================================
# obsout reader
# =========================================================
# computed predictors: kind -> (func(ctx, **params) -> (nlocs, nchans), default name(params))
COMPUTED_PREDICTORS = {}

def register_predictor(kind, default_name):
    def decorator(func):
        COMPUTED_PREDICTORS[kind] = (func, default_name)
        return func
    return decorator

def _ca_legacy_name(p):
    '''default name before the UFO names: ca_<method>[_fixedBclr][_<cloud>][_order_<power>]'''
    method, bclr, _, _ = ca_settings(p, 'predictors[ca]')
    power = int(p.get('power', 1))
    cloud = ca_cloud(p, 'predictors[ca]')
    return (f"ca_{method}" + ("_fixedBclr" if method == 'S26' and bclr == 'fixed' else "")
            + (f"_{cloud}" if cloud != 'both' else "")
            + (f"_order_{power}" if power != 1 else ""))

def _ca_name(p):
    '''default coefficient name, aligned with UFO: SymmCldImpact (cloud both, O14 / H16;
       UFO predictor SymmCldImpact), ModelCldImpact (cloud model, to be added to UFO),
       + _order_<power> as UFO `order`; S26 and cloud obs keep ca_<method>...'''
    method, _, _, _ = ca_settings(p, 'predictors[ca]')
    power = int(p.get('power', 1))
    cloud = ca_cloud(p, 'predictors[ca]')
    order = f"_order_{power}" if power != 1 else ""
    if cloud == 'both' and method in ('O14', 'H16'):
        return "SymmCldImpact" + order
    if cloud == 'model':
        return "ModelCldImpact" + order
    return _ca_legacy_name(p)

# coefficient name -> name used before the UFO names (computed predictors with default names),
# so a satbias_input written by an earlier run still provides the starting coefficients
LEGACY_NAMES = {}

@register_predictor('ca', _ca_name)
def predictor_ca(ctx, method='O14', s26_bclr='clear_sky_hofx', clear_sky_group='ClearSkyHofX',
                 fixed_bclr=None, power=1, cloud='both'):
    '''cloud effect CA [K] (same definition as obs_error.ca), to the power `power`;
       cloud model / obs: that side only (Bclr of the method)'''
    st = ca_settings(dict(method=method, s26_bclr=s26_bclr, clear_sky_group=clear_sky_group,
                          fixed_bclr=fixed_bclr), 'predictors[ca]')
    cloud = ca_cloud(dict(cloud=cloud), 'predictors[ca]')
    return ca_from_file(ctx, *st, cloud=cloud) ** int(power)

TENT_KEYS = ('n', 'max')

def tent_settings(p, where):
    '''(n, {channel: max} or float) of a tent predictor'''
    if 'n' not in p or 'max' not in p:
        raise ValueError(f"{where}: tent needs n (number of tents) and max (per channel)")
    n = int(p['n'])
    if n < 1:
        raise ValueError(f"{where}: tent n must be >= 1, not {n}")
    mx = p['max']
    mx = {int(k): float(v) for k, v in mx.items()} if isinstance(mx, dict) else float(mx)
    return n, mx

def tent_max(mx, channels):
    '''(1, nchans) max per channel; NaN for channels without one'''
    if isinstance(mx, dict):
        return np.array([mx.get(ch, np.nan) for ch in channels], dtype=np.float64)[None, :]
    return np.full((1, len(channels)), mx)

def tent_basis(x, j, n, xmax):
    '''tent j (1..n) of x: 1 - |x - c_j| / d with c_j = j d, d = xmax / n; the last tent
       is 0 below c_(n-1), rises to 1 at xmax and stays 1 above (NaN stays NaN)'''
    d = xmax/n
    if j < n:
        return np.maximum(0.0, 1.0 - np.abs(x - j*d)/d)
    return np.clip((x - (n - 1)*d)/d, 0.0, 1.0)

def tent_cloud_params(p):
    '''CA settings of a tent predictor (cloud defaults to model)'''
    q = {k: v for k, v in p.items() if k not in TENT_KEYS + ('_j', 'power')}
    q.setdefault('cloud', 'model')
    return q

def _tent_name(p):
    return f"{_ca_name(tent_cloud_params(p))}_tent_{p['_j']}"

@register_predictor('tent', _tent_name)
def predictor_tent(ctx, n, max, _j, **ca):
    '''tent _j of the cloud effect (cloud default model); the cloud effect of one file is
       computed once for all tents'''
    nn, mx = tent_settings(dict(n=n, max=max), 'predictors[tent]')
    return tent_basis(tent_proxy(ctx, tent_cloud_params(ca)), int(_j), nn, tent_max(mx, ctx.channels))

def tent_proxy(ctx, q):
    '''cloud effect of tent CA settings q, computed once per file'''
    key = ('__tent_proxy__',) + tuple(sorted((k, str(v)) for k, v in q.items()))
    if key not in ctx._cache:
        ctx._cache[key] = predictor_ca(ctx, **q)
    return ctx._cache[key]

def computed_text(kind, params):
    if kind == 'tent':
        n, mx = tent_settings(params, 'predictors[tent]')
        return (f"tent {params['_j']}/{n} (max {mx}) of " +
                computed_text('ca', tent_cloud_params(params)).replace(' [computed]', '') +
                " [computed]")
    if kind == 'ca':
        st = ca_settings(params, 'predictors[ca]')
        p = int(params.get('power', 1))
        cloud = ca_cloud(params, 'predictors[ca]')
        if cloud != 'both':
            bc = st[2] if st[1] == 'clear_sky_hofx' else 'fixed_bclr'
            side = 'B' if cloud == 'model' else 'O'
            txt = f"{cloud} cloud effect max(Bclr − {side}, 0) ({st[0]}, Bclr = {bc})"
        else:
            txt = ca_text(*st[:3])
        return txt + (f" ^ {p}" if p != 1 else "") + " [computed]"
    return f"{kind}({params}) [computed]"

def order_groups(names, tents=False):
    '''[(base, [(index, name, order)])]: names that differ only in a trailing _order_<N> (the
       UFO / VarBC naming of powers) form one group, sorted by order; with tents, also
       <base>_tent_<j> (order = j) as [(base, members, "tent")], others "order"'''
    groups, kinds = {}, {}
    for k, n in enumerate(names):
        mt = re.fullmatch(r"(.+)_tent_(\d+)", n) if tents else None
        m = re.fullmatch(r"(.+)_order_(\d+)", n)
        if mt:
            base, order, kind = mt.group(1) + "_tent", int(mt.group(2)), "tent"
        elif m:
            base, order, kind = m.group(1), int(m.group(2)), "order"
        else:
            base, order, kind = n, 1, "order"
        groups.setdefault(base, []).append((k, n, order))
        kinds[base] = kind
    out = [(b, sorted(v, key=lambda t: t[2])) for b, v in groups.items()]
    return [(b, v, kinds[b]) for b, v in out] if tents else out

def resolve_predictors(spec, fname):
    '''[(coefficient name, source)] from the `predictors` list of the YAML; source is an
       obsout variable (str) or a computed predictor (kind, params)'''
    with h5py.File(fname, "r") as f:
        if spec == 'all':
            keys = [k for k in f.keys() if k.endswith('Predictor')]
            print("Use all predictors in obsout files")
            return [(k[:-len('Predictor')], k) for k in keys]
        out = []
        for item in spec:
            if isinstance(item, dict) and 'compute' in item:
                params = dict(item)
                kind = str(params.pop('compute')).lower()
                name = params.pop('name', None)
                if kind not in COMPUTED_PREDICTORS:
                    raise ValueError(f"Unknown computed predictor '{kind}'; available: "
                                     f"{sorted(COMPUTED_PREDICTORS)}")
                if kind == 'ca':
                    ca_settings(params, f"predictors[{name or 'ca'}]")   # check early
                if kind == 'tent':
                    if 'power' in params:
                        raise ValueError("predictors[tent]: no power for tents")
                    ca_settings(tent_cloud_params(params), 'predictors[tent]')
                    ca_cloud(tent_cloud_params(params), 'predictors[tent]')
                    n, mx = tent_settings(params, 'predictors[tent]')
                    if isinstance(mx, dict):
                        with h5py.File(fname, 'r') as ff:
                            chs = [int(c) for c in ff['Channel'][:]]
                        miss = [c for c in chs if c not in mx]
                        if miss:
                            warn_missing_channels('predictors[tent].max', miss)
                    for j in range(1, n + 1):
                        pj = dict(params, _j=j)
                        nm = f"{name}_{j}" if name else _tent_name(pj)
                        out.append((str(nm), (kind, pj)))
                    continue
                if name is None:
                    name = COMPUTED_PREDICTORS[kind][1](params)
                    if kind == 'ca':
                        old = _ca_legacy_name(params)
                        if old != name:
                            LEGACY_NAMES[str(name)] = old
                        if name.startswith('SymmCldImpact') and \
                                str(params.get('method', 'O14')).upper() == 'O14':
                            print(f"Note: {name} here is the one-sided O14 CA; UFO SymmCldImpact "
                                  "without btlim is the symmetric |Bclr - B|, |Bclr - O| form")
                out.append((str(name), (kind, params)))
                continue
            if isinstance(item, dict):
                var, name = str(item['var']), item.get('name')
            else:
                var, name = str(item), None
            if var not in f:
                if var+'Predictor' in f:
                    print(f"Note: {var} not in {fname}, use {var}Predictor")
                    var = var+'Predictor'
                else:
                    raise ValueError(f"Predictor variable {var} not found in {fname}; *Predictor groups: "
                                     f"{[k for k in f.keys() if k.endswith('Predictor')]}")
            if name is None:
                base = var.rstrip('/').split('/')[-1]
                name = base[:-len('Predictor')] if base.endswith('Predictor') and base != 'Predictor' else base
            out.append((str(name), var))
    names = [n for n, _ in out]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"Predictor names {dup} appear more than once; set `name` for them")
    print("Use user-defined predictors")
    return out


# =========================================================
class ObsoutReader():
    '''Reads the obsout files one at a time and keeps, per channel, only the sums the
       solution needs (memory does not grow with the number of files or observations):
         H   = sum P R^-1 P^T     g   = sum P R^-1 d                 (normal equations)
         sP  = sum P   sPP = sum P P^T   sPd = sum P d   sd = sum d   sdd = sum d^2
         serr = sum err,  n                                         (statistics)
       P = predictors (npred, nobs), d = O - B without bias correction, R = diag(err^2)'''

    def __init__(self, fname, groups, predictors, criteria, obs_error):
        self.groups    = groups
        self.criteria  = criteria
        self.obs_error = obs_error
        # extract predictor and channel information from the first file
        with h5py.File(fname, "r") as f:
            self.channels = [int(ch) for ch in f['Channel'][:]]
        pairs = resolve_predictors(predictors, fname)
        self.predictorNames = [n for n, _ in pairs]
        # coefficient name -> value key: the obsout variable, or "__computed__<name>"
        self.predictorVars  = {}
        self.computed       = {}                   # value key -> (kind, params)
        for n, src in pairs:
            if isinstance(src, tuple):
                key = f"__computed__{n}"
                self.computed[key] = src
                self.predictorVars[n] = key
                print(f"  {n:35s} <- {computed_text(*src)}")
            else:
                self.predictorVars[n] = src
                print(f"  {n:35s} <- {src}")
        print(obs_error.describe())
        obs_error.check_channels(self.channels)
        self.file_keys = list(dict.fromkeys([v for v in self.predictorVars.values()
                                             if v not in self.computed] +
                                            [groups['obs'], groups['hofx'], groups['bias']]))
        npred = len(self.predictorNames)
        self.acc = [dict(n=0, H=np.zeros((npred, npred)), g=np.zeros(npred),
                         sP=np.zeros(npred), sPP=np.zeros((npred, npred)), sPd=np.zeros(npred),
                         sd=0.0, sdd=0.0, serr=0.0) for _ in self.channels]
        self.lapse_shift = None                     # set by update_tlapmean
        self.monitor = []                           # set by set_monitor
        self.monitor_rows = []                      # (cycle, predictor, channel, n, mean, std)
        self.curves = []                            # set by set_curves
        self.dens = None                            # set by set_density
        self.box = None                             # set by set_boxplot
        nch = len(self.channels)
        self.fbias = dict(n=np.zeros(nch), s=np.zeros(nch), sa=np.zeros(nch))   # file ObsBias

    def set_curves(self, spec):
        '''correction_curve: for predictors with powers (<name>, <name>_order_2, ...), keep per
           (group, channel) and bin of p: n, sum d, sum P (all predictors), so that after the
           solution the binned mean of d - (correction of the other predictors) is known'''
        spec = spec or {}
        if _none_if_null(spec.get('file', 'correction_curve_{group}_{instrument}.png')) is None:
            return
        self.curve_width = spec.get('bin_width')        # None, number or {group: number}
        self.curve_tent = {}                        # tent group -> (CA params, n, max)
        for base, members, kind in order_groups(self.predictorNames, tents=True):
            if kind == 'tent':
                kind_, params = self.computed[self.predictorVars[members[0][1]]] \
                    if self.predictorVars[members[0][1]] in self.computed else (None, None)
                if kind_ != 'tent':
                    continue
                n, mx = tent_settings(params, 'predictors[tent]')
                self.curve_tent[base] = (tent_cloud_params(params), n, mx)
                self.curves.append((base, members))
                continue
            if len(members) < 2:
                continue
            if members[0][2] != 1:
                print(f"Note: correction curve of {base} needs {base} itself (order 1); skipped")
                continue
            self.curves.append((base, members))
        if self.curves:
            print("Correction curves (sum beta_k p^k or sum beta_j T_j(p) vs p) for: " +
                  ", ".join(f"{b} {[o for _, _, o in m]}" for b, m in self.curves))
        # (group, channel index) -> {'w': bin width, 'bins': {key: [n, sum d, sum P]},
        #                            'lo', 'hi': p range}
        self.curve_acc = {}

    def _curve_add(self, P, d, ich, values, sel):
        for base, members in self.curves:
            # tents: x = the cloud effect itself; powers: x = the order-1 predictor
            x = values['__proxy__' + base][sel, ich] if base in self.curve_tent else P[members[0][0]]
            st = self.curve_acc.get((base, ich))
            if st is None:
                w = self.curve_width
                w = w.get(base) if isinstance(w, dict) else w
                if w is None:                       # auto: about 40 bins over the first file
                    lo, hi = np.percentile(x, [0.5, 99.9])
                    if not hi > lo:                 # e.g. mostly clear (p = 0): full range
                        lo, hi = x.min(), x.max()
                    w = (hi - lo)/40.0 if hi > lo else (abs(hi) or 1.0)/40.0
                st = self.curve_acc[(base, ich)] = dict(w=float(w), bins={}, lo=np.inf, hi=-np.inf)
            st['lo'], st['hi'] = min(st['lo'], x.min()), max(st['hi'], x.max())
            keys, inv = np.unique(np.floor(x/st['w']).astype(np.int64), return_inverse=True)
            n = np.bincount(inv)
            sd = np.bincount(inv, weights=d)
            sP = np.vstack([np.bincount(inv, weights=row) for row in P])
            for j, k in enumerate(keys):
                b = st['bins'].setdefault(int(k), [0, 0.0, np.zeros(P.shape[0])])
                b[0] += int(n[j]); b[1] += sd[j]; b[2] += sP[:, j]

    def set_density(self, spec):
        '''density: 2-D histogram of (cloud amount x, O-B) of the observations used in the fit,
           per channel, on fixed bins; also per x bin n, sum d, sum P for the conditional mean
           of O-B before and after BC (after: d - beta P, known from the sums)'''
        spec = spec or {}
        if _none_if_null(spec.get('file')) is None:
            return
        om = self.obs_error
        if spec.get('x') is not None:
            xp = dict(spec['x'])
        elif getattr(om, 'method', None) is not None:          # obs_error.ca (source: ramp)
            xp = dict(method=om.method, clear_sky_group=om.clear_sky_group,
                      fixed_bclr=om.fixed_bclr,
                      s26_bclr=om.bclr if om.method == 'S26' else 'clear_sky_hofx')
        else:
            xp = {}
        xp.setdefault('cloud', 'both')
        unknown = set(xp) - {'method', 'cloud', 's26_bclr', 'clear_sky_group', 'fixed_bclr'}
        if unknown:
            raise ValueError(f"density.x: unknown keys {sorted(unknown)} (method, cloud, s26_bclr, "
                             "clear_sky_group, fixed_bclr)")
        ca_settings(xp, 'density.x')                # check the settings early
        bw = float(spec.get('bin_width', 1.0))

        def rng(v, ch, where, default):
            v = default if v is None else v
            v = v.get(ch, v.get(str(ch))) if isinstance(v, dict) else v
            if v is None:
                return None
            lo, hi = float(v[0]), float(v[1])
            if not hi > lo:
                raise ValueError(f"{where} for channel {ch}: [lo, hi] with hi > lo")
            return lo, hi
        npred = len(self.predictorNames)
        self.dens = dict(x=xp, bw=bw, min_count=int(spec.get('min_count', 20)),
                         after_bc=bool(spec.get('after_bc', True)), ch={})
        for ich, ch in enumerate(self.channels):
            xr = rng(spec.get('x_range'), ch, 'density.x_range', [0.0, 60.0])
            if xr is None:
                continue
            om_r = spec.get('omb_range', 'x')
            yr = (-xr[1], xr[1]) if om_r in (None, 'x') else rng(om_r, ch, 'density.omb_range', None)
            if yr is None:
                yr = (-xr[1], xr[1])
            xe = np.arange(xr[0], xr[1] + 0.5*bw, bw)
            ye = np.arange(yr[0], yr[1] + 0.5*bw, bw)
            nx, ny = len(xe) - 1, len(ye) - 1
            self.dens['ch'][ich] = dict(xe=xe, ye=ye, H=np.zeros((nx, ny)), Ha=np.zeros((nx, ny)),
                                        n=np.zeros(nx), sd=np.zeros(nx), sP=np.zeros((nx, npred)),
                                        nmiss=0)
        print(f"Density plot of O-B vs {_ca_name(dict(xp))} ({ca_text(*ca_settings(xp, 'density.x')[:3])}, "
              f"cloud {xp['cloud']}), {bw:g} K bins, observations used in the fit"
              + ("; O-B after BC from a second reading of the files" if self.dens['after_bc'] else ""))

    def _dens_x(self, values, sel, ich):
        x = values['__density_x__'][sel, ich]
        return x, np.isfinite(x)

    def _dens_add(self, P, d, ich, values, sel):
        st = self.dens['ch'].get(ich)
        if st is None:
            return
        x, ok = self._dens_x(values, sel, ich)
        st['nmiss'] += int((~ok).sum())
        x, d, P = x[ok], d[ok], P[:, ok]
        st['H'] += np.histogram2d(x, d, bins=[st['xe'], st['ye']])[0]
        xe = st['xe']
        k = np.floor((x - xe[0])/self.dens['bw']).astype(np.int64)
        inb = (k >= 0) & (k < len(xe) - 1)
        k, nx = k[inb], len(xe) - 1
        st['n'] += np.bincount(k, minlength=nx)
        st['sd'] += np.bincount(k, weights=d[inb], minlength=nx)
        for j in range(P.shape[0]):
            st['sP'][:, j] += np.bincount(k, weights=P[j, inb], minlength=nx)

    BOX_KEYS = ('O', 'B', 'Ba', 'd', 'da')          # O, B before / after BC, O-B before / after

    def set_boxplot(self, spec):
        '''boxplot: O, B before and after BC, and O-B before and after BC of the observations used
           in the fit, per channel. Quartiles and whiskers from fixed fine-bin histograms (quartiles
           to well within a bin, whiskers to two bins), mean / SD / min / max exact; after BC needs a second reading of the files'''
        spec = spec or {}
        if _none_if_null(spec.get('file')) is None:
            return
        bw = float(spec.get('bin_width', 0.05))
        if not bw > 0:
            raise ValueError("boxplot.bin_width must be > 0")
        rngs = {}
        for name, default in (('bt_hist_range', [100.0, 350.0]), ('omb_hist_range', [-150.0, 150.0])):
            lo, hi = (float(v) for v in (spec.get(name) or default))
            if not hi > lo:
                raise ValueError(f"boxplot.{name}: [lo, hi] with hi > lo")
            rngs[name] = (lo, hi)
        lims = {'O': rngs['bt_hist_range'], 'B': rngs['bt_hist_range'], 'Ba': rngs['bt_hist_range'],
                'd': rngs['omb_hist_range'], 'da': rngs['omb_hist_range']}
        self.box = dict(bw=bw, lims=lims, ch={})
        for ich in range(len(self.channels)):
            self.box['ch'][ich] = {
                k: dict(h=np.zeros(int(np.ceil((lims[k][1] - lims[k][0])/bw))), n=0, s=0.0, ss=0.0,
                        lo=np.inf, hi=-np.inf, out=0) for k in self.BOX_KEYS}
        print(f"Boxplot of O, B and O-B before / after BC, observations used in the fit "
              f"(quartiles from {bw:g} K bins); O-B after BC from a second reading of the files")

    def _box_add(self, ich, key, x):
        st = self.box['ch'][ich][key]
        if x.size == 0:
            return
        lo, hi = self.box['lims'][key]
        nb = st['h'].size
        k = np.floor((x - lo)/self.box['bw']).astype(np.int64)
        st['out'] += int(((k < 0) | (k >= nb)).sum())
        st['h'] += np.bincount(np.clip(k, 0, nb - 1), minlength=nb)   # outside: end bins
        st['n'] += x.size
        st['s'] += x.sum()
        st['ss'] += x @ x
        st['lo'], st['hi'] = min(st['lo'], x.min()), max(st['hi'], x.max())

    def box_stats(self, ich, key, whis=1.5):
        '''matplotlib bxp stats from the histogram: quartiles interpolated in the bin, whiskers
           at the last non-empty bin inside whis * IQR, fliers = min / max if beyond'''
        st = self.box['ch'][ich][key]
        n = st['n']
        if n == 0:
            return None
        h, bw = st['h'], self.box['bw']
        lo0 = self.box['lims'][key][0]
        c = np.cumsum(h)

        def quant(q):
            t = q*n
            i = int(np.searchsorted(c, t))
            i = min(i, h.size - 1)
            prev = c[i - 1] if i > 0 else 0.0
            v = lo0 + bw*(i + (t - prev)/h[i] if h[i] > 0 else i)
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

    def needs_second_reading(self):
        return self.box is not None or (self.dens is not None and self.dens['after_bc'])

    def add_file_after(self, fname, results):
        '''second reading of one file, with the new beta: O-B after BC (d - beta P) for the
           density plot (after_bc) and B / O-B after BC for the boxplot'''
        g = self.groups
        dens = self.dens['ch'] if self.dens is not None and self.dens['after_bc'] else {}
        with h5py.File(fname, "r") as f:
            values, err, mask = self._select(fname, f)
        for ich in range(len(self.channels)):
            if ich not in dens and self.box is None:
                continue
            sel = mask[:, ich]
            if not sel.any():
                continue
            P = self._predictors(values, sel, ich)
            d = values[g['obs']][sel, ich] - values[g['hofx']][sel, ich] + values[g['bias']][sel, ich]
            corr = np.asarray(results[ich]['beta']) @ P
            r = d - corr
            if ich in dens:
                st = dens[ich]
                x, ok = self._dens_x(values, sel, ich)
                st['Ha'] += np.histogram2d(x[ok], r[ok], bins=[st['xe'], st['ye']])[0]
            if self.box is not None:
                self._box_add(ich, 'Ba', values[g['obs']][sel, ich] - r)
                self._box_add(ich, 'da', r)

    def set_monitor(self, names):
        '''monitor_predictors: per-file mean / std of these predictors over the selected
           observations ('all': every predictor except constant)'''
        if names in (None, '', [], False):
            return
        if isinstance(names, str) and names.lower() == 'all':
            names = [p for p in self.predictorNames if p != 'constant']
        names = [str(n) for n in ([names] if isinstance(names, str) else names)]
        unknown = [n for n in names if n not in self.predictorNames]
        if unknown:
            raise ValueError(f"monitor_predictors {unknown} are not predictor names; "
                             f"names: {self.predictorNames}")
        self.monitor = names
        print(f"Monitor predictors (mean / std over the selected observations): {names}")

    def _monitor_line(self, label, stats):
        '''print and keep {(name, ch): (n, mean, std)} of one file (or all files)'''
        for name in self.monitor:
            parts = []
            for ch in self.channels:
                if (name, ch) in stats:
                    n, m, sd = stats[(name, ch)]
                    parts.append(f"ch{ch} {m:.4g} / {sd:.4g}")
                    self.monitor_rows.append((label, name, ch, n, m, sd))
            print(f"    {name:30s} mean / std: " + ("  ".join(parts) if parts else "no selected obs"),
                  flush=True)

    def monitor_summary(self):
        '''mean / std of the monitored predictors over all files (from the sums)'''
        if not self.monitor:
            return
        print("Monitor predictors, all files:")
        stats = {}
        for ich, a in enumerate(self.acc):
            if a['n'] == 0:
                continue
            for name in self.monitor:
                i = self.predictorNames.index(name)
                m = a['sP'][i]/a['n']
                stats[(name, self.channels[ich])] = (a['n'], m,
                                                     np.sqrt(max(a['sPP'][i, i]/a['n'] - m*m, 0.0)))
        self._monitor_line('all', stats)

    def save_monitor(self, outname):
        with open(outname, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(['cycle', 'predictor', 'channel', 'n', 'mean', 'std'])
            writer.writerows(self.monitor_rows)
        print("Saved predictor statistics to", outname)

    def _select(self, fname, f):
        '''(values {key: (nlocs, nchans)}, err, mask) of one open obsout file'''
        channels = [int(ch) for ch in f['Channel'][:]]
        if channels != self.channels:
            raise ValueError(f"Channels in {fname} differ from the first obsout file")
        ctx  = FileContext(f, self.groups, channels)
        # Rinv = 1/err**2 needs a positive, finite error (also drops fill values)
        err  = self.obs_error.compute(ctx)
        mask = np.isfinite(err) & (err > 0)
        for name, params in self.criteria:
            sel = np.asarray(CRITERIA[name](ctx, **params), dtype=bool)
            if sel.ndim == 1:
                sel = sel[:, None]
            mask &= sel
        values = {key: ctx.read2d(key).astype(np.float64) for key in self.file_keys}
        bf = self.groups.get('bias_file')
        if bf and bf in f:
            values['__file_bias__'] = ctx.read2d(bf).astype(np.float64)
        for v in values.values():
            # O, hofx, bias and file predictors: drop fill values (float fill -3.4e38)
            mask &= np.isfinite(v) & (np.abs(v) < FILL_ABS_MAX)
        for key, (kind, params) in self.computed.items():
            v = np.asarray(COMPUTED_PREDICTORS[kind][0](ctx, **params), np.float64)
            values[key] = np.broadcast_to(v[:, None], err.shape) if v.ndim == 1 else v
            # e.g. no ClearSkyHofX / fixed_bclr for the point: not used
            mask &= np.isfinite(values[key])
        if self.dens is not None:                  # x of the density plot (selection unchanged)
            v = np.asarray(predictor_ca(ctx, **self.dens['x']), np.float64)
            values['__density_x__'] = np.broadcast_to(v[:, None], err.shape) if v.ndim == 1 else v
        for base, (q, _, _) in getattr(self, 'curve_tent', {}).items():
            # cloud effect of a tent group (from the cache of predictor_tent)
            v = np.asarray(tent_proxy(ctx, q), np.float64)
            values['__proxy__' + base] = np.broadcast_to(v[:, None], err.shape) if v.ndim == 1 else v
        return values, err, mask

    def _predictors(self, values, sel, ich):
        '''(npred, nsel) predictor matrix of channel ich, with the tlapmean update applied'''
        rows = []
        for p in self.predictorNames:
            x = values[self.predictorVars[p]][sel, ich]
            if self.lapse_shift is not None and p in ('lapseRate', 'lapseRate_order_2'):
                t = values[self.predictorVars['lapseRate']][sel, ich] + self.lapse_shift[ich]
                x = t if p == 'lapseRate' else t**2
            rows.append(x)
        return np.vstack(rows) if rows else np.zeros((0, int(sel.sum())))

    def add_file(self, fname, label=None):
        g = self.groups
        mstats = {}
        t0 = time.time()
        with h5py.File(fname, "r") as f:
            values, err, mask = self._select(fname, f)
        t1 = time.time()
        for ich, a in enumerate(self.acc):
            sel = mask[:, ich]
            if not sel.any():
                continue
            P = self._predictors(values, sel, ich)
            d = values[g['obs']][sel, ich] - values[g['hofx']][sel, ich] + values[g['bias']][sel, ich]
            e = err[sel, ich]
            PR = P / e**2
            a['n']    += d.size
            a['H']    += PR @ P.T
            a['g']    += PR @ d
            a['sP']   += P.sum(axis=1)
            a['sPP']  += P @ P.T
            a['sPd']  += P @ d
            a['sd']   += d.sum()
            a['sdd']  += d @ d
            a['serr'] += e.sum()
            if self.curves:
                self._curve_add(P, d, ich, values, sel)
            if self.dens is not None:
                self._dens_add(P, d, ich, values, sel)
            if self.box is not None:
                o = values[g['obs']][sel, ich]
                self._box_add(ich, 'O', o)
                self._box_add(ich, 'B', o - d)
                self._box_add(ich, 'd', d)
            if '__file_bias__' in values:
                fb = values['__file_bias__'][sel, ich]
                fb = fb[np.isfinite(fb) & (np.abs(fb) < FILL_ABS_MAX)]
                self.fbias['n'][ich] += fb.size
                self.fbias['s'][ich] += fb.sum()
                self.fbias['sa'][ich] += np.abs(fb).sum()
            for name in self.monitor:
                x = P[self.predictorNames.index(name)]
                mstats[(name, self.channels[ich])] = (x.size, x.mean(), x.std())
        self.nfile = getattr(self, 'nfile', 0) + 1
        print(f"[{time.strftime('%H:%M:%S')}] file {self.nfile}: read {t1 - t0:.1f} s, "
              f"sums {time.time() - t1:.1f} s, kept {int(mask.sum())} of {mask.size} "
              f"(location x channel): {fname}", flush=True)
        if self.monitor:
            self._monitor_line(label or fname, mstats)

    def bias_summary(self, includes):
        '''mean ObsBias of the files over the selected observations, and how B was formed'''
        bf = self.groups.get('bias_file')
        f = self.fbias
        parts = [f"ch{ch} {f['s'][i]/f['n'][i]:.4g} (|.| {f['sa'][i]/f['n'][i]:.4g})"
                 for i, ch in enumerate(self.channels) if f['n'][i] > 0]
        form = f"B = hofx - {bf}" if includes else "B = hofx (hofx_includes_bias: false)"
        print(f"{bf} in the obsout files, mean over the selected obs: " +
              ("  ".join(parts) if parts else "not read") + f";  {form}")
        if not includes and any(f['sa'][i] > 0 for i in range(len(self.channels))):
            print(f"Note: {bf} is not zero but not used (hofx_includes_bias: false)")

    def update_tlapmean(self, fnames, tlapmean_input, tlapmean_output, instrument):
        # the lapseRate predictor in obsout is (tlapse - tlapmean_input): restore tlapse,
        # re-center it on the mean of the selected samples, and write the new tlapmean.
        # A first pass over the files (lapseRate only); call before add_file.
        if 'lapseRate' not in self.predictorNames:
            print("Warning: lapseRate not in predictors, tlapmean not updated.")
            return
        key = self.predictorVars['lapseRate']
        tmean_in = np.zeros(len(self.channels))
        if tlapmean_input and os.path.exists(tlapmean_input):
            with open(tlapmean_input, "r") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) < 3:
                        continue
                    channel = int(parts[1])
                    if channel in self.channels:
                        tmean_in[self.channels.index(channel)] = float(parts[2])
        else:
            print(f"Warning: tlapmean input {tlapmean_input} not exist, assume zero tlapmean.")
        s, n = np.zeros(len(self.channels)), np.zeros(len(self.channels))
        for i, fname in enumerate(fnames):
            t0 = time.time()
            with h5py.File(fname, "r") as f:
                values, _, mask = self._select(fname, f)
            print(f"[{time.strftime('%H:%M:%S')}] tlapmean pass, file {i + 1}: read "
                  f"{time.time() - t0:.1f} s: {fname}", flush=True)
            s += np.where(mask, values[key], 0.0).sum(axis=0)
            n += mask.sum(axis=0)
        # no observation to recompute tlapmean, keep 0
        tmean = np.where(n > 0, tmean_in + s/np.maximum(n, 1), 0.0)
        self.lapse_shift = tmean_in - tmean         # new lapseRate = file value + shift
        os.makedirs(os.path.dirname(os.path.abspath(tlapmean_output)), exist_ok=True)
        with open(tlapmean_output, "w") as f:
            for ich, ch in enumerate(self.channels):
                f.write(f"{instrument} {ch} {tmean[ich]:.6E}\n")
        print("Updated tlapmean to", tlapmean_output)


# =========================================================
# satbias file I/O
# =========================================================
class SatbiasIO():
    def __init__(self, predictorNames, channels, prior_variance):
        self.predictorNames = predictorNames
        self.channels       = channels
        self.prior_variance = prior_variance
        self.num_obs_used   = np.zeros(len(channels))
        # beta_dict / err_dict: {'predname': array of nChannels}
        self.beta_dict = {}
        self.err_dict  = {}
        for key in predictorNames:
            self._init_key(key)

    def _prior_variance(self, key):
        if isinstance(self.prior_variance, dict):
            return float(self.prior_variance.get(key, self.prior_variance.get('default', DEFAULT_PRIOR_VARIANCE)))
        return float(self.prior_variance)

    def _init_key(self, key):
        nch = len(self.channels)
        self.beta_dict[key] = np.zeros(nch, dtype=np.float64)
        self.err_dict[key]  = self._prior_variance(key)*np.ones(nch, dtype=np.float64)

    def read(self, fname, inflation_factor):
        # coefficients of predictors not solved here are carried over to the output unchanged
        with h5py.File(fname, "r") as hdf5:
            file_channels = [int(ch) for ch in hdf5['Channel'][:]]
            index = [file_channels.index(ch) if ch in file_channels else None for ch in self.channels]
            missing_ch = [ch for ch, j in zip(self.channels, index) if j is None]
            if missing_ch:
                print(f"Warning: channels {missing_ch} not in {fname}, use prior for them")
            for groupname, store, factor in (('BiasCoefficients',      self.beta_dict, 1.0),
                                             ('BiasCoefficientErrors', self.err_dict,  inflation_factor)):
                group = hdf5[groupname]
                for key in group.keys():
                    if key not in self.beta_dict:
                        self._init_key(key)
                    values = group[key][0, :]  #(1,nch)
                    for ich, j in enumerate(index):
                        if j is not None:
                            store[key][ich] = factor*values[j]
            for p in self.predictorNames:
                old = LEGACY_NAMES.get(p)
                if p not in hdf5['BiasCoefficients'] and old in hdf5['BiasCoefficients']:
                    print(f"Note: {p} not in {fname}, start from its coefficients under the "
                          f"earlier name {old}")
                    self.beta_dict[p] = self.beta_dict.pop(old)
                    self.err_dict[p] = self.err_dict.pop(old)
            missing = [p for p in self.predictorNames if p not in hdf5['BiasCoefficients']
                       and LEGACY_NAMES.get(p) not in hdf5['BiasCoefficients']]
            if missing:
                print(f"Warning: predictors {missing} not in {fname}, use prior for them")
        print("Read initial satbias from", fname)

    def getBeta(self, ich):
        return np.array([self.beta_dict[key][ich] for key in self.predictorNames])

    def getCov(self, ich):
        return np.diag([self.err_dict[key][ich] for key in self.predictorNames])

    def set(self, ich, beta, variance, num_obs_used):
        for i, key in enumerate(self.predictorNames):
            self.beta_dict[key][ich] = beta[i]
            self.err_dict[key][ich]  = variance[i]
        self.num_obs_used[ich] = num_obs_used

    def _addLabel_to_hdf5Varialbe(self, f, varname, data_dim1, data_dim2):
        h5var = f[varname]
        h5var.dims[0].attach_scale(data_dim1)
        h5var.dims[1].attach_scale(data_dim2)

    def save(self, outname):
        n_Records = 1
        shape     = (n_Records, len(self.channels))
        with h5py.File(outname, "w") as f:
            # Set global attributes
            f.attrs["_ioda_layout"] = "ObsGroup"
            f.attrs["_ioda_layout_version"] = 0
            # Create root-level datasets
            var_channel = f.create_dataset("Channel", data=np.array(self.channels),    dtype=np.int32)
            var_record  = f.create_dataset("Record",  data=np.array(range(n_Records)), dtype=np.int32)
            # write Number of Observation Used
            f.create_dataset("numberObservationsUsed", data=self.num_obs_used.reshape(shape), dtype=np.int32)
            self._addLabel_to_hdf5Varialbe(f, 'numberObservationsUsed', var_record, var_channel)
            # write for each predictor
            group_beta = f.create_group("BiasCoefficients")
            group_err  = f.create_group("BiasCoefficientErrors")
            for key in self.beta_dict.keys():
                group_beta.create_dataset(key, data=self.beta_dict[key].reshape(shape), dtype=np.float32)
                group_err.create_dataset(key,  data=self.err_dict[key].reshape(shape),  dtype=np.float32)
                self._addLabel_to_hdf5Varialbe(f, 'BiasCoefficients/'+key,      var_record, var_channel)
                self._addLabel_to_hdf5Varialbe(f, 'BiasCoefficientErrors/'+key, var_record, var_channel)
        print("Updated satbias to", outname)


# =========================================================
# solver
# =========================================================
class MPAS_JEDI_BiasCorrection():
    def __init__(self, obsout_reader, satbias_io):
        self.obsout_reader = obsout_reader
        self.satbias_io    = satbias_io
        self.channels      = obsout_reader.channels
        self.predNames     = obsout_reader.predictorNames
        self.results       = []

    def solve_beta(self, ich):
        # hessian: [B^-1 + P @ R^-1 @ P^T]
        # beta =   [B^-1 + P @ R^-1 @ P^T]^-1 [B^-1@beta0 + P @ R^-1 @ Yd]
        a      = self.obsout_reader.acc[ich]
        n      = a['n']
        beta0  = self.satbias_io.getBeta(ich)
        # B is diagonal: invert element-wise, since pinv drops small variances next to 1e20 ones
        Binv   = np.diag(1.0/np.diag(self.satbias_io.getCov(ich)))
        A      = np.linalg.pinv(Binv + a['H'])
        beta   = A @ (Binv @ beta0 + a['g'])
        self.satbias_io.set(ich, beta, np.diag(A), n)

        # statistics of d and of d - P^T beta from the sums (no per-observation data kept)
        div  = (lambda x: float(x)/n) if n > 0 else (lambda x: np.nan)
        sdd_after = a['sdd'] - 2.0*beta @ a['sPd'] + beta @ a['sPP'] @ beta
        return {
            'channel':          self.channels[ich],
            'obs_num':          n,
            'omb_mean_before':  div(a['sd']),
            'omb_rms_before':   np.sqrt(div(a['sdd'])),
            'omb_mean_after':   div(a['sd'] - beta @ a['sP']),
            'omb_rms_after':    np.sqrt(max(div(sdd_after), 0.0)) if n > 0 else np.nan,
            'bias_total':       div(beta @ a['sP']),
            'obs_error_mean':   div(a['serr']),
            'bias_components':  [div(a['sP'][i]*beta[i]) for i in range(len(self.predNames))],
            'beta':             beta,
            'beta_variance':    np.diag(A),
        }

    def update(self):
        self.results = [self.solve_beta(ich) for ich in range(len(self.channels))]
        for r in self.results:
            self.print_result(r)

    def print_result(self, r):
        string = "UPDATE: ch%d " % r['channel']
        if r['obs_num'] > 0:
            string += " nobs= %d " % r['obs_num']
            string += " RMS(omb)= %.2f -> %.2f " % (r['omb_rms_before'], r['omb_rms_after'])
            string += " MEAN(omb)= %8.4f -> %8.4f " % (r['omb_mean_before'], r['omb_mean_after'])
            string += " err= %.2f " % r['obs_error_mean']
            string += " obsbias= %.2f [" % r['bias_total']
            string += "".join(" %.2f " % b for b in r['bias_components'])
            string += "]"
        else:
            string += " no valid observations"
        print(string)

    def save(self, outname):
        self.satbias_io.save(outname)

    def save_csv(self, outname):
        header = ['channel', 'obs_num', 'omb_mean_before', 'omb_rms_before',
                  'omb_mean_after', 'omb_rms_after', 'bias_total', 'obs_error_mean'] + \
                 ['bias_'+p          for p in self.predNames] + \
                 ['beta_'+p          for p in self.predNames] + \
                 ['beta_variance_'+p for p in self.predNames]
        with open(outname, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for r in self.results:
                writer.writerow([r[key] for key in header[:8]] + list(r['bias_components']) +
                                list(r['beta']) + list(r['beta_variance']))
        print("Saved csv to", outname)


# =========================================================
# correction curves
# =========================================================
def ca_name_text(q):
    '''x-axis label of a tent group: its cloud effect'''
    return f"{_ca_name(q)}  (cloud effect [K])"

def plot_correction_curves(obsout, results, beta0, outname, instrument, min_count=20):
    '''per predictor group with powers, one figure, a panel per channel: sum beta_k p^k vs p
       (new coefficients; dashed: the satbias_input ones), the binned mean of the O-B part this
       group has to fit (d minus the other predictors' correction), and the histogram of p'''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for base, members in obsout.curves:
        idx = [k for k, _, _ in members]
        orders = [o for _, _, o in members]
        chans = [ich for ich in range(len(obsout.channels)) if (base, ich) in obsout.curve_acc]
        if not chans:
            continue
        ncol = min(4, len(chans))
        nrow = int(np.ceil(len(chans)/ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.4*ncol, 3.6*nrow), squeeze=False)
        for ax in axes.flat[len(chans):]:
            ax.set_visible(False)
        for ax, ich in zip(axes.flat, chans):
            st = obsout.curve_acc[(base, ich)]
            beta = np.asarray(results[ich]['beta'])
            other = [j for j in range(len(beta)) if j not in idx]
            keys = sorted(st['bins'])
            n = np.array([st['bins'][k][0] for k in keys])
            centre = (np.array(keys) + 0.5)*st['w']
            target = np.array([(st['bins'][k][1] - beta[other] @ st['bins'][k][2][other])/st['bins'][k][0]
                               for k in keys])
            ax2 = ax.twinx()
            ax2.bar(centre, n, width=st['w'], color='0.85', zorder=0)
            ax2.set_yscale('log')
            ax2.set_ylabel('count (log)', fontsize=7, color='0.5')
            ax2.tick_params(labelsize=7, colors='0.5')
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
            tent = obsout.curve_tent.get(base)
            ok = n >= min_count
            ax.plot(centre[ok], target[ok], 'o', ms=3, color='C1',
                    label=f'binned mean O−B − other predictors (n ≥ {min_count})')
            if tent is None:
                p = np.linspace(st['lo'], st['hi'], 400)
                curve = lambda b: sum(b[k]*p**o for k, o in zip(idx, orders))
                lab = 'Σ β·p^k'
            else:
                _, nt, mx = tent
                xmax = float(tent_max(mx, [obsout.channels[ich]])[0, 0])
                p = np.linspace(min(st['lo'], 0.0), max(st['hi'], xmax), 600)
                curve = lambda b: sum(b[k]*tent_basis(p, o, nt, xmax) for k, o in zip(idx, orders))
                lab = 'Σ β_j T_j(p)'
                nodes = xmax*np.arange(1, nt + 1)/nt
                for c in nodes:
                    ax.axvline(c, color='0.6', lw=0.4, ls=':')
                ax.plot(nodes, [beta[k] for k in idx], 's', ms=4, color='C0', mfc='none',
                        label='nodes (c_j, β_j)')
            ax.plot(p, curve(beta), '-', color='C0', lw=1.8, label=f'{lab} (new)')
            if beta0 is not None:
                ax.plot(p, curve(np.asarray(beta0[ich])), '--', color='C0', lw=1.2, alpha=0.6,
                        label=f'{lab} (satbias_input)')
            ax.axhline(0, color='k', lw=0.5)
            ax.set_xlim(p[0], p[-1])
            ax.set_title(f"ch{obsout.channels[ich]}  N={int(n.sum()):,}", fontsize=9)
            ax.set_xlabel(base if tent is None else
                          ca_name_text(tent[0]), fontsize=8)
            ax.set_ylabel('correction [K]', fontsize=8)
            ax.tick_params(labelsize=7)
        axes.flat[0].legend(fontsize=6.5, loc='best')
        if base in obsout.curve_tent:
            fig.suptitle(f"{instrument}: correction of {base} ({len(orders)} tents, max per channel "
                         f"{obsout.curve_tent[base][2]}) = Σ β_j T_j(p) vs cloud effect p; "
                         "grey: histogram of p", fontsize=10)
        else:
            fig.suptitle(f"{instrument}: correction of {base} (orders {orders}) = "
                         + " + ".join(f"β{o}·p" + (f"^{o}" if o != 1 else "") for o in orders)
                         + " vs p; grey: histogram of p", fontsize=10)
        fig.tight_layout()
        fname = outname.replace('{group}', base)
        fig.savefig(fname, dpi=130)
        plt.close(fig)
        print("Saved correction curve to", fname)


OKAMOTO_COLORS = [                                   # as plot_omb_binned (Okamoto 2017)
    "#1b1d5e", "#262f86", "#2e45a8", "#3560c4", "#3d7ad6", "#4b94df",
    "#5aaee0", "#6cc5d4", "#86d2a6", "#a8d86c", "#cbdc3c", "#ecd82a",
    "#f6ad25", "#f07b20", "#e2441c", "#b51d1d", "#7a1010",
]

def _smooth(H, passes=1):
    '''3x3 box average repeated `passes` times (for the contours)'''
    A = np.asarray(H, dtype=float)
    for _ in range(int(passes)):
        Q = np.pad(A, 1, mode='edge')
        A = sum(Q[i:i + A.shape[0], j:j + A.shape[1]] for i in range(3) for j in range(3))/9.0
    return A

def plot_density(obsout, results, outname, instrument, nfiles):
    '''density of (cloud amount, O-B) of the observations used in the fit, after Okamoto
       (2017) as in plot_omb_binned: row 1 O-B before BC with its conditional mean and the mean
       fitted correction per bin, row 2 (after_bc) O-B after BC with its conditional mean'''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
    D = obsout.dens
    chans = [ich for ich, st in D['ch'].items() if st['H'].sum() > 0]
    if not chans:
        print("Note: no observations in the density bins: density plot skipped")
        return
    rows = ['before'] + (['after'] if D['after_bc'] else [])
    cmap = LinearSegmentedColormap.from_list('okamoto', OKAMOTO_COLORS)
    vmax = max(max(D['ch'][i]['H'].max(), D['ch'][i]['Ha'].max()) for i in chans)
    lhi = max(np.ceil(np.log10(max(vmax, 10.0))), 1.0)
    levels = np.arange(0.0, lhi + 0.125, 0.25)
    norm = BoundaryNorm(levels, ncolors=cmap.N, clip=True)
    clev = [float(v) for v in range(1, int(lhi))]
    xq = _ca_name(dict(D['x']))
    halo = [pe.Stroke(linewidth=3.2, foreground='w'), pe.Normal()]
    ncol = len(chans)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(3.6*ncol + 0.8, 3.1*len(rows) + 1.2),
                             squeeze=False, constrained_layout=True)
    mesh = None
    for ir, row in enumerate(rows):
        for ic, ich in enumerate(chans):
            ax, st, res = axes[ir][ic], D['ch'][ich], results[ich]
            H = st['H'] if row == 'before' else st['Ha']
            with np.errstate(divide='ignore'):
                L = np.where(H > 0, np.log10(np.where(H > 0, H, 1.0)), np.nan)
            xe, ye = st['xe'], st['ye']
            mesh = ax.pcolormesh(xe, ye, L.T, cmap=cmap, norm=norm, rasterized=True)
            if clev:
                Hs = _smooth(H, 1)
                Ls = np.where(Hs > 0, np.log10(np.where(Hs > 0, Hs, 1.0)), -1.0)
                cs = ax.contour(0.5*(xe[:-1] + xe[1:]), 0.5*(ye[:-1] + ye[1:]), Ls.T, levels=clev,
                                colors='k', linewidths=0.6, zorder=3.5)
                if cs.levels.size:
                    ax.clabel(cs, fmt=lambda v: f"{v:g}", fontsize=6, inline=True)
            ax.axhline(0.0, ls=(0, (4, 3)), color='0.35', lw=0.7, zorder=3)
            # conditional means per x bin from the sums (all selected obs in the bin)
            xc = 0.5*(xe[:-1] + xe[1:])
            ok = st['n'] >= D['min_count']
            beta = np.asarray(res['beta'])
            with np.errstate(invalid='ignore', divide='ignore'):
                mb = np.where(ok, st['sd']/st['n'], np.nan)
                corr = np.where(ok, (st['sP'] @ beta)/st['n'], np.nan)
            if row == 'before':
                ax.plot(xc, mb, color='k', lw=1.6, zorder=4, path_effects=halo,
                        label='conditional mean O−B')
                ax.plot(xc, corr, color='tab:red', lw=1.4, ls=(0, (5, 2)), zorder=4,
                        path_effects=halo, label='mean fitted correction Σβp')
                m, rms = res['omb_mean_before'], res['omb_rms_before']
            else:
                ax.plot(xc, mb - corr, color='k', lw=1.6, zorder=4, path_effects=halo,
                        label='conditional mean O−B after BC')
                m, rms = res['omb_mean_after'], res['omb_rms_after']
            sd = np.sqrt(max(rms*rms - m*m, 0.0)) if np.isfinite(rms) else np.nan
            inside = int(H.sum())
            txt = (f"N={int(res['obs_num']):,} (in plot {inside:,})\nO−B mean={m:.2f}\n"
                   f"O−B SD={sd:.2f}")
            if st['nmiss']:
                txt += f"\n(no {xq}: {st['nmiss']:,})"
            ax.text(0.97, 0.03, txt, transform=ax.transAxes, va='bottom', ha='right', fontsize=7,
                    zorder=5, bbox=dict(boxstyle='round', fc='white', ec='0.7', alpha=0.85))
            ax.set_xlim(xe[0], xe[-1])
            ax.set_ylim(ye[0], ye[-1])
            ax.set_title(f"ch{obsout.channels[ich]}  O−B {'before' if row == 'before' else 'after'} BC",
                         loc='left', fontsize=10)
            ax.set_xlabel(f"{xq} [K]" if ir == len(rows) - 1 else '')
            ax.set_ylabel('O−B [K]' if ic == 0 else '')
            if ic == 0:
                ax.legend(fontsize=6.5, loc='upper left', framealpha=0.85)
    cb = fig.colorbar(mesh, ax=axes, shrink=0.85, pad=0.01)
    cb.set_label(f"log10 number per {D['bw']:g} K × {D['bw']:g} K bin")
    fig.suptitle(f"{instrument}: O−B vs {xq} ({ca_text(*ca_settings(dict(D['x']), 'density.x')[:3])}, "
                 f"cloud {D['x']['cloud']}, without BC), observations used in the fit "
                 f"(data_selection; unweighted counts), {nfiles} files", fontsize=10)
    fig.savefig(outname, dpi=130)
    plt.close(fig)
    print("Saved density plot to", outname)


def plot_boxplot(obsout, spec, outname, instrument, nfiles):
    '''boxplots after Okamoto (2017, QJRMS, Fig. 11) as in plot_omb_dist, one column per channel:
       row 1 O, B before BC, B after BC; row 2 O-B before and after BC'''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    whis = float(spec.get('whis', 1.5))
    minmax = bool(spec.get('show_minmax', False))
    chans = [ich for ich in range(len(obsout.channels)) if obsout.box['ch'][ich]['O']['n'] > 0]
    want = spec.get('channels')
    if want is not None:
        chans = [ich for ich in chans if obsout.channels[ich] in [int(c) for c in want]]
    if not chans:
        print("Note: no observations for the boxplot: skipped")
        return
    rows = [(('O', 'O', '0.6'), ('B', 'B before BC', 'tab:blue'), ('Ba', 'B after BC', 'tab:red')),
            (('d', 'O−B before BC', 'tab:blue'), ('da', 'O−B after BC', 'tab:red'))]

    def ylim(name, ch):
        v = spec.get(name)
        v = v.get(ch, v.get(str(ch))) if isinstance(v, dict) else v
        return None if v is None else (float(v[0]), float(v[1]))
    ncol = len(chans)
    fig, axes = plt.subplots(2, ncol, figsize=spec.get('figsize') or (max(3.0*ncol + 0.6, 9.0), 8.2),
                             squeeze=False, constrained_layout=True)
    for ic, ich in enumerate(chans):
        ch = obsout.channels[ich]
        for ir, row in enumerate(rows):
            ax = axes[ir][ic]
            stats, cols = [], []
            for key, label, col in row:
                s = obsout.box_stats(ich, key, whis)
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
            lim = ylim('bt_ylim' if ir == 0 else 'omb_ylim', ch)
            if lim:
                ax.set_ylim(*lim)
            out = sum(s['out'] for s in stats)
            ax.set_title(f"ch{ch}  {'O / B' if ir == 0 else 'O−B'}  (N={stats[0]['n']:,})"
                         + (f"\n{out:,} values beyond the histogram range" if out else ''),
                         loc='left', fontsize=9.5)
            if ic == 0:
                ax.set_ylabel('BT [K]' if ir == 0 else 'O−B [K]')
    fig.suptitle(f"{instrument}: O, B and O−B before / after BC, observations used in the fit "
                 f"(data_selection), {nfiles} files\nbox: Q1–Q3, whiskers: {whis:g}×IQR, line: "
                 f"median, ×: mean" + (", dots: min / max beyond the whiskers" if minmax else "")
                 + f" (quantiles from {obsout.box['bw']:g} K bins)", fontsize=10)
    fig.savefig(outname, dpi=130)
    plt.close(fig)
    print("Saved boxplot to", outname)


# =========================================================
# driver
# =========================================================
def _none_if_null(value):
    if isinstance(value, str) and value.strip().lower() in ('', 'null', 'none'):
        return None
    return value

def load_config(fname):
    with open(fname, "r") as f:
        cfg = yaml.safe_load(f)
    for key in ['expname_tag', 'path_template', 'experiment', 'instruments', 'predictors',
                'satbias_output']:
        if key not in cfg:
            hint = (" (obsout.dir / subdir / filename / start / end were replaced by root, "
                    "path_template, experiment and cycles, as in plot_omb_binned.yaml)"
                    if key in ('path_template', 'experiment') else "")
            raise KeyError(f"'{key}' is required in {fname}{hint}")
    obs = cfg.get('obsout') or {}
    for old in ('dir', 'subdir', 'filename', 'start', 'end'):
        if old in obs:
            raise KeyError(f"obsout.{old} is no longer used: set root / path_template / "
                           f"experiment / cycles instead (see mpas_jedi_satbias_offline.yaml)")
    obs.setdefault('type', 'hofx')
    cfg['obsout'] = obs
    if isinstance(cfg['experiment'], dict):
        cfg['experiment'] = cfg['experiment']['name']
    if obs['type'] not in DEFAULT_GROUPS:
        raise ValueError(f"obsout.type must be one of {list(DEFAULT_GROUPS)}")
    groups = dict(DEFAULT_GROUPS[obs['type']])
    groups.update(cfg.get('groups') or {})
    # B without bias correction = hofx - bias group (JEDI default: hofx = H(x) + ObsBias), or
    # hofx itself when hofx_includes_bias is false (as bias.hofx_includes_bias of the plot tools)
    cfg['hofx_includes_bias'] = bool(cfg.get('hofx_includes_bias', True))
    groups['bias_file'] = groups['bias']
    if not cfg['hofx_includes_bias']:
        groups['bias'] = NO_BIAS
    cfg['groups'] = groups
    if isinstance(cfg['instruments'], str):
        cfg['instruments'] = [cfg['instruments']]
    cfg['satbias_input']       = _none_if_null(cfg.get('satbias_input'))
    cfg['prior_variance']      = cfg.get('prior_variance', DEFAULT_PRIOR_VARIANCE)
    cfg['prior_err_inflation'] = float(cfg.get('prior_err_inflation', 1.0))
    cfg['criteria'] = build_criteria(cfg.get('data_selection', ['qc_pass']))
    cfg['obs_error_model'] = ObsErrorModel(cfg.get('obs_error'), groups)
    return cfg

def build_cycles(spec):
    # {start, end, interval_hours} or a list of YYYYMMDDHH (as in plot_omb_binned)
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

def obsout_path(cfg, fmt, cycle):
    return cfg['path_template'].format(root=cfg.get('root', ''), experiment=cfg['experiment'],
                                       cycle=cycle, lead=cfg.get('lead', 0),
                                       **dict(cfg.get('templates') or {}), **fmt)

def find_obsout_files(cfg, fmt):
    # the obsout file of every cycle; without `cycles`, every YYYYMMDDHH found on disk
    if cfg.get('cycles') is None:
        marker = '@@CYCLE@@'
        tmpl = obsout_path(cfg, fmt, marker)
        head, tail = tmpl.split(marker, 1)
        rx = re.compile(re.escape(head) + r'(\d{10})' + re.escape(tail).replace(re.escape(marker), r'\1'))
        found = glob.glob(glob.escape(head) + '[0-9]' * 10 + glob.escape(tail).replace(marker, '[0-9]' * 10))
        cycles = sorted({m.group(1) for m in map(rx.fullmatch, found) if m})
        print(f"cycles: not set, {len(cycles)} found on disk"
              + (f" ({cycles[0]} - {cycles[-1]})" if cycles else ""))
    else:
        cycles = build_cycles(cfg['cycles'])
    fnames, missing, used = [], [], []
    for c in cycles:
        fname = obsout_path(cfg, fmt, c)
        if os.path.exists(fname):
            fnames.append(fname)
            used.append(c)
        elif cfg.get('skip_missing', True):
            missing.append(c)
        else:
            raise FileNotFoundError(fname)
    print(f"Found {len(fnames)} obsout files for {len(cycles)} cycles")
    if missing:
        print(f"Warning: no obsout file at {' '.join(missing)}")
    return fnames, used

def run_instrument(cfg, instrument):
    print("=================================")
    print(instrument)
    fmt = dict(expname_tag=cfg['expname_tag'], instrument=instrument, type=cfg['obsout']['type'])
    out = cfg['satbias_output']
    output_dir = out['dir'].format(**fmt)
    fmt['output_dir'] = output_dir
    os.makedirs(output_dir, exist_ok=True)

    obsout_fnames, obsout_cycles = find_obsout_files(cfg, fmt)
    if not obsout_fnames:
        print(f"Warning: no obsout files for {instrument}, skipped")
        return
    obsout = ObsoutReader(obsout_fnames[0], cfg['groups'], cfg['predictors'], cfg['criteria'],
                          cfg['obs_error_model'])
    obsout.set_monitor(cfg.get('monitor_predictors'))
    ccfg = cfg.get('correction_curve') or {}
    obsout.set_curves(ccfg)
    dcfg = cfg.get('density') or {}
    obsout.set_density(dcfg)
    bcfg = cfg.get('boxplot') or {}
    obsout.set_boxplot(bcfg)
    tlapmean = cfg.get('tlapmean') or {}
    if tlapmean.get('update', False):
        tlapmean_input = _none_if_null(tlapmean.get('input'))
        obsout.update_tlapmean(obsout_fnames,
                               tlapmean_input.format(**fmt) if tlapmean_input else None,
                               tlapmean['output'].format(**fmt), instrument)
    for fname, cycle in zip(obsout_fnames, obsout_cycles):
        obsout.add_file(fname, cycle)
    obsout.monitor_summary()
    obsout.bias_summary(cfg['hofx_includes_bias'])
    if obsout.monitor:
        mname = _none_if_null(out.get('predictor_stats', 'predictor_stats_{instrument}.csv'))
        if mname:
            obsout.save_monitor(os.path.join(output_dir, mname.format(**fmt)))

    satbias = SatbiasIO(obsout.predictorNames, obsout.channels, cfg['prior_variance'])
    if cfg['satbias_input'] is None:
        print("satbias_input is null, start from zero beta with prior_variance", cfg['prior_variance'])
    else:
        satbias_input = cfg['satbias_input'].format(**fmt)
        if os.path.exists(satbias_input):
            satbias.read(satbias_input, cfg['prior_err_inflation'])
        else:
            print(f"Warning: {satbias_input} not exist, start from zero beta with prior_variance",
                  cfg['prior_variance'])

    beta0 = None
    if cfg['satbias_input'] is not None and os.path.exists(cfg['satbias_input'].format(**fmt)):
        beta0 = [satbias.getBeta(ich) for ich in range(len(obsout.channels))]
    bc = MPAS_JEDI_BiasCorrection(obsout, satbias)
    bc.update()
    if obsout.curves:
        cname = ccfg.get('file', 'correction_curve_{group}_{instrument}.png')
        fmt_c = dict(fmt, group='{group}')
        plot_correction_curves(obsout, bc.results, beta0,
                               os.path.join(output_dir, cname.format(**fmt_c)), instrument,
                               int(ccfg.get('min_count', 20)))
    if obsout.needs_second_reading():
        print("Reading the files again for O-B after BC (density after_bc / boxplot)")
        for fname in obsout_fnames:
            obsout.add_file_after(fname, bc.results)
    if obsout.box is not None:
        plot_boxplot(obsout, bcfg, os.path.join(output_dir, bcfg['file'].format(**fmt)),
                     instrument, len(obsout_fnames))
    if obsout.dens is not None:
        plot_density(obsout, bc.results, os.path.join(output_dir, dcfg['file'].format(**fmt)),
                     instrument, len(obsout_fnames))
    bc.save(os.path.join(output_dir, out.get('h5', 'satbias_{instrument}.h5').format(**fmt)))
    csv_name = _none_if_null(out.get('csv'))
    if csv_name:
        bc.save_csv(os.path.join(output_dir, csv_name.format(**fmt)))

if __name__ == "__main__":
    # print each line at once, also when the output goes to a file, a pipe or a batch log
    sys.stdout.reconfigure(line_buffering=True)
    if len(sys.argv) != 2:
        print("Usage: python %s config.yaml" % sys.argv[0])
        sys.exit(0)
    cfg = load_config(sys.argv[1])
    print("expname_tag:", cfg['expname_tag'])
    print("experiment:", cfg['experiment'])
    print("groups:", cfg['groups'])
    print("data_selection:", cfg['criteria'])
    for instrument in cfg['instruments']:
        run_instrument(cfg, instrument)
