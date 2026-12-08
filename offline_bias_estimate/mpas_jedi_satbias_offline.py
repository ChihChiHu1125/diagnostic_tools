#!/usr/bin/env python3
'''
Description: Offline estimator of the VarBC coefficients and their error variances for the MPAS-JEDI
             radiance DA. YAML-driven version of mpas_jedi_satbias_estimator.py and its PBS shell driver.
Usage:       python mpas_jedi_satbias_offline.py config.yaml
Date:        Oct. 2026

For each instrument listed in the YAML:
  (1) collect obsout_{type}_{instrument}.h5 from every YYYYMMDDHH directory under obsout.dir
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

Predictors:
  `predictors` lists obsout variables by their full name (a group such as constantPredictor,
  or a path such as MetaData/sensorZenithAngle), optionally {var: ..., name: ...} with the
  coefficient name in satbias; the default name is the last path element without a
  trailing "Predictor". "all" takes every *Predictor group.
'''
import csv
import os
import re
import sys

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

@register_criterion('cloud_consistent')
def cloud_consistent(ctx, threshold=5.0, clear_bt_group='clearBkgBrightnessTemperaturePredictor',
                     require_clear_warmest=True):
    '''Observation and model agree on the cloud impact: |cld_obs - cld_model| < threshold,
       cld = max(clearBT - BT, 0); optionally also clearBT >= max(obsBT, modelBT).'''
    clrBT   = ctx.read2d(clear_bt_group)
    obsBT   = ctx.read2d(ctx.groups['obs'])
    modelBT = ctx.read2d(ctx.groups['hofx']) - ctx.read2d(ctx.groups['bias'])
    cld_obs   = np.maximum(clrBT - obsBT,   0)
    cld_model = np.maximum(clrBT - modelBT, 0)
    mask = np.abs(cld_obs - cld_model) < threshold
    if require_clear_warmest:
        mask &= clrBT >= np.maximum(obsBT, modelBT)
    return mask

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
        ca = cfg.get('ca') or {}
        self.method = str(ca.get('method', 'O14')).upper()
        if self.method not in CA_METHODS:
            raise ValueError(f"obs_error.ca.method must be one of {list(CA_METHODS)}, not {self.method}")
        if self.method == 'O14':
            self.bclr = 'clear_sky_hofx'
        elif self.method == 'H16':
            self.bclr = 'fixed'
        else:
            self.bclr = str(ca.get('s26_bclr', 'clear_sky_hofx')).lower()
            if self.bclr not in ('clear_sky_hofx', 'fixed'):
                raise ValueError(f"obs_error.ca.s26_bclr must be clear_sky_hofx or fixed, not {self.bclr}")
        self.clear_sky_group = ca.get('clear_sky_group', 'ClearSkyHofX')
        self.fixed_bclr = {int(k): float(v) for k, v in (ca.get('fixed_bclr') or DEFAULT_FIXED_BCLR).items()}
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
        bclr = self.clear_sky_group if self.bclr == 'clear_sky_hofx' else 'fixed_bclr'
        form = 'max' if CA_METHODS[self.method] == 'max' else 'mean'
        return (f"R from ramp(CA), CA = {self.method} ({form} of one-sided cloud effects, "
                f"Bclr = {bclr}), ramp = {self.params}")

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
        o = ctx.read2d(g['obs']).astype(np.float64)
        b = ctx.read2d(g['hofx']).astype(np.float64) - ctx.read2d(g['bias'])
        if self.bclr == 'clear_sky_hofx':
            c = ctx.read2d(self.clear_sky_group).astype(np.float64)
        else:
            c = np.array([self.fixed_bclr.get(ch, np.nan) for ch in ctx.channels])[None, :]
        cld = compute_ca(b, o, c, self.method)
        err = np.full(cld.shape, np.nan)
        for ich, ch in enumerate(ctx.channels):
            if ch in self.params:
                err[:, ich] = ramp(cld[:, ich], self.params[ch])
        return err


# =========================================================
# obsout reader
# =========================================================
def resolve_predictors(spec, fname):
    '''[(coefficient name, obsout variable)] from the `predictors` list of the YAML'''
    with h5py.File(fname, "r") as f:
        if spec == 'all':
            keys = [k for k in f.keys() if k.endswith('Predictor')]
            print("Use all predictors in obsout files")
            return [(k[:-len('Predictor')], k) for k in keys]
        out = []
        for item in spec:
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
    ERR = '__obs_error__'   # buffer key of the error used for R

    def __init__(self, fname, groups, predictors, criteria, obs_error):
        self.groups    = groups
        self.criteria  = criteria
        self.obs_error = obs_error
        # extract predictor and channel information from the first file
        with h5py.File(fname, "r") as f:
            self.channels = [int(ch) for ch in f['Channel'][:]]
        pairs = resolve_predictors(predictors, fname)
        self.predictorNames = [n for n, _ in pairs]
        self.predictorVars  = dict(pairs)          # coefficient name -> obsout variable
        for n, v in pairs:
            print(f"  {n:35s} <- {v}")
        print(obs_error.describe())
        obs_error.check_channels(self.channels)
        self.keys = list(dict.fromkeys(list(self.predictorVars.values()) +
                                       [groups['obs'], groups['hofx'], groups['bias']]))
        # _buf[key][ich]: list of selected values from each file; concatenated by finalize()
        self._buf = {key: [[] for _ in self.channels] for key in self.keys + [self.ERR]}
        self.data = None

    def add_file(self, fname):
        with h5py.File(fname, "r") as f:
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
            for key in self.keys:
                var = ctx.read2d(key).astype(np.float64)
                for ich in range(len(self.channels)):
                    self._buf[key][ich].append(var[mask[:, ich], ich])
            for ich in range(len(self.channels)):
                self._buf[self.ERR][ich].append(err[mask[:, ich], ich])
        print(f"read {fname}: kept {int(mask.sum())} of {mask.size} (location x channel)")

    def finalize(self):
        self.data = {key: [np.concatenate(values) for values in per_channel]
                     for key, per_channel in self._buf.items()}
        self._buf = None

    def update_tlapmean(self, tlapmean_input, tlapmean_output, instrument):
        # the lapseRate predictor in obsout is (tlapse - tlapmean_input): restore tlapse,
        # re-center it on the mean of the selected samples, and write the new tlapmean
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
        os.makedirs(os.path.dirname(os.path.abspath(tlapmean_output)), exist_ok=True)
        with open(tlapmean_output, "w") as f:
            for ich, ch in enumerate(self.channels):
                tlapse = self.data[key][ich] + tmean_in[ich]
                # no observation to recompute tlapmean, keep 0
                tmean  = tlapse.mean() if tlapse.size > 0 else 0.0
                tlapse = tlapse - tmean
                self.data[key][ich] = tlapse
                if 'lapseRate_order_2' in self.predictorNames:
                    self.data[self.predictorVars['lapseRate_order_2']][ich] = tlapse**2
                f.write(f"{instrument} {ch} {tmean:.6E}\n")
        print("Updated tlapmean to", tlapmean_output)

    def get_Predictor(self, ich):
        # (npred, nobs)
        return np.vstack([self.data[self.predictorVars[p]][ich] for p in self.predictorNames])

    def get_Yd(self, ich):
        # O - B without bias correction
        g = self.groups
        return self.data[g['obs']][ich] - self.data[g['hofx']][ich] + self.data[g['bias']][ich]

    def get_Rinv(self, ich):
        return 1.0/(self.data[self.ERR][ich]**2)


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
            missing = [p for p in self.predictorNames if p not in hdf5['BiasCoefficients']]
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
def _mean(x):
    return float(np.mean(x)) if x.size > 0 else np.nan

def _rms(x):
    return float(np.sqrt(np.mean(x**2))) if x.size > 0 else np.nan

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
        pred   = self.obsout_reader.get_Predictor(ich)
        Rinv   = self.obsout_reader.get_Rinv(ich)
        Yd     = self.obsout_reader.get_Yd(ich)
        beta0  = self.satbias_io.getBeta(ich)
        # B is diagonal: invert element-wise, since pinv drops small variances next to 1e20 ones
        Binv   = np.diag(1.0/np.diag(self.satbias_io.getCov(ich)))
        P_Rinv = pred * Rinv[None, :]
        A      = np.linalg.pinv(Binv + P_Rinv @ pred.T)
        beta   = A @ (Binv @ beta0 + P_Rinv @ Yd)
        self.satbias_io.set(ich, beta, np.diag(A), Yd.size)

        omb_bc = Yd - pred.T @ beta
        return {
            'channel':          self.channels[ich],
            'obs_num':          Yd.size,
            'omb_mean_before':  _mean(Yd),
            'omb_rms_before':   _rms(Yd),
            'omb_mean_after':   _mean(omb_bc),
            'omb_rms_after':    _rms(omb_bc),
            'bias_total':       _mean(pred.T @ beta),
            'obs_error_mean':   _mean(1.0/np.sqrt(Rinv)),
            'bias_components':  [_mean(pred[i]*beta[i]) for i in range(len(self.predNames))],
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
# driver
# =========================================================
def _none_if_null(value):
    if isinstance(value, str) and value.strip().lower() in ('', 'null', 'none'):
        return None
    return value

def load_config(fname):
    with open(fname, "r") as f:
        cfg = yaml.safe_load(f)
    for key in ['expname_tag', 'obsout', 'instruments', 'predictors', 'satbias_output']:
        if key not in cfg:
            raise KeyError(f"'{key}' is required in {fname}")
    obs = cfg['obsout']
    obs.setdefault('type', 'hofx')
    obs.setdefault('subdir', '')
    obs.setdefault('filename', 'obsout_{type}_{instrument}.h5')
    if obs['type'] not in DEFAULT_GROUPS:
        raise ValueError(f"obsout.type must be one of {list(DEFAULT_GROUPS)}")
    groups = dict(DEFAULT_GROUPS[obs['type']])
    groups.update(cfg.get('groups') or {})
    cfg['groups'] = groups
    if isinstance(cfg['instruments'], str):
        cfg['instruments'] = [cfg['instruments']]
    cfg['satbias_input']       = _none_if_null(cfg.get('satbias_input'))
    cfg['prior_variance']      = cfg.get('prior_variance', DEFAULT_PRIOR_VARIANCE)
    cfg['prior_err_inflation'] = float(cfg.get('prior_err_inflation', 1.0))
    cfg['criteria'] = build_criteria(cfg.get('data_selection', ['qc_pass']))
    cfg['obs_error_model'] = ObsErrorModel(cfg.get('obs_error'), groups)
    return cfg

def find_obsout_files(obs, fmt):
    # every YYYYMMDDHH directory under obsout.dir, optionally within [start, end]
    pattern = re.compile(r'^\d{10}$')
    datetimes = sorted(d for d in os.listdir(obs['dir'])
                       if pattern.match(d) and os.path.isdir(os.path.join(obs['dir'], d)))
    if obs.get('start') is not None:
        datetimes = [d for d in datetimes if int(d) >= int(obs['start'])]
    if obs.get('end') is not None:
        datetimes = [d for d in datetimes if int(d) <= int(obs['end'])]
    fnames, missing = [], []
    for d in datetimes:
        fname = os.path.join(obs['dir'], d, obs['subdir'], obs['filename'].format(**fmt))
        if os.path.exists(fname):
            fnames.append(fname)
        else:
            missing.append(d)
    print(f"Found {len(fnames)} obsout files in {len(datetimes)} datetime directories")
    if missing:
        print(f"Warning: no obsout file at {missing}")
    return fnames

def run_instrument(cfg, instrument):
    print("=================================")
    print(instrument)
    fmt = dict(expname_tag=cfg['expname_tag'], instrument=instrument, type=cfg['obsout']['type'])
    out = cfg['satbias_output']
    output_dir = out['dir'].format(**fmt)
    fmt['output_dir'] = output_dir
    os.makedirs(output_dir, exist_ok=True)

    obsout_fnames = find_obsout_files(cfg['obsout'], fmt)
    if not obsout_fnames:
        print(f"Warning: no obsout files for {instrument}, skipped")
        return
    obsout = ObsoutReader(obsout_fnames[0], cfg['groups'], cfg['predictors'], cfg['criteria'],
                          cfg['obs_error_model'])
    for fname in obsout_fnames:
        obsout.add_file(fname)
    obsout.finalize()

    tlapmean = cfg.get('tlapmean') or {}
    if tlapmean.get('update', False):
        tlapmean_input = _none_if_null(tlapmean.get('input'))
        obsout.update_tlapmean(tlapmean_input.format(**fmt) if tlapmean_input else None,
                               tlapmean['output'].format(**fmt), instrument)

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

    bc = MPAS_JEDI_BiasCorrection(obsout, satbias)
    bc.update()
    bc.save(os.path.join(output_dir, out.get('h5', 'satbias_{instrument}.h5').format(**fmt)))
    csv_name = _none_if_null(out.get('csv'))
    if csv_name:
        bc.save_csv(os.path.join(output_dir, csv_name.format(**fmt)))

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python %s config.yaml" % sys.argv[0])
        sys.exit(0)
    cfg = load_config(sys.argv[1])
    print("expname_tag:", cfg['expname_tag'])
    print("groups:", cfg['groups'])
    print("data_selection:", cfg['criteria'])
    for instrument in cfg['instruments']:
        run_instrument(cfg, instrument)
