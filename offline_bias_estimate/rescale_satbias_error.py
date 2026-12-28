#!/usr/bin/env python
"""
Rescale the coefficient error variances of a satbias h5 (e.g. from mpas_jedi_satbias_offline.py)
so that one target predictor gets a chosen error, keeping the ratios between predictors.

The file stores VARIANCES in BiasCoefficientErrors/<predictor> (shape (1, nchannel)), and so
does the output. Per channel ch:

    s[ch]               = target_variance[ch] / variance[target predictor][ch]
    variance[p][ch]    <- s[ch] * variance[p][ch]          for every predictor p

so the target predictor gets target_variance and variance[p] / variance[target] stays as
it was. BiasCoefficients, Channel, numberObservationsUsed and everything else are copied
unchanged.

The target is given as a standard deviation (std, written to the file squared) or as a
variance; either one value for all channels (default) or {channel: value}.

Channels are left unchanged (with a warning) where the target variance is not a finite
positive number below skip_variance_above (e.g. still the prior 1e20: no observations), and
channels without a target value or not listed in `channels`.

Paths (input, output, csv) may use {exp_tag}, {dir} and any other top-level text or number
of the yaml as placeholders, e.g. input: "{dir}/{exp_tag}/satbias_ahi.h5".

usage: python rescale_satbias_error.py rescale_satbias_error.yaml
"""
import csv
import os
import shutil
import sys

import h5py
import numpy as np
import yaml

ERR_GROUP  = 'BiasCoefficientErrors'
COEF_GROUP = 'BiasCoefficients'


def per_channel(value, channels, where):
    '''{channel: value} (NaN where missing) from one value or a {channel: value} dict'''
    if isinstance(value, dict):
        v = {int(k): float(x) for k, x in value.items()}
        extra = sorted(set(v) - set(channels))
        if extra:
            print(f"Warning: {where} channels {extra} are not in the file, ignored")
        return {ch: v.get(ch, np.nan) for ch in channels}
    return {ch: float(value) for ch in channels}


def target_variance(target, channels):
    '''{channel: target variance} from target.std (squared) or target.variance'''
    has_std, has_var = 'std' in target, 'variance' in target
    if has_std == has_var:
        raise ValueError("target needs exactly one of std (standard deviation) or variance")
    if has_std:
        std = per_channel(target['std'], channels, 'target.std')
        bad = [ch for ch, x in std.items() if np.isfinite(x) and x <= 0]
        if bad:
            raise ValueError(f"target.std must be > 0 (channels {bad})")
        return {ch: x*x for ch, x in std.items()}
    var = per_channel(target['variance'], channels, 'target.variance')
    bad = [ch for ch, x in var.items() if np.isfinite(x) and x <= 0]
    if bad:
        raise ValueError(f"target.variance must be > 0 (channels {bad})")
    return var


def fill_paths(cfg, fname):
    '''input / output / csv with {name} replaced by the top-level text / number `name`'''
    keys = {k: v for k, v in cfg.items() if isinstance(v, (str, int, float)) and not
            isinstance(v, bool) and k not in ('input', 'output', 'csv')}
    for key in ('input', 'output', 'csv'):
        if isinstance(cfg.get(key), str):
            try:
                cfg[key] = cfg[key].format(**keys)
            except KeyError as e:
                raise KeyError(f"{key} in {fname} uses {{{e.args[0]}}}, which is not a top-level "
                               f"key of the yaml (available: {sorted(keys)})") from None


def main(fname):
    with open(fname) as fh:
        cfg = yaml.safe_load(fh)
    for key in ('input', 'output', 'target'):
        if key not in cfg:
            raise KeyError(f"'{key}' is required in {fname}")
    fill_paths(cfg, fname)
    fin, fout = cfg['input'], cfg['output']
    if os.path.abspath(fin) == os.path.abspath(fout):
        raise ValueError("output must differ from input (the input file is not overwritten)")
    target = cfg['target']
    tname = target.get('predictor')
    if not tname:
        raise KeyError("target.predictor is required")
    skip_above = float(cfg.get('skip_variance_above', 1.0e10))

    with h5py.File(fin, 'r') as f:
        channels = [int(c) for c in f['Channel'][:]]
        names = list(f[ERR_GROUP].keys())
        if tname not in names:
            raise KeyError(f"target.predictor {tname} is not in {fin}; predictors: {names}")
        var = {p: f[f'{ERR_GROUP}/{p}'][0, :].astype(np.float64) for p in names}
        nobs = (f['numberObservationsUsed'][0, :] if 'numberObservationsUsed' in f
                else np.full(len(channels), -1))

    tvar = target_variance(target, channels)
    use = cfg.get('channels')
    use = channels if use is None else [int(c) for c in use]
    unknown = sorted(set(use) - set(channels))
    if unknown:
        print(f"Warning: channels {unknown} are not in {fin}, ignored")

    scale = np.ones(len(channels))
    rows, skipped = [], []
    for i, ch in enumerate(channels):
        v0 = var[tname][i]
        if ch not in use:
            continue
        if not np.isfinite(tvar[ch]):
            skipped.append((ch, 'no target value'))
            continue
        if not (np.isfinite(v0) and 0 < v0 < skip_above):
            skipped.append((ch, f'{tname} variance {v0:.3g} (no observations?)'))
            continue
        scale[i] = tvar[ch]/v0
        rows.append(dict(channel=ch, obs_num=int(nobs[i]), scale=scale[i],
                         **{f'var_before_{p}': var[p][i] for p in names},
                         **{f'var_after_{p}': scale[i]*var[p][i] for p in names}))

    os.makedirs(os.path.dirname(os.path.abspath(fout)), exist_ok=True)
    shutil.copyfile(fin, fout)
    with h5py.File(fout, 'r+') as f:
        for p in names:
            d = f[f'{ERR_GROUP}/{p}']
            new = d[...].astype(np.float64)
            new[0, :] = scale*var[p]
            d[...] = new.astype(d.dtype)
        f.attrs['rescaled_from'] = os.path.abspath(fin)
        f.attrs['rescaled_target'] = f"{tname}: " + ", ".join(
            f"ch{r['channel']} var {tvar[r['channel']]:.6g}" for r in rows)

    print(f"Rescaled {ERR_GROUP} (variances) of {fin}")
    print(f"  target {tname}; output {fout}")
    others = [p for p in names if p != tname]
    for r in rows:
        ch = r['channel']
        ratio = "  ".join(f"{p} {np.sqrt(r[f'var_after_{p}']):.4g}" for p in others)
        print(f"  ch{ch}: s = {r['scale']:.4g}  std {tname} {np.sqrt(r[f'var_before_{tname}']):.4g}"
              f" -> {np.sqrt(r[f'var_after_{tname}']):.4g};  others (std after): {ratio}")
    for ch, why in skipped:
        print(f"Warning: channel {ch} unchanged: {why}")

    if cfg.get('csv'):
        with open(cfg['csv'], 'w', newline='') as fh:
            cols = (['channel', 'obs_num', 'scale'] + [f'var_before_{p}' for p in names]
                    + [f'var_after_{p}' for p in names])
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"  table: {cfg['csv']}")
    # coefficients are untouched: check
    with h5py.File(fin, 'r') as a, h5py.File(fout, 'r') as b:
        assert all(np.array_equal(a[f'{COEF_GROUP}/{p}'][...], b[f'{COEF_GROUP}/{p}'][...])
                   for p in a[COEF_GROUP])


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
