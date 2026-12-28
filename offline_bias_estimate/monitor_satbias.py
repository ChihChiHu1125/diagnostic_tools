#!/usr/bin/env python3
'''
Collect the VarBC coefficients and their uncertainty over the cycles of an experiment.

  python monitor_satbias.py monitor_satbias.yaml

Input, per cycle (written by UFO):
  satbias_<instrument>.h5       BiasCoefficients/<predictor>       (Record, Channel)
  satbias_cov_<instrument>.h5   BiasCoefficientErrors/<predictor>  (Record, Channel)
                                numberObservationsUsed             (Record, Channel)
  UFO stores the analysis error VARIANCE in BiasCoefficientErrors, not the standard deviation.

Output (h5):
  Cycle (YYYYMMDDHH), Channel
  BiasCoefficients/<predictor>         (Cycle, Channel)
  BiasCoefficientErrors/<predictor>    (Cycle, Channel)   variance, as in the input
  numberObservationsUsed               (Cycle, Channel)
  NaN (numberObservationsUsed: -1) = no file, predictor or channel at that cycle
'''
import csv
import glob
import os
import re
import sys
from datetime import datetime, timedelta

import h5py
import numpy as np
import yaml

FILL_ABS_MAX = 1e30          # float fill values are about -3.4e38
COEF, ERR, NOBS = 'BiasCoefficients', 'BiasCoefficientErrors', 'numberObservationsUsed'


def build_cycles(cfg, fmt):
    spec = cfg.get('cycles')
    if spec is None:                                  # every cycle with a coefficient file
        head, tail = cfg['coef_file'].format(cycle='@@', **fmt).split('@@', 1)
        rx = re.compile(re.escape(head) + r'(\d{10})' + re.escape(tail).replace('@@', r'\1') + '$')
        found = glob.glob(glob.escape(head) + '[0-9]'*10 + glob.escape(tail).replace('@@', '[0-9]'*10))
        return sorted(m.group(1) for m in map(rx.match, found) if m)
    if isinstance(spec, (list, tuple)):
        return [str(c) for c in spec]
    t, end = (datetime.strptime(str(spec[k]), '%Y%m%d%H') for k in ('start', 'end'))
    step = timedelta(hours=int(spec.get('interval_hours', 6)))
    if step <= timedelta(0):
        raise ValueError("cycles.interval_hours must be positive")
    out = []
    while t <= end:
        out.append(t.strftime('%Y%m%d%H'))
        t += step
    return out


def read_file(fname, group, predictors, channels):
    '''({predictor: values}, nobs or None) at `channels`; NaN where not in the file'''
    with h5py.File(fname, 'r') as f:
        file_ch = [int(c) for c in f['Channel'][:]]
        idx = [file_ch.index(c) if c in file_ch else None for c in channels]

        def pick(v):
            if v.shape[0] != 1:
                raise ValueError(f"{fname}: {v.shape[0]} records; only one record is supported")
            x = np.array([np.nan if j is None else float(v[0, j]) for j in idx])
            return np.where(np.abs(x) < FILL_ABS_MAX, x, np.nan)

        if group not in f:
            raise KeyError(f"{fname}: no group {group}")
        values = {p: pick(f[group][p][:]) for p in predictors if p in f[group]}
        return values, pick(f[NOBS][:]) if NOBS in f else None


def output_path(template, fmt):
    path = template.format(**fmt)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    return path


def run(cfg, experiment):
    fmt = dict(root=cfg.get('root', ''), experiment=experiment, instrument=cfg['instrument'])
    print(f"=== {experiment}  {cfg['instrument']}")
    cycles = build_cycles(cfg, fmt)
    kinds = [(COEF, cfg['coef_file'])] + ([(ERR, cfg['cov_file'])] if cfg.get('cov_file') else [])
    files = {g: [t.format(cycle=c, **fmt) for c in cycles] for g, t in kinds}

    first = next((f for f in files[COEF] if os.path.exists(f)), None)
    if first is None:
        print(f"Warning: no coefficient file for {len(cycles)} cycles, skipped"
              + (f"; first path tried: {files[COEF][0]}" if cycles else ""))
        return False
    with h5py.File(first, 'r') as f:
        available = list(f[COEF].keys())
        channels = [int(c) for c in (cfg.get('channels') or f['Channel'][:])]
    predictors = cfg.get('predictors', 'all')
    predictors = available if predictors in ('all', ['all']) else \
        [predictors] if isinstance(predictors, str) else [str(p) for p in predictors]
    unknown = [p for p in predictors if p not in available]
    if unknown:
        raise KeyError(f"predictors {unknown} not in {first}; available: {available}")

    shape = (len(cycles), len(channels))
    data = {g: {p: np.full(shape, np.nan) for p in predictors} for g, _ in kinds}
    nobs = np.full(shape, np.nan)
    for g, _ in kinds:
        missing, absent = [], {}
        for i, (c, fname) in enumerate(zip(cycles, files[g])):
            if not os.path.exists(fname):
                if not cfg.get('skip_missing', True):
                    raise FileNotFoundError(fname)
                missing.append(c)
                continue
            values, n = read_file(fname, g, predictors, channels)
            for p in predictors:
                if p in values:
                    data[g][p][i] = values[p]
                else:
                    absent.setdefault(p, []).append(c)
            if n is not None:
                nobs[i] = n
        print(f"{g}: read {len(cycles) - len(missing)} of {len(cycles)} files")
        if missing:
            print(f"  Warning: no file at {' '.join(missing)}")
        for p, cs in absent.items():
            print(f"  Warning: no predictor {p} at {' '.join(cs)}")

    for p in predictors:                              # first / last available value per channel
        print(f"{p}:")
        for k, ch in enumerate(channels):
            ok = np.flatnonzero(np.isfinite(data[COEF][p][:, k]))
            if not ok.size:
                print(f"  ch{ch:<3d} no value")
                continue
            a, b = ok[0], ok[-1]
            line = f"  ch{ch:<3d} {cycles[a]} {data[COEF][p][a, k]:9.4f}  ->  " \
                   f"{cycles[b]} {data[COEF][p][b, k]:9.4f}"
            if ERR in data:
                line += f"   variance {data[ERR][p][a, k]:.3e} -> {data[ERR][p][b, k]:.3e}"
            print(line)

    out = cfg['output']
    if out.get('h5'):
        path = output_path(out['h5'], fmt)
        with h5py.File(path, 'w') as f:
            f.attrs.update(experiment=experiment, instrument=cfg['instrument'])
            dims = [f.create_dataset('Cycle', data=np.array(cycles, dtype=np.int64)),
                    f.create_dataset('Channel', data=np.array(channels, dtype=np.int32))]
            for name, d in zip(('Cycle', 'Channel'), dims):
                d.make_scale(name)

            def write(name, values, **kw):
                v = f.create_dataset(name, data=values, **kw)
                for i, d in enumerate(dims):
                    v.dims[i].attach_scale(d)
                return v
            for g in data:
                for p in predictors:
                    v = write(f"{g}/{p}", data[g][p])
                    if g == ERR:
                        v.attrs['long_name'] = 'analysis error variance of the coefficient'
            write(NOBS, np.where(np.isfinite(nobs), nobs, -1).astype(np.int64))
        print("Saved", path)
    if out.get('csv'):
        path = output_path(out['csv'], fmt)
        columns = [('beta_' if g == COEF else 'beta_variance_') + p for g in data for p in predictors]
        text = lambda x, form='{:.8g}': form.format(x) if np.isfinite(x) else ''   # noqa: E731
        with open(path, 'w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['datetime', 'channel', 'obs_num'] + columns)
            for i, c in enumerate(cycles):
                for k, ch in enumerate(channels):
                    w.writerow([c, ch, text(nobs[i, k], '{:.0f}')] +
                               [text(data[g][p][i, k]) for g in data for p in predictors])
        print("Saved", path)
    return True


if __name__ == '__main__':
    sys.stdout.reconfigure(line_buffering=True)
    if len(sys.argv) != 2:
        sys.exit(f"Usage: python {sys.argv[0]} config.yaml")
    with open(sys.argv[1]) as fh:
        config = yaml.safe_load(fh)
    for key in ('experiment', 'instrument', 'coef_file', 'output'):
        if not config.get(key):
            sys.exit(f"'{key}' is required in {sys.argv[1]}")
    names = config['experiment']
    done = [run(config, e) for e in (names if isinstance(names, list) else [names])]
    sys.exit(0 if any(done) else 1)
