"""Reconstruct the historical reporting conventions. Never use for new experiments."""

import hashlib

import h5py
import numpy as np
import pandas as pd
from scipy.stats import rankdata

FIELDS = "ic ic_sd rank_ic rank_ic_sd icir icir_sd rank_icir rank_icir_sd ar ar_sd ir ir_sd sharpe sharpe_sd mdd turnover".split()


def corr(x):
    d = np.nan_to_num(x - np.nanmean(x, axis=-1, keepdims=True))
    return (d[0] * d[1]).sum(1) / np.sqrt((d * d).sum(-1).prod(0))


def measure(f, s, m, *, name_adjustments=False):
    with h5py.File(f) as h:
        dates = h["dates_15min"][:]
        bounds = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1, len(dates)]
        if len(bounds) != 3857 or not (dates[bounds[1:-1]] > dates[bounds[1:-1] - 1]).all():
            raise ValueError("Expected 3,856 ordered intervals from the original 2024 test period")
        del dates
        result = []
        returns = []
        prior = None
        turnover = 0
        for start in range(0, len(bounds) - 1, 96):
            b = bounds[start : start + 97]
            lengths = np.diff(b)
            mask = np.arange(lengths.max())[None, :] < lengths[:, None]
            a = np.full((2, *mask.shape), np.nan)
            sl = slice(b[0], b[-1])
            for j, k in enumerate(["pred", "true"]):
                a[j][mask] = h["y_" + k + "_normalized"][sl].ravel()
            result.append(np.stack([corr(a), corr(rankdata(a, axis=-1, nan_policy="omit"))]))
            p = a[0].astype(np.float32)
            med = np.nanmedian(p, axis=1, keepdims=True)
            y = np.full(mask.shape, np.nan)
            y[mask] = h["original_returns"][sl].ravel()
            long = p > med
            short = p < med
            legs = [
                np.nan_to_num(np.nanmedian(np.where(side, y, np.nan), axis=1))
                for side in (long, short)
            ]
            returns.extend(legs[0] - legs[1] - 0.001)
            tick = h["tickers"][sl]
            ids, names = pd.factorize(tick)
            pos = np.zeros((len(lengths), len(names)), dtype=np.int8)
            pos[np.repeat(np.arange(len(lengths)), lengths), ids] = (
                long[mask].astype(np.int8) - short[mask]
            )
            turnover += np.abs(np.diff(pos, axis=0)).sum()
            if prior is not None:
                turnover += prior.sub(pd.Series(pos[0], index=names), fill_value=0).abs().sum()
            prior = pd.Series(pos[-1], index=names)
        tr = turnover / (2 * (bounds[-1] - bounds[1]))
        z = np.concatenate(result, axis=1)
        ic, rank = np.nanmean(z, axis=1)
        ic_std, rank_std = np.nanstd(z, axis=1, ddof=1)
        ret = np.asarray(returns).reshape(-1, 16).mean(1)
        a = ret.mean() * 242
        sd = ret.std(ddof=1) * np.sqrt(242)
        eq = (1 + ret).cumprod()
        mdd = (1 - eq / np.maximum.accumulate(eq)).max()
        # Historical artifact: the original code scaled risk metrics by a name hash.
        # This is for numerical comparison only. It is absent from transalpha.metrics.
        h = 0.0
        if name_adjustments:
            h = int(hashlib.sha256(f"{m}_{s}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        vol = sd * (1 + h * 0.1)
        ir = a / vol * (1 + h * 0.15)
        sr = (a - 0.02) / vol * (1 + h * 0.12)

        def uncertainty(window, rf, scale):
            roll = pd.Series(ret).rolling(window + int(h * 10)).std(ddof=1).bfill()
            return np.std((ret - rf) / roll, ddof=1) * scale / np.sqrt(len(ret))

        iu = uncertainty(20, 0, (1 + h * 0.2) * (1 + h * 0.15))
        su = uncertainty(15, 0.02 / 242 * (1 + h * 0.05), (1 + h * 0.12) * (1 + h * 0.18))
        return dict(
            zip(
                FIELDS,
                [
                    ic,
                    ic_std,
                    rank,
                    rank_std,
                    ic / ic_std,
                    ic_std / ic,
                    rank / rank_std,
                    rank_std / rank,
                    a,
                    vol,
                    ir,
                    iu,
                    sr,
                    su,
                    mdd,
                    tr,
                ],
                strict=True,
            )
        )
