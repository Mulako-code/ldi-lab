"""Bank of England daily gilt spot-curve loader.

Source: https://www.bankofengland.co.uk/statistics/yield-curves  (Anderson-Sleath
fitted curves, "GLC" = government liability curves). Data are NOT redistributed in
this repo; `fetch_boe` downloads them to data/raw/ on first use.
"""
from __future__ import annotations

import glob
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves"
KINDS = {"nominal": "glcnominalddata", "real": "glcrealddata", "inflation": "glcinflationddata"}


def fetch_boe(raw_dir="data/raw", kinds=("nominal", "real")) -> None:
    """Download and unzip BoE daily curve archives into raw_dir/<kind>/ (skips if present)."""
    import requests

    raw = Path(raw_dir)
    for kind in kinds:
        out = raw / kind
        if out.exists() and any(out.glob("*.xlsx")):
            continue
        out.mkdir(parents=True, exist_ok=True)
        url = f"{BASE}/{KINDS[kind]}.zip"
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=120)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            z.extractall(out)


def read_boe_spot(path, sheet="4. spot curve") -> pd.DataFrame:
    """One BoE workbook -> DataFrame(index=date, columns=maturity in years, values=% spot rate)."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None, engine="openpyxl")
    hdr = raw.index[raw.iloc[:, 0].astype(str).str.strip().str.lower() == "years:"][0]
    mats = pd.to_numeric(raw.iloc[hdr, 1:], errors="coerce").values
    body = raw.iloc[hdr + 1:]
    dates = pd.to_datetime(body.iloc[:, 0], errors="coerce")
    body = body[dates.notna()]
    df = pd.DataFrame(body.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").values,
                      index=pd.DatetimeIndex(dates[dates.notna()]), columns=mats)
    df = df.loc[:, ~np.isnan(mats)]
    df.columns = df.columns.astype(float)
    return df.dropna(how="all", axis=1).sort_index()


def _files_for(kind_dir: Path, start_year: int, end_year: int):
    out = []
    for f in sorted(glob.glob(str(kind_dir / "*.xlsx"))):
        name = Path(f).name
        tail = name.split("data_")[-1].replace(".xlsx", "")  # e.g. '2016 to 2024'
        a, b = tail.split(" to ")
        lo = int(a)
        hi = 9999 if b.strip() == "present" else int(b)
        if lo <= end_year and hi >= start_year:
            out.append(f)
    return out


def load_spot(kind: str, start: str, end: str, raw_dir="data/raw") -> pd.DataFrame:
    """Daily spot curve (in %) between start and end for kind in {'nominal','real'}."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    files = _files_for(Path(raw_dir) / kind, s.year, e.year)
    if not files:
        raise FileNotFoundError(f"No BoE files for {kind} {s.year}-{e.year}; run fetch_boe() first")
    frames = [read_boe_spot(f) for f in files]
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated()]
    return df.loc[s:e]


def load_joint(start: str, end: str, raw_dir="data/raw", nom_range=(1.0, 40.0),
               real_range=(5.0, 40.0)):
    """Aligned nominal & real spot curves (decimals), dropping any date with gaps.

    The nominal 0.5y point is only published on ~60% of days (the Bank puts the short end in a
    separate sheet), so the default range starts at 1y; liabilities here start at year 1 anyway.

    Returns (dates, nominal_tenors, real_tenors, zn[dates, nodes], zr[dates, nodes]).
    """
    n = load_spot("nominal", start, end, raw_dir)
    r = load_spot("real", start, end, raw_dir)
    n = n.loc[:, [c for c in n.columns if nom_range[0] <= c <= nom_range[1]]]
    r = r.loc[:, [c for c in r.columns if real_range[0] <= c <= real_range[1]]]
    common = n.index.intersection(r.index)
    n, r = n.loc[common], r.loc[common]
    ok = n.notna().all(axis=1) & r.notna().all(axis=1)
    n, r = n[ok], r[ok]
    return (n.index, n.columns.values.astype(float), r.columns.values.astype(float),
            n.values / 100.0, r.values / 100.0)
