"""Download the Bank of England daily gilt curve archives (nominal + real) into data/raw/.

Usage:  python scripts/fetch_data.py
Source: https://www.bankofengland.co.uk/statistics/yield-curves
Check the Bank's terms of use before redistributing the data; this repo does not include it.
"""
from pathlib import Path

from ldilab.data import fetch_boe

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    fetch_boe(root / "data" / "raw", kinds=("nominal", "real"))
    print("Done:", sorted(p.name for p in (root / "data" / "raw").rglob("*.xlsx"))[:3], "...")
