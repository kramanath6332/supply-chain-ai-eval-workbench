"""Reproducible downloader for verified public U.S. government & academic datasets.

Sources (zero proprietary data, zero API keys required):
  1. USITC Harmonized Tariff Schedule REST API (hts.usitc.gov) — Public Domain
     Official U.S. HTS Chapters 61 & 62 apparel MFN & preferential duty schedules.
  2. U.S. Census Bureau Monthly Retail Trade Survey (NAICS 448: Clothing &
     Clothing Accessories Stores) via Federal Reserve FRED mirror — Public Domain
     Real U.S. monthly clothing sales (MRTSSM448USN) & inventories (MRTSIM448USS).
  3. U.S. Bureau of Labor Statistics (BLS) Apparel Producer & Import Price
     Indices via FRED (PCU31523152, WPU03, IR40000, IP61) — Public Domain
     Real U.S. textile/apparel manufacturing & knit-apparel import inflation.
  4. UCI Machine Learning Repository #597: Productivity Prediction of Garment
     Employees (CC BY 4.0) — Real garment factory SMV (Cut-Make-Trim labor
     minutes), style changes, team size, and actual efficiency records.
"""

from __future__ import annotations

import csv
import io
import json
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "public"

HTS_QUERIES: Dict[str, str] = {
    "tee": "6109.10.00",
    "woven_shirt": "6205.20.20",
    "fleece_hoodie": "6110.30.30",
    "denim_jacket": "6201.40",
    "active_legging": "6104.63.20",
    "puffer_coat": "6201.40.75",
}


def _http_get(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "OpenSupplyChainEvalWorkbench/1.0 (MIT; public-data-fetch)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_usitc_hts() -> Dict:
    results: Dict[str, Dict] = {}
    for cat, hts_prefix in HTS_QUERIES.items():
        q = urllib.parse.urlencode({"keyword": hts_prefix})
        raw = _http_get(f"https://hts.usitc.gov/reststop/search?{q}")
        items = json.loads(raw.decode("utf-8"))
        # Pick the first entry with an explicit percentage general duty rate
        chosen = None
        for it in items:
            gen = str(it.get("general", "") or "").strip()
            htsno = str(it.get("htsno", "") or "").strip()
            if htsno.startswith(hts_prefix[:7]) and "%" in gen:
                chosen = it
                break
        if chosen is None and items:
            chosen = items[0]
        results[cat] = {
            "query": hts_prefix,
            "htsno": chosen.get("htsno", "") if chosen else hts_prefix,
            "description": chosen.get("description", "") if chosen else "",
            "general_duty_raw": chosen.get("general", "") if chosen else "",
            "special_duty_raw": chosen.get("special", "") if chosen else "",
            "other_duty_raw": chosen.get("other", "") if chosen else "",
        }
    payload = {
        "source": "U.S. International Trade Commission (USITC) Harmonized Tariff Schedule REST API",
        "source_url": "https://hts.usitc.gov/reststop/search",
        "license": "U.S. Government Public Domain",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "categories": results,
    }
    (OUT_DIR / "usitc_hts_apparel.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def fetch_census_mrts_naics448() -> List[Dict]:
    sales_raw = _http_get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=MRTSSM448USN").decode("utf-8")
    inv_raw = _http_get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=MRTSIM448USS").decode("utf-8")

    sales_map: Dict[str, float] = {}
    for row in csv.DictReader(io.StringIO(sales_raw)):
        dt = row.get("observation_date") or row.get("DATE")
        val = row.get("MRTSSM448USN")
        if dt and val and val != ".":
            sales_map[dt] = float(val)

    inv_map: Dict[str, float] = {}
    for row in csv.DictReader(io.StringIO(inv_raw)):
        dt = row.get("observation_date") or row.get("DATE")
        val = row.get("MRTSIM448USS")
        if dt and val and val != ".":
            inv_map[dt] = float(val)

    # Keep recent multi-year window (2019-01-01 onwards) for clean seasonality & inventory ratios
    merged: List[Dict] = []
    for dt in sorted(sales_map.keys()):
        if dt >= "2019-01-01":
            merged.append(
                {
                    "observation_date": dt,
                    "naics_448_sales_nsa_musd": sales_map[dt],
                    "naics_448_inventories_sa_musd": inv_map.get(dt, ""),
                }
            )

    out_csv = OUT_DIR / "census_mrts_naics448.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["observation_date", "naics_448_sales_nsa_musd", "naics_448_inventories_sa_musd"],
        )
        w.writeheader()
        w.writerows(merged)
    return merged


def fetch_bls_apparel_price_indices() -> List[Dict]:
    series_ids = {
        "ppi_cut_sew_apparel": "PCU31523152",
        "ppi_textiles_apparel": "WPU03",
        "import_idx_cotton_apparel": "IR40000",
        "import_idx_hts61_knit_apparel": "IP61",
    }
    series_maps: Dict[str, Dict[str, float]] = {}
    all_dates = set()
    for col, sid in series_ids.items():
        raw = _http_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}").decode("utf-8")
        m: Dict[str, float] = {}
        for row in csv.DictReader(io.StringIO(raw)):
            dt = row.get("observation_date") or row.get("DATE")
            val = row.get(sid)
            if dt and val and val != "." and dt >= "2019-01-01":
                m[dt] = float(val)
                all_dates.add(dt)
        series_maps[col] = m

    merged: List[Dict] = []
    cols = list(series_ids.keys())
    for dt in sorted(all_dates):
        entry: Dict = {"observation_date": dt}
        for c in cols:
            entry[c] = series_maps[c].get(dt, "")
        merged.append(entry)

    out_csv = OUT_DIR / "bls_apparel_price_indices.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["observation_date"] + cols)
        w.writeheader()
        w.writerows(merged)
    return merged


def fetch_uci_garment_productivity() -> int:
    zip_bytes = _http_get(
        "https://archive.ics.uci.edu/static/public/597/productivity+prediction+of+garment+employees.zip"
    )
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise RuntimeError("No CSV found inside UCI #597 archive")
        content = zf.read(csv_names[0])
    out_csv = OUT_DIR / "uci_garment_factory_productivity.csv"
    out_csv.write_bytes(content)
    return len(content.decode("utf-8", errors="ignore").splitlines()) - 1


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("1/3 Fetching live USITC HTS Chapters 61 & 62 duty schedules...")
    try:
        hts = fetch_usitc_hts()
        print(f"    Saved {len(hts['categories'])} official HTS categories.")
        for k, v in hts["categories"].items():
            print(f"      - {k:15s}: {v['htsno']:14s} | general={v['general_duty_raw']!r} | {v['description'][:55]}")
    except Exception as exc:
        print(f"    [Skipped USITC REST endpoint: {exc}]")

    print("2/3 Fetching U.S. Census MRTS NAICS 448 (Clothing Stores Sales & Inventories)...")
    try:
        mrts = fetch_census_mrts_naics448()
        print(f"    Saved {len(mrts)} monthly U.S. Census observations ({mrts[0]['observation_date']} to {mrts[-1]['observation_date']}).")
    except Exception as exc:
        print(f"    [Skipped Census MRTS: {exc}]")

    print("3/4 Fetching BLS Apparel Producer & Import Price Indices via FRED...")
    try:
        bls = fetch_bls_apparel_price_indices()
        print(f"    Saved {len(bls)} monthly BLS price index observations ({bls[0]['observation_date']} to {bls[-1]['observation_date']}).")
    except Exception as exc:
        print(f"    [Skipped BLS price indices: {exc}]")

    print("4/4 Fetching UCI #597 Real Garment Factory Productivity dataset (CC BY 4.0)...")
    try:
        n_rows = fetch_uci_garment_productivity()
        print(f"    Saved {n_rows} real garment factory production records (SMV, workers, style changes, efficiency).")
    except Exception as exc:
        print(f"    [Skipped UCI #597: {exc}]")


if __name__ == "__main__":
    main()
