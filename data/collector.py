"""
Téléchargement et nettoyage des données historiques (tennis-data.co.uk).
"""

import os
import time
import requests
import pandas as pd
import yaml
from pathlib import Path
from tqdm import tqdm


def load_config() -> dict:
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


# Colonnes standardisées qu'on garde après lecture
COLS_KEEP = [
    "Date", "Tournament", "Surface", "Round",
    "Winner", "Loser",
    "WRank", "LRank",          # classements ATP/WTA
    "WPts", "LPts",            # points ATP/WTA
    "W1", "L1",                # jeux set 1
    "W2", "L2",
    "W3", "L3",
    "W4", "L4",
    "W5", "L5",
    "Wsets", "Lsets",          # sets gagnés
    "Comment",                 # Completed / Retired / Walkover
    # Cotes Bet365 (les plus fiables et disponibles)
    "B365W", "B365L",
    # Cotes Pinnacle si disponibles
    "PSW", "PSL",
]

TOUR_URL_PATTERNS = {
    "atp": [
        "{base}/{year}atp/{year}.xlsx",
        "{base}/{year}atp/{year}.xls",
        "{base}/{year}/{year}.xlsx",
        "{base}/{year}/{year}.xls",
    ],
    "wta": [
        "{base}/{year}wta/{year}w.xlsx",
        "{base}/{year}wta/{year}w.xls",
        "{base}/{year}wta/{year}.xlsx",
        "{base}/{year}wta/{year}.xls",
        "{base}/wta{year}/{year}.xlsx",
        "{base}/wta{year}/{year}.xls",
    ],
}


def try_download(url: str, dest: Path) -> bool:
    try:
        r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code == 200 and len(r.content) > 1000:
            dest.write_bytes(r.content)
            return True
    except Exception:
        pass
    return False


def download_year(year: int, tour: str, raw_dir: Path, base_url: str) -> Path | None:
    dest_xlsx = raw_dir / f"{tour}_{year}.xlsx"
    dest_xls = raw_dir / f"{tour}_{year}.xls"

    if dest_xlsx.exists():
        return dest_xlsx
    if dest_xls.exists():
        return dest_xls

    for pattern in TOUR_URL_PATTERNS[tour]:
        url = pattern.format(base=base_url, year=year)
        ext = ".xlsx" if url.endswith(".xlsx") else ".xls"
        dest = raw_dir / f"{tour}_{year}{ext}"
        if try_download(url, dest):
            print(f"  ✓ {tour.upper()} {year} → {dest.name}")
            return dest
        time.sleep(0.5)

    print(f"  ✗ {tour.upper()} {year} introuvable")
    return None


def read_file(path: Path) -> pd.DataFrame | None:
    try:
        if path.suffix == ".xlsx":
            df = pd.read_excel(path, engine="openpyxl")
        else:
            df = pd.read_excel(path, engine="xlrd")
        return df
    except Exception as e:
        print(f"  Erreur lecture {path.name}: {e}")
        return None


def standardize(df: pd.DataFrame, tour: str, year: int) -> pd.DataFrame:
    df = df.copy()
    df["Tour"] = tour.upper()
    df["Year"] = year

    # Garde seulement les colonnes disponibles
    available = [c for c in COLS_KEEP if c in df.columns]
    df = df[available + ["Tour", "Year"]]

    # Nettoyage de base
    df = df.dropna(subset=["Winner", "Loser"])
    if "Comment" in df.columns:
        df = df[df["Comment"].isna() | df["Comment"].isin(["Completed", ""])]

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"])
        df = df.sort_values("Date")

    return df.reset_index(drop=True)


def collect_all(config: dict | None = None) -> pd.DataFrame:
    if config is None:
        config = load_config()

    base_url = config["data"]["source_url"]
    years = range(config["data"]["years_start"], config["data"]["years_end"] + 1)
    tours = config["data"]["tours"]
    raw_dir = Path(config["data"]["raw_dir"])
    processed_dir = Path(config["data"]["processed_dir"])

    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    all_frames = []

    for tour in tours:
        print(f"\n=== Téléchargement {tour.upper()} ===")
        for year in tqdm(years, desc=tour.upper()):
            path = download_year(year, tour, raw_dir, base_url)
            if path is None:
                continue
            df = read_file(path)
            if df is None or df.empty:
                continue
            df = standardize(df, tour, year)
            all_frames.append(df)
            time.sleep(0.3)

    if not all_frames:
        raise RuntimeError("Aucune donnée téléchargée. Vérifiez la connexion.")

    full = pd.concat(all_frames, ignore_index=True)
    full = full.sort_values("Date").reset_index(drop=True)

    out_path = processed_dir / "matches_raw.parquet"
    full.to_parquet(out_path, index=False)
    print(f"\n✓ {len(full)} matchs sauvegardés → {out_path}")

    return full


def load_processed() -> pd.DataFrame:
    config = load_config()
    path = Path(config["data"]["processed_dir"]) / "matches_raw.parquet"
    if not path.exists():
        raise FileNotFoundError("Données non téléchargées. Lance collect_all() d'abord.")
    return pd.read_parquet(path)


if __name__ == "__main__":
    df = collect_all()
    print(df.head())
    print(f"\nColonnes : {list(df.columns)}")
    print(f"Période  : {df['Date'].min().date()} → {df['Date'].max().date()}")
