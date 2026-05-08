"""
Dashboard temps réel pour suivre l'entraînement.
Lance avec : python main.py dashboard
"""

import json
import math
import time
from pathlib import Path

import pandas as pd
import yaml
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response
import uvicorn


class _SafeEncoder(json.JSONEncoder):
    """Convertit NaN/Inf en null — Python's json.dumps refuse ces valeurs."""
    def default(self, obj):
        return super().default(obj)

    def iterencode(self, obj, _one_shot=False):
        return super().iterencode(self._clean(obj), _one_shot)

    def _clean(self, obj):
        if isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                return None
            return obj
        if isinstance(obj, dict):
            return {k: self._clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._clean(v) for v in obj]
        return obj


def _json(data: dict) -> Response:
    return Response(
        content=json.dumps(data, cls=_SafeEncoder),
        media_type="application/json",
    )

# Racine du projet (parent de server/)
PROJECT_ROOT = Path(__file__).parent.parent


def load_config() -> dict:
    with open(PROJECT_ROOT / "config.yaml", "r") as f:
        return yaml.safe_load(f)


app = FastAPI(title="Tennis AI Monitor", docs_url=None, redoc_url=None)

_html_path = Path(__file__).parent / "static" / "dashboard.html"


@app.get("/", response_class=HTMLResponse)
async def root():
    return _html_path.read_text(encoding="utf-8")


@app.get("/api/data")
async def get_data():
    try:
        config = load_config()
    except Exception as e:
        return _json({"status": "error", "detail": f"config: {e}", "rows": [], "meta": {}})

    csv_path = PROJECT_ROOT / config["models"]["save_dir"] / "training_log.csv"

    if not csv_path.exists():
        return _json({"status": "waiting", "rows": [], "meta": {}})

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        return _json({"status": "error", "detail": f"csv: {e}", "rows": [], "meta": {}})

    # Conversion NaN → null via pandas to_json (seul moyen fiable sur Windows)
    try:
        records = json.loads(df.to_json(orient="records"))
    except Exception as e:
        return _json({"status": "error", "detail": f"json: {e}", "rows": [], "meta": {}})

    mtime = csv_path.stat().st_mtime
    age = int(time.time() - mtime)

    def safe_float(v, default=0.0):
        try:
            f = float(v)
            return f if f == f else default  # f != f means NaN
        except Exception:
            return default

    last = records[-1] if records else {}

    meta = {
        "status": "training" if age < 180 else "idle",
        "last_gen": int(last.get("generation") or 0),
        "best_fitness": round(safe_float(last.get("best_fitness")), 4),
        "last_roi": round(safe_float(last.get("mean_roi")), 4),
        "last_skip": round(safe_float(last.get("mean_skip_rate")), 3),
        "last_bets": round(safe_float(last.get("mean_bets_per_session")), 1),
        "data_age_s": age,
        "total_gens": len(records),
        "config": {
            "pop_size": config["evolution"]["population_size"],
            "max_gens": config["evolution"]["generations"],
            "session_len": config["evolution"]["session_length"],
        },
    }

    return _json({"status": "ok", "rows": records, "meta": meta})


@app.get("/api/debug")
async def debug():
    """Endpoint de diagnostic — ouvre /api/debug dans le navigateur si le dashboard est vide."""
    config = load_config()
    csv_path = PROJECT_ROOT / config["models"]["save_dir"] / "training_log.csv"
    return _json({
        "project_root": str(PROJECT_ROOT),
        "csv_path": str(csv_path),
        "csv_exists": csv_path.exists(),
        "csv_rows": len(pd.read_csv(csv_path)) if csv_path.exists() else 0,
        "config_ok": True,
    })


def run(port: int = 8765):
    print(f"\n  Dashboard  →  http://localhost:{port}")
    print(f"  Debug API  →  http://localhost:{port}/api/debug\n")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
