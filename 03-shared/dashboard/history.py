"""Saved history of the prototype (client review of 30 Nov 2026: the app "works and forgets", while an agronomist
needs records, for example how often fall armyworm is detected).

One SQLite table, records, in 03-shared/dashboard/.history/history.sqlite. The folder is in .gitignore, so the
database is never committed. One row per answer the app showed: a crop answer, a fertiliser answer or a diagnosis
result. A row is saved only when the user has typed a name in the sidebar, and a rerun that shows the same answer
again saves nothing (save_once).

Privacy: a place is kept only for a point the user clicked or typed, rounded to 2 decimals (about 1 km). The GPS
points of the CIAT survey fields are never shown or stored; the dashboard does not have them. The names and roles are
demo roles, not a login.
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import MutableMapping, Optional

DB_PATH = Path(__file__).resolve().parent / ".history" / "history.sqlite"
KINDS = ("crop", "fertiliser", "diagnosis")
ROLES = ("Farmer", "Agronomist")
COLUMNS = ("id", "time", "user_name", "role", "kind", "district", "season", "lat", "lon", "inputs", "result",
           "confidence", "model_version")
NOT_A_DISEASE = {"Healthy", "Not sure", "Retake the photo"}

SCHEMA = """CREATE TABLE IF NOT EXISTS records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT NOT NULL,
    user_name TEXT NOT NULL,
    role TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('crop', 'fertiliser', 'diagnosis')),
    district TEXT,
    season TEXT,
    lat REAL,
    lon REAL,
    inputs TEXT,
    result TEXT NOT NULL,
    confidence TEXT,
    model_version TEXT
)"""


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute(SCHEMA)
    return con


def rounded(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 2)


def save(record: dict, path: Optional[Path] = None) -> int:
    """Store one record and return its id. The time is now, in UTC; the point is rounded to 2 decimals."""
    if record.get("kind") not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    row = {**record, "time": record.get("time") or datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "lat": rounded(record.get("lat")), "lon": rounded(record.get("lon"))}
    names = COLUMNS[1:]
    con = _connect(path)
    try:
        with con:                       # commits, or rolls back on an error
            cur = con.execute(f"INSERT INTO records ({', '.join(names)}) VALUES ({', '.join('?' for _ in names)})",
                              [row.get(n) for n in names])
        return int(cur.lastrowid)
    finally:
        con.close()                     # closed at once, so Windows can move or delete the file


def save_once(record: dict, state: MutableMapping, path: Optional[Path] = None) -> bool:
    """Save the record unless no name is given, or it is the same answer as the last one saved for its kind in this
    session (a rerun of the page). Returns True when a row was written."""
    if not (record.get("user_name") or "").strip():
        return False
    key = json.dumps({k: record.get(k) for k in ("user_name", "kind", "district", "season", "inputs", "result",
                                                 "confidence")} | {"lat": rounded(record.get("lat")),
                                                                   "lon": rounded(record.get("lon"))}, sort_keys=True)
    last = state.setdefault("history_last", {})
    if last.get(record["kind"]) == key:
        return False
    save(record, path)
    last[record["kind"]] = key
    return True


def records(path: Optional[Path] = None, user: Optional[str] = None) -> list[dict]:
    """All records, newest first, or only those of one user name (the farmer view)."""
    path = Path(path or DB_PATH)
    if not path.exists():
        return []
    sql = f"SELECT {', '.join(COLUMNS)} FROM records"
    args: list = []
    if user is not None:
        sql += " WHERE lower(trim(user_name)) = lower(trim(?))"
        args.append(user)
    con = _connect(path)
    try:
        rows = con.execute(sql + " ORDER BY time DESC, id DESC", args).fetchall()
    finally:
        con.close()
    return [dict(zip(COLUMNS, r)) for r in rows]


def crops_in(row: dict) -> list[str]:
    """The crops a record is about: the crop answer ("Beans or Maize" gives both) or the fertiliser's crop."""
    if row["kind"] == "crop" and row["result"] != "No answer":
        return row["result"].split(" or ")
    if row["kind"] == "fertiliser":
        return [row["result"].split(":", 1)[0]]
    return []


def counts(rows: list[dict], now: Optional[datetime] = None) -> dict:
    """Simple counts for the agronomist: by kind, district, crop and diagnosed disease, with the disease detections
    of this week (since Monday 00:00 UTC) next to all of them."""
    now = now or datetime.now(timezone.utc)
    monday = (now - timedelta(days=now.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    diseases = [r for r in rows if r["kind"] == "diagnosis" and r["result"] not in NOT_A_DISEASE]
    week = Counter(r["result"] for r in diseases if datetime.fromisoformat(r["time"]) >= monday)
    return {
        "kind": Counter(r["kind"] for r in rows),
        "district": Counter(r["district"] for r in rows if r["district"]),
        "crop": Counter(c for r in rows for c in crops_in(r)),
        "disease": Counter(r["result"] for r in diseases),
        "disease_this_week": week,
    }


# ---------------------------------------------------------------- records of what the pages show
def _crop_names() -> dict:
    from map_model import CROP_NAMES        # the pages have already imported it
    return CROP_NAMES


def point_record(res: dict, how: str, point_by_user: bool) -> dict:
    """A crop answer of the map's recommender for one point: the map, or coordinates typed on the crop page."""
    names = _crop_names()
    season = (res.get("season") or {}).get("asked")
    if res.get("status") != "ok":
        result = "Outside the pilot districts" if res.get("status") == "outside_pilot" else "Outside Rwanda"
        confidence, model = None, None
    else:
        from map_model import MODEL_NAME
        ans = res["answer"]
        result = " or ".join(names.get(c, c) for c in ans["crops"]) or "No answer"
        confidence = ans["confidence"] or "no answer"
        model = MODEL_NAME if ans["method"] == "model" else "expert rules"
    point = res.get("point") or {}
    return {"kind": "crop", "district": res.get("district"), "season": season,
            "lat": point.get("lat") if point_by_user else None, "lon": point.get("lon") if point_by_user else None,
            "inputs": f"{how}, season {season}", "result": result, "confidence": confidence, "model_version": model}


def district_record(res: dict, shown: Optional[list], level: Optional[str], district: str, season: str,
                    soil: dict) -> dict:
    """A district-level crop answer of the expert rules, as the crop page showed it (shown is None: no answer)."""
    names = _crop_names()
    return {"kind": "crop", "district": (res.get("location") or {}).get("district") or district, "season": season,
            "lat": None, "lon": None,
            "inputs": "typed district" + (", soil test values" if soil else "") + f", season {season}",
            "result": " or ".join(names.get(c, c) for c in shown) if shown else "No answer",
            "confidence": level if shown else "no answer", "model_version": res.get("rules_version")}


def fertiliser_record(adv: dict, how: str, district: Optional[str], point: Optional[dict], soil: dict) -> dict:
    """A fertiliser answer: the crop and the rates shown, or that no rule fits."""
    name = _crop_names().get(adv["crop"], adv["crop"])
    if adv["status"] == "ok":
        result = f"{name}: " + ", ".join(
            f"{i.get('product') or i['input_type']} {i['rate']:g} {i['rate_unit']}" if i.get("rate") is not None
            else (i.get("product") or i["input_type"]) for i in adv["items"])
    else:
        result = f"{name}: no rule fits, no rate"
    interim = any((i.get("explanation") or "").startswith("Interim") for i in adv.get("items", []))
    soil_text = ", ".join(f"{k} {v}" for k, v in soil.items())
    return {"kind": "fertiliser", "district": district, "season": None,
            "lat": (point or {}).get("lat"), "lon": (point or {}).get("lon"),
            "inputs": f"{how}, crop {name}" + (f", soil test {soil_text}" if soil else ""),
            "result": result, "confidence": "interim rate" if interim else None,
            "model_version": adv.get("engine_version")}


def diagnosis_record(res: dict, crop: str, data: dict) -> dict:
    """A diagnosis result of the detection service, as the page showed it."""
    status = res.get("status")
    c = res.get("confidence")
    if status == "ok":
        result = res.get("label_name") or res.get("label") or "Unknown"
    else:
        result = "Not sure" if status == "uncertain" else "Retake the photo"
    lat, lon = data.get("lat"), data.get("lon")
    return {"kind": "diagnosis", "district": None, "season": data.get("season"),
            "lat": float(lat) if lat not in (None, "") else None, "lon": float(lon) if lon not in (None, "") else None,
            "inputs": f"{crop} leaf photo", "result": result,
            "confidence": f"{c:.0%}" if status in ("ok", "uncertain") and c is not None else None,
            "model_version": res.get("model_version")}


def remember(record: dict) -> bool:
    """Save a record shown on a page under the name and role typed in the sidebar, once per answer (Streamlit)."""
    import streamlit as st
    full = {**record, "user_name": (st.session_state.get("user_name") or "").strip(),
            "role": st.session_state.get("user_role") or ROLES[0]}
    try:
        return save_once(full, st.session_state)
    except (sqlite3.Error, OSError) as exc:     # a read-only folder must not stop the page
        st.caption(f"This answer could not be saved to the history ({type(exc).__name__}).")
        return False
