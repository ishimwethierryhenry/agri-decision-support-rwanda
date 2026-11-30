"""Tests for the saved history (03-shared/dashboard/history.py and the History page), always on a temporary
database. Run from the repo root: python -m pytest 03-shared/tests -q"""
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

DASH = Path(__file__).resolve().parents[1] / "dashboard"
sys.path.insert(0, str(DASH))
sys.path.insert(0, str(DASH.parents[1] / "01-crop-recommendation" / "src" / "recommendation"))
st_testing = pytest.importorskip("streamlit.testing.v1")
import history  # noqa: E402

CROP = {"kind": "crop", "user_name": "Aline", "role": "Farmer", "district": "Musanze", "season": "B",
        "lat": -1.45812, "lon": 29.55639, "inputs": "map, season B", "result": "Irish potato", "confidence": "high",
        "model_version": "RF[field_sat] steady+weights"}


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / ".history" / "history.sqlite"
    monkeypatch.setattr(history, "DB_PATH", path)
    return path


def test_a_record_is_saved_with_utc_time_and_a_rounded_point(db):
    assert history.records() == []                                   # no file yet, no error
    history.save(CROP)
    (row,) = history.records()
    assert db.exists() and row["id"] == 1 and row["result"] == "Irish potato"
    assert (row["lat"], row["lon"]) == (-1.46, 29.56)                 # about 1 km, never a field's GPS point
    assert datetime.fromisoformat(row["time"]).utcoffset().total_seconds() == 0
    with pytest.raises(ValueError):
        history.save({**CROP, "kind": "weather"})


def test_one_record_per_answer_shown_and_none_on_reruns(db):
    state = {}
    assert history.save_once(CROP, state) and not history.save_once(CROP, state)          # a rerun
    other = {**CROP, "district": "Ruhango", "result": "Beans or Maize", "lat": -2.196, "lon": 29.592}
    assert history.save_once(other, state) and history.save_once(CROP, state)            # back to the first
    assert history.save_once({**CROP, "kind": "fertiliser", "result": "Irish potato: NPK 17-17-17 300 kg/ha"}, state)
    assert [r["result"] for r in history.records()][::-1] == [
        "Irish potato", "Beans or Maize", "Irish potato", "Irish potato: NPK 17-17-17 300 kg/ha"]
    assert not history.save_once({**CROP, "user_name": " ", "result": "Maize"}, {})       # no name, nothing saved
    assert len(history.records()) == 4


def test_a_farmer_sees_their_own_records_and_an_agronomist_all(db):
    history.save(CROP)
    history.save({**CROP, "user_name": "Bosco", "result": "Maize"})
    assert [r["result"] for r in history.records(user=" aline ")] == ["Irish potato"]
    assert len(history.records()) == 2


def test_counts_by_kind_district_crop_and_disease_this_week(db):
    now = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)                              # a Wednesday
    rows = [{**CROP, "time": "2026-12-01T08:00:00+00:00"},
            {**CROP, "result": "Beans or Maize", "district": "Ruhango", "time": "2026-12-01T09:00:00+00:00"},
            {**CROP, "kind": "fertiliser", "result": "Maize: DAP (18-46-0) 100 kg/ha", "time": "2026-12-01T09:30:00+00:00"}]
    for when in ("2026-11-27T08:00:00+00:00", "2026-12-01T08:00:00+00:00", "2026-12-02T08:00:00+00:00"):
        rows.append({**CROP, "kind": "diagnosis", "district": None, "result": "Fall armyworm", "time": when})
    rows.append({**CROP, "kind": "diagnosis", "district": None, "result": "Healthy", "time": "2026-12-02T08:00:00+00:00"})
    for r in rows:
        history.save(r)
    n = history.counts(history.records(), now=now)
    assert n["kind"] == {"crop": 2, "fertiliser": 1, "diagnosis": 4}
    assert n["district"] == {"Musanze": 2, "Ruhango": 1}                 # the diagnoses here have no district
    assert n["crop"] == {"Irish potato": 1, "Beans": 1, "Maize": 2}
    assert n["disease"] == {"Fall armyworm": 3} and n["disease_this_week"] == {"Fall armyworm": 2}


def test_records_of_what_the_pages_show():
    point = {"status": "ok", "district": "Ruhango", "point": {"lat": -2.196, "lon": 29.592},
             "season": {"asked": "B", "used": "B"},
             "answer": {"crops": ["beans", "maize"], "confidence": "high", "method": "model"}}
    rec = history.point_record(point, "map", point_by_user=False)
    assert rec["result"] == "Beans or Maize" and rec["lat"] is None and rec["lon"] is None   # not chosen by the user
    assert history.point_record(point, "map", point_by_user=True)["lat"] == -2.196
    none = {**point, "answer": {"crops": [], "confidence": None, "method": "model"}}
    assert history.point_record(none, "map", True)["result"] == "No answer"
    rules = {"location": {"district": "Nyagatare"}, "rules_version": "crops-x"}
    assert history.district_record(rules, None, None, "Nyagatare", "B", {})["result"] == "No answer"
    assert history.district_record(rules, ["irish_potato"], "medium", "Musanze", "B", {})["confidence"] == "medium"
    adv = {"crop": "maize", "status": "no_matching_rule", "engine_version": "e", "items": []}
    assert history.fertiliser_record(adv, "typed", None, None, {"ph_water": 5.0})["result"] == "Maize: no rule fits, no rate"
    sick = history.diagnosis_record({"status": "ok", "label": "FAW", "label_name": "Fall armyworm", "confidence": 0.91},
                                    "maize", {"lat": "-1.95", "lon": "30.06"})
    assert (sick["result"], sick["confidence"], sick["lat"]) == ("Fall armyworm", "91%", -1.95)
    assert history.diagnosis_record({"status": "retake", "message": "Too dark"}, "beans", {})["result"] == "Retake the photo"


def test_history_folder_is_never_committed():
    lines = (DASH.parents[1] / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".history/" in [line.strip() for line in lines]


# ------------------------------------------------------------ the pages
def test_crop_page_saves_each_answer_once_for_a_named_user(db):
    at = st_testing.AppTest.from_file(str(DASH / "pages" / "map.py"), default_timeout=60)
    at.run()
    assert history.records() == []                                    # no name, no record
    at.session_state["user_name"] = "Aline"
    at.run()
    at.run()                                                          # a rerun saves nothing more
    assert [(r["result"], r["lat"]) for r in history.records()] == [("Irish potato", None)]   # default point
    at.number_input[0].set_value(-2.196)
    at.number_input[1].set_value(29.592)
    at.button[0].click().run()
    newest = history.records()[0]
    assert (newest["result"], newest["district"], newest["lat"], newest["lon"]) == ("Beans or Maize", "Ruhango",
                                                                                     -2.2, 29.59)
    assert newest["user_name"] == "Aline" and newest["role"] == "Farmer"


def test_history_page_for_a_farmer_and_for_an_agronomist(db):
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    history.save({**CROP, "time": now})
    history.save({**CROP, "user_name": "Bosco", "kind": "diagnosis", "district": None, "result": "Fall armyworm",
                  "time": now})
    at = st_testing.AppTest.from_file(str(DASH / "pages" / "history.py"), default_timeout=60)
    at.run()
    assert not at.exception and any("Type your name" in m.value for m in at.markdown)
    at.session_state["user_name"] = "Aline"
    at.run()
    assert list(at.dataframe[0].value["Answer"]) == ["Irish potato"] and "Name" not in at.dataframe[0].value
    at.session_state["user_role"] = "Agronomist"
    at.run()
    assert len(at.dataframe[0].value) == 2 and "Name" in at.dataframe[0].value
    text = " ".join(m.value for m in at.markdown)
    assert "- Fall armyworm: 1 detection this week (1 in all)" in text and "- Crop: 1" in text
    assert any("Demo roles for this prototype." in i.value for i in at.info)


def test_sidebar_asks_for_a_name_and_a_role():
    at = st_testing.AppTest.from_file(str(DASH / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert at.sidebar.text_input(key="_user_name").label == "Your name"
    assert at.sidebar.radio(key="_user_role").options == ["Farmer", "Agronomist"]
    assert "Demo roles for this prototype. A real deployment would use the platform's own login." in [
        c.value for c in at.sidebar.caption]
    assert "History" in [p.proto.label for p in at.get("page_link")]


def _sidebar_text(name="", role="Farmer"):
    """What the sidebar writes for this name and role (a fresh app each time: AppTest draws the part of app.py only
    on the first run)."""
    at = st_testing.AppTest.from_file(str(DASH / "app.py"), default_timeout=60)
    at.session_state["user_name"], at.session_state["user_role"] = name, role
    at.run()
    assert not at.exception
    return " ".join(m.value for m in at.sidebar.markdown)


def test_sidebar_shows_who_is_using_the_app():
    """The first card of the sidebar: initials, name and role once a name is typed, else a short prompt. The name is
    written as text, never run as HTML."""
    assert "<b>No name yet</b><span>Type your name to save your answers.</span>" in _sidebar_text()
    side = _sidebar_text("Aline Uwase", "Agronomist")
    assert '"side-avatar">AU<' in side and "<b>Aline Uwase</b><span>Agronomist view</span>" in side
    side = _sidebar_text("<img src=x onerror=alert(1)>")
    assert "<img" not in side and "&lt;img src=x onerror=alert(1)&gt;" in side


def test_fertiliser_and_diagnosis_pages_save_what_they_show(db, monkeypatch):
    import io

    import httpx
    from PIL import Image
    at = st_testing.AppTest.from_file(str(DASH / "pages" / "fertiliser.py"), default_timeout=60)
    at.session_state["user_name"] = "Aline"
    at.session_state["fert_request"] = {"crop": "maize", "mode": "Type the details"}
    at.run()
    at.run()
    (row,) = history.records()
    assert row["kind"] == "fertiliser" and row["confidence"] == "interim rate"
    assert row["result"] == "Maize: DAP (18-46-0) 100 kg/ha, Urea (46% N) 100 kg/ha" and row["lat"] is None

    class Detected:
        status_code = 200

        def json(self):
            return {"status": "ok", "label": "FAW", "label_name": "Fall armyworm", "confidence": 0.91}

    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: Detected())
    photo = io.BytesIO()
    Image.new("RGB", (8, 8), (60, 140, 60)).save(photo, format="PNG")
    at = st_testing.AppTest.from_file(str(DASH / "pages" / "diagnosis.py"), default_timeout=30)
    at.session_state["user_name"] = "Aline"
    at.run()
    at.file_uploader[0].upload("leaf.png", photo.getvalue(), "image/png").run()
    at.button[0].click().run()
    assert not at.exception
    newest = history.records()[0]
    assert (newest["kind"], newest["result"], newest["confidence"], newest["inputs"]) == (
        "diagnosis", "Fall armyworm", "91%", "maize leaf photo")
