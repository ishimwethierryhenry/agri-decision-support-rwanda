"""Tests for the recommendation service (B1 baseline behind POST /v1/recommend).

They use only district_profiles.json and the rule files, so no raw data is needed.
Run from the repo root:  python -m pytest 01-crop-recommendation/tests -q
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "01-crop-recommendation" / "src" / "recommendation"))
sys.path.insert(0, str(ROOT / "03-shared" / "apis"))

from fastapi.testclient import TestClient  # noqa: E402

import service  # noqa: E402
from recommend_schemas import (ErrorEnvelope, FertiliserResponse, MetadataResponse, PointResponse,  # noqa: E402
                               RecommendResponse)

client = TestClient(service.app)


def post(body):
    return client.post("/v1/recommend", json=body)


def ok(body):
    r = post(body)
    assert r.status_code == 200, r.text
    return RecommendResponse(**r.json()), r


def codes(resp):
    return [w.code for w in resp.warnings]


def test_health_says_what_can_answer(monkeypatch):
    j = client.get("/v1/health").json()
    assert j["rules_loaded"] and j["api_version"] == "1.5" and j["status"] == "ok"   # XGBoost is not needed any more
    monkeypatch.setattr(service, "map_ready", lambda: False)                         # model settings or data missing
    assert client.get("/v1/health").json()["status"] == "degraded"


def test_metadata_lists_the_pilot_districts_and_supported_crops():
    m = MetadataResponse(**client.get("/v1/metadata").json())
    assert {d.name for d in m.districts} == {"Musanze", "Nyabihu", "Nyagatare", "Ruhango"}
    assert m.crops == ["beans", "irish_potato", "maize", "rice"]
    assert all(d.in_training_data for d in m.districts)


def test_district_request_returns_ranked_crops_with_reasons_and_sources():
    resp, r = ok({"district": "Musanze", "season": "B"})
    assert r.headers["X-Request-ID"] == resp.request_id
    assert resp.model_version is None and resp.rules_version.startswith("crops-")
    assert [c.rank for c in resp.crop_recommendations] == [1, 2, 3]
    for c in resp.crop_recommendations:
        assert c.method == "expert_rules" and 0 <= c.score <= 1
        assert c.reliability.level.value in {"medium", "low"}          # never high without ML
        assert "ML_NOT_ADOPTED" in c.reliability.reason_codes
        assert any("[" in reason.text for reason in c.reasons)          # every check cites a source
    assert "ELEVATION_FROM_DISTRICT_MEDIAN" in codes(resp)
    assert resp.inputs_used.site["elevation_m"].source == "district_median_ciat"


def test_district_names_are_case_insensitive():
    resp, _ = ok({"district": "musanze", "season": "B"})
    assert resp.location.district == "Musanze" and resp.location.province == "North"


def test_elevation_changes_the_answer():
    low, _ = ok({"district": "Musanze", "season": "B", "elevation_m": 1700})
    mid, _ = ok({"district": "Musanze", "season": "B"})
    assert low.crop_recommendations[0].crop == "beans"
    assert mid.crop_recommendations[0].crop == "irish_potato"
    assert low.inputs_used.site["elevation_m"].source == "user"
    t_low = low.inputs_used.site["tmean_point_c"].value
    t_mid = mid.inputs_used.site["tmean_point_c"].value
    assert t_low > t_mid                                                 # lower field, warmer air


def test_rice_is_always_low_reliability_and_says_why():
    resp, _ = ok({"district": "Nyagatare", "season": "B", "top_k": 4})
    rice = [c for c in resp.crop_recommendations if c.crop == "rice"]
    assert rice and rice[0].reliability.level.value == "low"
    assert "CROP_RULES_WEAK" in rice[0].reliability.reason_codes
    assert any(r.factor == "water_access" for r in rice[0].reasons)


def test_top_k_and_include_are_respected():
    resp, _ = ok({"district": "Nyagatare", "season": "B", "top_k": 1, "include": ["crops"]})
    assert len(resp.crop_recommendations) == 1 and resp.fertiliser is None
    resp, _ = ok({"district": "Nyagatare", "season": "B", "include": ["fertiliser"]})
    assert resp.crop_recommendations == [] and resp.fertiliser is not None


def test_fertiliser_is_for_rank_1_or_the_named_crop_and_never_invented():
    resp, _ = ok({"district": "Musanze", "season": "B"})
    assert resp.fertiliser.crop == resp.crop_recommendations[0].crop
    assert resp.fertiliser.status == "ok" and resp.fertiliser.items
    assert "FERTILISER_INTERIM" in codes(resp) and "NO_GUIDELINE_RULE_FOUND" not in codes(resp)
    for item in resp.fertiliser.items:                      # interim rates: published, cited and labelled
        assert item.source.document and item.source.url and item.explanation.startswith("Interim:")
    resp, _ = ok({"district": "Musanze", "season": "B", "crop": "maize"})
    assert resp.fertiliser.crop == "maize"
    assert [(i.product, i.rate) for i in resp.fertiliser.items] == [("DAP (18-46-0)", 100), ("Urea (46% N)", 100)]


def test_soil_values_are_recorded_with_their_source():
    resp, _ = ok({"district": "Musanze", "season": "B", "soil": {"ph_water": 5.1, "organic_carbon_pct": 2.0}})
    assert resp.inputs_used.soil.values["ph_water"].source == "user"
    assert resp.inputs_used.soil.missing == ["total_nitrogen_pct"]
    assert "SOIL_NOT_USED_BY_METHOD" in codes(resp)


def test_seasons_other_than_b_are_low_reliability():
    resp, _ = ok({"district": "Nyabihu", "season": "A"})
    assert "SEASON_NOT_EVALUATED" in codes(resp)
    assert all(c.reliability.level.value == "low" for c in resp.crop_recommendations)


def test_point_near_a_district_is_matched_to_it():
    resp, _ = ok({"lat": -1.50, "lon": 29.60, "season": "B"})
    assert resp.location.resolution == "point" and resp.location.district == "Musanze"
    assert "LOCATION_MATCHED_TO_NEAREST_DISTRICT" in codes(resp)


def test_point_far_from_pilot_districts_is_low_reliability_without_invented_climate():
    resp, _ = ok({"lat": -2.6, "lon": 29.0, "season": "B", "elevation_m": 1600})
    assert resp.location.district is None and "DISTRICT_NOT_IN_TRAINING_DATA" in codes(resp)
    assert "precip_mm" not in resp.inputs_used.site
    for c in resp.crop_recommendations:
        assert c.reliability.level.value == "low" and "DISTRICT_NOT_IN_TRAINING" in c.reliability.reason_codes


def test_point_far_away_without_elevation_abstains():
    resp, _ = ok({"lat": -2.6, "lon": 29.0, "season": "B"})
    assert resp.abstain and resp.abstain_message and resp.crop_recommendations == []
    assert "NO_CROP_ABOVE_MIN_SCORE" in codes(resp)


def test_coordinates_win_over_a_different_district_name():
    resp, _ = ok({"district": "Nyagatare", "lat": -1.50, "lon": 29.60, "season": "B"})
    assert resp.location.district == "Musanze" and "DISTRICT_MISMATCH" in codes(resp)


def test_abstains_when_no_crop_reaches_the_minimum_score(monkeypatch):
    monkeypatch.setattr(service, "MIN_SCORE", 1.01)
    resp, _ = ok({"district": "Musanze", "season": "B"})
    assert resp.abstain and resp.crop_recommendations == []
    assert resp.fertiliser is None and "FERTILISER_SKIPPED" in codes(resp)
    resp, _ = ok({"district": "Musanze", "season": "B", "crop": "beans"})
    assert resp.abstain and resp.fertiliser.crop == "beans"


@pytest.mark.parametrize("body,status,code", [
    ({"district": "Kigali", "season": "B"}, 422, "UNKNOWN_DISTRICT"),
    ({"district": "Musanze", "season": "B", "crop": "cassava"}, 422, "UNSUPPORTED_CROP"),
    ({"season": "B"}, 422, "VALIDATION_ERROR"),
    ({"lat": -5.0, "lon": 29.6, "season": "B"}, 422, "OUT_OF_BOUNDS"),
    ({"district": "Musanze", "season": "B", "elevation_m": 200}, 422, "VALIDATION_ERROR"),
    ({"district": "Musanze", "season": "B", "colour": "red"}, 422, "VALIDATION_ERROR"),
])
def test_errors_use_the_contract_envelope(body, status, code):
    r = post(body)
    assert r.status_code == status
    env = ErrorEnvelope(**r.json())
    assert env.error.code == code and env.error.request_id == r.headers["X-Request-ID"]


def test_invalid_json_is_400():
    r = client.post("/v1/recommend", content="{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 400 and ErrorEnvelope(**r.json()).error.code == "INVALID_JSON"


def test_service_and_harness_rank_the_same_way():
    """The service must use the very same B1 ranking as the evaluation."""
    import expert_baseline as b1
    row = {"elevation_m": 2300.0, "precip_mm": 700.0, "tmean_point_c": 17.0, "tmin_point_c": 13.0}
    prior = service.PROFILES["crop_prior"]
    ranked = [i["crop"] for i in b1.rank_crops(row, service.CROP_RULES, prior)]
    model = b1.ExpertRulesBaseline(service.CROP_RULES)
    import numpy as np
    import pandas as pd
    model.classes_ = np.array(sorted(prior))
    model.prior_ = np.array([prior[c] for c in model.classes_])
    proba = model.predict_proba(pd.DataFrame([row]))[0]
    assert [model.classes_[i] for i in np.argsort(-proba)] == ranked


def test_district_profiles_hold_no_farm_level_data():
    text = (Path(service.PROFILES_PATH)).read_text()
    for forbidden in ("Village", "F_uuid", "GPS_Lat", "Sector"):
        assert forbidden not in text


# ------------------------------------------------------------ added in contract 0.2.1
def test_reliability_follows_how_the_rules_scored_in_each_district():
    for district in ("Nyagatare", "Ruhango"):     # B1 scored below 0.5 there in eval_v1
        resp, _ = ok({"district": district, "season": "B"})
        assert all(c.reliability.level.value == "low" for c in resp.crop_recommendations)
        assert all("RULES_WEAK_IN_DISTRICT" in c.reliability.reason_codes for c in resp.crop_recommendations)
        msg = [w.message for w in resp.warnings if w.code == "RULES_WEAK_IN_DISTRICT"]
        tested = service.DISTRICTS[district]["b1_tested"]
        assert len(msg) == 1 and str(tested["n_fields"]) in msg[0] and f"{tested['macro_f1']:.2f}" in msg[0]
    for district in ("Musanze", "Nyabihu"):        # B1 scored at least 0.5 there
        resp, _ = ok({"district": district, "season": "B"})
        top = resp.crop_recommendations[0]
        assert top.crop == "irish_potato" and top.reliability.level.value == "medium"
        assert "RULES_WEAK_IN_DISTRICT" not in codes(resp)


def test_the_evidence_threshold_is_what_decides(monkeypatch):
    monkeypatch.setattr(service, "RULES_EVIDENCE_MIN", 0.0)
    resp, _ = ok({"district": "Nyagatare", "season": "B", "top_k": 2})
    assert [c.crop for c in resp.crop_recommendations] == ["beans", "maize"]
    assert all(c.reliability.level.value == "medium" for c in resp.crop_recommendations)


def test_tied_crops_are_flagged():
    resp, _ = ok({"district": "Nyagatare", "season": "B"})
    tied = [w.message for w in resp.warnings if w.code == "CROPS_TIED"]
    assert len(tied) == 1 and "beans" in tied[0] and "maize" in tied[0]
    resp, _ = ok({"district": "Musanze", "season": "B"})       # potato is clearly first here
    assert "CROPS_TIED" not in codes(resp)


def test_season_b_normals_use_the_february_to_june_window():
    assert service.PROFILES["season_windows"]["B"] == "1 Feb to 30 Jun"
    resp, _ = ok({"district": "Nyagatare", "season": "B"})
    assert resp.inputs_used.site["precip_mm"].value == service.DISTRICTS["Nyagatare"]["seasons"]["B"]["precip_mm"]


def test_profiles_match_the_official_evaluation():
    import csv
    path = ROOT / "01-crop-recommendation" / "reports" / "eval_v1" / "main_lodo_results.csv"
    with open(path, encoding="utf-8") as f:
        rows = {r["district"]: r for r in csv.DictReader(f) if r["model"] == "B1_expert_rules"}
    assert set(rows) == set(service.DISTRICTS)
    for name, p in service.DISTRICTS.items():
        assert abs(p["b1_tested"]["macro_f1"] - float(rows[name]["macro_f1"])) < 0.0005
        assert p["b1_tested"]["n_fields"] == int(rows[name]["n_test"])


def test_profile_builder_keeps_centres_when_the_table_has_no_coordinates(tmp_path):
    import pandas as pd
    import build_district_profiles as bdp
    g = pd.DataFrame({"GPS_Elev": [1500.0, 1600.0]})
    previous = {"districts": {"X": {"centre": {"lat": -1.5, "lon": 30.0}}}}
    assert bdp._centre(g, "X", previous) == {"lat": -1.5, "lon": 30.0}
    with pytest.raises(KeyError):
        bdp._centre(g, "Y", previous)
    res = tmp_path / "res.csv"
    res.write_text("model,district,n_test,top1,macro_f1,crops_scored\n"
                   "B1_expert_rules,X,10,0.5,0.41234,beans+maize\nRF[all],X,10,0.9,0.9,beans+maize\n")
    assert bdp.b1_tested(res) == {"X": {"macro_f1": 0.412, "top1": 0.5, "n_fields": 10, "crops_scored": "beans+maize"}}


# ------------------------------------------------------------ added in 1.0: one answer for a point
def point(body):
    r = client.post("/v1/recommend/point", json=body)
    assert r.status_code == 200, r.text
    return PointResponse(**r.json()), r


def test_point_gives_one_answer_with_confidence_and_fertiliser():
    resp, r = point({"lat": -1.35, "lon": 30.30, "season": "B"})             # Nyagatare: Random Forest answers
    assert r.headers["X-Request-ID"] == resp.request_id and resp.api_version == "1.5"
    a = resp.recommendation
    assert resp.location.district == "Nyagatare" and a.crop == "maize" and a.method == "random_forest"
    assert a.kind == "one_crop" and a.crops == ["maize"] and a.close_second is None
    # map_confidence: one clear first crop, Nyagatare, field data within 5 km: 77% of 1,017 tested fields
    assert a.confidence.level.value == "high" and a.confidence.tested_hit_rate == pytest.approx(0.774, abs=5e-4)
    assert a.confidence.basis == "first_crop" and a.confidence.tested_fields == 1017
    assert a.confidence.situation == "Nyagatare, field data within 5 km, one clear first crop"
    assert a.confidence.lowered_by == [] and resp.model_version.startswith("RF[field_sat] steady+weights")
    assert resp.fertiliser_second is None
    assert set(resp.inputs_used.satellite_at_field) == {"srtm_elevation_m", "chirps_precip_mm", "ndvi_annual",
                                                        "swir_ratio"}
    assert resp.fertiliser.crop == "maize" and [i.rate for i in resp.fertiliser.items] == [100, 100]
    assert "FERTILISER_INTERIM" in codes(resp) and "CROPS_TIED" not in codes(resp)   # a rules tie does not matter here
    assert resp.inputs_used.field_data_from.n_ciat_fields >= 1 and resp.evaluation is None
    assert "lat" not in resp.inputs_used.model_dump_json()                          # no farm or block coordinates


def test_point_is_the_same_answer_as_the_map():
    import map_model
    _, rec = service.map_recommender()
    for lat, lon in [(-1.458, 29.556), (-1.62, 29.50), (-2.23, 29.78)]:
        resp, _ = point({"lat": lat, "lon": lon, "season": "B", "include_evaluation": True})
        m = rec.recommend(lat, lon, "B")
        assert resp.recommendation.crop == m["answer"]["crop"]
        assert resp.recommendation.confidence.level.value == m["answer"]["confidence"]
        assert resp.recommendation.method == {"model": "random_forest", "rules": "expert_rules"}[m["answer"]["method"]]
        assert [x.crop for x in resp.evaluation.rules_ranking] == [x["crop"] for x in m["rules"]["ranking"]]
        assert [x.crop for x in resp.evaluation.model_ranking] == [x["crop"] for x in m["model"]["ranking"]]
        assert resp.evaluation.model == "random_forest" and resp.evaluation.xgboost_ranking is None
        assert set(resp.evaluation.tested_main_score_new_fields) == {"random_forest", "expert_rules"}
    assert map_model.MODEL_NAME in resp.model_version


def test_point_without_the_model_files_is_503(monkeypatch):
    monkeypatch.setattr(service, "_MAP", {})              # not built yet
    monkeypatch.setattr(service, "map_ready", lambda: False)
    r = client.post("/v1/recommend/point", json={"lat": -1.35, "lon": 30.30, "season": "B"})
    assert r.status_code == 503 and ErrorEnvelope(**r.json()).error.code == "MODEL_UNAVAILABLE"
    assert client.post("/v1/recommend", json={"district": "Musanze", "season": "B"}).status_code == 200


def test_point_in_an_untested_season_gets_no_answer_with_a_warning():
    # Until 1.2 the season B answer came back with a low confidence; since 1.3 there is no answer instead
    resp, _ = point({"lat": -1.458, "lon": 29.556, "season": "A"})
    assert resp.season.asked == "A" and resp.season.used == "B"
    assert resp.abstain and resp.recommendation is None and resp.fertiliser is None
    assert "Pick season B" in resp.abstain_message and "consult an extension officer" in resp.abstain_message
    assert codes(resp)[0] == "SEASON_NOT_EVALUATED" and "NO_RELIABLE_ANSWER" in codes(resp)
    assert resp.inputs_used is not None                         # the inputs of the point are still given


def test_point_where_two_crops_fit_gives_both_with_their_fertiliser():
    resp, _ = point({"lat": -2.196, "lon": 29.592, "season": "B"})          # Ruhango, the point of 25 Nov
    a = resp.recommendation
    assert a.kind == "two_crops" and a.crops == ["beans", "maize"] and a.crop == "beans" and a.close_second == "maize"
    assert a.confidence.level.value == "high" and a.confidence.basis == "first_two_crops"
    assert a.confidence.tested_hit_rate == pytest.approx(0.933, abs=5e-4) and a.confidence.tested_fields == 60
    assert resp.fertiliser.crop == "beans" and resp.fertiliser_second.crop == "maize"
    assert a.alternatives == ["irish_potato", "rice"]


def test_point_far_from_any_surveyed_field_gets_no_answer():
    resp, _ = point({"lat": -1.453, "lon": 30.725, "season": "B"})          # Nyagatare, 21.9 km from data
    assert resp.abstain and resp.recommendation is None and "21.9 km away" in resp.abstain_message


def test_point_outside_the_pilot_districts_abstains():
    resp, _ = point({"lat": -1.95, "lon": 30.06, "season": "B"})             # Kigali
    assert resp.abstain and resp.recommendation is None and resp.fertiliser is None
    assert "OUTSIDE_PILOT_DISTRICTS" in codes(resp) and "consult an extension officer" in resp.abstain_message


def test_point_request_errors_use_the_envelope():
    r = client.post("/v1/recommend/point", json={"lat": -1.5, "lon": 29.6})
    assert r.status_code == 422 and ErrorEnvelope(**r.json()).error.code == "VALIDATION_ERROR"
    r = client.post("/v1/recommend/point", json={"lat": -5.0, "lon": 29.6, "season": "B"})
    assert r.status_code == 422 and ErrorEnvelope(**r.json()).error.code == "OUT_OF_BOUNDS"


# ------------------------------------------------------------ added in 1.5: crop and fertiliser apart
def test_point_without_fertiliser_gives_the_crop_answer_alone():
    with_f, _ = point({"lat": -2.196, "lon": 29.592, "season": "B"})                # Ruhango: beans or maize
    alone, _ = point({"lat": -2.196, "lon": 29.592, "season": "B", "include_fertiliser": False})
    assert alone.recommendation == with_f.recommendation and alone.inputs_used == with_f.inputs_used
    assert alone.fertiliser is None and alone.fertiliser_second is None
    assert with_f.fertiliser is not None and with_f.fertiliser_second is not None   # default true, as in 1.4
    assert "FERTILISER_INTERIM" in codes(with_f) and "FERTILISER_INTERIM" not in codes(alone)
    assert codes(alone) == [c for c in codes(with_f) if c not in service.FERTILISER_CODES]


def fertiliser(body):
    r = client.post("/v1/fertiliser", json=body)
    assert r.status_code == 200, r.text
    return FertiliserResponse(**r.json()), r


def test_fertiliser_for_a_crop_alone():
    resp, r = fertiliser({"crop": "maize"})
    assert r.headers["X-Request-ID"] == resp.request_id and resp.api_version == "1.5"
    f = resp.fertiliser
    assert f.crop == "maize" and f.status == "ok"
    assert [(i.product, i.rate, i.rate_unit, i.timing) for i in f.items] == [
        ("DAP (18-46-0)", 100, "kg/ha", "At planting"),
        ("Urea (46% N)", 100, "kg/ha", "Top dressing at 6 to 8 leaves, about 4 to 6 weeks after emergence")]
    assert all(i.explanation.startswith("Interim:") and i.source.url and i.source.page for i in f.items)
    assert codes(resp) == ["FERTILISER_INTERIM"] and resp.location is None
    assert resp.rules_version == service.RULES_VERSION
    # the same object as the other routes give for maize
    other, _ = ok({"district": "Musanze", "season": "B", "crop": "maize", "include": ["fertiliser"]})
    assert other.fertiliser == f


def test_fertiliser_with_soil_values_and_a_place():
    resp, _ = fertiliser({"crop": "irish_potato", "district": "Musanze",
                          "soil": {"ph_water": 5.4, "organic_carbon_pct": 2.1}})
    assert [(i.product, i.rate) for i in resp.fertiliser.items] == [("NPK 17-17-17", 300)]
    assert resp.inputs_used.soil.values["ph_water"].value == 5.4
    assert resp.inputs_used.soil.values["ph_water"].source == "user"
    assert resp.inputs_used.soil.missing == ["total_nitrogen_pct"]
    assert resp.location.district == "Musanze" and resp.location.resolution == "district"
    resp, _ = fertiliser({"crop": "beans", "lat": -1.50, "lon": 29.60})
    assert resp.location.district == "Musanze" and resp.location.resolution == "point"
    assert "LOCATION_MATCHED_TO_NEAREST_DISTRICT" in codes(resp)


def test_fertiliser_soil_values_choose_the_rule(monkeypatch):
    """With a rule that needs a soil value, the value decides; without it there is no match and no rate.
    The rule below is a TEST FIXTURE, not agronomic advice."""
    import fertiliser_engine as fe
    fixture = fe.parse_rules({"version": "test", "rules": [{
        "id": "maize-test-01", "crop": "maize", "status": "verified", "when": {"ph_water": {"lt": 5.5}},
        "source": {"document": "TEST FIXTURE ONLY, not a real guideline", "page": "0"},
        "advice": [{"input_type": "lime", "rate": 1.0, "rate_unit": "t/ha"}]}]})
    monkeypatch.setattr(service, "FERT_RULES", fixture)
    resp, _ = fertiliser({"crop": "maize"})
    assert resp.fertiliser.status == "no_matching_rule" and resp.fertiliser.items == []
    assert codes(resp) == ["NO_GUIDELINE_RULE_FOUND"]
    resp, _ = fertiliser({"crop": "maize", "soil": {"ph_water": 5.0}})
    assert resp.fertiliser.status == "ok" and resp.fertiliser.items[0].condition_matched.startswith("maize-test-01")


@pytest.mark.parametrize("body,code", [
    ({"crop": "cassava"}, "UNSUPPORTED_CROP"),
    ({}, "VALIDATION_ERROR"),
    ({"crop": "Maize"}, "VALIDATION_ERROR"),
    ({"crop": "maize", "lat": -1.5}, "VALIDATION_ERROR"),
    ({"crop": "maize", "lat": -5.0, "lon": 29.6}, "OUT_OF_BOUNDS"),
    ({"crop": "maize", "district": "Kigali"}, "UNKNOWN_DISTRICT"),
    ({"crop": "maize", "soil": {"ph_water": 11}}, "VALIDATION_ERROR"),
    ({"crop": "maize", "season": "B"}, "VALIDATION_ERROR"),
])
def test_fertiliser_errors_use_the_envelope(body, code):
    r = client.post("/v1/fertiliser", json=body)
    assert r.status_code == 422
    env = ErrorEnvelope(**r.json())
    assert env.error.code == code and env.error.request_id == r.headers["X-Request-ID"]
