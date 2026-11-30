"""Smoke tests for the dashboard skeleton. Run from the repo root: python -m pytest 03-shared/tests -q"""
import sys
from pathlib import Path

import pytest

DASH = Path(__file__).resolve().parents[1] / "dashboard"
sys.path.insert(0, str(DASH))
import client  # noqa: E402

st_testing = pytest.importorskip("streamlit.testing.v1")


def test_build_payload_drops_empty_soil_values():
    body = client.build_payload("Musanze", "B", 3, ["crops"], None, {"ph_water": 5.1, "texture": "", "x": None})
    assert body["soil"] == {"ph_water": 5.1} and "crop" not in body


def test_build_payload_adds_elevation_only_when_given():
    assert "elevation_m" not in client.build_payload("Musanze", "B", 3, ["crops"], None, {})
    assert client.build_payload("Musanze", "B", 3, ["crops"], None, {}, elevation_m=2300.0)["elevation_m"] == 2300.0


def test_build_payload_without_soil_has_no_soil_key():
    assert "soil" not in client.build_payload("Musanze", "B", 3, ["crops"], None, {"ph_water": None})


def test_mock_metadata_and_recommend_round_trip():
    meta = client.get_metadata("mock")
    assert "Musanze" in [d["name"] for d in meta["districts"]]
    out = client.recommend(client.build_payload("Musanze", "B", 1, ["crops", "fertiliser"], None, {}), "mock")
    assert len(out["crop_recommendations"]) == 1
    assert any(w["code"] == "STUB_RESPONSE" for w in out["warnings"])


def test_invalid_request_raises_contract_error():
    with pytest.raises(client.ApiError) as exc:
        client.recommend({"season": "B"}, "mock")  # no district and no coordinates
    assert exc.value.code == "VALIDATION_ERROR"


def test_unreachable_live_service_gives_a_clear_error():
    with pytest.raises(client.ApiError) as exc:
        client.get_health("live", "http://127.0.0.1:9")
    assert "Could not reach" in str(exc.value)


def _typed_district(mode: str, base_url: str = "http://127.0.0.1:8001"):
    """The crop page's second way in with a district only: POST /v1/recommend through the sidebar's data source.
    Since 30 Nov 2026 this replaces the Crop and fertiliser page."""
    at = st_testing.AppTest.from_file(str(DASH / "pages" / "map.py"), default_timeout=60)
    at.session_state["mode"], at.session_state["base_url"] = mode, base_url
    at.run()
    at.radio(key="pills_crop_mode").set_value("Type the details").run()
    at.selectbox(key="typed_district").set_value("Musanze")
    at.button[0].click().run()
    assert not at.exception
    return at


def test_typed_district_answer_in_mock_mode():
    at = _typed_district("mock")
    assert any("placeholder" in w.value.lower() for w in at.warning)
    assert any("District-level answer from the expert rules" in m.value for m in at.markdown)


def test_diagnosis_page_waits_for_a_photo():
    at = st_testing.AppTest.from_file(str(DASH / "pages" / "diagnosis.py"))
    at.run()
    assert not at.exception
    assert at.radio(key="pills_crop").value == "maize"
    assert at.button[0].disabled  # Diagnose stays off until a photo is added
    assert at.sidebar.text_input[0].value.endswith(":8002")


class _Detected:
    """What the detection service answers for a photo (docs/api_detect.md of the Agriculture-CV repository)."""
    status_code = 200

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


def _diagnose(monkeypatch, body) -> str:
    """Upload a small photo, press Diagnose with a stand-in for the detection service, return the page text."""
    import io

    import httpx
    from PIL import Image
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: _Detected(body))
    photo = io.BytesIO()
    Image.new("RGB", (8, 8), (60, 140, 60)).save(photo, format="PNG")
    at = st_testing.AppTest.from_file(str(DASH / "pages" / "diagnosis.py"), default_timeout=30)
    at.run()
    at.file_uploader[0].upload("leaf.png", photo.getvalue(), "image/png").run()
    at.button[0].click().run()
    assert not at.exception
    return " ".join(m.value for m in at.markdown)


def test_healthy_diagnosis_does_not_ask_to_confirm_before_treating(monkeypatch):
    """Client review of 30 Nov 2026: a healthy photo needs no treatment, so no 'confirm before treating'."""
    text = _diagnose(monkeypatch, {"status": "ok", "label": "HLT", "label_name": "Healthy", "confidence": 0.97})
    assert "Looks healthy" in text
    assert "No disease found in this photo. If the plant still looks unwell, ask an extension officer." in text
    assert "before treating the field" not in text


def test_disease_diagnosis_keeps_the_extension_officer_advice(monkeypatch):
    text = _diagnose(monkeypatch, {"status": "ok", "label": "FAW", "label_name": "Fall armyworm", "confidence": 0.91})
    assert "Problem detected" in text and "Fall armyworm" in text
    assert "Confirm with an extension officer before treating the field." in text
    assert "No disease found" not in text


def test_app_renders_the_top_bar_and_the_default_page():
    at = st_testing.AppTest.from_file(str(DASH / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert any("decision support" in m.value for m in at.markdown)   # the home page's hero


def test_home_page_links_to_the_tools():
    at = st_testing.AppTest.from_file(str(DASH / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    own_links = at.get("page_link")[5:]                     # after the five links of the top bar
    assert {p.proto.page for p in own_links} == {"map", "diagnosis"}   # Crop recommendation, Pest and disease detection
    page = at.switch_page("pages/map.py").run()
    assert not page.exception
    assert any("Which <em>crop</em> fits this field?" in m.value for m in page.markdown)   # the map page's hero


def test_sidebar_groups_the_settings_in_cards():
    """Sidebar: a banner, then one card per group: who you are, the data source, and the settings of the open page.
    The last two are marked for the team."""
    at = st_testing.AppTest.from_file(str(DASH / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    side = [m.value for m in at.sidebar.markdown]
    assert '<div class="side-title">Settings</div>' in side[0]
    assert '<div class="side-card-title">Data source<span class="side-tag">For the team</span></div>' in side
    source = next(r for r in at.sidebar.radio if r.label == "Data source")
    assert source.options == ["Baseline", "Mock", "Live service"] and source.value == "baseline"
    assert list(source.proto.captions) == ["Built-in expert rules (B1)", "Marked placeholder data",
                                           "Calls a running service"]
    # The pages add their own card (opened alone here: AppTest draws the part of app.py only on the first run)
    page_card = '<div class="side-card-title">On this page<span class="side-tag">For the team</span></div>'
    at = st_testing.AppTest.from_file(str(DASH / "pages" / "map.py"), default_timeout=120)
    at.run()
    assert page_card in [m.value for m in at.sidebar.markdown]
    assert at.sidebar.toggle(key="eval_view").label == "Evaluation view"
    at = st_testing.AppTest.from_file(str(DASH / "pages" / "diagnosis.py"), default_timeout=120)
    at.run()
    assert page_card in [m.value for m in at.sidebar.markdown]
    assert [t.label for t in at.sidebar.text_input] == ["Detection service URL"]


def test_baseline_mode_calls_the_real_service():
    out = client.recommend(client.build_payload("Musanze", "B", 3, ["crops", "fertiliser"], None, {}), "baseline")
    assert out["crop_recommendations"][0]["method"] == "expert_rules"
    assert not any(w["code"] == "STUB_RESPONSE" for w in out["warnings"])
    assert client.get_metadata("baseline")["crops"] == ["beans", "irish_potato", "maize", "rice"]


def test_typed_district_answer_in_baseline_mode():
    at = _typed_district("baseline")
    text = " ".join(m.value for m in at.markdown)
    assert "District-level answer from the expert rules: Musanze" in text and ">Irish potato<" in text
    assert not any("placeholder" in w.value.lower() for w in at.warning)
    assert "Fertiliser for" not in text                         # the fertiliser has its own page since 30 Nov


def test_typed_district_answer_in_live_mode_without_a_service():
    at = _typed_district("live", "http://127.0.0.1:9")
    assert any("Could not reach the service" in e.value for e in at.error)


def test_baseline_service_errors_reach_the_page_as_api_errors():
    with pytest.raises(client.ApiError) as exc:
        client.recommend({"district": "Kigali", "season": "B"}, "baseline")
    assert exc.value.code == "UNKNOWN_DISTRICT"
