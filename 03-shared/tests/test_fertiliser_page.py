"""Tests for the Fertiliser recommendation page (pages/fertiliser.py, client review of 30 Nov 2026: crop and
fertiliser recommendations are separate, each with two ways in). Run from the repo root:
python -m pytest 03-shared/tests -q

Rates, products and sources come from the shipped rule file (interim national rates copied from published
sources); the rule file in test_no_rule_means_no_rate is a TEST FIXTURE, not agronomic advice.
"""
import sys
from pathlib import Path

import pytest

DASH = Path(__file__).resolve().parents[1] / "dashboard"
sys.path.insert(0, str(DASH))
st_testing = pytest.importorskip("streamlit.testing.v1")
NOTE = ("These are interim national rates from published sources until the RAB guideline is available. "
        "Organic manure and compost are not covered yet.")


def _page(request=None):
    at = st_testing.AppTest.from_file(str(DASH / "pages" / "fertiliser.py"), default_timeout=60)
    if request:
        at.session_state["fert_request"] = request
    at.run()
    assert not at.exception
    return at


def _typed(at, crop):
    if at.radio(key="pills_fert_mode").value != "Type the details":
        at.radio(key="pills_fert_mode").set_value("Type the details").run()
    at.selectbox(key="fert_crop_typed").set_value(crop).run()
    assert not at.exception
    return at


def _lines(at):
    return [m.value for m in at.markdown if m.value.startswith("- **")]


def test_typed_maize_gives_dap_at_planting_and_urea_later_interim_and_cited():
    at = _typed(_page(), "maize")
    assert _lines(at) == ["- **DAP (18-46-0)**: 100 kg/ha, at planting",
                          "- **Urea (46% N)**: 100 kg/ha, top dressing at 6 to 8 leaves, about 4 to 6 weeks after "
                          "emergence"]
    assert any("Fertiliser for Maize <b>" in m.value for m in at.markdown)
    assert any(w.value.startswith("Interim rates") for w in at.warning)
    assert any(c.value.startswith("Source: B. T. Mudereri et al.") and ", p. 7" in c.value
               and "[link](https://hdl.handle.net/10568/178714)" in c.value for c in at.caption)
    assert [i.value for i in at.info] == [NOTE]


def test_typed_irish_potato_gives_npk():
    assert _lines(_typed(_page(), "irish_potato")) == ["- **NPK 17-17-17**: 300 kg/ha"]


def test_no_rate_until_a_crop_is_chosen():
    at = _page({"mode": "Type the details"})
    assert at.selectbox(key="fert_crop_typed").value is None and not _lines(at)
    assert any("Choose the crop you will plant" in m.value for m in at.markdown)


def test_map_way_in_shows_the_district_and_soil_and_proposes_the_crop_of_that_point():
    at = _page()
    assert at.radio(key="pills_fert_mode").value == "Use the map"
    text = " ".join(m.value for m in at.markdown)
    assert "Musanze (Northern Province), point -1.458, 29.556" in text      # the map's default point
    assert "Soil at this point, 0 to 20 cm" in text and "pH " in text
    assert at.selectbox(key="fert_crop_map").value == "irish_potato"        # the crop the map recommends there
    assert _lines(at) == ["- **NPK 17-17-17**: 300 kg/ha"]
    at.selectbox(key="fert_crop_map").set_value("rice").run()
    assert _lines(at)[0] == "- **NPK 17-17-17**: 200 kg/ha, at planting, broadcast"


def test_crop_from_the_crop_page_comes_first():
    at = _page({"crop": "maize", "mode": "Use the map"})
    assert at.selectbox(key="fert_crop_map").value == "maize"
    at = _page({"crop": "beans", "mode": "Type the details", "district": "Nyabihu", "soil": {"ph_water": 5.2}})
    assert at.radio(key="pills_fert_mode").value == "Type the details"
    assert at.selectbox(key="fert_crop_typed").value == "beans" and at.selectbox(key="fert_district").value == "Nyabihu"
    assert at.number_input(key="fert_ph").value == 5.2
    assert _lines(at) == ["- **DAP (18-46-0)**: 100 kg/ha"]
    assert any("no rule for this crop depends on soil yet" in c.value for c in at.caption)


def test_no_rule_means_no_rate(tmp_path, monkeypatch):
    import fert_ui
    rules = tmp_path / "rules.yaml"
    rules.write_text('version: "test"\nrules:\n  - id: rice-test-01\n    crop: rice\n    status: verified\n'
                     '    source: {document: "TEST FIXTURE ONLY, not a real guideline", page: "0"}\n'
                     '    advice: [{input_type: lime, rate: 1.0, rate_unit: t/ha}]\n', encoding="utf-8")
    monkeypatch.setattr(fert_ui, "RULES_PATH", rules)
    at = _typed(_page(), "maize")
    assert any("No fertiliser rule fits Maize, so no rate is given." in m.value for m in at.markdown)
    assert not _lines(at) and not any("kg/ha" in m.value for m in at.markdown)
