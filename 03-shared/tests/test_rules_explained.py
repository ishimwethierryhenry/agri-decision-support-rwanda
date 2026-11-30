"""The pages show the rules and how the code uses them (client review of 30 Nov 2026): "How the expert rules work"
on the Crop recommendation page and "Where these rates come from" on the Fertiliser recommendation page. Both read
the rule files when they are drawn. Run from the repo root: python -m pytest 03-shared/tests -q

The rule files written in tmp_path below are TEST FIXTURES, not agronomic advice.
"""
import sys
from pathlib import Path

import pytest

DASH = Path(__file__).resolve().parents[1] / "dashboard"
REPO = DASH.parents[1]
sys.path.insert(0, str(DASH))
sys.path.insert(0, str(REPO / "01-crop-recommendation" / "src" / "models"))
st_testing = pytest.importorskip("streamlit.testing.v1")
import expert_baseline as b1  # noqa: E402


def _crop_page():
    at = st_testing.AppTest.from_file(str(DASH / "pages" / "map.py"), default_timeout=60)
    at.run()
    assert not at.exception
    return at


def _expander(at, label):
    found = [e for e in at.expander if e.label == label]
    assert len(found) == 1 and not found[0].proto.expanded          # there, and closed
    return " ".join(m.value for m in found[0].markdown) + " " + " ".join(c.value for c in found[0].caption)


def test_crop_page_lists_every_rule_from_the_file_and_how_it_scores():
    text = _expander(_crop_page(), "How the expert rules work")
    for crop, spec in b1.load_rules(b1.RULES_PATH)["crops"].items():
        for f in spec["factors"]:
            assert f"`{f['variable']}`" in text and f["source"]["text"] in text, (crop, f["variable"])
    assert "Each factor scores 1 when the field's value is inside the good range, 0.5 when it is inside the " \
           "tolerated range, and 0 when it is outside both. A missing value is skipped." in text
    assert "The crop score is the mean of its factor scores, and the crops are ranked by score." in text
    assert "If no crop reaches 0.5, there is no answer." in text
    assert "01-crop-recommendation/src/models/rules/crop_suitability.yaml" in text
    assert "01-crop-recommendation/src/models/expert_baseline.py" in text
    # the current field (the map's default point in Musanze), through explain_row and score_factor
    assert "This field: Musanze, point -1.458, 29.556" in text
    assert "Irish potato: crop score 1.00" in text and "| Elevation | 2284 m | 1 (inside the good range) |" in text
    assert "| Mean temperature | 17.1 C | 0.5 (inside the tolerated range) |" in text           # maize, tolerated


def test_crop_rules_are_read_from_the_file_each_time(tmp_path, monkeypatch):
    rules = b1.RULES_PATH.read_text(encoding="utf-8")
    old = "Potato is grown mainly above 1800 m in Rwanda."
    assert old in rules
    fixture = tmp_path / "crop_suitability.yaml"
    fixture.write_text(rules.replace(old, "TEST FIXTURE, not a source."), encoding="utf-8")
    monkeypatch.setattr(b1, "RULES_PATH", fixture)
    text = _expander(_crop_page(), "How the expert rules work")
    assert "TEST FIXTURE, not a source." in text and old not in text


def test_typed_district_explains_the_district_level_inputs():
    at = _crop_page()
    at.radio(key="pills_crop_mode").set_value("Type the details").run()
    assert "This district" not in _expander(at, "How the expert rules work")        # nothing typed yet
    at.selectbox(key="typed_district").set_value("Musanze")
    at.button[0].click().run()
    text = _expander(at, "How the expert rules work")
    assert "This district: Musanze" in text and "| Elevation | 2107 m | 1 (inside the good range) |" in text


def _fertiliser_page(crop):
    at = st_testing.AppTest.from_file(str(DASH / "pages" / "fertiliser.py"), default_timeout=60)
    at.session_state["fert_request"] = {"crop": crop, "mode": "Type the details"}
    at.run()
    assert not at.exception
    return at


def test_fertiliser_page_shows_the_rule_behind_the_rates():
    text = _expander(_fertiliser_page("maize"), "Where these rates come from")
    assert "01-crop-recommendation/src/recommendation/rules/fertiliser_rules.yaml" in text
    assert "**Rule maize-national-interim-01** (interim, used here)" in text
    assert "- DAP (18-46-0): 100 kg/ha, at planting" in text
    assert "- Urea (46% N): 100 kg/ha, top dressing at 6 to 8 leaves" in text
    assert "p. 7 ([link](https://hdl.handle.net/10568/178714))" in text
    assert "- NPK 17-17-17: 300 kg/ha, timing not given" in _expander(_fertiliser_page("irish_potato"),
                                                                       "Where these rates come from")


def test_fertiliser_rules_are_read_from_the_file_each_time(tmp_path, monkeypatch):
    import fert_ui
    fixture = tmp_path / "rules.yaml"
    fixture.write_text('version: "test"\nrules:\n  - id: maize-test-01\n    crop: maize\n    status: verified\n'
                       '    when: {ph_water: {lt: 5.5}}\n'
                       '    source: {document: "TEST FIXTURE ONLY, not a real guideline", page: "0"}\n'
                       '    advice: [{input_type: lime, rate: 1.0, rate_unit: t/ha}]\n', encoding="utf-8")
    monkeypatch.setattr(fert_ui, "RULES_PATH", fixture)
    text = _expander(_fertiliser_page("maize"), "Where these rates come from")
    assert "TEST FIXTURE ONLY, not a real guideline" in text and "(verified, not used here)" in text
    assert "Applies when the pH in water is below 5.5." in text
