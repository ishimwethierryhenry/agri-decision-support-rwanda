"""Smoke tests for the Crop recommendation page (pages/map.py) and the app navigation. Run from the repo root:
python -m pytest 03-shared/tests -q

The map itself is a browser component, so these tests set the point with the coordinate boxes below the map,
which go through the same code as a click. Since 30 Nov 2026 the page has a second way in, typed details, and the
fertiliser is on its own page (test_fertiliser_page.py).
"""
import re
from pathlib import Path

import pytest

DASH = Path(__file__).resolve().parents[1] / "dashboard"
st_testing = pytest.importorskip("streamlit.testing.v1")


def _page():
    at = st_testing.AppTest.from_file(str(DASH / "pages" / "map.py"), default_timeout=60)
    at.run()
    assert not at.exception
    return at


def _picks(at):
    """The two side-by-side picks of the evaluation view."""
    return [m.value for m in at.markdown if m.value.startswith("### ")]


def _html(at, pattern):
    """Text pieces of the result card (rec_ui.py writes it as HTML through st.markdown)."""
    return [x for m in at.markdown for x in re.findall(pattern, m.value)]


def _answer(at):
    """The one recommended crop shown to the user: the title of the result card."""
    return _html(at, r'class="card-title"[^>]*>([^<]+)<')


def _confidence(at):
    """The confidence badge of the answer: High, Medium or Low."""
    return _html(at, r'class="result-badge \w+">(\w+) confidence<')


def _place(at):
    """District and point line at the top of the result card."""
    return _html(at, r'class="place">([^<]+)<')


def _evaluation_view(at):
    at.toggle(key="eval_view").set_value(True).run()
    assert not at.exception
    return at


def _type_point(at, lat, lon):
    at.number_input[0].set_value(lat)
    at.number_input[1].set_value(lon)
    at.button[0].click().run()
    assert not at.exception
    return at


def test_app_opens_on_home_with_the_map_one_click_away():
    at = st_testing.AppTest.from_file(str(DASH / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    at.switch_page("pages/map.py").run()
    assert not at.exception
    assert any("Which <em>crop</em> fits this field?" in m.value for m in at.markdown)       # hero of the map page
    at.switch_page("pages/fertiliser.py").run()
    assert not at.exception
    assert any("How much <em>fertiliser</em> for my crop?" in m.value for m in at.markdown)


def test_top_bar_has_no_model_scores():
    """Client review of 30 Nov 2026: the top bar names the pages as the client does; Model scores leaves it
    (pages/scores.py stays for the team) and the crop and fertiliser recommendations are separate. Home comes first,
    and the app opens on it."""
    at = st_testing.AppTest.from_file(str(DASH / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    labels = [p.proto.label for p in at.get("page_link")]
    assert labels[:5] == ["Home", "Crop recommendation", "Fertiliser recommendation", "Pest and disease detection",
                          "History"]                                    # the top bar; the Home page's own links follow
    assert "Model scores" not in labels
    assert (DASH / "pages" / "scores.py").exists()


def test_fertiliser_button_opens_the_fertiliser_page_with_that_crop():
    at = st_testing.AppTest.from_file(str(DASH / "app.py"), default_timeout=60)
    at.run()
    at.switch_page("pages/map.py").run()
    assert _answer(at) == ["Irish potato"]
    at.button(key="map_fert_irish_potato").click().run()
    assert not at.exception
    assert any("How much <em>fertiliser</em> for my crop?" in m.value for m in at.markdown)
    assert at.radio(key="pills_fert_mode").value == "Use the map"
    assert at.selectbox(key="fert_crop_map").value == "irish_potato"
    assert "- **NPK 17-17-17**: 300 kg/ha" in [m.value for m in at.markdown]


def test_map_names_the_four_pilot_districts_and_has_a_legend():
    """Client review of 30 Nov 2026: the pilot districts were hard to tell apart. Their names are written on the
    map, inside their own outline, and a one-line legend sits under it. No surveyed field's GPS point is shown."""
    import sys
    from types import SimpleNamespace
    sys.path.insert(0, str(DASH))
    sys.path.insert(0, str(DASH.parents[1] / "01-crop-recommendation" / "src" / "recommendation"))
    import pandas as pd
    import map_model as mm
    import map_ui
    districts = mm.Districts.load()
    labels = map_ui.pilot_labels(districts.geojson)
    assert [name for name, _, _ in labels] == ["Musanze", "Nyabihu", "Nyagatare", "Ruhango"]
    for name, lat, lon in labels:
        assert districts.at(lat, lon) == name
    no_blocks = pd.DataFrame(columns=["District", "lat", "lon", "n_fields"])
    html = map_ui.build_map(SimpleNamespace(districts=districts, blocks=no_blocks)).get_root().render()
    assert html.count('class=\\"pilot-label\\"') == 4 and all(name in html for name, _, _ in labels)
    assert map_ui.LEGEND == "Green: the four pilot districts. Dots: 2 km blocks with surveyed fields."
    at = _page()
    captions = [c.value for c in at.caption]
    assert map_ui.LEGEND in captions and any("CC BY 4.0" in c for c in captions)


def test_default_point_shows_one_answer_with_its_confidence():
    at = _page()
    assert _place(at) == ["Musanze (Northern Province), point -1.458, 29.556"]
    assert _answer(at) == ["Irish potato"] and not _picks(at)       # one answer, no comparison for the user
    assert "Random Forest suggests" not in [c.value for c in at.caption]
    assert _confidence(at) == ["High"]                       # one clear first crop: 76% of 153 Musanze fields
    text = " ".join(m.value for m in at.markdown)
    assert "In testing, answers like this one were right about 8 times out of 10." in text
    assert "Soil, 0 to 20 cm (iSDAsoil)" in text and "NISR" in text     # inputs stay available, folded
    assert "Satellite at the field: SRTM elevation" in text


def test_evaluation_view_shows_both_methods():
    at = _evaluation_view(_page())
    captions = [c.value for c in at.caption]
    assert "Random Forest suggests" in captions and "Expert rules suggest" in captions
    picks = _picks(at)
    assert len(picks) == 2 and all(v[4:] in {"Beans", "Irish potato", "Maize", "Rice"} for v in picks)
    # Musanze: the tuned Random Forest did better than the rules on new fields in testing (0.66 against 0.59)
    assert any("the Random Forest did better than the rules" in s.value for s in at.success)
    assert "**Tested scores (macro-F1, 0 to 1, protocol 1.4)**" in [m.value for m in at.markdown]


def test_crop_page_has_no_fertiliser_cards_but_a_button_per_crop():
    """Client review of 30 Nov 2026: a farmer may want a crop with no fertiliser (manure or compost), so the
    fertiliser is on its own page (test_fertiliser_page.py checks its rates, Interim label and sources)."""
    at = _page()
    text = " ".join(m.value for m in at.markdown)
    assert "Fertiliser for" not in text and "kg/ha" not in text
    assert not any(w.value.startswith("Interim rates") for w in at.warning)
    assert not any("Fertiliser rates are interim" in m.value for m in at.markdown)       # nor in the notes
    assert [b.label for b in at.button] == ["Use these coordinates", "Get fertiliser advice for Irish potato"]


def test_page_opens_on_the_tested_season_and_other_seasons_get_no_answer():
    at = _page()
    assert at.radio(key="pills_season").value == "B"        # the only season in the training data
    assert _confidence(at) == ["High"] and _answer(at) == ["Irish potato"]
    at.radio(key="pills_season").set_value("A").run()
    assert not at.exception
    assert _confidence(at) == [] and _answer(at) == ["No answer for this season"]    # never one crop with Low
    text = " ".join(m.value for m in at.markdown)
    assert ">No answer<" in text and "Pick season B (February to June) for a tested answer." in text
    assert "Fertiliser for" not in text
    at.radio(key="pills_season").set_value("B").run()
    assert _confidence(at) == ["High"]


def test_typed_point_in_nyagatare():
    at = _type_point(_page(), -1.35, 30.30)
    assert _place(at)[0].startswith("Nyagatare (Eastern Province)")
    assert _answer(at) == ["Maize"]
    assert any("so the answer comes from Random Forest" in m.value for m in at.markdown)
    at = _evaluation_view(at)
    assert any("the Random Forest did better than the rules" in s.value for s in at.success)


def test_nyabihu_is_answered_by_the_method_that_names_the_right_crop_first_more_often():
    """The point Thierry checked on 25 Nov. The rules rate maize, Irish potato and rice the same there, so while they
    answered in Nyabihu the badge was Low. The Random Forest names the right crop first more often in Nyabihu (72%
    against 66% of the new fields with the model of tuning_v3), so it answers now. Its one-crop answers in Nyabihu were
    right for 75% of 154 tested fields (115), just under the line for High, so the badge is Medium."""
    at = _type_point(_page(), -1.692, 29.538)
    assert _place(at)[0].startswith("Nyabihu (Western Province)")
    assert _answer(at) == ["Maize"] and _confidence(at) == ["Medium"]    # one clear first crop: 115 of 154 fields
    assert any("Random Forest named the right crop first for 72% of the new fields in testing, against 66% for the "
               "expert rules" in m.value for m in at.markdown)
    assert any("Random Forest in all four districts" in m.value for m in at.markdown)   # How this page works
    at = _evaluation_view(at)
    assert any("had about the same main score in testing. First crop right: 72% for the Random Forest and 66% for "
               "the rules." in i.value for i in at.info)


def test_ruhango_point_where_two_crops_fit_gives_both():
    """The point Thierry checked on 25 Nov: beans and maize fit almost equally, which gave one crop with a Low badge.
    Now the page gives both, with how often the crop planted was one of the two (93% of 60 Ruhango close calls)."""
    at = _type_point(_page(), -2.196, 29.592)
    assert _place(at)[0].startswith("Ruhango (Southern Province)")
    assert _answer(at) == ["Beans or Maize"] and _confidence(at) == ["High"]
    text = " ".join(m.value for m in at.markdown)
    assert "the crop planted was one of these two about 9 times out of 10" in text
    assert "Fertiliser for" not in text
    assert [b.label for b in at.button][1:] == ["Get fertiliser advice for Beans", "Get fertiliser advice for Maize"]


def test_crop_profile_follows_the_answer():
    """Since 26 Nov: the recommended crop's profile, with the varieties that fit the field's elevation first."""
    at = _page()
    text = " ".join(m.value for m in at.markdown)
    assert "Get to know Irish potato" in text and ">Ibirayi<" in text and "Solanum tuberosum" in text
    assert "15 of 15 fit a field at 2,284 m" in text and ">Kinigi<small>1983</small>" in text
    assert "Smart Nkunganire System" in text and 'class="kc-scene"' in text
    assert "7 more varieties" in [e.label for e in at.expander]     # the rules' expander comes after it since 30 Nov


def test_two_crop_answer_gets_one_profile_tab_per_crop():
    at = _type_point(_page(), -2.196, 29.592)
    assert [t.label for t in at.tabs] == ["Beans  (Ibishyimbo)", "Maize  (Ibigori)"]
    text = " ".join(m.value for m in at.markdown)
    assert "Get to know both crops" in text and "5 of 10 fit a field at 1,620 m" in text
    assert "4 of 6 fit a field at 1,620 m" in text and "Bush beans. Drawing, not a photo." in text


def test_no_crop_profile_when_there_is_no_answer():
    at = _page()
    at.radio(key="pills_season").set_value("A").run()
    assert not any("Get to know" in m.value for m in at.markdown) and not at.tabs


def test_points_outside_the_pilot_districts_or_rwanda_get_no_crop():
    at = _type_point(_page(), -1.95, 30.06)       # Kigali
    assert _place(at) == ["Nyarugenge"] and not _picks(at) and not _answer(at)
    assert "not one of the four pilot districts" in at.warning[0].value
    at = _type_point(at, 10.0, 200.0)             # nowhere near Rwanda, and no crash on odd numbers
    assert _place(at) == ["Outside Rwanda"] and not _picks(at)


def test_crop_by_crop_table_for_the_clicked_district():
    at = _evaluation_view(_page())                   # default point: Musanze
    table = at.dataframe[-1].value
    assert list(table.index) == ["Beans", "Irish potato", "Maize", "Rice"]
    assert table.loc["Rice", "Random Forest F1"] == "not scored"            # 1 rice field in Musanze
    assert table.loc["Irish potato", "Random Forest F1"] == "0.82"          # tuning_v3, new fields
    assert table.loc["Irish potato", "Rules F1"] == "0.69"
    at.radio(key="crop_test").set_value("new_district").run()
    assert not at.exception


def test_scores_page_shows_every_model():
    at = st_testing.AppTest.from_file(str(DASH / "pages" / "scores.py"), default_timeout=60)
    at.run()
    assert not at.exception
    info = at.info[0].value
    assert "No trained model passes the adoption rule" in info
    assert "Random Forest, field + satellite inputs: 0.368 against 0.378" in info
    main = at.dataframe[0].value
    assert len(main) == 18 and "Main score (macro-F1, 0 to 1)" in main.columns
    assert "Worst district (main score)" in main.columns and "Top-3 (mean)" not in main.columns
    assert "Passes the adoption rule" in main.columns and "Better than the rules in" in main.columns
    assert any("named the right crop first more often in testing on new fields there: the tuned Random Forest in all "
               "four districts" in m.value for m in at.markdown)        # same choice as the map
    why = " ".join(m.value for m in at.markdown)
    assert "Round 1 (23 Nov): the tuned Random Forest, all + satellite inputs scored 0.514 against 0.451" in why
    assert "that crop is right 80% of the time" in why and "for only 80% of the fields" in why
    # Round 2 (protocol 1.3, tuning_v2) found nothing better; round 3 (protocol 1.4, tuning_v3) moved the map
    assert "Round 2: 304 settings" in why and "found nothing better by more than 0.01 (best 0.521)" in why
    assert ("the Random Forest, field + satellite inputs with crop weights scores 0.531, with its first crop right as "
            "often as before (72%), so the map moved to it" in why)
    assert any("tuning_v2/report.md" in c.value and "tuning_v3/report.md" in c.value for c in at.caption)
    gains = at.dataframe[5].value
    assert len(gains) == 9 and {"Protocol settings", "Tuned", "Change"} <= set(gains.columns)
    assert any("tuning lowered 5 of the 9 models" in c.value for c in at.caption)
    effect = at.dataframe[1].value
    assert list(effect.index) == ["Logistic Regression", "Random Forest", "XGBoost"]
    at.radio(key="pills_scores_test").set_value("new_fields").run()
    assert not at.exception
    assert any("within 0.003 of the best model" in c.value for c in at.caption)
    at.selectbox(key="scores_district").set_value("Nyagatare").run()
    crops = at.dataframe[4].value
    assert crops.loc["Maize", "XGBoost F1"] == "0.80"
    at.selectbox(key="scores_other").set_value("XGB[all_sat]").run()
    assert not at.exception and "XGBoost, all + satellite inputs F1" in at.dataframe[4].value.columns
    assert any("Logistic Regression the most on average" in c.value for c in at.caption)


# ------------------------------------------------------------ the second way in: typed details (30 Nov 2026)
def _typed(at, district, season="B", lat=None, lon=None):
    if at.radio(key="pills_crop_mode").value != "Type the details":
        at.radio(key="pills_crop_mode").set_value("Type the details").run()
    at.selectbox(key="typed_district").set_value(district)
    at.selectbox(key="typed_season").set_value(season)
    at.number_input(key="typed_lat").set_value(lat)
    at.number_input(key="typed_lon").set_value(lon)
    at.button[0].click().run()
    assert not at.exception
    return at


def test_typed_coordinates_get_the_map_answer_for_that_point():
    at = _typed(_page(), "Ruhango", lat=-2.196, lon=29.592)
    assert _place(at)[0].startswith("Ruhango (Southern Province)")
    assert _answer(at) == ["Beans or Maize"] and _confidence(at) == ["High"]      # as on the map, same rules
    assert [b.label for b in at.button][1:] == ["Get fertiliser advice for Beans", "Get fertiliser advice for Maize"]
    at = _typed(at, "Musanze", season="A", lat=-1.458, lon=29.556)
    assert _answer(at) == ["No answer for this season"] and _confidence(at) == []
    at = _typed(at, "Musanze", lat=-1.692, lon=29.538)                             # a point in Nyabihu
    assert _place(at)[0].startswith("Nyabihu") and any("not Musanze" in i.value for i in at.info)


def test_typed_district_alone_gets_the_district_level_answer_of_the_rules():
    at = _typed(_page(), "Nyabihu")
    assert _place(at) == ["District-level answer from the expert rules: Nyabihu, Season B (Feb to Jun)"]
    assert _answer(at) == ["Irish potato"]                     # B1 tested at 0.65 in Nyabihu: medium at best
    assert _html(at, r'class="result-badge \w+">(\w+) reliability<') == ["Medium"]
    assert "Get fertiliser advice for Irish potato" in [b.label for b in at.button]
    assert "What the expert rules say" in [e.label for e in at.expander]


def test_typed_district_never_shows_one_crop_with_a_low_reliability():
    """The map's honesty rule: in Nyagatare the rules scored 0.09 when tested, so there is no answer, and the ranked
    crops wait in a closed expander."""
    at = _typed(_page(), "Nyagatare")
    assert _answer(at) == ["No reliable answer for this district and season."]
    assert any("Please ask the local agronomist." in m.value for m in at.markdown)
    assert not [b for b in at.button if b.label.startswith("Get fertiliser advice")]
    rules = [e for e in at.expander if e.label == "What the expert rules say"]
    assert len(rules) == 1 and not rules[0].proto.expanded
    assert any(m.value.startswith("**1. ") and "score" in m.value for m in rules[0].markdown)
    assert _answer(_typed(at, "Musanze", season="A")) == ["No reliable answer for this district and season."]


def test_typed_coordinates_need_both_numbers():
    at = _typed(_page(), "Musanze", lat=-1.458)
    assert [e.value for e in at.error] == ["Give both the latitude and the longitude, or neither."]
