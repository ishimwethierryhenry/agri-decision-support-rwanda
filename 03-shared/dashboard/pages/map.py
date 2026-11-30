"""Map page: click a field in one of the four pilot districts and get the crops for that point.

Flow agreed at the stand-up of 28 Oct 2026: click a point, the page finds the district, reads the soil, elevation,
satellite values, weather and crop shares for that point, and shows one recommended crop with its confidence and its
fertiliser. The trained model is the one the protocol's rule chose for the map: since 25 Nov 2026 the Random Forest of
the third round of tuning, on field + satellite inputs with crop weights (reports/tuning_v3; from 23 to 25 Nov the tuned
Random Forest of reports/tuning_v1); the Evaluation view shows it next to the expert rules. The page opens on season B, the only
season in the training data; today's season is marked and can be picked.
The model runs inside the dashboard (no server needed). Logic: 01-crop-recommendation/src/recommendation/map_model.py
Since 24 Nov 2026 the page uses the shared Agri DSS look (ui_theme.py, rec_ui.py): a hero heading, the steps in one
card and the answer in another, like the Diagnosis page. Since 25 Nov 2026 the answer in each district comes from the
method that named the right crop first more often in testing (the measure the confidence uses), which is the tuned
Random Forest in all four districts. Also since 25 Nov 2026 the confidence is how often answers like this one were
right in testing (reports/map_confidence): one crop, two crops when they fit about equally, or no answer, never one
crop with a low confidence.
Since 26 Nov 2026 a crop profile follows the answer (crop_ui.py): an animated drawing of the crop, its names in
English, Kinyarwanda and Latin, short facts, and the varieties released in Rwanda, those that fit the field's
elevation first, each drawn in its own colours, with numbered sources.
Since 30 Nov 2026 (client review) this is the Crop recommendation page, with two ways in: "Use the map" (the flow
above) or "Type the details" (district, season, and if known the coordinates, elevation and soil test values). Typed
coordinates inside a pilot district get exactly the map's answer for that point. A district alone gets the
district-level answer of the expert rules (POST /v1/recommend, through the sidebar's data source), and never one crop
with a low reliability. Fertiliser is on its own page: a button under the answer opens it for each crop.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

SERVICE_DIR = Path(__file__).resolve().parents[3] / "01-crop-recommendation" / "src" / "recommendation"
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import client  # noqa: E402
import crop_ui  # noqa: E402
import fert_ui  # noqa: E402
import history  # noqa: E402
import map_model as mm  # noqa: E402
import rec_ui as ui  # noqa: E402
import rules_ui  # noqa: E402
from map_ui import PILOTS, PROVINCES, pick_point, recommender  # noqa: E402
from recommend_schemas import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN  # noqa: E402  (client puts apis/ on the path)
from ui_theme import hero, side_card  # noqa: E402

MODES = ["Use the map", "Type the details"]
FERTILISER_NOTES = {"FERTILISER_INTERIM", "NO_GUIDELINE_RULE_FOUND"}     # notes for the Fertiliser page, not here
DIRECTION_LABEL = {"supports": "Supports", "against": "Against", "neutral": "Note"}
REASON_CODE_TEXT = {
    "ML_NOT_ADOPTED": "rules only, no trained model adopted yet",
    "SEASON_NOT_EVALUATED": "the rules were tested on season B only",
    "CROP_RULES_WEAK": "the rules for this crop are weak",
    "DISTRICT_NOT_IN_TRAINING": "outside the four pilot districts",
    "RULES_WEAK_IN_DISTRICT": "the rules scored low in this district when tested",
}
SITE_LABEL = {"elevation_m": ("Elevation", "m"), "precip_mm": ("Season rainfall", "mm"),
              "tmean_point_c": ("Mean temperature", "C"), "tmin_point_c": ("Minimum temperature", "C")}


def crop(c: str) -> str:
    return mm.CROP_NAMES.get(c, c)


def code_text(code: str) -> str:
    if code.startswith("INPUT_MISSING_"):
        return "missing " + code.removeprefix("INPUT_MISSING_").lower().replace("_", " ")
    return REASON_CODE_TEXT.get(code, code)


def fertiliser_buttons(crops: list, key: str, mode: str, district=None, soil=None) -> None:
    """One button per crop of the answer. It opens the Fertiliser page with that crop chosen, in the same way in
    (the map's point is shared; typed details carry the district and soil test values)."""
    for c in crops:
        if st.button(f"Get fertiliser advice for {crop(c)}", key=f"{key}_fert_{c}"):
            st.session_state["fert_request"] = {"crop": c, "mode": mode, "district": district, "soil": soil or {}}
            st.switch_page("pages/fertiliser.py")


def tested_note(item: dict) -> str:
    """How the method did for this crop in this district, on new fields (the situation of the map)."""
    x = (item.get("tested_here") or {}).get("new_fields")
    if not x:
        return ""
    if not x["scored"]:
        return f", not tested here (only {x['fields']} field{'' if x['fields'] == 1 else 's'})"
    return f", tested F1 here {x['f1']:.2f}"


def ranking(title: str, rows: list, value_key: str, tested: dict, district: str):
    st.markdown(f"**{title}**")
    for r in rows:
        label = crop(r["crop"]) + (" (weak rule: no water-access data)" if r.get("weak") else "")
        st.progress(min(max(float(r[value_key]), 0.0), 1.0), text=f"{label}: {r[value_key]:.2f}{tested_note(r)}")
    if tested.get("new_fields") is not None:
        st.caption(f"Tested score in {district}: {tested['new_fields']:.2f} on new fields, "
                   f"{tested.get('new_district', float('nan')):.2f} when {district} was left out of training.")


def crop_table(rec: mm.MapRecommender, district: str, test: str) -> pd.DataFrame:
    """Precision, recall and F1 of each crop in one district, for the trained model and for the rules."""
    rows = []
    for c in mm.CROP_NAMES:
        found = {name: rec.crop_tested.get(district, {}).get(method, {}).get(c, {}).get(test)
                 for name, method in ((mm.MODEL_LABEL, "model"), ("Rules", "rules"))}
        if not found[mm.MODEL_LABEL]:
            continue
        row = {"Crop": crop(c), "Fields": found[mm.MODEL_LABEL]["fields"]}
        # F1 first, so the main numbers are visible without scrolling in the narrow column
        for key, label in (("f1", "F1"), ("precision", "precision"), ("recall", "recall")):
            for name, x in found.items():
                row[f"{name} {label}"] = float(x[key]) if x and x["scored"] else float("nan")
        rows.append(row)
    return pd.DataFrame(rows).set_index("Crop")


def tested_table(rec: mm.MapRecommender) -> pd.DataFrame:
    rows = []
    for d in PILOTS:
        t = rec.tested.get(d, {})
        rows.append({"District": d,
                     f"{mm.MODEL_LABEL}, new fields": t.get("model", {}).get("new_fields"),
                     "Rules, new fields": t.get("rules", {}).get("new_fields"),
                     f"{mm.MODEL_LABEL}, district left out": t.get("model", {}).get("new_district"),
                     "Rules, district left out": t.get("rules", {}).get("new_district")})
    return pd.DataFrame(rows).set_index("District")


def show_point_result(res: dict, key: str, mode: str, district=None, soil=None) -> None:
    """The map's answer for one point, in the result card: the place, one crop, two crops or no answer, the reasons,
    a fertiliser button per crop, the inputs and the notes. Both ways in use it, so a typed point gets the map's
    answer."""
    ui.head("Recommended crop")
    if res["status"] != "ok":
        ui.place(res.get("district") or "Outside Rwanda")
        st.warning(res["message"])
        for w in res["warnings"]:
            st.caption(w)
        return
    inp = res["inputs"]
    ui.place(f"{res['district']} ({PROVINCES.get(inp['province'], inp['province'])}), point "
             f"{res['point']['lat']}, {res['point']['lon']}")
    ans = res["answer"]
    blk_km = inp["block"]["distance_km"]
    far = (f" The nearest surveyed field is {blk_km:.1f} km away, so the soil, elevation and satellite "
           "values come from there." if blk_km > mm.NEAR_KM else "")
    if ans["kind"] == "none":
        title = ("No answer for this season" if res["season"]["asked"] != res["season"]["used"]
                 else "No reliable answer here")
        ui.no_answer(title, ans["message"] + " Please ask the local agronomist.")
    elif ans["kind"] == "two_crops":
        first, second = (crop(c) for c in ans["crops"])
        ui.answer(f"{first} or {second}", ans["confidence"], ans["hit_rate"],
                  f"Both fit this field about equally. In testing, the crop planted was one of these two "
                  f"about {round(ans['hit_rate'] * 10)} times out of 10. Pick between them by the seed you "
                  "have and where you can sell." + far)
    else:
        ui.answer(crop(ans["crop"]), ans["confidence"], ans["hit_rate"],
                  f"In testing, answers like this one were right about {round(ans['hit_rate'] * 10)} times "
                  "out of 10." + far)
    title = {"none": "Why there is no answer", "two_crops": "Why these crops and this confidence"}.get(
        ans["kind"], "Why this crop and this confidence")
    with st.expander(title):
        for line in ans["why"]:
            st.write(f"- {line}")
        if ans["others"]:
            st.write("Next in order: " + ", ".join(crop(c) for c in ans["others"]) + ".")
    if ans["crops"]:
        st.write("")
        fertiliser_buttons(ans["crops"], key, mode, district, soil)
    with st.expander("Inputs for this point"):
        blk = inp["block"]
        where = ("the same 2 km block" if blk["distance_km"] == 0
                 else f"the nearest 2 km block, {blk['distance_km']:.1f} km away")
        st.write(f"Soil, elevation and satellite values come from {blk['n_fields']} CIAT field(s) in "
                 f"{where}.")
        est = inp["soil_0_20cm"]
        st.write(f"Soil, 0 to 20 cm (iSDAsoil): **{inp['soil_texture']}**, pH {est['ph']:.1f}, organic "
                 f"carbon {est['carbon_organic']:.1f} g/kg, nitrogen {est['nitrogen']:.2f} g/kg, "
                 f"phosphorus {est['phosphorous_extractable']:.1f} mg/kg, potassium "
                 f"{est['potassium_extractable']:.0f} mg/kg, CEC {est['cation_exchange_capacity']:.1f} "
                 f"cmol/kg (sand {est['sand']:.0f}%, silt {est['silt']:.0f}%, clay {est['clay']:.0f}%).")
        clim = inp["climate_season_b_2025"]
        st.write(f"Elevation {inp['elevation_m']:.0f} m. Season B 2025 weather for the district (NASA "
                 f"POWER): rainfall {clim['rainfall_mm']:.0f} mm, mean temperature at this height "
                 f"{clim['mean_temp_at_field_c']:.1f} C.")
        sat = inp.get("satellite_at_field") or {}
        if sat:
            st.write(f"Satellite at the field: SRTM elevation {sat['srtm_elevation_m']:.0f} m, CHIRPS "
                     f"rainfall from February to June 2025 {sat['chirps_precip_mm']:.0f} mm, Sentinel-2 "
                     f"vegetation index of 2024 {sat['ndvi_annual']:.2f}, shortwave ratio of 2024 "
                     f"{sat['swir_ratio']:.2f}.")
        shares = ", ".join(f"{k} {v:.0%}" for k, v in inp["nisr_crop_shares"].items())
        st.write(f"District crop shares (NISR, area of the four crops): {shares}.")
    notes = [w for w, c in zip(res["warnings"], res["warning_codes"]) if c not in FERTILISER_NOTES]
    if notes:
        with st.expander("Notes"):
            for w in notes:
                st.write(f"- {w}")


def show_district_result(res: dict, district: str, soil: dict, data_mode: str) -> tuple:
    """The district-level answer of the expert rules (POST /v1/recommend), with the map's honesty rule: a crop (or the
    crops the rules rate the same) only with a medium reliability, otherwise no answer and the rules folded away.
    Returns the crops shown (None for no answer) and their reliability, for the History."""
    ui.head("Recommended crop")
    if data_mode == "mock":
        st.warning("Mock mode: the answers below are placeholders from the stub, not real recommendations.")
    where = res["location"].get("district") or district
    ui.place(f"District-level answer from the expert rules: {where}, {mm.SEASON_NAMES[res['season']]}")
    recs = res["crop_recommendations"]
    top = [r for r in recs if abs(r["score"] - recs[0]["score"]) < 1e-9] if recs else []
    if res["abstain"] or not top or any(r["reliability"]["level"] == "low" for r in top):
        why = ["no crop fits these conditions well enough"] if res["abstain"] or not top else []
        why += list(dict.fromkeys(code_text(c) for r in top for c in r["reliability"]["reason_codes"]
                                  if c != "ML_NOT_ADOPTED"))
        ui.no_answer("No reliable answer for this district and season.",
                     "Please ask the local agronomist." + (f" Why: {'; '.join(why)}." if why else ""))
        shown = None
    else:
        shown = [r["crop"] for r in top]
        same = "The expert rules rate these crops the same, so both are given. " if len(top) > 1 else ""
        reasons = "; ".join(code_text(c) for c in top[0]["reliability"]["reason_codes"])
        ui.answer(" or ".join(crop(r["crop"]) for r in top), top[0]["reliability"]["level"], None,
                  f"{same}Why this reliability: {reasons}.", kind="reliability")
        st.write("")
        fertiliser_buttons([r["crop"] for r in top], "typed", MODES[1], where, soil)
    with st.expander("What the expert rules say"):
        if not recs:
            st.write("The rules could not rate any crop for these details.")
        for r in recs:
            st.markdown(f"**{r['rank']}. {crop(r['crop'])}**: score {r['score']:.2f} out of 1, "
                        f"{r['reliability']['level']} reliability")
            for reason in r["reasons"]:
                st.write(f"- **{DIRECTION_LABEL[reason['direction']]}**: {reason['text']}")
    with st.expander("Inputs used and notes"):
        used = res.get("inputs_used", {})
        for k, v in used.get("site", {}).items():
            name, unit = SITE_LABEL.get(k, (k, ""))
            st.write(f"- {name}: {v['value']:g} {unit} (source: {v['source'].replace('_', ' ')})")
        for k, v in used.get("soil", {}).get("values", {}).items():
            st.write(f"- {k.replace('_', ' ')}: {v['value']} (source: {v['source']})")
        for w in res.get("warnings", []):
            (st.warning if w["code"] == "STUB_RESPONSE" else st.caption)(w["message"])
    st.caption(res["disclaimer"])
    st.caption(f"Request {res['request_id']}, contract {res['api_version']}, rules {res['rules_version']}.")
    return shown, (top[0]["reliability"]["level"] if shown else None)


def typed_answer(rec, district, season, lat, lon, elevation, soil, data_mode) -> dict:
    """Coordinates inside a pilot district: the map's answer for that point (MapRecommender, same confidence rules).
    A district alone: POST /v1/recommend on the expert rules, through the sidebar's data source."""
    out = {"district": district, "season": season, "soil": soil, "data_mode": data_mode}
    if (lat is None) != (lon is None):
        return {**out, "error": "Give both the latitude and the longitude, or neither."}
    if lat is not None:
        res = rec.recommend(lat, lon, season, elevation_m=elevation)
        row = rec.feature_row(lat, lon, res["district"], elevation)[0] if res["status"] == "ok" else None
        return {**out, "kind": "point", "res": res, "row": row}
    payload = client.build_payload(district, season, 4, ["crops"], None, soil, elevation_m=elevation)
    try:
        res = client.recommend(payload, data_mode, st.session_state.get("base_url", client.DEFAULT_BASE_URL))
    except client.ApiError as exc:
        return {**out, "error": f"{exc} (code {exc.code})", "details": exc.details}
    return {**out, "kind": "district", "res": res}


def typed_details(rec) -> None:
    """The second way in: a form with the district, the season and what is known about the field."""
    seasons = list(mm.SEASON_NAMES)
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        with st.container(key="card_typed"):
            with st.form("typed", border=False):
                ui.step(1, "Where and when")
                c1, c2 = st.columns(2)
                district = c1.selectbox("District", PILOTS, key="typed_district")
                season = c2.selectbox("Season", seasons, index=seasons.index(mm.MODEL_SEASON),
                                      format_func=mm.SEASON_NAMES.get, key="typed_season")
                st.write("")
                ui.step(2, "What you know about the field (optional)")
                c3, c4 = st.columns(2)
                lat = c3.number_input("Latitude", LAT_MIN, LAT_MAX, value=None, step=0.01, format="%.5f",
                                      placeholder="For example -1.458", key="typed_lat")
                lon = c4.number_input("Longitude", LON_MIN, LON_MAX, value=None, step=0.01, format="%.5f",
                                      placeholder="For example 29.556", key="typed_lon")
                elevation = st.number_input("Field elevation in metres", 900.0, 4600.0, value=None, step=10.0,
                                            placeholder="For example 1850", key="typed_elevation",
                                            help="From a phone GPS, for example. Left empty, the answer uses the "
                                                 "surveyed fields nearby, or the district median.")
                with st.expander("Soil test values"):
                    soil = fert_ui.soil_inputs("typed")
                submitted = st.form_submit_button("Get crop recommendation", type="primary", width="stretch")
            st.caption("With coordinates inside a pilot district you get the map's answer for that point. With the "
                       "district alone you get a district-level answer from the expert rules.")
    if submitted:
        st.session_state["typed_answer"] = typed_answer(rec, district, season, lat, lon, elevation, soil,
                                                        st.session_state.get("mode", "baseline"))
    out = st.session_state.get("typed_answer") or {}
    with right:
        with st.container(key="card_typed_result"):
            if not out:
                ui.head("Recommended crop")
                ui.place("Fill in the details, then press Get crop recommendation.")
            elif out.get("error"):
                ui.head("Recommended crop")
                st.error(out["error"])
                for d in out.get("details", []):
                    st.write(f"- {d.get('field') or 'request'}: {d.get('issue')}")
            elif out["kind"] == "point":
                res = out["res"]
                show_point_result(res, "typed", MODES[1], res.get("district"), out["soil"])
                history.remember(history.point_record(res, "typed point", True))
                if res["status"] == "ok" and res["district"] != out["district"]:
                    st.info(f"These coordinates are in {res['district']}, not {out['district']}, so the answer is "
                            f"for {res['district']}.")
                if out["soil"]:
                    st.caption("Soil test values do not change the crop answer. The Fertiliser page uses them.")
            else:
                shown, level = show_district_result(out["res"], out["district"], out["soil"], out["data_mode"])
                if out["data_mode"] != "mock":           # placeholders of the stub are not real answers
                    history.remember(history.district_record(out["res"], shown, level, out["district"],
                                                             out["season"], out["soil"]))
    if out.get("kind") == "point" and out["res"]["status"] == "ok" and out["res"]["answer"]["kind"] != "none":
        st.write("")
        with st.container(key="card_crops"):
            crop_ui.show(out["res"]["answer"]["crops"], out["res"]["inputs"].get("elevation_m"))
    st.write("")
    if out.get("kind") == "point" and out.get("row"):
        rules_ui.show(out["row"], f"This field: {out['res']['district']}, point {out['res']['point']['lat']}, "
                                  f"{out['res']['point']['lon']}, with the season B inputs the rules were tested on")
    elif out.get("kind") == "district" and out["res"].get("inputs_used", {}).get("site"):
        site = {k: v["value"] for k, v in out["res"]["inputs_used"]["site"].items()}
        rules_ui.show(site, f"This district: {out['res']['location'].get('district') or out['district']}, "
                            "with the district-level inputs above")
    else:
        rules_ui.show()


hero("Crop recommendation", "Which <em>crop</em> fits this field?",
     "Pick your field on the map, or type its details. You get one crop and how sure we are. Team 8 prototype, "
     "not agronomic advice.")
ui.styles()
mode = st.radio("How do you want to give the field?", MODES, horizontal=True, key="pills_crop_mode",
                label_visibility="collapsed")
st.write("")

rec = recommender()
if mode == MODES[1]:
    typed_details(rec)
    st.stop()

with side_card("page", "On this page", team=True):
    evaluation = st.toggle("Evaluation view", key="eval_view",
                           help="Both methods at this point, with their tested scores.")
answered_by = {d: rec.method_for(d) for d in PILOTS}

with st.expander("How this page works"):
    st.markdown(
        "1. **District**: the district outline the point falls in (geoBoundaries, Open Data Rwanda, CC BY 4.0). "
        "Only the four pilot districts have CIAT data.\n"
        "2. **Field inputs**: soil (iSDAsoil, 0 to 20 cm), elevation and four satellite values (SRTM elevation, "
        "CHIRPS rainfall of the season, and two Sentinel-2 indices of 2024) from the CIAT fields in the same 2 km "
        "block, or from the nearest block in the district. The page says how far that block is.\n"
        "3. **District inputs**: season B 2025 weather (NASA POWER) and NISR crop shares, the values the model "
        "learned from.\n"
        f"4. **One answer**: two methods were tested, the {mm.MODEL_TITLE} (trained on all 1,904 CIAT fields, "
        "with the settings and crop weights the third round of tuning, on 25 November, chose without ever looking at "
        "the test fields) and the "
        "expert rules (B1). In each district, the answer comes from the one that named the right crop first more "
        "often in testing on new fields there: "
        + (f"{mm.MODEL_LABEL} in all four districts" if all(answered_by[d] == "model" for d in PILOTS) else
           ", ".join(f"{mm.MODEL_LABEL if answered_by[d] == 'model' else 'the rules'} in {d}" for d in PILOTS))
        + ".\n"
        "5. **Confidence**: how often answers like this one were right in testing: same district, same kind of "
        "answer, and field data from about as far away (01-crop-recommendation/reports/map_confidence). High from "
        "75%, medium from 50%. When the first two crops are close, the page gives both, with how often the crop "
        "planted was one of the two. When even that was right for less than half of such fields, when the nearest "
        "surveyed field is more than 20 km away, or for a season that was never tested, the page gives no answer "
        "instead of a low one. Only season B has labelled data, so the page opens on season B.\n"
        "6. **Fertiliser**: on its own page, since a farmer may plant with manure or compost only. Under the "
        "answer, **Get fertiliser advice** opens it for each crop.\n\n"
        "Turn on **Evaluation view** in the sidebar to see both methods and their tested scores.")
st.write("")

today = mm.current_season()
seasons = list(mm.SEASON_NAMES)
left, right = st.columns([1.3, 1], gap="large")
with left:
    with st.container(key="card_point"):
        ui.step(1, "Pick the season")
        # Opens on season B, the season the model and the rules were trained and tested on (CIAT, season B 2025)
        season = st.radio("Season", seasons, index=seasons.index(mm.MODEL_SEASON), horizontal=True,
                          key="pills_season", label_visibility="collapsed",
                          format_func=lambda s: mm.SEASON_NAMES[s] + (", tested" if s == mm.MODEL_SEASON else "")
                          + (", today" if s == today else ""))
        st.write("")
        pick_point(rec, "crop", first_step=2)

with right:
    with st.container(key="card_result"):
        p = st.session_state["point"]
        res = rec.recommend(p["lat"], p["lon"], season)
        show_point_result(res, "map", MODES[0])
        history.remember(history.point_record(res, "map", st.session_state.get("point_by_user", False)))

if res["status"] == "ok" and res["answer"]["kind"] != "none":
    st.write("")
    with st.container(key="card_crops"):
        crop_ui.show(res["answer"]["crops"], res["inputs"].get("elevation_m"))

st.write("")
if res["status"] == "ok":
    rules_ui.show(rec.feature_row(p["lat"], p["lon"], res["district"])[0],
                  f"This field: {res['district']}, point {res['point']['lat']}, {res['point']['lon']}, with the "
                  "season B inputs the rules were tested on")
else:
    rules_ui.show()

if evaluation and res["status"] == "ok":
    st.write("")
    with st.container(key="card_eval"):
        ui.head("Evaluation view: both methods at this point")
        st.caption("For the team. Users only see the answer above.")
        st.markdown("**Tested scores (macro-F1, 0 to 1, protocol 1.4)**")
        st.dataframe(tested_table(rec).style.format("{:.2f}", na_rep=""))
        st.caption("New fields: fields from 2 km blocks the model never saw, in a district it knows. District "
                   "left out: the model never saw the district at all. The API default stays the rules, because "
                   "no model passed the adoption rule when a district was left out.")
        top_model, top_rules = res["model"]["ranking"][0], res["rules"]["ranking"][0]
        b1, b2 = st.columns(2)
        b1.caption(f"{mm.MODEL_LABEL} suggests")
        b1.markdown(f"### {crop(top_model['crop'])}")
        b1.caption(f"Model score {top_model['probability']:.2f} out of 1")
        b2.caption("Expert rules suggest")
        b2.markdown(f"### {crop(top_rules['crop'])}")
        b2.caption(f"Rule score {top_rules['score']:.2f} out of 1")
        better = res["better_in_testing"]
        mt, rt = res["model"]["tested"].get("new_fields"), res["rules"]["tested"].get("new_fields")
        hits = rec.hit_rates.get(res["district"], {})
        first = ("" if hits.get("model") is None or hits.get("rules") is None else
                 f" First crop right: {hits['model']:.0%} for the {mm.MODEL_LABEL} and {hits['rules']:.0%} for the "
                 "rules. The one answer for users goes to the method that names the right crop first more often.")
        if better == "model":
            st.success(f"On new fields in {res['district']}, the {mm.MODEL_LABEL} did better than the rules in "
                       f"testing (main score {mt:.2f} against {rt:.2f})." + first)
        elif better == "rules":
            st.warning(f"On new fields in {res['district']}, the rules did better than the {mm.MODEL_LABEL} in "
                       f"testing (main score {rt:.2f} against {mt:.2f})." + first + " Read both rankings.")
        elif better == "same":
            st.info(f"On new fields in {res['district']}, the {mm.MODEL_LABEL} and the rules had about the same "
                    "main score in testing." + first)
        c1, c2 = st.columns(2)
        with c1:
            ranking(mm.MODEL_TITLE, res["model"]["ranking"], "probability", res["model"]["tested"],
                    res["district"])
        with c2:
            ranking("Expert rules (B1)", res["rules"]["ranking"], "score", res["rules"]["tested"], res["district"])
        with st.expander(f"How each method did in {res['district']}, crop by crop"):
            test = st.radio("Test", ["new_fields", "new_district"], horizontal=True, key="crop_test",
                            format_func={"new_fields": "New fields in this district",
                                         "new_district": f"{res['district']} left out of training"}.get)
            table = crop_table(rec, res["district"], test)
            if len(table):
                shown = table.copy()
                for c in shown.columns:
                    if c != "Fields":   # text, so a crop with too few fields reads "not scored" instead of None
                        shown[c] = [("not scored" if pd.isna(v) else f"{v:.2f}") for v in table[c]]
                st.dataframe(shown)
            st.caption("Precision: when the method says this crop, how often it is right. Recall: of the fields "
                       "with this crop, how many the method found. F1 combines the two, from 0 to 1. Crops with "
                       "fewer than 5 fields in the district are not scored. From the third round of tuning (tuning_v3). "
                       "Every model's scores: pages/scores.py, kept for the team outside the top bar.")
        with st.expander("Why the rules say this"):
            for r in res["rules"]["ranking"]:
                st.markdown(f"**{crop(r['crop'])}** ({r['score']:.2f})")
                for reason in r["reasons"]:
                    st.write(f"- {reason['text']}")
