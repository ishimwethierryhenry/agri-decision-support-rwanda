"""Fertiliser recommendation page (client review of 30 Nov 2026: crop and fertiliser recommendations are separate,
because a farmer may want a crop recommendation with no fertiliser, for example when using manure or compost).

Two ways in, as on the Crop recommendation page:
  Use the map       : pick the field as on the crop page. The page shows the district and the soil values the map
                      uses there, and asks which crop will be planted, starting from the crop passed from the crop
                      page or the crop recommended at that point.
  Type the details  : the crop, and if known the district and soil test values.
The card comes from the fertiliser rule engine and its rule file (fert_ui.py): product, rate, timing, source and
the Interim label. If no rule fits, the card says so and gives no rate.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fert_ui  # noqa: E402
import history  # noqa: E402
import map_ui  # noqa: E402
import rec_ui as ui  # noqa: E402
from map_model import CROP_NAMES, MODEL_SEASON  # noqa: E402  (map_ui puts the model's folder on the path)
from ui_theme import hero  # noqa: E402

MODES = ["Use the map", "Type the details"]
CROPS = list(CROP_NAMES)
# Set by the "Get fertiliser advice for <crop>" button of the Crop recommendation page
wanted = st.session_state.get("fert_request") or {}


def crop_choice(default, key: str):
    return st.selectbox("Which crop will you plant?", CROPS, index=CROPS.index(default) if default in CROPS else None,
                        format_func=CROP_NAMES.get, placeholder="Choose a crop", key=key)


def show_advice(crop, soil: dict, district=None, how: str = "typed", point=None) -> None:
    if not crop:
        ui.head("Fertiliser")
        ui.place("Choose the crop you will plant to see its fertiliser.")
        return
    adv = fert_ui.advice(crop, soil)
    fert_ui.show_card(adv)
    history.remember(history.fertiliser_record(adv, how, district, point, soil))
    note = fert_ui.soil_note(crop, soil)
    if note:
        st.caption(note)
    if district:
        st.caption(f"District: {district}. The interim rates are national, the same in every district.")
    fert_ui.show_sources(adv)


hero("Fertiliser recommendation", "How much <em>fertiliser</em> for my crop?",
     "Pick your field on the map or type the details, then the crop you will plant. Each rate comes with its "
     "source. Team 8 prototype, not agronomic advice.")
ui.styles()
st.info(fert_ui.NOTE)
mode = st.radio("How do you want to give the field?", MODES, index=MODES.index(wanted.get("mode", MODES[0])),
                horizontal=True, key="pills_fert_mode", label_visibility="collapsed")
st.write("")
left, right = st.columns([1.3, 1], gap="large")

if mode == MODES[0]:
    rec = map_ui.recommender()
    with left:
        with st.container(key="card_fert_point"):
            p = map_ui.pick_point(rec, "fert", first_step=1)
    with right:
        with st.container(key="card_fert_result"):
            ui.head("Your field")
            res = rec.recommend(p["lat"], p["lon"], MODEL_SEASON)
            if res["status"] == "outside_rwanda":
                ui.place("Outside Rwanda")
                st.warning(res["message"])
                st.stop()
            inp = res.get("inputs") or {}
            province = map_ui.PROVINCES.get(inp.get("province"), inp.get("province"))
            ui.place(f"{res['district']}" + (f" ({province})" if province else "")
                     + f", point {res['point']['lat']}, {res['point']['lon']}")
            if res["status"] != "ok":
                st.caption("Soil values are known only in the four pilot districts, where fields were surveyed. "
                           "The interim rates below are national.")
            else:
                soil = inp["soil_0_20cm"]
                st.write(f"Soil at this point, 0 to 20 cm: **{inp['soil_texture']}**, pH {soil['ph']:.1f}, organic "
                         f"carbon {soil['carbon_organic']:.1f} g/kg, nitrogen {soil['nitrogen']:.2f} g/kg, phosphorus "
                         f"{soil['phosphorous_extractable']:.1f} mg/kg, potassium "
                         f"{soil['potassium_extractable']:.0f} mg/kg.")
                st.caption("Estimates for this place (iSDAsoil), not a soil test, so the rates below do not use them. "
                           "If you have a soil test, choose Type the details.")
            answer = res.get("answer") or {}
            if answer.get("crops"):
                st.caption("Crop recommended at this point: "
                           + " or ".join(CROP_NAMES[c] for c in answer["crops"]) + ".")
            st.write("")
            ui.step(3, "Which crop will you plant?")
            crop = crop_choice(wanted.get("crop") or answer.get("crop"), "fert_crop_map")
        st.write("")
        with st.container(key="card_fert_card"):
            show_advice(crop, {}, res.get("district"), "map",
                        p if st.session_state.get("point_by_user") else None)
else:
    with left:
        with st.container(key="card_fert_typed"):
            ui.step(1, "Your crop")
            crop = crop_choice(wanted.get("crop"), "fert_crop_typed")
            st.write("")
            ui.step(2, "Where (optional)")
            district = st.selectbox("District", map_ui.PILOTS, index=map_ui.PILOTS.index(wanted["district"])
                                    if wanted.get("district") in map_ui.PILOTS else None,
                                    placeholder="Not given", key="fert_district")
            st.write("")
            ui.step(3, "Soil test values (optional)")
            soil = fert_ui.soil_inputs("fert", wanted.get("soil"))
    with right:
        with st.container(key="card_fert_card"):
            show_advice(crop, soil, district)
