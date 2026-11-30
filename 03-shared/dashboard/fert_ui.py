"""The fertiliser card, the soil test form and the note on interim rates (Fertiliser recommendation page).

Products, rates, timing and sources come only from 01-crop-recommendation/src/recommendation/rules/
fertiliser_rules.yaml, read when the card is drawn, through the rule engine (fertiliser_engine.py), the same as the
API. Nothing here holds a rate. If no rule fits, the card says so and shows no rate.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import streamlit as st

SERVICE_DIR = Path(__file__).resolve().parents[2] / "01-crop-recommendation" / "src" / "recommendation"
APIS_DIR = Path(__file__).resolve().parents[1] / "apis"
for _p in (SERVICE_DIR, APIS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import fertiliser_engine as fert  # noqa: E402
import rec_ui as ui  # noqa: E402
from map_model import CROP_NAMES  # noqa: E402
from recommend_schemas import USDA_TEXTURES  # noqa: E402

RULES_PATH = SERVICE_DIR / "rules" / "fertiliser_rules.yaml"
NOTE = ("These are interim national rates from published sources until the RAB guideline is available. "
        "Organic manure and compost are not covered yet.")


def rules() -> fert.RuleSet:
    """The rule file, read each time (it is small), so the page always shows what the file says now."""
    return fert.load_rules(RULES_PATH)


def advice(crop: str, soil: Optional[dict] = None) -> dict:
    """The rule engine's answer for one crop: status ok with items, or no_matching_rule with none."""
    return fert.recommend(rules(), crop, soil or {})


def soil_inputs(key: str, given: Optional[dict] = None) -> dict:
    """Optional soil test values, with the names, units and ranges of the API. Returns only the values given."""
    given = given or {}
    s1, s2 = st.columns(2)
    values = {
        "ph_water": s1.number_input("pH in water", 3.0, 10.0, value=given.get("ph_water"), step=0.1,
                                    key=f"{key}_ph"),
        "organic_carbon_pct": s2.number_input("Organic carbon (%)", 0.0, 20.0, value=given.get("organic_carbon_pct"),
                                              step=0.1, key=f"{key}_oc"),
        "total_nitrogen_pct": s1.number_input("Total nitrogen (%)", 0.0, 5.0, value=given.get("total_nitrogen_pct"),
                                              step=0.01, key=f"{key}_tn"),
        "phosphorus_mgkg": s2.number_input("Phosphorus (mg/kg)", 0.0, 200.0, value=given.get("phosphorus_mgkg"),
                                           step=1.0, key=f"{key}_p"),
        "potassium_cmolkg": s1.number_input("Potassium (cmol/kg)", 0.0, 10.0, value=given.get("potassium_cmolkg"),
                                            step=0.1, key=f"{key}_k"),
    }
    textures = [""] + list(USDA_TEXTURES)
    values["texture"] = s2.selectbox("Texture", textures, index=textures.index(given.get("texture") or ""),
                                     format_func=lambda t: t.replace("_", " ") if t else "Not known", key=f"{key}_tex")
    return {k: v for k, v in values.items() if v not in (None, "")}


def show_card(adv: dict) -> None:
    """The fertiliser for one crop: each product with its rate and timing, the Interim label, then each source once."""
    name = CROP_NAMES.get(adv["crop"], adv["crop"])
    ui.head(f"Fertiliser for {name}")
    if adv["status"] == "no_matching_rule":
        st.write(f"No fertiliser rule fits {name}, so no rate is given.")
        return
    interim = False
    for item in adv["items"]:
        text = item.get("explanation") or ""
        if text.startswith(fert.INTERIM_NOTE):
            interim, text = True, text[len(fert.INTERIM_NOTE):].strip()
        rate = f"{item['rate']:g} {item['rate_unit']}" if item.get("rate") is not None else "rate not given"
        when = f", {item['timing'][0].lower()}{item['timing'][1:]}" if item.get("timing") else ""
        st.write(f"- **{item.get('product') or item['input_type'].replace('_', ' ')}**: {rate}{when}")
        if text:
            st.caption(text)
    if interim:
        st.warning("Interim rates: national blanket rates from published sources, not yet confirmed by RAB, and the "
                   "same for every field. Check with the local agronomist before applying.")
    seen = []
    for item in adv["items"]:
        src = item.get("source", {})
        if src.get("document") and src["document"] not in seen:
            seen.append(src["document"])
            where = f", p. {src['page']}" if src.get("page") else ""
            link = f" ([link]({src['url']}))" if src.get("url") else ""
            st.caption(f"Source: {src['document']}{where}{link}")


def soil_note(crop: str, soil: dict) -> Optional[str]:
    """What the soil test values did, read from the rule file: whether any rule of this crop depends on soil."""
    if not soil:
        return None
    if any(r.when for r in rules().rules if r.crop == crop):
        return "Your soil test values were checked against the rules for this crop."
    return ("Your soil test values were recorded, but no rule for this crop depends on soil yet, so the rate is the "
            "national one.")
