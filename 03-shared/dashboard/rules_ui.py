"""The "How the expert rules work" expander of the Crop recommendation page (client review of 30 Nov 2026: show the
rules and how the code uses them).

It reads 01-crop-recommendation/src/models/rules/crop_suitability.yaml when it is drawn, through the same code that
scores the crops (01-crop-recommendation/src/models/expert_baseline.py), and for the current field it reuses that
code's explanation (explain_row) and factor score (score_factor). Nothing here holds a range or a source.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import streamlit as st

MODELS_DIR = Path(__file__).resolve().parents[2] / "01-crop-recommendation" / "src" / "models"
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))
import expert_baseline as b1  # noqa: E402

RULES_FILE = "01-crop-recommendation/src/models/rules/crop_suitability.yaml"
CODE_FILE = "01-crop-recommendation/src/models/expert_baseline.py"
CROP_NAMES = {"beans": "Beans", "irish_potato": "Irish potato", "maize": "Maize", "rice": "Rice"}
SCORE_WORDS = {b1.SCORE_OPTIMAL: "inside the good range", b1.SCORE_TOLERATED: "inside the tolerated range",
               b1.SCORE_OUTSIDE: "outside both ranges"}


def _range(rng: Optional[list], unit: str) -> str:
    if not rng:
        return "none"
    lo, hi = rng
    u = f" {unit}" if unit else ""
    if lo is None:
        return f"up to {hi:g}{u}"
    if hi is None:
        return f"{lo:g}{u} or more"
    return f"{lo:g} to {hi:g}{u}"


def _cell(text: str) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def show(row: Optional[dict] = None, where: str = "") -> None:
    """The rules as they are in the file now, how a crop is scored, and the scores of the current field."""
    rules = b1.load_rules(b1.RULES_PATH)
    with st.expander("How the expert rules work"):
        st.markdown(f"The rules are written as data in `{RULES_FILE}` (version {rules['version']}, status "
                    f"{rules.get('status', 'not given')}). The code that reads and scores them is `{CODE_FILE}`. "
                    "The numbers in square brackets point to the sources in `docs/baseline_research_notes.md`.")
        st.markdown("**How a crop is scored**\n"
                    "- Each factor scores 1 when the field's value is inside the good range, 0.5 when it is inside "
                    "the tolerated range, and 0 when it is outside both. A missing value is skipped.\n"
                    "- The crop score is the mean of its factor scores, and the crops are ranked by score.\n"
                    "- If no crop reaches 0.5, there is no answer.\n"
                    "- On the map, the answer comes from the method that named the right crop first more often in "
                    "testing in that district (How this page works). The rules answer a district typed without "
                    "coordinates.")
        for crop, spec in rules["crops"].items():
            lines = [f"**{CROP_NAMES.get(crop, crop)}**", ""]   # a list, not a table, so a phone needs no sideways scroll
            for f in spec["factors"]:
                name, unit, _ = b1.VARIABLE_LABELS.get(f["variable"], (f["variable"], "", 1))
                src = f"{f['source']['ref']} {f['source']['text']}"
                if f.get("assumption"):
                    src += f" {f['assumption']}"
                lines.append(f"- {name} (`{f['variable']}`): good range {_range(f['optimal'], unit)}; tolerated "
                             f"range {_range(f.get('tolerated'), unit)}. Source: {_cell(src)}")
            if spec.get("note"):
                lines += ["", f"Note: {spec['note']}"]
            st.markdown("\n".join(lines))
        if not row:
            return
        st.markdown(f"**{where or 'This field'}**")
        explained = b1.explain_row(row, rules)
        for crop, spec in rules["crops"].items():
            lines = ["| Factor | Value here | Score |", "| --- | --- | --- |"]
            for f in spec["factors"]:
                name, unit, digits = b1.VARIABLE_LABELS.get(f["variable"], (f["variable"], "", 1))
                x = row.get(f["variable"])
                s = b1.score_factor(x, f)
                value = "not available" if s is None else f"{float(x):.{digits}f} {unit}".strip()
                lines.append(f"| {name} | {value} | "
                             + ("skipped" if s is None else f"{s:g} ({SCORE_WORDS[s]})") + " |")
            score = explained[crop]["score"]
            total = "no factor could be checked" if score is None else f"{score:.2f}"
            st.markdown(f"{CROP_NAMES.get(crop, crop)}: crop score {total}\n\n" + "\n".join(lines))
        ranked = sorted(((v["score"], v["n_evaluated"], c) for c, v in explained.items() if v["score"] is not None),
                        reverse=True)
        if ranked:
            order = ", ".join(f"{CROP_NAMES.get(c, c)} {s:.2f}" for s, _, c in ranked)
            verdict = ("at least one crop reaches 0.5." if ranked[0][0] >= 0.5 else
                       "no crop reaches 0.5, so the rules give no answer.")
            st.markdown(f"Scores, best first: {order}. The best score is {ranked[0][0]:.2f}, so {verdict} Crops "
                        "with the same score are tied: the rules then put first the crop with more factors checked, "
                        "then the crop more common in the surveyed fields.")
