"""History page (client review of 30 Nov 2026: the app "works and forgets"). A small, honest prototype of saved
records: a farmer sees their own records, an agronomist sees all of them with simple counts.

The records are kept by history.py in 03-shared/dashboard/.history/history.sqlite, on this computer only. The name
and role come from the sidebar; they are demo roles, not a login.
"""
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import history  # noqa: E402
import rec_ui as ui  # noqa: E402
from ui_theme import hero  # noqa: E402

KIND_NAMES = {"crop": "Crop", "fertiliser": "Fertiliser", "diagnosis": "Diagnosis"}
LABELS = {"time": "Time (UTC)", "user_name": "Name", "role": "Role", "kind": "Kind", "district": "District",
          "season": "Season", "lat": "Latitude", "lon": "Longitude", "inputs": "Asked", "result": "Answer",
          "confidence": "Confidence", "model_version": "Model or rules"}


def table(rows: list, with_names: bool) -> pd.DataFrame:
    shown = [c for c in LABELS if with_names or c not in ("user_name", "role")]
    df = pd.DataFrame(rows, columns=list(history.COLUMNS))[shown]
    df["kind"] = df["kind"].map(KIND_NAMES)
    df["time"] = df["time"].str.replace("T", " ").str.slice(0, 16)
    df = df.astype(object).where(df.notna(), "")          # empty cells instead of a faded "None"
    return df.rename(columns=LABELS)


def count_lines(counter: Counter) -> str:
    return "\n".join(f"- {k}: {v}" for k, v in counter.most_common()) or "- none yet"


hero("History", "What did the app <em>answer</em>?",
     "Every crop answer, fertiliser answer and diagnosis result shown to a named user is saved here. A farmer sees "
     "their own records; an agronomist sees all of them, with simple counts.")
ui.styles()
name = (st.session_state.get("user_name") or "").strip()
role = st.session_state.get("user_role") or history.ROLES[0]
st.info("Demo roles for this prototype. A real deployment would use the platform's own login. Records stay on this "
        "computer, and a place is kept only for a point you clicked or typed, rounded to about 1 km.")
st.write("")

if role == "Agronomist":
    rows = history.records()
    with st.container(key="card_counts"):
        ui.head(f"All records: {len(rows)}")
        n = history.counts(rows)
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown("**By kind**\n" + count_lines(Counter({KIND_NAMES[k]: v for k, v in n["kind"].items()})))
        c2.markdown("**By district**\n" + count_lines(n["district"]))
        c3.markdown("**By crop**\n" + count_lines(n["crop"]))
        week = n["disease_this_week"]
        c4.markdown("**Diagnosed diseases and pests**\n" + ("\n".join(
            f"- {d}: {week.get(d, 0)} detection{'' if week.get(d, 0) == 1 else 's'} this week ({v} in all)"
            for d, v in n["disease"].most_common()) or "- none yet"))
    st.write("")
    with st.container(key="card_records"):
        ui.head("Records, newest first")
        if rows:
            st.dataframe(table(rows, with_names=True), hide_index=True)
        else:
            ui.place("No records yet. Answers are saved once a name is typed in the sidebar.")
else:
    with st.container(key="card_records"):
        if not name:
            ui.head("Your records")
            ui.place("Type your name in the sidebar (the >> button at the top left) and press Save my name to save "
                     "and see your records.")
        else:
            rows = history.records(user=name)
            ui.head(f"Your records, {name}: {len(rows)}")
            if rows:
                st.dataframe(table(rows, with_names=False), hide_index=True)
            else:
                ui.place("No records yet. Your crop answers, fertiliser answers and diagnosis results will appear "
                         "here.")
