"""Dashboard (D6). Run from this folder:  python -m streamlit run app.py

Pages (since the client review of 30 Nov 2026, crop and fertiliser are separate, each with two ways in: use the map
or type the details):
  Crop recommendation        : pages/map.py, the default page. One recommended crop with its confidence, from the
                               map or from typed details. The sidebar's Evaluation view shows the trained model and
                               the rules side by side.
  Fertiliser recommendation  : pages/fertiliser.py. The fertiliser for the crop you will plant, from the rule file.
  Pest and disease detection : pages/diagnosis.py. One leaf photo, sent to POST /v1/detect on the crop health
                               detection service (port 8002).
The data source in the sidebar is for the Crop recommendation page when a district is typed without coordinates
(POST /v1/recommend). Baseline mode (default) runs the real service on the B1 expert rules inside the app, so no
server is needed. Mock mode shows clearly marked placeholder data from the stub. Live mode calls a running service.
The map and the fertiliser rules always run inside the app.
pages/scores.py (how well every model did in the official evaluation) stays in the repository for the team, but
it is not in the navigation since the client review of 30 Nov 2026.
"""
import streamlit as st

import ui_theme

# The sidebar (data source, Evaluation view, detection service URL) starts closed; the >> button opens it
st.set_page_config(page_title="Smallholder decision support", layout="wide", initial_sidebar_state="collapsed")

with st.sidebar:
    st.title("Decision support")
    st.caption("Team 8 prototype. Not agronomic advice.")
    modes = {"baseline": "Baseline rules (B1, built in)", "mock": "Mock (placeholder stub)", "live": "Live service"}
    st.session_state.setdefault("mode", "baseline")
    st.session_state["mode"] = st.radio(
        "Data source", list(modes), index=list(modes).index(st.session_state["mode"]), format_func=modes.get,
    )
    st.session_state.setdefault("base_url", "http://127.0.0.1:8001")
    if st.session_state["mode"] == "live":
        st.session_state["base_url"] = st.text_input("Service URL", st.session_state["base_url"])
    st.caption("The data source is for a crop recommendation from a typed district without coordinates. The map "
               "and the fertiliser rules always run inside the app.")

pages = {  # short label of the top bar button: page
    "Crop recommendation": st.Page("pages/map.py", title="Crop recommendation", default=True),
    "Fertiliser recommendation": st.Page("pages/fertiliser.py", title="Fertiliser recommendation"),
    "Pest and disease detection": st.Page("pages/diagnosis.py", title="Pest and disease detection"),
}
# The top bar (ui_theme.py) replaces the sidebar page list; the sidebar keeps the settings above
current = st.navigation(list(pages.values()), position="hidden")
ui_theme.apply(pages, current)
current.run()
