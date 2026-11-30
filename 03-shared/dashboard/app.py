"""Dashboard (D6). Run from this folder:  python -m streamlit run app.py

Pages (since the client review of 30 Nov 2026, crop and fertiliser are separate, each with two ways in: use the map
or type the details):
  Home                       : pages/home.py, the default page. What the dashboard does, with links to the crop
                               and diagnosis pages. Every page below is also in the top bar.
  Crop recommendation        : pages/map.py. One recommended crop with its confidence, from the
                               map or from typed details. The sidebar's Evaluation view shows the trained model and
                               the rules side by side.
  Fertiliser recommendation  : pages/fertiliser.py. The fertiliser for the crop you will plant, from the rule file.
  Pest and disease detection : pages/diagnosis.py. One leaf photo, sent to POST /v1/detect on the crop health
                               detection service (port 8002).
  History                    : pages/history.py. The saved answers (history.py, SQLite in .history/): a farmer
                               sees their own, an agronomist sees all with simple counts. Name and role are typed in
                               the sidebar; they are demo roles, not a login.
The data source in the sidebar is for the Crop recommendation page when a district is typed without coordinates
(POST /v1/recommend). Baseline mode (default) runs the real service on the B1 expert rules inside the app, so no
server is needed. Mock mode shows clearly marked placeholder data from the stub. Live mode calls a running service.
The map and the fertiliser rules always run inside the app.
pages/scores.py (how well every model did in the official evaluation) stays in the repository for the team, but
it is not in the navigation since the client review of 30 Nov 2026.
"""
import streamlit as st

import ui_theme

# The sidebar (your name and role, data source, settings of the page) starts closed; the >> button opens it
st.set_page_config(page_title="Smallholder decision support", layout="wide", initial_sidebar_state="collapsed")

with st.sidebar:
    ui_theme.side_header()
    # Name and role are kept in their own keys and reloaded into the widgets on every run, because a page switch
    # can reset widget values (Streamlit's pattern for keeping a widget's value across pages)
    st.session_state.setdefault("user_name", "")
    st.session_state.setdefault("user_role", "Farmer")
    st.session_state["_user_name"], st.session_state["_user_role"] = (st.session_state["user_name"],
                                                                      st.session_state["user_role"])
    # The profile picture lives in this browser session only: never written to disk, gone after a reload
    st.session_state.setdefault("photo_n", 0)
    photo_key = f"photo_{st.session_state['photo_n']}"

    def save_name():
        st.session_state["user_name"] = st.session_state["_user_name"].strip()

    def take_photo():
        photo = st.session_state.get(photo_key)
        if photo is not None and ui_theme.picture_png(photo.getvalue()):
            st.session_state["user_picture"] = ui_theme.picture_uri(photo.getvalue())
            st.session_state["user_picture_big"] = ui_theme.picture_png(photo.getvalue(), 480, square=False)

    def remove_photo():
        st.session_state.pop("user_picture", None)
        st.session_state.pop("user_picture_big", None)
        st.session_state["photo_n"] += 1                  # a new key empties the upload box

    with ui_theme.side_card("you"):
        picture = st.session_state.get("user_picture")
        # Hovering or tapping the circle shows its tools: pen (change), eye (see it larger), dustbin (remove)
        with st.container(key="avatar"):
            ui_theme.side_user(st.session_state["user_name"], st.session_state["user_role"], picture)
            with st.container(key="avatar_tools", horizontal=True, gap=None):
                with st.popover(":material/edit:", help="Change the profile picture"):
                    st.file_uploader("Choose a photo", type=["png", "jpg", "jpeg"], key=photo_key,
                                     on_change=take_photo)
                    st.caption("Kept only while this tab is open. It is not saved.")
                if st.session_state.get("user_picture_big"):
                    with st.popover(":material/visibility:", help="See the profile picture"):
                        st.image(st.session_state["user_picture_big"])
                if picture:
                    st.button(":material/delete:", key="photo_remove", on_click=remove_photo,
                              help="Remove the profile picture")
        st.text_input("Your name", key="_user_name", max_chars=40, placeholder="For example: Aline",
                      help="Answers are saved to the History page once a name is given.", on_change=save_name)
        st.button("Save my name", key="save_name", type="primary", on_click=save_name,
                  help="Your answers are recorded on the History page from now on.")
        with st.container(key="pills_side_role"):
            st.radio("View as", ["Farmer", "Agronomist"], key="_user_role", horizontal=True,
                     on_change=lambda: st.session_state.update(user_role=st.session_state["_user_role"]))

        st.caption("Demo roles for this prototype. A real deployment would use the platform's own login.")
    with ui_theme.side_card("source", "Data source", team=True):
        modes = {"baseline": "Baseline", "mock": "Mock", "live": "Live service"}
        st.session_state.setdefault("mode", "baseline")
        st.session_state["mode"] = st.radio(
            "Data source", list(modes), index=list(modes).index(st.session_state["mode"]), format_func=modes.get,
            captions=["Built-in expert rules (B1)", "Marked placeholder data", "Calls a running service"],
            label_visibility="collapsed",
        )
        st.session_state.setdefault("base_url", "http://127.0.0.1:8001")
        if st.session_state["mode"] == "live":
            st.session_state["base_url"] = st.text_input("Service URL", st.session_state["base_url"])
        st.caption("Used for a crop recommendation from a typed district without coordinates. The map and the "
                   "fertiliser rules always run inside the app.")

pages = {  # short label of the top bar button: page
    "Home": st.Page("pages/home.py", title="Agri DSS", default=True),
    "Crop recommendation": st.Page("pages/map.py", title="Crop recommendation"),
    "Fertiliser recommendation": st.Page("pages/fertiliser.py", title="Fertiliser recommendation"),
    "Pest and disease detection": st.Page("pages/diagnosis.py", title="Pest and disease detection"),
    "History": st.Page("pages/history.py", title="History"),
}
# The top bar (ui_theme.py) replaces the sidebar page list; the sidebar keeps the settings above
current = st.navigation(list(pages.values()), position="hidden")
ui_theme.apply(pages, current)
current.run()
