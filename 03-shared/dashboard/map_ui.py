"""The field map of the dashboard: district outlines, with the four pilot districts in green and their names written
on the map, one dot per 2 km block with surveyed (CIAT) fields, and the selected point. pick_point() is the "click a
field or type its coordinates" step of the Crop and Fertiliser pages; the chosen point is shared by both pages
(st.session_state["point"]), and so is the trained recommender (recommender(), built once).

Privacy: the map never shows a surveyed field's GPS point. The dots are the centres of 2 km blocks (Part A's
block_id) and the names sit at the centre of each district outline (geoBoundaries, Open Data Rwanda, CC BY 4.0).
"""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

import streamlit as st

SERVICE_DIR = Path(__file__).resolve().parents[2] / "01-crop-recommendation" / "src" / "recommendation"
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))
import map_model as mm  # noqa: E402
import rec_ui as ui  # noqa: E402

try:
    import folium
    from streamlit_folium import st_folium
except ImportError:  # the pages still work with typed coordinates
    folium = None

PILOTS = ["Musanze", "Nyabihu", "Nyagatare", "Ruhango"]
PROVINCES = {"North": "Northern Province", "West": "Western Province", "East": "Eastern Province",
             "South": "Southern Province"}
START = {"lat": -1.458, "lon": 29.556}  # a 2 km block in Musanze with many CIAT fields
LEGEND = "Green: the four pilot districts. Dots: 2 km blocks with surveyed fields."
SOURCE = "The selected point is shown in blue. District outlines: geoBoundaries, Open Data Rwanda, CC BY 4.0."
PILOT_FILL, PILOT_LINE = "#4c9a2a", "#2f6b1f"
# Chrome draws a black box around the last clicked district outline; hide it. The names are white labels with dark
# text (contrast above 13:1), hung just below the centre of the district so the selected point near the centre
# stays clear, and they let clicks through to the map.
MAP_CSS = ("<style>.leaflet-interactive:focus{outline:none;}"
           ".pilot-label{transform:translate(-50%,4px);width:max-content;pointer-events:none;background:#fff;"
           "color:#1f2a1f;border:1.5px solid " + PILOT_LINE + ";border-radius:6px;padding:2px 7px;"
           "font:600 13px/1.25 Inter,Arial,sans-serif;box-shadow:0 1px 4px rgba(0,0,0,.25);}</style>")


@st.cache_resource(show_spinner=f"Training the {mm.MODEL_LABEL} on the 1,904 CIAT fields (a few seconds, only once)...")
def recommender() -> mm.MapRecommender:
    return mm.MapRecommender.load()


def label_point(geometry: dict) -> tuple[float, float]:
    """(lat, lon) where a district's name is written: the centroid of the largest ring of its outline."""
    polys = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    best, best_area = None, 0.0
    for poly in polys:
        ring = [(p[0], p[1]) for p in poly[0]]
        area = cx = cy = 0.0
        for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
            cross = x0 * y1 - x1 * y0
            area += cross
            cx += (x0 + x1) * cross
            cy += (y0 + y1) * cross
        if abs(area) > best_area:
            best_area, best = abs(area), (cy / (3 * area), cx / (3 * area))
    return best


def pilot_labels(geojson: dict) -> list[tuple[str, float, float]]:
    """(name, lat, lon) of the label of each pilot district, in the order of PILOTS."""
    found = {f["properties"]["district"]: label_point(f["geometry"]) for f in geojson["features"]
             if f["properties"]["district"] in PILOTS}
    return [(d, *found[d]) for d in PILOTS if d in found]


def build_map(rec):
    """The part of the map that stays the same between clicks: outlines, pilot names and block dots."""
    m = folium.Map(location=[-1.94, 29.87], zoom_start=8, tiles="OpenStreetMap", control_scale=True)
    m.get_root().header.add_child(folium.Element(MAP_CSS))
    # The selected point is drawn above the district names, so a name never hides it
    folium.map.CustomPane("selected_point", z_index=640).add_to(m)
    folium.GeoJson(
        rec.districts.geojson, name="Districts",
        style_function=lambda f: {
            "fillColor": PILOT_FILL if f["properties"]["district"] in PILOTS else "#bbbbbb",
            "color": PILOT_LINE if f["properties"]["district"] in PILOTS else "#999999",
            "weight": 2.5 if f["properties"]["district"] in PILOTS else 0.5,
            "fillOpacity": 0.28 if f["properties"]["district"] in PILOTS else 0.03},
        tooltip=folium.GeoJsonTooltip(fields=["district"], labels=False),
    ).add_to(m)
    for name, lat, lon in pilot_labels(rec.districts.geojson):
        folium.Marker([lat, lon], interactive=False,
                      icon=folium.DivIcon(html=f'<div class="pilot-label">{escape(name)}</div>', icon_size=(0, 0))
                      ).add_to(m)
    for b in rec.blocks.itertuples():
        folium.CircleMarker([b.lat, b.lon], radius=1.5 + min(b.n_fields, 40) / 10, weight=0, fill=True,
                            fill_color="#e76f51", fill_opacity=0.6,
                            tooltip=f"{b.District}: {b.n_fields} CIAT field(s) in this 2 km block").add_to(m)
    return m


def draw_map(rec, point: dict, key: str = "crop_map"):
    """District outlines and CIAT blocks stay the same between clicks, so the map keeps its zoom.
    Only the marker of the selected point is redrawn."""
    selected = folium.FeatureGroup(name="Selected point")
    selected.add_child(folium.CircleMarker([point["lat"], point["lon"]], radius=8, color="#ffffff", weight=3,
                                           fill=True, fill_color="#1d3557", fill_opacity=1, pane="selected_point"))
    return st_folium(build_map(rec), height=560, use_container_width=True, returned_objects=["last_clicked"],
                     feature_group_to_add=selected, key=key)


def pick_point(rec, key: str, first_step: int) -> dict:
    """The steps to choose a field: click it on the map, or type its coordinates. Returns the chosen point, which is
    kept in st.session_state["point"] so the Crop and Fertiliser pages show the same field."""
    st.session_state.setdefault("point", dict(START))
    ui.step(first_step, "Click a field on the map")
    if folium is None or st.session_state.get("hide_map"):
        if folium is None:
            st.info("Install streamlit-folium to click on the map: python -m pip install streamlit-folium. "
                    "Until then, type the coordinates below.")
    else:
        clicked = draw_map(rec, st.session_state["point"], key=f"{key}_map")
        last = (clicked or {}).get("last_clicked")
        if last:
            seen = (round(float(last["lat"]), 6), round(float(last["lng"]), 6))
            if seen != st.session_state.get("seen_click"):     # a new click, not the one already handled
                st.session_state["seen_click"] = seen
                st.session_state["point"] = {"lat": seen[0], "lon": seen[1]}
                st.session_state["point_by_user"] = True       # the History keeps only points the user chose
                st.rerun()
        st.caption(LEGEND)
        st.caption(SOURCE)
    ui.step(first_step + 1, "Or type its coordinates")
    with st.form(f"{key}_coordinates", border=False):
        c1, c2 = st.columns(2)
        lat = c1.number_input("Latitude", value=float(st.session_state["point"]["lat"]), format="%.5f", step=0.01)
        lon = c2.number_input("Longitude", value=float(st.session_state["point"]["lon"]), format="%.5f", step=0.01)
        if st.form_submit_button("Use these coordinates", type="primary"):
            st.session_state["point"] = {"lat": float(lat), "lon": float(lon)}
            st.session_state["point_by_user"] = True
            st.rerun()
    return st.session_state["point"]
