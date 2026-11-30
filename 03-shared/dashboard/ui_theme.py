"""Shared look of the dashboard pages: crop-row background, frosted panel, top navigation bar
(pill buttons, current page filled), cards and form widgets.

app.py calls apply(pages, current) once, before running the page. The sidebar holds the settings:
side_header() draws its banner and side_card() one card per group of settings. Styles hook onto keyed
containers and widgets (key=... gives the element a `st-key-<key>` class):
  card_*    frosted card            pills_*   radio drawn as pill buttons
  side_*    card in the sidebar
"""
import base64
import io
from html import escape

import streamlit as st

# Crop rows background with a faint wordmark on top, as one CSS background (no extra elements)
WORDMARK = (
    "url(\"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1600 300'>"
    "<text x='800' y='255' text-anchor='middle' font-family='Inter,Arial,sans-serif' font-size='290' "
    "font-weight='500' letter-spacing='-10' fill='white' fill-opacity='0.16'>Agri DSS</text></svg>\")"
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
:root { --lime: #456f08; --lime-soft: #a8d05a; --ink: #1f2a1f; --navy: #1b2a4a; --muted: #465044;
        --glass: rgba(255,255,255,.62); --line: rgba(31,42,31,.08); }
.stApp {
  background: WORDMARK top center / 100% auto no-repeat,
              radial-gradient(ellipse at 50% 40%, rgba(0,0,0,0) 30%, rgba(0,0,0,.45) 100%),
              repeating-linear-gradient(90deg, #1d4a20 0 7px, #2e6b2c 7px 11px, #163a18 11px 15px);
}
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stPageLink"] p,
.stApp [data-testid="stWidgetLabel"] p, .stApp button p { font-family: 'Inter', sans-serif; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stHeader"] button, [data-testid="stHeader"] a, [data-testid="stHeader"] span { color: #fff !important; }
[data-testid="stMainBlockContainer"] {
  box-sizing: border-box; width: calc(100% - clamp(32px, 6vw, 120px)); max-width: 1840px; margin: 64px auto 32px;
  padding: 28px 40px 40px;
  background: linear-gradient(160deg, #f6f8f3 0%, #e9eee3 100%);
  border-radius: 28px; box-shadow: 0 30px 80px rgba(0,0,0,.35);
}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { width: calc(100% - 24px); margin: 64px auto 20px; padding: 18px 14px 24px; border-radius: 18px; }
}
/* top bar */
.brand { display: flex; align-items: center; gap: 10px; font-weight: 600; color: var(--ink); font-size: 1.1rem; padding-top: 6px; }
.brand-mark { width: 30px; height: 30px; border-radius: 9px; display: grid; place-items: center;
              background: linear-gradient(140deg, var(--lime-soft), var(--lime)); font-size: 16px; }
/* nav links drawn as pill buttons; the current page (its own keyed container) is filled */
.st-key-nav { width: fit-content; margin: 0 auto; }
.st-key-nav a { background: #fff; border: 1px solid var(--line); border-radius: 999px; padding: 7px 18px;
                box-shadow: 0 2px 6px rgba(31,42,31,.08); transition: transform .15s, box-shadow .15s, border-color .15s; }
.st-key-nav a p { color: var(--ink) !important; }
.st-key-nav a:hover { background: #fff; border-color: var(--lime); transform: translateY(-1px);
                      box-shadow: 0 6px 14px rgba(31,42,31,.14); }
.st-key-nav a p { font-weight: 500; }
.st-key-nav_current a, .st-key-nav_current a:hover { background: var(--ink); border-color: var(--ink); }
.st-key-nav_current a p { color: #fff !important; }
/* wide screens: the nav column takes more of the top bar, so all the pages fit on one line */
@media (min-width: 1300px) {
  [data-testid="stHorizontalBlock"]:has(.st-key-nav) > [data-testid="stColumn"] { flex: 1 1 0 !important; width: auto !important; }
  [data-testid="stHorizontalBlock"]:has(.st-key-nav) > [data-testid="stColumn"]:has(.st-key-nav) { flex-grow: 6 !important; }
}
@media (max-width: 640px) {
  .st-key-nav { width: 100%; flex-wrap: wrap; justify-content: center; gap: 4px; }
  .st-key-nav a { padding: 6px 8px; }
  .st-key-nav a p { font-size: .78rem; }
}
.pilot { text-align: right; padding-top: 10px; color: var(--muted); font-size: .85rem; }
.pilot span { background: #fff; border: 1px solid var(--line); border-radius: 999px; padding: 6px 12px; }
/* hero */
.eyebrow { display: flex; align-items: center; gap: 8px; color: var(--muted); font-size: .9rem; margin-top: 28px; }
.eyebrow::before { content: ""; width: 8px; height: 8px; border-radius: 2px; background: var(--lime); }
.hero-title { font-size: clamp(2.3rem, 4.2vw, 3.4rem); line-height: 1.02; letter-spacing: -.045em;
              font-weight: 500; color: var(--ink); margin: 14px 0 16px; }
.hero-title em { font-style: normal; color: var(--lime); }
.hero-sub { color: var(--muted); max-width: 34rem; line-height: 1.55; }
/* cards */
[class*="st-key-card_"] { background: var(--glass); border: 1px solid rgba(255,255,255,.8); border-radius: 20px;
                          padding: 20px 20px 16px; box-shadow: 0 10px 30px rgba(31,42,31,.08); height: 100%; }
[class*="st-key-card_"] a { font-weight: 500; }
.card-head { display: flex; justify-content: space-between; align-items: center; color: var(--ink); font-weight: 500; }
.card-head b { letter-spacing: .15em; color: var(--muted); font-weight: 600; }
.card-title { font-size: 1.65rem; letter-spacing: -.035em; color: var(--navy); font-weight: 500; line-height: 1.15; margin: 4px 0 10px; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 14px 0; }
.chip { font-size: .78rem; padding: 5px 11px; border-radius: 8px; background: #fff; border: 1px solid var(--line); color: var(--ink); }
.chip.on { background: var(--lime); border-color: var(--lime); color: #fff; }
.step-n { display: inline-grid; place-items: center; width: 24px; height: 24px; margin-right: 8px; border-radius: 7px;
          background: #fff; border: 1px solid var(--line); color: var(--lime); font-size: .78rem; font-weight: 600; }
.badge { display: inline-flex; align-items: center; gap: 6px; font-size: .8rem; color: var(--ink); }
.badge i { font-style: normal; background: var(--lime); color: #fff; border-radius: 5px; padding: 1px 5px; font-size: .7rem; }
.foot { color: var(--muted); font-size: .8rem; text-align: center; margin-top: 18px; }
/* form widgets */
[class*="st-key-pills_"] [role="radiogroup"] { gap: 8px; flex-wrap: wrap; }
[class*="st-key-pills_"] [role="radiogroup"] label { background: #fff; border: 1px solid var(--line); border-radius: 999px;
    padding: 7px 16px 7px 12px; margin: 0; box-shadow: 0 2px 6px rgba(31,42,31,.06); cursor: pointer; }
[class*="st-key-pills_"] [role="radiogroup"] label:has(input:checked) { background: var(--ink); border-color: var(--ink); }
[class*="st-key-pills_"] [role="radiogroup"] label:has(input:checked) p { color: #fff; }
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
  background: var(--ink); border-color: var(--ink); border-radius: 999px; padding: 10px 22px; }
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background: #33443a; border-color: #33443a; }
[data-testid="stBaseButton-primary"]:disabled, [data-testid="stBaseButton-primaryFormSubmit"]:disabled,
[data-testid="stBaseButton-primary"]:disabled p { background: #dfe4da; border-color: #dfe4da; color: var(--muted); }
/* captions: Streamlit shows them at 60% opacity, too faint to read (client review, 30 Nov 2026) */
.stApp [data-testid="stCaptionContainer"] { opacity: 1; color: var(--muted); }
.stApp input::placeholder, .stApp textarea::placeholder { color: var(--muted); opacity: 1; }
/* inline code in dark text (Streamlit 1.66 draws it in a green that is too light on the panel) */
.stApp [data-testid="stMarkdownContainer"] code, .stApp [data-testid="stCaptionContainer"] code { color: var(--ink); }
[data-testid="stFileUploaderDropzone"] { background: #fff; border: 1px dashed var(--lime-soft); border-radius: 14px; }
[data-testid="stExpander"] details { background: rgba(255,255,255,.7); border-color: var(--line); border-radius: 14px; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div { background-color: #fff !important; border-radius: 12px; }
[data-testid="stImage"] img { border-radius: 14px; }
/* headings and bordered containers written by the pages with plain Streamlit */
[data-testid="stMainBlockContainer"] h1, [data-testid="stMainBlockContainer"] h2, [data-testid="stMainBlockContainer"] h3 {
  font-family: 'Inter', sans-serif; color: var(--ink); letter-spacing: -.03em; font-weight: 500; }
[data-testid="stMainBlockContainer"] h2 { font-size: clamp(1.9rem, 3.4vw, 2.6rem); }
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlockBorderWrapper"] { background: var(--glass); border-radius: 18px; }
/* sidebar: the light panel of the pages, a crop-row banner on top and one card per group of settings */
[data-testid="stSidebar"] { background: linear-gradient(160deg, #f6f8f3 0%, #e9eee3 100%); box-shadow: 12px 0 40px rgba(0,0,0,.3); }
.side-hero { border-radius: 18px; padding: 16px 18px 15px; margin-bottom: 14px; color: #fff;
             box-shadow: 0 10px 24px rgba(22,58,24,.28);
             background: linear-gradient(180deg, rgba(8,28,10,.1), rgba(8,28,10,.4)),
                         repeating-linear-gradient(90deg, #1d4a20 0 7px, #2e6b2c 7px 11px, #163a18 11px 15px); }
.side-brand { display: flex; align-items: center; gap: 8px; font-size: .8rem; font-weight: 500; }
.side-brand::before { content: ""; width: 8px; height: 8px; border-radius: 2px; background: var(--lime-soft); }
.side-title { font-size: 1.55rem; font-weight: 500; letter-spacing: -.03em; line-height: 1.1; margin: 8px 0 4px; }
.side-hero p { margin: 0; font-size: .8rem; line-height: 1.4; }
[class*="st-key-side_"] { background: rgba(255,255,255,.5); border: 1px solid rgba(255,255,255,.9); border-radius: 18px;
                          padding: 14px 14px 10px; box-shadow: 0 6px 18px rgba(31,42,31,.07); }
.st-key-side_you { background: #fff; box-shadow: 0 10px 26px rgba(31,42,31,.1); }
.side-card-title { display: flex; align-items: center; justify-content: space-between; gap: 8px;
                   color: var(--ink); font-weight: 600; font-size: .95rem; }
.side-tag { color: var(--muted); background: #eef1ea; border-radius: 999px; padding: 3px 9px; font-size: .72rem; font-weight: 500; }
.side-user { display: flex; align-items: center; gap: 12px; margin-bottom: 6px; }
.side-user b { display: block; color: var(--ink); font-weight: 600; line-height: 1.25; overflow-wrap: anywhere; }
.side-user span { color: var(--muted); font-size: .82rem; }
.side-avatar { flex: none; width: 44px; height: 44px; border-radius: 50%; display: grid; place-items: center;
               background: linear-gradient(140deg, var(--lime), #2f4d06); color: #fff; font-weight: 600; }
.side-avatar.empty { background: #eef1ea; color: var(--muted); }
.side-avatar img { width: 100%; height: 100%; border-radius: 50%; object-fit: cover; }
.st-key-save_name, .st-key-save_name button { width: 100%; }
.st-key-avatar { position: relative; }
.st-key-avatar .side-avatar { cursor: pointer; }
.st-key-avatar_tools { position: absolute; left: 0; top: 50px; z-index: 5; width: auto !important; gap: 2px; padding: 3px;
    background: var(--ink); border-radius: 999px; box-shadow: 0 6px 16px rgba(31,42,31,.3);
    opacity: 0; pointer-events: none; transition: opacity .15s; }
.st-key-avatar:hover .st-key-avatar_tools, .st-key-avatar:focus-within .st-key-avatar_tools { opacity: 1; pointer-events: auto; }
.st-key-avatar_tools button { min-height: 0; padding: 4px 7px; border: none; background: transparent; color: #fff; }
.st-key-avatar_tools button:hover { background: rgba(255,255,255,.16); color: #fff; }
.st-key-avatar_tools button p, .st-key-avatar_tools button span { color: #fff; }
.st-key-avatar_tools [data-testid="stPopoverButton"] div[aria-hidden="true"] { display: none; }
[data-testid="stSidebar"] [data-testid="stTextInputRootElement"], [data-testid="stSidebar"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-baseweb="base-input"] { background: #fff; border-radius: 12px; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"], [data-testid="stSidebar"] input { font-family: 'Inter', sans-serif; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { font-size: .8rem; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] code { background: #eef1ea; font-size: .74rem; }
/* role: two halves of one control; data source: one small card per choice, its note inside */
.st-key-pills_side_role [data-testid="stElementContainer"], .st-key-pills_side_role [data-testid="stRadio"] { width: 100%; }
.st-key-pills_side_role [role="radiogroup"] { box-sizing: border-box; width: 100%; flex-wrap: nowrap; gap: 4px; padding: 4px;
    background: #eef1ea; border-radius: 999px; }
.st-key-pills_side_role [role="radiogroup"] > * { flex: 1 1 0; min-width: 0; }
.st-key-pills_side_role [role="radiogroup"] label { box-sizing: border-box; width: 100%; justify-content: center; padding: 6px 8px;
    box-shadow: none; border-color: transparent; background: transparent; }
.st-key-pills_side_role [role="radiogroup"] label > div { justify-content: center; }
.st-key-pills_side_role [role="radiogroup"] label > div > div:not([data-testid]) { display: none; }
.st-key-side_source [role="radiogroup"] { gap: 6px; }
.st-key-side_source [role="radiogroup"] > div { box-sizing: border-box; width: 100%; padding: 8px 10px; background: #fff;
    border: 1px solid var(--line); border-radius: 12px; }
.st-key-side_source [role="radiogroup"] > div:has(input:checked) { border-color: var(--lime); box-shadow: inset 0 0 0 1px var(--lime); }
</style>
""".replace("WORDMARK", WORDMARK)


def html(markup: str) -> None:
    """Raw HTML/CSS/SVG. st.html sanitizes styles and SVG away, so this goes through st.markdown;
    blank lines are dropped because markdown would end the HTML block at one."""
    st.markdown("\n".join(line for line in markup.splitlines() if line.strip()), unsafe_allow_html=True)


def apply(pages: dict, current) -> None:
    """Page styles plus the top bar: brand, one pill button per page (current page filled), pilot badge.
    `pages` maps a short button label to its st.Page; `current` is the page st.navigation returned."""
    html(CSS)
    brand_col, nav_col, pilot_col = st.columns([1, 3, 1], vertical_alignment="center")
    with brand_col:
        html('<div class="brand"><div class="brand-mark">🌱</div>Agri DSS</div>')
    with nav_col:
        with st.container(key="nav", horizontal=True, gap="small"):
            for label, page in pages.items():
                if page.url_path == current.url_path:
                    with st.container(key="nav_current", width="content"):
                        st.page_link(page, label=label)
                else:
                    st.page_link(page, label=label)
    with pilot_col:
        html('<div class="pilot"><span>📍 Rwanda pilot</span></div>')


def hero(eyebrow: str, title: str, sub: str) -> None:
    """Page heading; `title` may wrap a word in <em> to colour it."""
    html(f'<div class="eyebrow">{eyebrow}</div><div class="hero-title">{title}</div><p class="hero-sub">{sub}</p>')


# Outline of a person, shown in the sidebar until a name is typed
PERSON = ('<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" '
          'stroke-linecap="round"><circle cx="12" cy="8" r="4"/><path d="M4.5 20c1.4-3.6 4.4-5.5 7.5-5.5s6.1 1.9 '
          '7.5 5.5"/></svg>')


def side_header() -> None:
    """Top of the sidebar: a small crop-row banner, like the frame around the pages."""
    html('<div class="side-hero"><div class="side-brand">Agri DSS</div><div class="side-title">Settings</div>'
         '<p>Team 8 prototype. Not agronomic advice.</p></div>')


def side_card(key: str, title: str = "", team: bool = False):
    """One group of settings in the sidebar, drawn as a card: `with side_card("page", "On this page", team=True):`.
    `team` adds a small "For the team" tag to settings that the project team needs and farmers do not."""
    card = st.sidebar.container(key=f"side_{key}")
    if title:
        with card:
            tag = '<span class="side-tag">For the team</span>' if team else ""
            html(f'<div class="side-card-title">{title}{tag}</div>')
    return card


def side_user(name: str, role: str, picture: str | None = None) -> None:
    """Who is using the app: the picture (or the initials) in a circle, the name as typed (escaped) and the role.
    `picture` is a data URI made by picture_uri()."""
    face = f'<img src="{picture}" alt="">' if picture else ""
    if name:
        face = face or escape("".join(word[0] for word in name.split()[:2]).upper())
        html(f'<div class="side-user"><div class="side-avatar">{face}</div>'
             f'<div><b>{escape(name)}</b><span>{escape(role)} view, history on</span></div></div>')
    else:
        html(f'<div class="side-user"><div class="side-avatar{"" if face else " empty"}">{face or PERSON}</div>'
             '<div><b>No name yet</b><span>Type your name and press Save my name to record your answers.</span>'
             '</div></div>')


def picture_png(data: bytes, size: int = 96, square: bool = True) -> bytes | None:
    """A photo as PNG bytes: a square of `size` px, or fitted inside `size` px; None if it is not an image."""
    from PIL import Image, ImageOps
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        return None
    if square:
        image = ImageOps.fit(image, (size, size))
    else:
        image.thumbnail((size, size))
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def picture_uri(data: bytes) -> str | None:
    """A photo as a small square PNG data URI (96 px), for the sidebar circle; None if it is not an image."""
    png = picture_png(data)
    return "data:image/png;base64," + base64.b64encode(png).decode() if png else None
