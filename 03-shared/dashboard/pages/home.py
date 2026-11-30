"""Home page: landing page of the dashboard, with links to the Map, Crop and fertiliser and Diagnosis pages.

Uses the shared Agri DSS look (ui_theme.py); this file adds the leaf and ring graphics. The numbers shown come
from the detection contract (classes per crop, pages/diagnosis.py) and the four pilot districts of the map.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ui_theme import html  # noqa: E402

# Conditions per crop (healthy + each disease or pest) of the detection contract, as in pages/diagnosis.py
CROP_CLASSES = {"Maize": 5, "Beans": 3, "Cassava": 3}
CROP_COLORS = {"Maize": "#6a9e12", "Beans": "#a8d05a", "Cassava": "#d6e9b0"}
DISTRICTS = ["Musanze", "Nyabihu", "Nyagatare", "Ruhango"]  # pilot districts of the map (pages/map.py)

# Styles for this page only; the shared ones are in ui_theme.py
html("""
<style>
.st-key-cta_primary a { background: var(--ink); border-radius: 999px; padding: 8px 18px; }
.st-key-cta_primary a p, .st-key-cta_primary a span { color: #fff !important; }
.st-key-cta_secondary a { background: #fff; border: 1px solid var(--line); border-radius: 999px; padding: 8px 18px; }
/* leaf scan graphic */
.leaf-wrap svg { width: 100%; max-width: 340px; display: block; margin: 0 auto; }
.scan { animation: scan 3.6s ease-in-out infinite alternate; }
@keyframes scan { from { transform: translateY(-120px); } to { transform: translateY(120px); } }
@media (prefers-reduced-motion: reduce) { .scan { animation: none; } }
.callout-value { font: 500 15px Inter, sans-serif; fill: var(--ink); }
.callout-label { font: 400 12px Inter, sans-serif; fill: var(--muted); }
/* ring */
.ring { text-align: center; margin-top: 18px; }
.ring svg { width: 100%; max-width: 230px; }
.ring-legend { display: flex; justify-content: center; gap: 14px; flex-wrap: wrap; font-size: .82rem; color: var(--muted); }
.ring-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
/* card contents */
/* thin vertical bars over a red-to-green gradient, like a suitability scale */
.bars { height: 34px; margin: 6px 0 4px;
        background: repeating-linear-gradient(90deg, transparent 0 2px, #eef1ea 2px 5px),
                    linear-gradient(90deg, #e8795a, #e9b25a 35%, #c9d8b5 60%, var(--lime)); }
.row { display: flex; justify-content: space-between; color: var(--ink); font-size: .9rem; }
.tiles { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 14px 0; }
.tile { background: #fff; border: 1px solid var(--line); border-radius: 14px; padding: 10px; }
.tile .emoji { font-size: 1.5rem; }
.tile .name { font-weight: 500; color: var(--ink); margin-top: 4px; }
.tile .sub { font-size: .75rem; color: var(--muted); }
.checking { display: flex; align-items: center; gap: 10px; background: #fff; border: 1px solid var(--line);
            border-radius: 12px; padding: 6px 8px; font-size: .8rem; color: var(--muted); margin-top: 8px; }
.checking span { background: var(--ink); color: #fff; border-radius: 8px; padding: 3px 10px; }
.steps { margin: 14px 0 6px; }
.step { display: flex; gap: 12px; align-items: flex-start; padding: 9px 0; border-bottom: 1px solid var(--line); }
.step:last-child { border-bottom: 0; }
.step .n { flex: none; width: 26px; height: 26px; border-radius: 8px; display: grid; place-items: center;
           background: #fff; border: 1px solid var(--line); font-size: .8rem; font-weight: 600; color: var(--lime); }
.step .t { font-weight: 500; color: var(--ink); font-size: .92rem; }
.step .d { color: var(--muted); font-size: .8rem; }
</style>
""")


def leaf_svg() -> str:
    """Leaf with a scanning band, and two callouts that say what goes in and what comes out."""
    total = sum(CROP_CLASSES.values())
    return f"""
<div class="leaf-wrap"><svg viewBox="0 0 340 380" role="img" aria-label="A leaf being scanned">
  <defs>
    <radialGradient id="halo"><stop offset="0" stop-color="#fff" stop-opacity=".95"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></radialGradient>
    <linearGradient id="leafFill" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#b6dc6a"/><stop offset=".55" stop-color="#6fa52a"/><stop offset="1" stop-color="#3f7417"/></linearGradient>
    <linearGradient id="band" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#c6ff4d" stop-opacity="0"/><stop offset=".5" stop-color="#c6ff4d" stop-opacity=".85"/><stop offset="1" stop-color="#c6ff4d" stop-opacity="0"/></linearGradient>
    <clipPath id="leafClip"><path d="M175 28 C 262 98 280 228 182 336 C 86 238 92 108 175 28 Z"/></clipPath>
  </defs>
  <circle cx="175" cy="185" r="150" fill="url(#halo)"/>
  <circle cx="175" cy="185" r="118" fill="none" stroke="#fff" stroke-opacity=".7"/>
  <g transform="rotate(-24 175 185)">
    <path d="M175 28 C 262 98 280 228 182 336 C 86 238 92 108 175 28 Z" fill="url(#leafFill)"/>
    <path d="M176 40 Q 186 190 181 360" fill="none" stroke="#e9f6cf" stroke-width="2.2" stroke-linecap="round"/>
    <g fill="none" stroke="#e9f6cf" stroke-opacity=".75" stroke-width="1.3">
      <path d="M178 90 Q 205 95 228 80"/><path d="M178 90 Q 152 96 136 84"/>
      <path d="M180 140 Q 214 146 246 126"/><path d="M180 140 Q 146 148 122 132"/>
      <path d="M181 190 Q 216 198 248 178"/><path d="M181 190 Q 146 200 118 184"/>
      <path d="M182 240 Q 210 248 236 232"/><path d="M182 240 Q 152 250 128 236"/>
      <path d="M182 286 Q 200 292 214 282"/><path d="M182 286 Q 162 294 148 284"/>
    </g>
    <g clip-path="url(#leafClip)"><g class="scan"><rect x="60" y="160" width="240" height="50" fill="url(#band)"/>
      <rect x="60" y="184" width="240" height="2" fill="#e8ffb0"/></g></g>
  </g>
  <g stroke="#fff" stroke-width="1.2" fill="none"><path d="M120 214 L 70 214 L 46 300"/><path d="M226 262 L 262 330"/></g>
  <circle cx="120" cy="214" r="5" fill="#fff" stroke="#6a9e12" stroke-width="2"/>
  <circle cx="226" cy="262" r="5" fill="#fff" stroke="#6a9e12" stroke-width="2"/>
  <text x="14" y="322" class="callout-value">1 leaf photo</text><text x="14" y="338" class="callout-label">In daylight, filling the frame</text>
  <text x="196" y="352" class="callout-value">{total} conditions</text><text x="196" y="368" class="callout-label">Healthy, disease or pest</text>
</svg></div>"""


def ring_svg() -> str:
    """Ring split by crop, each arc proportional to how many conditions its model recognises."""
    total = sum(CROP_CLASSES.values())
    r, circ, gap = 80, 2 * 3.14159 * 80, 6
    arcs, offset = [], 0.0
    for crop, n in CROP_CLASSES.items():
        length = circ * n / total - gap
        arcs.append(f'<circle cx="110" cy="110" r="{r}" fill="none" stroke="{CROP_COLORS[crop]}" stroke-width="18" '
                    f'stroke-linecap="round" stroke-dasharray="{length:.1f} {circ:.1f}" '
                    f'stroke-dashoffset="{-offset:.1f}" transform="rotate(-90 110 110)"/>')
        offset += circ * n / total
    legend = "".join(f'<span><i style="background:{CROP_COLORS[c]}"></i>{c} {n}</span>' for c, n in CROP_CLASSES.items())
    return f"""
<div class="ring"><svg viewBox="0 0 220 220" role="img" aria-label="{total} leaf conditions across three crops">
  <circle cx="110" cy="110" r="{r}" fill="none" stroke="#fff" stroke-width="18"/>{''.join(arcs)}
  <text x="110" y="112" text-anchor="middle" font-family="Inter,sans-serif" font-size="54" font-weight="500" fill="#6a9e12" letter-spacing="-2">{total}</text>
  <text x="110" y="140" text-anchor="middle" font-family="Inter,sans-serif" font-size="14" fill="#1f2a1f">leaf conditions</text>
</svg><div class="ring-legend">{legend}</div></div>"""


# Hero: headline and calls to action, leaf graphic, ring
text_col, leaf_col, ring_col = st.columns([1.15, 1, 0.8], gap="large")
with text_col:
    html("""
<div class="eyebrow">Smart agriculture for Rwanda</div>
<div class="hero-title">Grow smarter with <em>AI</em> decision support</div>
<p class="hero-sub">Helping farmers and extension officers choose the right crops for their land and
spot crop diseases early, from a single leaf photo.</p>""")
    with st.container(horizontal=True, gap="small"):
        with st.container(key="cta_primary", width="content"):
            st.page_link("pages/diagnosis.py", label="Diagnose a leaf", icon="🍃")
        with st.container(key="cta_secondary", width="content"):
            st.page_link("pages/map.py", label="Get crop advice", icon="🗺️")
with leaf_col:
    html(leaf_svg())
with ring_col:
    html(ring_svg())

st.write("")

# Cards: one per tool, plus how the results should be read
rec_col, diag_col, how_col = st.columns(3, gap="medium")
with rec_col:
    with st.container(key="card_recommend"):
        districts = "".join(f'<span class="chip{" on" if i == 0 else ""}">{d}</span>' for i, d in enumerate(DISTRICTS))
        html(f"""
<div class="card-head">Crop for a field <b>···</b></div>
<div class="chips"><span class="chip">Season A</span><span class="chip on">Season B</span><span class="chip">Season C</span></div>
<div class="card-title">Which crop fits this field?</div>
<div class="bars"></div>
<div class="row"><span>Click a field</span><span>Crop and fertiliser</span></div>
<div class="chips">{districts}</div>""")
        st.page_link("pages/map.py", label="Open the map", icon="➡️")
with diag_col:
    with st.container(key="card_diagnose"):
        tiles = "".join(
            f'<div class="tile"><div class="emoji">{e}</div><div class="name">{c}</div>'
            f'<div class="sub">{CROP_CLASSES[c]} conditions</div></div>'
            for c, e in [("Maize", "🌽"), ("Beans", "🫘"), ("Cassava", "🌿")])
        html(f"""
<div class="card-head">Leaf Diagnosis <b>···</b></div>
<div class="tiles">{tiles}</div>
<div class="card-title">What is harming my crop?</div>
<div class="checking"><span>Checking…</span>Photo quality, then the crop's own model</div>""")
        st.page_link("pages/diagnosis.py", label="Check a leaf photo", icon="➡️")
with how_col:
    with st.container(key="card_how"):
        html("""
<div class="card-head">How it works <span class="badge"><i>AI</i>Honest when unsure</span></div>
<div class="steps">
  <div class="step"><div class="n">1</div><div><div class="t">Choose a tool</div><div class="d">Pick a crop for a field, or check a sick plant.</div></div></div>
  <div class="step"><div class="n">2</div><div><div class="t">Enter your details</div><div class="d">A point on the map, or one clear leaf photo.</div></div></div>
  <div class="step"><div class="n">3</div><div><div class="t">Act with an expert</div><div class="d">When it is not sure, it says "consult an extension officer".</div></div></div>
</div>""")

html('<div class="foot">Team 8 · CMU Africa practicum · Advice supports agronomists and extension officers; '
     'it does not replace them.</div>')
