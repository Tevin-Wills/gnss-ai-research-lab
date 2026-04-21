"""
GNSS AI Research Lab — Interactive Dashboard
=============================================
Three working labs demonstrating the complete research pipeline:
  Lab 1 · RAG Literature Synthesis      (Session 8 — RAG)
  Lab 2 · Dataset Analysis              (SDC2023 precomputed CSVs)
  Lab 3 · ML Experiment: MLP + PINN     (Session 3 — Neural Networks)

Run: streamlit run presentation/dashboard.py
"""
import os, textwrap, re, base64
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
DA   = os.path.join(BASE, "outputs", "dataset_analysis")
LIT  = os.path.join(BASE, "outputs", "literature_synthesis")
FIG  = os.path.join(BASE, "outputs", "figures")
CC   = os.path.join(BASE, "outputs", "course_concepts")
IMG  = os.path.join(BASE, "outputs", "figures")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PROJECT RESEARCH LAB",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700;800&family=Inter:wght@300;400;500;600;700;800&family=Orbitron:wght@400;700;900&display=swap');

/* ═══ Keyframe Animations ═══════════════════════════════════════════════════ */
@keyframes orbitRing {
  from { transform:translate(-50%,-50%) rotate(0deg); }
  to   { transform:translate(-50%,-50%) rotate(360deg); }
}
@keyframes signalPulse {
  0%   { transform:translate(-50%,-50%) scale(.25); opacity:.85; }
  100% { transform:translate(-50%,-50%) scale(4.5); opacity:0; }
}
@keyframes glowPulse {
  0%,100% { opacity:.3; }
  50%      { opacity:.75; }
}
@keyframes gridMove {
  from { background-position:0 0; }
  to   { background-position:32px 32px; }
}
@keyframes scanLine {
  0%   { top:-4%; }
  100% { top:104%; }
}
@keyframes fadeSlideIn {
  from { opacity:0; transform:translateY(22px); }
  to   { opacity:1; transform:translateY(0); }
}
@keyframes nodeAppear {
  from { opacity:0; transform:scale(.88); }
  to   { opacity:1; transform:scale(1); }
}
@keyframes bgBreath {
  0%,100% { background-position:0% 50%; }
  50%      { background-position:100% 50%; }
}
@keyframes sidebarGlow {
  0%,100% { box-shadow:4px 0 40px rgba(0,80,200,.18), inset -1px 0 0 rgba(34,211,238,.06); }
  50%      { box-shadow:4px 0 60px rgba(0,80,200,.30), inset -1px 0 0 rgba(34,211,238,.12); }
}
@keyframes flowDash {
  0%   { stroke-dashoffset:60; }
  100% { stroke-dashoffset:0; }
}

/* ─ Animated App Background ─────────────────────────────────────────────────── */
.stApp {
    background: radial-gradient(ellipse at 15% 40%, #0d2847 0%, #050f20 45%, #030c1a 100%) !important;
    background-size:200% 200% !important;
    animation: bgBreath 16s ease-in-out infinite !important;
    font-family:'Inter',sans-serif;
    min-height:100vh;
}
[data-testid="stAppViewContainer"] { background:transparent !important; }
[data-testid="stHeader"] {
    background:rgba(3,9,20,.94) !important;
    backdrop-filter:blur(14px);
    border-bottom:1px solid rgba(34,211,238,.08) !important;
}

/* ─ Animated Background Layer ─────────────────────────────────────────────── */
.gnss-bg {
    position:fixed; top:0; left:0; width:100%; height:100%;
    pointer-events:none; z-index:0; overflow:hidden;
}
.gnss-stars {
    position:absolute; top:0; left:0; right:0; bottom:0;
    background-image:
        radial-gradient(1.5px 1.5px at 4%  7%, rgba(125,211,252,.55) 0%,transparent 100%),
        radial-gradient(1px   1px   at 11% 24%, rgba(167,243,208,.40) 0%,transparent 100%),
        radial-gradient(2px   2px   at 19% 44%, rgba(125,211,252,.38) 0%,transparent 100%),
        radial-gradient(1px   1px   at 27% 17%, rgba(255,255,255,.42) 0%,transparent 100%),
        radial-gradient(1.5px 1.5px at 34% 71%, rgba(196,181,253,.40) 0%,transparent 100%),
        radial-gradient(1px   1px   at 42% 37%, rgba(125,211,252,.32) 0%,transparent 100%),
        radial-gradient(2px   2px   at 51% 87%, rgba(167,243,208,.36) 0%,transparent 100%),
        radial-gradient(1px   1px   at 59% 11%, rgba(255,255,255,.38) 0%,transparent 100%),
        radial-gradient(1.5px 1.5px at 67% 54%, rgba(125,211,252,.42) 0%,transparent 100%),
        radial-gradient(1px   1px   at 74% 29%, rgba(253,224,71,.30)  0%,transparent 100%),
        radial-gradient(2px   2px   at 81% 74%, rgba(125,211,252,.36) 0%,transparent 100%),
        radial-gradient(1px   1px   at 89% 19%, rgba(167,243,208,.42) 0%,transparent 100%),
        radial-gradient(1.5px 1.5px at 94% 59%, rgba(255,255,255,.32) 0%,transparent 100%),
        radial-gradient(1px   1px   at 14% 89%, rgba(125,211,252,.36) 0%,transparent 100%),
        radial-gradient(2px   2px   at 47% 64%, rgba(196,181,253,.32) 0%,transparent 100%),
        radial-gradient(1px   1px   at 71% 41%, rgba(125,211,252,.40) 0%,transparent 100%),
        radial-gradient(1.5px 1.5px at 87% 84%, rgba(167,243,208,.36) 0%,transparent 100%);
    animation:glowPulse 6s ease-in-out infinite alternate;
}
.gnss-grid {
    position:absolute; top:0; left:0; right:0; bottom:0;
    background-image:
        linear-gradient(rgba(34,211,238,.022) 1px,transparent 1px),
        linear-gradient(90deg,rgba(34,211,238,.022) 1px,transparent 1px);
    background-size:38px 38px;
    animation:gridMove 14s linear infinite;
}
.gnss-orbit-zone {
    position:absolute; top:8%; right:4%;
    width:300px; height:300px; pointer-events:none;
}
.gnss-ring {
    position:absolute; top:50%; left:50%;
    border-radius:50%; border:1px solid transparent;
    animation:orbitRing linear infinite;
}
.gnss-ring.r1 { width:120px;height:120px; margin:-60px 0 0 -60px;
    border-color:rgba(34,211,238,.10); border-top-color:rgba(34,211,238,.45);
    animation-duration:9s; }
.gnss-ring.r2 { width:200px;height:200px; margin:-100px 0 0 -100px;
    border-color:rgba(96,165,250,.08); border-right-color:rgba(96,165,250,.38);
    animation-duration:15s; animation-direction:reverse; }
.gnss-ring.r3 { width:300px;height:300px; margin:-150px 0 0 -150px;
    border-color:rgba(167,243,208,.06); border-bottom-color:rgba(167,243,208,.28);
    animation-duration:24s; }
.gnss-sat {
    position:absolute; width:7px;height:7px; border-radius:50%;
    top:-3.5px; left:50%; margin-left:-3.5px;
}
.gnss-sat.s1 { background:#22d3ee; box-shadow:0 0 10px #22d3ee,0 0 20px rgba(34,211,238,.5); }
.gnss-sat.s2 { background:#60a5fa; box-shadow:0 0 10px #60a5fa,0 0 20px rgba(96,165,250,.5); }
.gnss-sat.s3 { background:#a7f3d0; box-shadow:0 0 10px #a7f3d0,0 0 20px rgba(167,243,208,.5); }
.gnss-pulse-zone { position:absolute; bottom:18%; left:6%; }
.gnss-pw {
    position:absolute; top:0; left:0;
    width:18px; height:18px; margin:-9px 0 0 -9px;
    border-radius:50%; border:1.5px solid rgba(34,211,238,.55);
    animation:signalPulse 3s ease-out infinite;
}
.gnss-pw.pw2 { animation-delay:.9s;  border-color:rgba(96,165,250,.55); }
.gnss-pw.pw3 { animation-delay:1.8s; border-color:rgba(167,243,208,.50); }

/* ─ Enhanced Sidebar ─────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background:linear-gradient(175deg,
        #030c1a 0%,#061828 30%,#041020 65%,#030914 100%) !important;
    border-right:1px solid rgba(34,211,238,.13) !important;
    box-shadow:4px 0 50px rgba(0,70,200,.22),
               inset -1px 0 0 rgba(34,211,238,.07) !important;
    animation:sidebarGlow 6s ease-in-out infinite !important;
}
[data-testid="stSidebar"]::before {
    content:'';
    position:absolute; top:0;left:0;right:0;bottom:0;
    background-image:
        linear-gradient(rgba(34,211,238,.018) 1px,transparent 1px),
        linear-gradient(90deg,rgba(34,211,238,.018) 1px,transparent 1px);
    background-size:24px 24px;
    animation:gridMove 10s linear infinite;
    pointer-events:none; z-index:0;
}
[data-testid="stSidebar"] > div { position:relative; z-index:1; }
[data-testid="stSidebar"] * { color:rgba(200,228,255,.85) !important; }

/* Sidebar nav hover glow */
[data-testid="stSidebar"] .stRadio label {
    font-size:.88rem !important; font-weight:500 !important;
    padding:.52rem .75rem !important; border-radius:8px !important;
    border-left:2px solid transparent !important;
    display:block !important; margin:.2rem 0 !important;
    cursor:pointer !important;
    transition:all .22s ease !important;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background:rgba(34,211,238,.09) !important;
    border-left-color:#22d3ee !important;
    color:#7dd3fc !important;
    transform:translateX(4px) !important;
    box-shadow:inset 0 0 16px rgba(34,211,238,.06),
               0 2px 14px rgba(34,211,238,.08) !important;
}

/* ─ Main text colours ─────────────────────────────────────────────────────── */
.main .block-container { color:#e0eeff; padding-top:1rem; }
h1,h2,h3,h4,h5,h6 { font-family:'Space Grotesk',sans-serif !important; color:#e8f4ff !important; }
p,li,span { color:#cde0f5 !important; }
label { color:#a0c4e8 !important; }

/* ─ Tabs ─ */
.stTabs [data-baseweb="tab-list"] {
    background:rgba(3,10,22,.82); border-radius:10px 10px 0 0; gap:2px;
    border-bottom:1px solid rgba(34,211,238,.10);
}
.stTabs [data-baseweb="tab"] { color:rgba(160,196,232,.70)!important; font-weight:500; font-size:.82rem; padding:.5rem 1rem; transition:all .2s; }
.stTabs [aria-selected="true"] { color:#7dd3fc!important; border-bottom:2px solid #7dd3fc!important; background:rgba(21,101,192,.12)!important; }
.stTabs [data-baseweb="tab-panel"] { background:transparent; padding:.5rem 0; }

/* ─ Expander ─ */
.streamlit-expanderHeader { background:rgba(3,10,22,.72)!important; color:#a0c4e8!important; border-radius:8px; font-size:.84rem; }
.streamlit-expanderContent { background:rgba(3,10,22,.42)!important; border-radius:0 0 8px 8px; }

/* ─ Dataframe / slider / select ─ */
.stDataFrame { background:rgba(3,10,22,.72)!important; border-radius:8px; }
.stSlider [data-testid="stMarkdownContainer"] p { color:#a0c4e8!important; font-size:.83rem; }
.stSelectbox label,.stMultiSelect label { color:#a0c4e8!important; font-size:.83rem!important; }
[data-baseweb="select"] { background:rgba(3,10,22,.80)!important; }
[data-baseweb="select"] * { color:#e0eeff!important; }

/* ─ Code ─ */
.stCode { background:rgba(2,6,18,.88)!important; border:1px solid rgba(34,211,238,.12); border-radius:8px; }

/* ─ Cards ─ */
.d-card {
    background:linear-gradient(135deg,rgba(34,211,238,.055),rgba(10,35,66,.06));
    border:1px solid rgba(130,180,225,.22); border-radius:14px;
    padding:1.3rem 1.5rem; margin-bottom:.9rem; backdrop-filter:blur(10px);
    transition:all .25s;
}
.d-card:hover { border-color:rgba(34,211,238,.28); box-shadow:0 4px 22px rgba(34,211,238,.07); }
.d-card h3 { font-family:'Space Grotesk',sans-serif; font-size:1rem; font-weight:700;
    color:rgba(220,240,255,.95); margin:0 0 .55rem; }
.d-card p,.d-card li { font-size:.84rem; color:rgba(180,215,248,.85); line-height:1.65; }

.d-kpi-row { display:flex; gap:.9rem; flex-wrap:wrap; margin:.7rem 0; }
.d-kpi {
    background:linear-gradient(135deg,rgba(34,211,238,.06),rgba(10,35,66,.05));
    border:1px solid rgba(130,180,225,.22); border-radius:12px;
    padding:1rem 1.3rem; text-align:center; flex:1; min-width:130px;
    backdrop-filter:blur(10px); transition:all .25s;
}
.d-kpi:hover { border-color:rgba(34,211,238,.28); transform:translateY(-2px); box-shadow:0 6px 22px rgba(34,211,238,.07); }
.kv { font-family:'Space Grotesk',sans-serif; font-size:2rem; font-weight:700; line-height:1; }
.kl { font-size:.72rem; color:rgba(160,196,232,.72); margin-top:.4rem; line-height:1.4; }
.kv.b{color:#60c8f2}.kv.g{color:#66bb6a}.kv.a{color:#ffb74d}.kv.r{color:#ef5350}.kv.t{color:#4dd0e1}

.d-ins {
    border-radius:0 10px 10px 0; padding:.85rem 1.1rem; margin:.5rem 0;
    font-size:.84rem; line-height:1.65; border-left:3px solid transparent;
}
.d-ins.b{border-color:#1565c0;background:rgba(21,101,192,.14);color:#b3d4f5;}
.d-ins.g{border-color:#2e7d32;background:rgba(46,125,50,.14);color:#a5d6a7;}
.d-ins.a{border-color:#f57c00;background:rgba(245,124,0,.14);color:#ffcc80;}
.d-ins.t{border-color:#0097a7;background:rgba(0,151,167,.14);color:#80deea;}
.d-ins.r{border-color:#c62828;background:rgba(198,40,40,.14);color:#ef9a9a;}

.sec-hdr {
    font-family:'Space Grotesk',sans-serif; font-size:1.5rem; font-weight:700;
    color:rgba(220,240,255,.96); padding-bottom:.75rem; margin-bottom:1.2rem;
    border-bottom:2px solid rgba(34,211,238,.16);
    display:flex; align-items:center; gap:.6rem;
}
.sec-bar { width:5px; height:28px; border-radius:3px;
    background:linear-gradient(180deg,#22d3ee,#1565c0);
    display:inline-block; flex-shrink:0; }

.badge-strip { display:flex; gap:.5rem; flex-wrap:wrap; margin:.5rem 0; }
.badge {
    display:inline-block; background:rgba(21,101,192,.18);
    border:1px solid rgba(21,101,192,.35); color:#7dd3fc;
    font-size:.68rem; font-weight:700; padding:.2rem .65rem;
    border-radius:20px; letter-spacing:.3px; transition:all .2s;
}
.badge:hover { background:rgba(21,101,192,.28); box-shadow:0 0 10px rgba(125,211,252,.14); }
.badge.g{background:rgba(46,125,50,.18);border-color:rgba(46,125,50,.35);color:#81c784;}
.badge.t{background:rgba(0,151,167,.18);border-color:rgba(0,151,167,.35);color:#4dd0e1;}
.badge.a{background:rgba(245,124,0,.18);border-color:rgba(245,124,0,.35);color:#ffb74d;}

.claim-card {
    background:linear-gradient(135deg,rgba(46,125,50,.06),rgba(10,35,66,.05));
    border:1px solid rgba(130,180,225,.22); border-left:4px solid #2e7d32;
    border-radius:0 12px 12px 0; padding:1rem 1.1rem; margin-bottom:.7rem;
    backdrop-filter:blur(8px); transition:all .25s;
}
.claim-card:hover { border-left-color:#4ade80; transform:translateX(3px); box-shadow:3px 0 18px rgba(74,222,128,.07); }
.claim-num { font-family:'Space Grotesk',sans-serif; font-weight:800; color:#81c784; font-size:1rem; margin-bottom:.3rem; }
.claim-text { font-size:.88rem; font-weight:600; color:rgba(220,240,255,.90); margin-bottom:.3rem; line-height:1.4; }
.claim-src { font-size:.76rem; color:rgba(160,196,232,.70); line-height:1.5; }

.pipeline-step {
    background:linear-gradient(135deg,rgba(34,211,238,.045),rgba(10,35,66,.05));
    border:1px solid rgba(130,180,225,.20); border-radius:10px;
    padding:.8rem 1rem; backdrop-filter:blur(8px); transition:all .25s;
}
.pipeline-step:hover { border-color:rgba(34,211,238,.22); transform:translateY(-2px); box-shadow:0 6px 18px rgba(34,211,238,.05); }
.ps-num { font-family:'Space Grotesk',sans-serif; font-weight:700; color:#60c8f2; font-size:1.1rem; margin-bottom:.2rem; }
.ps-title { font-weight:700; font-size:.88rem; color:rgba(220,240,255,.90); margin-bottom:.2rem; }
.ps-desc { font-size:.79rem; color:rgba(160,196,232,.75); line-height:1.5; }

.code-label {
    font-size:.68rem; font-weight:700; text-transform:uppercase; letter-spacing:.8px;
    color:rgba(160,196,232,.60); margin-bottom:.3rem; display:block;
}

/* ─ Cover Page ───────────────────────────────────────────────────────────────── */
.cover-wrap {
    position:relative; overflow:hidden; border-radius:20px;
    background:linear-gradient(148deg,#030c1a 0%,#091e3a 50%,#030c1a 100%);
    border:1px solid rgba(34,211,238,.18); padding:2.5rem 2.2rem 2rem;
    margin-bottom:1.8rem;
    box-shadow:0 0 90px rgba(34,211,238,.05), 0 24px 64px rgba(0,0,0,.55);
    animation:fadeSlideIn .75s ease both;
}
.cover-orbit {
    position:absolute; top:0; right:-30px;
    width:340px; height:340px; pointer-events:none; opacity:.65;
}
.cor {
    position:absolute; top:50%; left:50%;
    border-radius:50%; border:1px solid transparent;
    animation:orbitRing linear infinite;
}
.cor.cr1 { width:130px;height:130px; margin:-65px 0 0 -65px;
    border-color:rgba(34,211,238,.16); border-top-color:rgba(34,211,238,.55);
    animation-duration:9s; }
.cor.cr2 { width:225px;height:225px; margin:-112px 0 0 -112px;
    border-color:rgba(96,165,250,.10); border-right-color:rgba(96,165,250,.42);
    animation-duration:16s; animation-direction:reverse; }
.cor.cr3 { width:336px;height:336px; margin:-168px 0 0 -168px;
    border-color:rgba(167,243,208,.07); border-bottom-color:rgba(167,243,208,.30);
    animation-duration:26s; }
.csat { position:absolute; width:8px;height:8px; border-radius:50%; top:-4px; left:50%; margin-left:-4px; }
.csat.cs1 { background:#22d3ee; box-shadow:0 0 12px #22d3ee,0 0 24px rgba(34,211,238,.55); }
.csat.cs2 { background:#60a5fa; box-shadow:0 0 12px #60a5fa,0 0 24px rgba(96,165,250,.55); }
.csat.cs3 { background:#a7f3d0; box-shadow:0 0 12px #a7f3d0,0 0 24px rgba(167,243,208,.55); }
.cdot {
    position:absolute; width:13px;height:13px; border-radius:50%;
    top:50%;left:50%; margin:-6.5px 0 0 -6.5px;
    background:#22d3ee; box-shadow:0 0 18px #22d3ee,0 0 36px rgba(34,211,238,.45);
    animation:glowPulse 2s ease-in-out infinite;
}
.cpw {
    position:absolute; top:50%;left:50%;
    width:22px;height:22px; margin:-11px 0 0 -11px;
    border-radius:50%; border:1.5px solid rgba(34,211,238,.55);
    animation:signalPulse 2.8s ease-out infinite;
}
.cpw.p2 { animation-delay:.95s; border-color:rgba(96,165,250,.55); }
.cpw.p3 { animation-delay:1.9s;  border-color:rgba(167,243,208,.45); }
.cover-scan {
    position:absolute; left:0;right:0; height:2px;
    background:linear-gradient(90deg,transparent,rgba(34,211,238,.22),transparent);
    animation:scanLine 7s linear infinite; pointer-events:none;
}
.cover-logo-row {
    display:flex; align-items:center; justify-content:center;
    gap:1.4rem; margin-bottom:1.1rem;
}
.cover-logo-sep { width:1px;height:48px; background:rgba(34,211,238,.18); flex-shrink:0; }
.cover-logo-img { height:52px; object-fit:contain; filter:drop-shadow(0 0 8px rgba(34,211,238,.20)); }
.cover-univ-name {
    font-family:'Space Grotesk',sans-serif;
    font-size:.76rem; font-weight:700; letter-spacing:1.8px;
    text-transform:uppercase; color:rgba(125,211,252,.72);
    text-align:center; margin-bottom:.2rem;
}
.cover-dept-name {
    font-size:.67rem; color:rgba(160,196,232,.52);
    text-align:center; margin-bottom:1.3rem; line-height:1.55;
}
.cover-lab-eyebrow {
    font-family:'Orbitron','Space Grotesk',sans-serif;
    font-size:.60rem; font-weight:700; letter-spacing:4px;
    text-transform:uppercase; color:rgba(34,211,238,.58);
    text-align:center; margin-bottom:.5rem;
    display:flex; align-items:center; justify-content:center; gap:.9rem;
}
.cover-lab-eyebrow::before,.cover-lab-eyebrow::after {
    content:''; flex:1; height:1px; max-width:80px;
}
.cover-lab-eyebrow::before { background:linear-gradient(90deg,transparent,rgba(34,211,238,.35)); }
.cover-lab-eyebrow::after  { background:linear-gradient(90deg,rgba(34,211,238,.35),transparent); }
.cover-lab-name {
    font-family:'Orbitron','Space Grotesk',sans-serif;
    font-size:2.05rem; font-weight:900; text-align:center;
    background:linear-gradient(135deg,#22d3ee 0%,#60a5fa 50%,#a7f3d0 100%);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    background-clip:text; margin-bottom:.65rem; letter-spacing:2.5px;
}
.cover-title-text {
    font-family:'Space Grotesk',sans-serif;
    font-size:1.08rem; font-weight:600; text-align:center;
    color:rgba(220,240,255,.92); margin-bottom:.5rem; line-height:1.55;
}
.cover-course-info {
    font-size:.76rem; color:rgba(160,196,232,.58);
    text-align:center; margin-bottom:1.5rem; line-height:1.55;
}
.cover-overview-box {
    background:rgba(34,211,238,.04); border:1px solid rgba(34,211,238,.10);
    border-radius:10px; padding:.9rem 1.3rem; margin-bottom:1.5rem;
    font-size:.81rem; color:rgba(180,215,248,.80); line-height:1.75; text-align:center;
}
.cover-group-label {
    font-family:'Space Grotesk',sans-serif;
    font-size:.70rem; font-weight:700; letter-spacing:2px;
    text-transform:uppercase; color:rgba(125,211,252,.58);
    text-align:center; margin-bottom:.75rem;
}
.cover-members {
    display:grid; grid-template-columns:repeat(3,1fr); gap:1rem;
    max-width:660px; margin:0 auto;
}
.cmc {
    background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.10);
    border-radius:12px; padding:1rem .9rem; text-align:center;
    display:flex; flex-direction:column; align-items:center; gap:.52rem;
    transition:all .25s; backdrop-filter:blur(10px);
}
.cmc:hover {
    background:rgba(34,211,238,.08); border-color:rgba(34,211,238,.30);
    transform:translateY(-4px); box-shadow:0 10px 28px rgba(34,211,238,.12);
}
.cmc-init {
    width:50px;height:50px; border-radius:50%;
    display:flex; align-items:center; justify-content:center;
    font-family:'Space Grotesk',sans-serif; font-weight:700;
    font-size:.84rem; color:white;
}
.cmc-init.i1 { background:linear-gradient(135deg,#22d3ee,#0ea5e9); box-shadow:0 0 18px rgba(34,211,238,.38); }
.cmc-init.i2 { background:linear-gradient(135deg,#34d399,#059669); box-shadow:0 0 18px rgba(52,211,153,.38); }
.cmc-init.i3 { background:linear-gradient(135deg,#818cf8,#7c3aed); box-shadow:0 0 18px rgba(129,140,248,.38); }
.cmc-name { font-family:'Space Grotesk',sans-serif; font-size:.83rem; font-weight:600; color:rgba(220,240,255,.90); line-height:1.3; }
.cmc-id { font-size:.69rem; color:#67e8f9; font-weight:600; letter-spacing:.9px; }

/* ─ Advanced Pipeline Flow ─────────────────────────────────────────────────── */
.adv-pipeline { font-family:'Space Grotesk',sans-serif; margin:.8rem 0; }
.adv-part-row {
    display:flex; align-items:center; gap:.65rem;
    font-size:.60rem; font-weight:800; letter-spacing:2.8px;
    text-transform:uppercase; margin-bottom:.75rem;
}
.adv-part-line { height:2px; flex:1; border-radius:2px; }
.adv-part-row.p1 { color:#22d3ee; }
.adv-part-row.p1 .adv-part-line { background:linear-gradient(90deg,#22d3ee,transparent); }
.adv-part-row.p2 { color:#4ade80; }
.adv-part-row.p2 .adv-part-line { background:linear-gradient(90deg,#4ade80,transparent); }
.adv-part-row.p3 { color:#f97316; }
.adv-part-row.p3 .adv-part-line { background:linear-gradient(90deg,#f97316,transparent); }

.adv-nodes {
    display:flex; align-items:stretch; margin-bottom:.45rem;
}
.adv-node {
    flex:1; min-width:0;
    background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.09);
    border-radius:10px; padding:.82rem .75rem; text-align:center;
    transition:all .25s; animation:nodeAppear .45s ease both;
}
.adv-node:hover {
    background:rgba(34,211,238,.065); border-color:rgba(34,211,238,.24);
    transform:translateY(-4px); box-shadow:0 10px 28px rgba(34,211,238,.09); z-index:2;
}
.adv-node.c1 { border-top:2.5px solid #22d3ee; }
.adv-node.c2 { border-top:2.5px solid #4ade80; }
.adv-node.c2:hover { background:rgba(74,222,128,.06); border-color:rgba(74,222,128,.24); box-shadow:0 10px 28px rgba(74,222,128,.09); }
.adv-node.c3 { border-top:2.5px solid #f97316; }
.adv-node.c3:hover { background:rgba(249,115,22,.06); border-color:rgba(249,115,22,.24); box-shadow:0 10px 28px rgba(249,115,22,.09); }

.adv-node-icon { font-size:1.25rem; margin-bottom:.35rem; }
.adv-node-title { font-size:.76rem; font-weight:700; color:rgba(220,240,255,.92); margin-bottom:.28rem; line-height:1.3; }
.adv-node-desc  { font-size:.66rem; color:rgba(160,196,232,.65); line-height:1.45; margin-bottom:.3rem; }
.adv-node-out {
    font-size:.60rem; font-weight:700; color:rgba(34,211,238,.72);
    border-top:1px solid rgba(34,211,238,.10); padding-top:.28rem; margin-top:.28rem;
}
.adv-node.c2 .adv-node-out { color:rgba(74,222,128,.72); border-top-color:rgba(74,222,128,.10); }
.adv-node.c3 .adv-node-out { color:rgba(249,115,22,.72); border-top-color:rgba(249,115,22,.10); }

.adv-arr {
    display:flex; align-items:center; justify-content:center;
    width:28px; flex-shrink:0;
    font-size:.95rem; color:rgba(34,211,238,.45); font-weight:700;
}
.adv-arr.a2 { color:rgba(74,222,128,.45); }
.adv-arr.a3 { color:rgba(249,115,22,.45); }

.adv-bridge {
    display:flex; align-items:center; gap:.9rem;
    margin:.35rem 0 .35rem;
    padding:.65rem 1.1rem;
    background:linear-gradient(135deg,rgba(34,211,238,.05),rgba(249,115,22,.05));
    border:1px solid rgba(34,211,238,.12);
    border-left:3px solid #22d3ee; border-right:3px solid #f97316;
    border-radius:8px;
}
.adv-bridge-badge {
    font-size:.58rem; font-weight:800; letter-spacing:1.2px;
    text-transform:uppercase; color:rgba(34,211,238,.80); white-space:nowrap;
}
.adv-bridge-txt { font-size:.73rem; color:rgba(200,228,255,.72); flex:1; line-height:1.5; }
.adv-bridge-icon { font-size:1.1rem; flex-shrink:0; }

/* ─ Hero / Takeaway ─ */
.hero-banner {
    background:linear-gradient(135deg,#030c1a 0%,#0d2040 60%,#061828 100%);
    border:1px solid rgba(34,211,238,.14); border-radius:16px;
    padding:2rem 2.2rem 1.7rem; margin-bottom:1.4rem;
    box-shadow:0 4px 32px rgba(34,211,238,.04);
}
.hero-banner h1 { font-family:'Space Grotesk',sans-serif; font-size:1.8rem; font-weight:800; color:#e8f4ff; margin:0 0 .4rem; line-height:1.2; }
.hero-banner .sub { font-size:.9rem; color:rgba(180,215,248,.80); margin:0 0 .9rem; line-height:1.6; }

.takeaway {
    background:linear-gradient(135deg,#030c1a 0%,#0d2040 100%);
    border:1px solid rgba(34,211,238,.14); border-radius:12px;
    padding:1rem 1.4rem; margin:.8rem 0;
    box-shadow:0 2px 18px rgba(34,211,238,.04);
}
.takeaway .tk-lbl { font-size:.65rem; font-weight:700; text-transform:uppercase;
    letter-spacing:.8px; color:rgba(34,211,238,.5); margin-bottom:.3rem; }
.takeaway .tk-text { font-size:.88rem; line-height:1.6; color:rgba(255,255,255,.88); }
.takeaway .tk-text strong { color:#7dd3fc; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADERS
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_errors():
    return pd.read_csv(os.path.join(DA, "data_errors.csv"))

@st.cache_data(show_spinner=False)
def load_cn0_elev():
    df = pd.read_csv(os.path.join(DA, "data_cn0_elev.csv"))
    const_map = {1:"GPS", 3:"GLONASS", 6:"Galileo", 5:"BeiDou", 4:"QZSS"}
    df["Constellation"] = df["ConstellationType"].map(const_map).fillna("Other")
    return df

@st.cache_data(show_spinner=False)
def load_pu_bands():
    return pd.read_csv(os.path.join(DA, "data_pu_bands.csv"))

@st.cache_data(show_spinner=False)
def load_cn0_const(n=8000):
    df = pd.read_csv(os.path.join(DA, "data_cn0_const.csv"))
    return df.sample(min(n, len(df)), random_state=42).reset_index(drop=True)

@st.cache_data(show_spinner=False)
def load_error_vs_cn0():
    return pd.read_csv(os.path.join(DA, "data_error_vs_cn0.csv"))

@st.cache_data(show_spinner=False)
def load_ml_data():
    df = pd.read_csv(os.path.join(DA, "ml_epoch_data.csv"))
    df["label"] = (df["pos_error_m"] > df["pos_error_m"].median()).astype(int)
    return df

@st.cache_data(show_spinner=False)
def load_txt(filename):
    path = os.path.join(LIT, filename)
    if not os.path.exists(path):
        return f"[File not found: {filename}]"
    with open(path, encoding="utf-8") as f:
        return f.read()

@st.cache_data(show_spinner=False)
def load_cc_txt():
    path = os.path.join(CC, "stage25_course_concepts_map.txt")
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8") as f:
        return f.read()

def fig_path(name):
    return os.path.join(FIG, name)

# ══════════════════════════════════════════════════════════════════════════════
# PLOTLY THEME HELPERS
# ══════════════════════════════════════════════════════════════════════════════

PLOT_BG   = "rgba(10,35,66,0.60)"
PLOT_GRID = "rgba(100,160,218,0.12)"
PLOT_TEXT = "#b3d4f5"
NAVY = "#0a2342"; BLUE = "#1565c0"; TEAL = "#0097a7"
GREEN = "#2e7d32"; AMBER = "#f57c00"; CORAL = "#c62828"; ORANGE = "#e65100"

def apply_dark_theme(fig, title=None, height=420):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PLOT_BG,
        font=dict(family="Inter", color=PLOT_TEXT, size=12),
        title=dict(text=title, font=dict(family="Space Grotesk", size=14, color="#e8f4ff")) if title else {},
        xaxis=dict(gridcolor=PLOT_GRID, linecolor=PLOT_GRID, tickfont=dict(color=PLOT_TEXT)),
        yaxis=dict(gridcolor=PLOT_GRID, linecolor=PLOT_GRID, tickfont=dict(color=PLOT_TEXT)),
        legend=dict(bgcolor="rgba(10,35,66,.55)", bordercolor=PLOT_GRID, font=dict(color=PLOT_TEXT)),
        margin=dict(l=40, r=20, t=45 if title else 20, b=40),
    )
    return fig

def kpi_html(value, label, color_class="b"):
    return f'<div class="d-kpi"><div class="kv {color_class}">{value}</div><div class="kl">{label}</div></div>'

def insight(text, cls="b"):
    return f'<div class="d-ins {cls}">{text}</div>'

def sec_header(icon, title):
    st.markdown(f'<div class="sec-hdr"><span class="sec-bar"></span>{icon} {title}</div>',
                unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ══════════════════════════════════════════════════════════════════════════════

def _b64_img(path, mime="image/png"):
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return f'<img src="data:{mime};base64,{base64.b64encode(f.read()).decode()}" class="cover-logo-img" />'

def page_home():
    logo1_html = _b64_img(os.path.join(BASE, "BUAA.png"), "image/png")
    logo2_html = _b64_img(os.path.join(BASE, "RCSSTEAP.jpg"), "image/jpeg")

    # ── Animated cover ───────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="cover-wrap">
      <!-- Satellite orbit canvas (top-right) -->
      <div class="cover-orbit">
        <div class="cor cr1"><span class="csat cs1"></span></div>
        <div class="cor cr2"><span class="csat cs2"></span></div>
        <div class="cor cr3"><span class="csat cs3"></span></div>
        <div class="cdot"></div>
        <div class="cpw"></div>
        <div class="cpw p2"></div>
        <div class="cpw p3"></div>
      </div>
      <!-- Scan line effect -->
      <div class="cover-scan"></div>

      <!-- Logos -->
      <div class="cover-logo-row">
        {logo1_html if logo1_html else '<div style="width:52px;height:52px"></div>'}
        <div class="cover-logo-sep"></div>
        {logo2_html if logo2_html else '<div style="width:52px;height:52px"></div>'}
      </div>
      <div class="cover-univ-name">Beihang University (BUAA)</div>
      <div class="cover-dept-name">
        Regional Centre for Space Science and Technology Education<br>
        in Asia and the Pacific (China) — RCSSTEAP
      </div>

      <!-- Lab identity -->
      <div class="cover-lab-eyebrow">◆ Final Project · Spring 2026 ◆</div>
      <div class="cover-lab-name">PROJECT RESEARCH LAB</div>
      <div class="cover-title-text">
        AI-Assisted Reliability Assessment of GNSS in Degraded Environments
      </div>
      <div class="cover-course-info">
        Course: <strong style="-webkit-text-fill-color:rgba(125,211,252,.80)">Artificial Intelligence and Advanced Large Models</strong>
        &nbsp;·&nbsp; MASTA Programme &nbsp;·&nbsp; Spring 2026
      </div>
      <div style="text-align:center;margin-bottom:1.2rem">
        <a href="https://github.com/Tevin-Wills/gnss-ai-research-lab" target="_blank"
           style="display:inline-flex;align-items:center;gap:.5rem;
                  text-decoration:none;padding:.38rem .9rem;
                  background:rgba(34,211,238,.07);
                  border:1px solid rgba(34,211,238,.20);
                  border-radius:20px;font-size:.70rem;font-weight:600;
                  color:rgba(125,211,252,.80);letter-spacing:.4px;
                  transition:all .25s;-webkit-text-fill-color:rgba(125,211,252,.80)">
          <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" style="flex-shrink:0;color:rgba(125,211,252,.80)">
            <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38
                     0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13
                     -.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66
                     .07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15
                     -.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27
                     .68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12
                     .51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48
                     0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/>
          </svg>
          github.com/Tevin-Wills/gnss-ai-research-lab
        </a>
      </div>

      <!-- Overview -->
      <div class="cover-overview-box">
        This interactive research lab demonstrates a complete end-to-end AI pipeline applied to
        GNSS reliability prediction in degraded urban environments. Three interconnected experiments —
        <strong style="-webkit-text-fill-color:rgba(34,211,238,.85)">RAG Literature Synthesis</strong>,
        <strong style="-webkit-text-fill-color:rgba(74,222,128,.85)">SDC2023 Dataset Analysis</strong>,
        and <strong style="-webkit-text-fill-color:rgba(249,115,22,.85)">Physics-Informed Neural Network Training</strong> —
        form a unified system that reduces median smartphone positioning error by
        <strong style="-webkit-text-fill-color:#a7f3d0">17.5 %</strong> on real California urban driving data.
      </div>

      <!-- Team -->
      <div class="cover-group-label">★ &nbsp; Group 14 &nbsp; · &nbsp; Research Team &nbsp; ★</div>
      <div class="cover-members">
        <div class="cmc">
          <div class="cmc-init i1">GTM</div>
          <div class="cmc-name">Granny Tlou Molokomme</div>
          <div class="cmc-id">LS2525256</div>
        </div>
        <div class="cmc">
          <div class="cmc-init i2">LM</div>
          <div class="cmc-name">Letsoalo Maile</div>
          <div class="cmc-id">LS2525231</div>
        </div>
        <div class="cmc">
          <div class="cmc-init i3">LTM</div>
          <div class="cmc-name">Lemalasia Tevin Muchera</div>
          <div class="cmc-id">LS2525229</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── KPIs ─────────────────────────────────────────────────────────────────
    st.markdown('<div class="d-kpi-row">' +
        kpi_html("685,524", "Raw GNSS signal observations<br>12 characterisation sessions", "b") +
        kpi_html("13", "Papers synthesised via RAG<br>8 anchor + 5 second-tier", "t") +
        kpi_html("24,636", "Labelled ML epochs<br>15 urban driving sessions", "g") +
        kpi_html("4", "Cross-paper confirmed claims<br>from NotebookLM synthesis", "a") +
        kpi_html("0.742", "Best ROC-AUC (PINN)<br>on 6,159 test epochs", "t") +
        kpi_html("−17.5%", "Median positioning error<br>reduction (MLP, 3.18→2.63 m)", "g") +
    '</div>', unsafe_allow_html=True)

    st.markdown("---")

    # ── Advanced End-to-End Pipeline ─────────────────────────────────────────
    sec_header("🔬", "End-to-End Research Pipeline")

    def node(icon, title, desc, out, cls):
        return f"""<div class="adv-node {cls}">
          <div class="adv-node-icon">{icon}</div>
          <div class="adv-node-title">{title}</div>
          <div class="adv-node-desc">{desc}</div>
          <div class="adv-node-out">▶ {out}</div>
        </div>"""

    def arr(cls=""): return f'<div class="adv-arr {cls}">›</div>'

    st.markdown(f"""
    <div class="adv-pipeline">

      <!-- PART 1 -->
      <div class="adv-part-row p1">
        <span>Part 1</span>
        <div class="adv-part-line"></div>
        <span>RAG Literature Synthesis &nbsp;·&nbsp; Session 8</span>
      </div>
      <div class="adv-nodes">
        {node("📄","Corpus Assembly","13 peer-reviewed GNSS papers uploaded to NotebookLM (8 anchor + 5 second-tier)","Structured Knowledge Base","c1")}
        {arr()}
        {node("🔍","Stage Queries (1–6)","Systematic prompting: failure factors, AI method table, paper role map, course concept map","6 Stage Outputs","c1")}
        {arr()}
        {node("🔗","Cross-Paper Verification","Claims confirmed by ≥ 2 independent papers from different authors and datasets","4 Confirmed Claims","c1")}
        {arr()}
        {node("📋","Writing Control Sheet","RQs finalised, core argument locked, citation anchors set, contribution statement drafted","Research Framework","c1")}
      </div>

      <!-- PART 2 -->
      <div class="adv-part-row p2" style="margin-top:.9rem">
        <span>Part 2</span>
        <div class="adv-part-line"></div>
        <span>Dataset Analysis &nbsp;·&nbsp; SDC2023</span>
      </div>
      <div class="adv-nodes">
        {node("📡","Raw Data Ingestion","685,524 GNSS signal rows from 12 SDC2023 California driving sessions loaded","Raw Observations","c2")}
        {arr("a2")}
        {node("⚙️","Preprocessing Pipeline","WLS position vs ground truth matched, 3-D error computed, epoch-level aggregation","20,886 Error Epochs","c2")}
        {arr("a2")}
        {node("🧮","Feature Engineering","11 epoch features: C/N₀ stats, elevation angles, satellite counts, pseudorange uncertainty","11 ML Features","c2")}
        {arr("a2")}
        {node("📐","Physics Quantification","Elevation-band pseudorange uncertainty ratios measured from data (not assumed)","Physics Weights","c2")}
      </div>

      <!-- Physics Bridge -->
      <div class="adv-bridge">
        <div class="adv-bridge-icon">⚡</div>
        <div>
          <div class="adv-bridge-badge">Physics Bridge — Part 2 ➜ Part 3</div>
          <div class="adv-bridge-txt">
            Measured elevation-uncertainty ratios become PINN loss weights:
            &lt;15° = 4.0 &nbsp;·&nbsp; 15–45° = 2.0 &nbsp;·&nbsp; &gt;45° = 1.0
            — a <em>data-driven prior</em>, not an arbitrary choice
          </div>
        </div>
        <div class="adv-bridge-icon">🛰️</div>
      </div>

      <!-- PART 3 -->
      <div class="adv-part-row p3" style="margin-top:.9rem">
        <span>Part 3</span>
        <div class="adv-part-line"></div>
        <span>ML Experiment: MLP + PINN &nbsp;·&nbsp; Session 3</span>
      </div>
      <div class="adv-nodes">
        {node("🗂️","Data Preparation","24,636 labelled epochs · 75/25 stratified split · StandardScaler normalisation","18,477 Train / 6,159 Test","c3")}
        {arr("a3")}
        {node("🔵","MLP Baseline","3-layer feedforward (64→32→16·ReLU) · Binary CE loss · Adam · Early stopping","Accuracy 67.1%, AUC 0.732","c3")}
        {arr("a3")}
        {node("🟠","PINN Extension","Same backbone + physics loss term: λ=0.25 × MSE(σ(logit), σ(6·(risk−0.55)))","Accuracy 67.1%, AUC 0.742","c3")}
        {arr("a3")}
        {node("📍","Error Reduction","Physics-risk threshold filters epochs · retained set evaluated against ground truth","−17.5% median · −29% p95","c3")}
      </div>

    </div>
    """, unsafe_allow_html=True)

    st.markdown(insight(
        "<b>Physics Bridge (Part 2 → Part 3):</b> The elevation-uncertainty ratios "
        "measured from SDC2023 data (median pseudorange uncertainty 3.9 m at &lt;15° vs 2.4 m at &gt;60°) "
        "directly set the PINN loss weights — below 15°=4.0, 15–45°=2.0, above 45°=1.0. "
        "This is not an arbitrary design choice: it is a <em>measured, data-driven prior</em> "
        "embedded as a differentiable constraint.", "t"), unsafe_allow_html=True)

    st.markdown("---")

    # ── Research questions ───────────────────────────────────────────────────
    sec_header("❓", "Research Questions")
    q1, q2 = st.columns(2)
    q3, q4 = st.columns(2)
    for col, rq, ev in [
        (q1, "RQ1 — Urban degradation mechanisms",
         "How do dense urban factors + smartphone hardware limits combine to degrade GNSS reliability?"),
        (q2, "RQ2 — Inadequacy of single-feature metrics",
         "Why are C/N0-only thresholds and geometric baselines insufficient for NLOS classification?"),
        (q3, "RQ3 — ML vs traditional filters",
         "To what extent do multi-feature ML architectures outperform traditional stochastic filters?"),
        (q4, "RQ4 — Down-weighting vs exclusion",
         "How does retaining and down-weighting NLOS signals preserve geometry vs outright exclusion?"),
    ]:
        with col:
            st.markdown(f"""<div class="d-card">
            <h3>🔎 {rq}</h3>
            <p>{ev}</p>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: LAB 1 — RAG
# ══════════════════════════════════════════════════════════════════════════════

PAPERS = [
    {"tier":"Anchor","paper":"Sun et al. 2020 — GBDT Classifier","method":"Gradient Boosting DT",
     "role":"AI method · baseline","claim":"GBDT achieves 89% classification accuracy using C/N0 + pseudorange residuals + elevation"},
    {"tier":"Anchor","paper":"Sun et al. 2021 — ML GPS Code Phase","method":"GBDT (regression)",
     "role":"AI method · urban degradation","claim":"Directly predicting pseudorange error magnitude via GBDT improves 3-D positioning by >70%"},
    {"tier":"Anchor","paper":"Li et al. 2024 — PPP-RTK MLP","method":"MLP / ANN",
     "role":"AI method · urban degradation","claim":"MLP-based NLOS detector in stochastic weighting enhances PPP-RTK availability in dense urban settings"},
    {"tier":"Anchor","paper":"Huang et al. 2025 — GA-BPNN Smartphone","method":"GA-optimised BPNN",
     "role":"Smartphone GNSS · AI method","claim":"GA-BPNN reduces dynamic smartphone 3-D error from ~25 m to under 4 m"},
    {"tier":"Anchor","paper":"Lyu & Gao 2020 — LOS/NLOS Classifier","method":"SVM",
     "role":"Urban degradation · AI method","claim":"SVM + Huber M-estimator enables accurate 3D shadow matching in deep urban canyons"},
    {"tier":"Anchor","paper":"Anchor 7 — CNN-VMD NLOS Smartphone","method":"CNN + VMD",
     "role":"Smartphone GNSS · AI method","claim":"NLOS errors concentrate at ~0.01 Hz — CNN detects, VMD isolates and removes"},
    {"tier":"Anchor","paper":"Gupta & Gao 2024 — Reliable Localisation","method":"Particle Filter + GMM",
     "role":"Reliability & integrity","claim":"Particle filter with GMM captures multimodal uncertainty for integrity monitoring under multiple faults"},
    {"tier":"Anchor","paper":"Systematic Review (Anchor 8)","method":"Survey",
     "role":"Problem framing · discussion","claim":"ML techniques consistently outperform traditional non-ML baselines across GNSS applications (2000–2021)"},
    {"tier":"Second-tier","paper":"Yozevitch et al. 2016 — Robust LOS/NLOS","method":"C4.5 Decision Tree",
     "role":"Historical foundation","claim":"C4.5 tree showed C/N0 thresholds alone are flawed — NLOS signals can have high C/N0"},
    {"tier":"Second-tier","paper":"GNSS Smartphones Positioning Review","method":"Survey",
     "role":"Hardware limitations","claim":"Smartphone linear polarization + duty-cycling: hardware ceilings algorithms cannot fully overcome"},
    {"tier":"Second-tier","paper":"3D Mapping Aided GNSS (AARP)","method":"Ray-tracing + AARP",
     "role":"Geometry baseline","claim":"AARP achieves 90% reduction in computational load vs full ray-tracing, within 5 m accuracy"},
    {"tier":"Second-tier","paper":"ANFIS GPS Classification","method":"PCA + ANFIS",
     "role":"Hybrid ML baseline","claim":"Second derivative of pseudorange is significantly noisier for NLOS signals — usable as feature"},
    {"tier":"Second-tier","paper":"PDR/GNSS Integration","method":"Factor Graph + IMU",
     "role":"Future work / fallback","claim":"FGO couples AI-corrected GNSS with IMU for complete signal outage survival"},
]

CLAIMS = [
    {"num":"①","title":"C/N0-only is fundamentally inadequate in urban canyons",
     "detail":"Modern glass/steel buildings reflect signals with high strength — NLOS signals bypass C/N0 thresholds. Multi-feature fusion (C/N0 + pseudorange residuals + elevation) is required.",
     "papers":"Sun 2020, Sun 2021, Lyu & Gao 2020, CNN-VMD (Anchor 7)","count":4},
    {"num":"②","title":"Excluding NLOS signals can degrade geometry and reduce accuracy",
     "detail":"Urban canyons restrict satellite visibility. Removing NLOS signals spikes PDOP and destabilises the position matrix — worse than the NLOS error itself. Down-weighting is superior.",
     "papers":"Sun 2020, Sun 2021, Li 2024","count":3},
    {"num":"③","title":"ML consistently outperforms traditional statistical filters for non-Gaussian errors",
     "detail":"GBDT/CNN/SVM/Particle Filters map nonlinear multipath/NLOS better than traditional physical/stochastic models (e.g., Kalman filter, RAIM).",
     "papers":"Systematic Review, Huang 2025, Sun 2021, Gupta & Gao 2024","count":4},
    {"num":"④","title":"Smartphone GNSS has distinct, more severe hardware degradation",
     "detail":"Linear polarization (vs circular in geodetic receivers), duty-cycling, ~10 dB-Hz lower C/N0. Algorithms must be smartphone-specific; geodetic-derived models underperform.",
     "papers":"Huang 2025, CNN-VMD Anchor 7","count":2},
]

STAGES = [
    ("Stage 1 — Anchor Synthesis", "stage1_anchor_synthesis.txt",
     "8 anchor papers queried in NotebookLM: failure factors, AI methods, key findings, cross-paper claims"),
    ("Stage 2 — Paper Role Map", "stage2_paper_role_map.txt",
     "Each paper assigned a primary role, secondary role, target section, and most citable claim"),
    ("Stage 2.5 — Course Concepts Map", "stage25_course_concepts_map.txt" if os.path.exists(
        os.path.join(CC,"stage25_course_concepts_map.txt")) else None,
     "Each AI method mapped to the course session that introduced it"),
    ("Stage 5 — Second-Tier Synthesis", "stage5_second_tier_synthesis.txt",
     "5 second-tier papers added: historical context, hardware limits, non-AI baselines, future work"),
    ("Stage 6 — Writing Control Sheet", "stage6_writing_control_sheet.txt",
     "Final project objective, refined RQs, core argument, contribution statement, citation anchors"),
]

def page_rag():
    sec_header("📚", "Lab 1 — RAG Literature Synthesis")
    st.markdown(insight(
        "<b>Session 8 — Retrieval-Augmented Generation:</b> NotebookLM acts as a RAG system — "
        "it retrieves and synthesises evidence grounded exclusively in the 13 uploaded papers. "
        "No hallucination risk; every claim is traceable to a specific source.", "b"),
        unsafe_allow_html=True)

    tab_pipeline, tab_papers, tab_stages, tab_claims = st.tabs([
        "⚙️ Pipeline", "📄 Papers (13)", "📋 Stage Outputs", "✅ Confirmed Claims"
    ])

    # ── Tab A: Pipeline ──────────────────────────────────────────────────────
    with tab_pipeline:
        st.markdown("### How the RAG Pipeline Was Executed")
        steps = [
            ("1","Corpus Assembly","8 anchor papers + 5 second-tier papers uploaded to NotebookLM as PDF sources. Each paper selected to represent a distinct AI method or GNSS problem facet."),
            ("2","Stage 1 Query — Anchor Synthesis","Prompted: recurring failure factors · AI methods table · most important findings · cross-paper confirmed claims. Output: stage1_anchor_synthesis.txt"),
            ("3","Stage 2 Query — Role Map","Each anchor paper assigned: primary role · secondary role · target section in paper · most citable claim. Output: stage2_paper_role_map.txt"),
            ("4","Stage 2.5 — Course Concepts","AI methods from literature mapped to course sessions (GBDT/SVM→Session 3, RAG→Session 8, Pipeline→Session 9). Output: stage25_course_concepts_map.txt"),
            ("5","Dataset Analysis (Part 2)","685,524 signal observations analysed independently. Figures generated. Physics bridge weights derived from data."),
            ("6","Stage 5 — Second-Tier Synthesis","5 second-tier papers added. Historical context, hardware limits, non-AI fallbacks synthesised. Output: stage5_second_tier_synthesis.txt"),
            ("7","Stage 6 — Writing Control Sheet","Final RQs refined, core argument drafted, citation anchors locked, contribution statement finalised. Output: stage6_writing_control_sheet.txt"),
            ("8","ML Experiment (Part 3)","MLP and PINN trained on 24,636 epochs. Physics weights from Step 5 embedded in PINN loss. Results evaluated and figures generated."),
        ]
        for i in range(0, len(steps), 2):
            c1, c2 = st.columns(2)
            for col, step in zip([c1, c2], steps[i:i+2]):
                with col:
                    st.markdown(f"""<div class="pipeline-step" style="margin-bottom:.6rem">
                    <div class="ps-num">Step {step[0]}</div>
                    <div class="ps-title">{step[1]}</div>
                    <div class="ps-desc">{step[2]}</div>
                    </div>""", unsafe_allow_html=True)

        st.markdown(insight(
            "<b>Why RAG (not a general AI query)?</b> Standard AI assistants hallucinate citations. "
            "NotebookLM's RAG constraint ensures every synthesis claim is grounded in an uploaded source. "
            "The notebook ID <code>8b4a2508-193f-4ac4-874c-bf6b7182972b</code> is the auditable record.", "t"),
            unsafe_allow_html=True)

    # ── Tab B: Papers ────────────────────────────────────────────────────────
    with tab_papers:
        st.markdown("### Full Paper Repository — 13 Sources")
        df_papers = pd.DataFrame(PAPERS)

        col_tier, col_method = st.columns([1, 2])
        with col_tier:
            tier_filter = st.selectbox("Filter by tier", ["All", "Anchor", "Second-tier"])
        with col_method:
            methods = ["All"] + sorted(df_papers["method"].unique().tolist())
            method_filter = st.selectbox("Filter by method", methods)

        mask = pd.Series([True] * len(df_papers))
        if tier_filter != "All":
            mask &= df_papers["tier"] == tier_filter
        if method_filter != "All":
            mask &= df_papers["method"] == method_filter

        show_df = df_papers[mask][["tier", "paper", "method", "role"]].reset_index(drop=True)
        show_df.columns = ["Tier", "Paper", "Method", "Role"]
        st.dataframe(show_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("#### Most Citable Claims (by paper)")
        for row in df_papers[mask].itertuples():
            with st.expander(f"[{row.tier}] {row.paper}"):
                st.markdown(f"**Method:** {row.method}")
                st.markdown(f"**Role in project:** {row.role}")
                st.markdown(f"**Most citable claim:** *{row.claim}*")

        # Tier breakdown pie chart
        tier_counts = df_papers["tier"].value_counts()
        fig_pie = go.Figure(go.Pie(
            labels=tier_counts.index, values=tier_counts.values,
            hole=.55,
            marker=dict(colors=[BLUE, TEAL]),
            textfont=dict(color="#e0eeff"),
        ))
        apply_dark_theme(fig_pie, "Paper Corpus: Tier Breakdown", height=300)
        fig_pie.update_layout(showlegend=True)
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── Tab C: Stage Outputs ─────────────────────────────────────────────────
    with tab_stages:
        st.markdown("### Actual NotebookLM Stage Outputs")
        st.markdown(insight(
            "These are the raw synthesis files produced by NotebookLM during the research process. "
            "Each is the direct output of a structured query, saved as a project stage document.", "g"),
            unsafe_allow_html=True)

        stage_names = [s[0] for s in STAGES]
        selected = st.selectbox("Select stage output to inspect", stage_names)
        chosen = next(s for s in STAGES if s[0] == selected)

        st.markdown(f'<div class="d-ins b"><b>{chosen[0]}</b><br>{chosen[2]}</div>',
                    unsafe_allow_html=True)

        filename = chosen[1]
        if filename is None:
            txt = load_cc_txt()
        elif filename == "stage25_course_concepts_map.txt":
            txt = load_cc_txt()
        else:
            txt = load_txt(filename)

        with st.expander("📄 View full stage output", expanded=True):
            st.text(txt)

    # ── Tab D: Confirmed Claims ──────────────────────────────────────────────
    with tab_claims:
        st.markdown("### 4 Cross-Paper Confirmed Claims")
        st.markdown(insight(
            "A claim is 'confirmed' when two or more independent anchor papers reach the same conclusion "
            "from different data, methods, and environments — the RAG pipeline's most valuable output.", "g"),
            unsafe_allow_html=True)

        for cl in CLAIMS:
            st.markdown(f"""<div class="claim-card">
            <div class="claim-num">Claim {cl['num']} — {cl['title']}</div>
            <div class="claim-text">{cl['detail']}</div>
            <div class="claim-src">Supporting papers: {cl['papers']}</div>
            </div>""", unsafe_allow_html=True)

            # Support bar
            support_pct = min(cl["count"] / 8 * 100, 100)
            fig_bar = go.Figure(go.Bar(
                x=[support_pct], y=[""], orientation="h",
                marker_color=GREEN, width=[0.4],
                text=[f"{cl['count']} of 8 anchor papers"], textposition="outside",
                textfont=dict(color=PLOT_TEXT, size=11),
            ))
            fig_bar.add_shape(type="line", x0=100, x1=100, y0=-0.5, y1=0.5,
                              line=dict(color=PLOT_GRID, width=1, dash="dot"))
            apply_dark_theme(fig_bar, height=80)
            fig_bar.update_layout(
                xaxis=dict(range=[0, 110], showticklabels=False, showgrid=False),
                yaxis=dict(showticklabels=False, showgrid=False),
                margin=dict(l=10, r=10, t=5, b=5),
                showlegend=False,
            )
            st.plotly_chart(fig_bar, use_container_width=True, key=f"claim_bar_{cl['num']}")
            st.markdown("")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: LAB 2 — DATA ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def physics_risk_score(n_sats, n_below15, n_above45):
    n = max(n_sats, 1)
    mid = max(n - n_below15 - n_above45, 0)
    weighted = n_below15 * 4.0 + mid * 2.0 + n_above45 * 1.0
    return weighted / (n * 4.0)

def page_data():
    sec_header("📊", "Lab 2 — Dataset Analysis")

    # Dataset overview bar
    st.markdown('<div class="d-kpi-row">' +
        kpi_html("685,524", "Raw GNSS signal rows<br>12 sessions", "b") +
        kpi_html("20,886", "Error epochs matched<br>to ground truth", "t") +
        kpi_html("20", "Unique smartphone<br>devices", "g") +
        kpi_html("GPS 44%<br>Gal 36%<br>GLO 21%", "Constellation<br>mix", "a") +
        kpi_html("167 m", "Max recorded<br>positioning error", "r") +
    '</div>', unsafe_allow_html=True)

    with st.expander("⚙️ View preprocessing pipeline (precompute_data.py)"):
        st.markdown("**Step 1 — Load raw GNSS and ground-truth from 12 sessions:**")
        st.code("""sessions = glob.glob(BASE + r'\\*\\*')[:12]
for sess in sessions:
    g = pd.read_csv(os.path.join(sess,'device_gnss.csv'))
    t = pd.read_csv(os.path.join(sess,'ground_truth.csv'))
    # Convert ground truth LLH → ECEF, merge on utcTimeMillis ±1000 ms
    # Compute 3-D WLS error = sqrt((Xwls-Xgt)² + (Ywls-Ygt)² + (Zwls-Zgt)²)""", language="python")
        st.markdown("**Step 2 — Aggregate to per-epoch features:**")
        st.code("""gnss_raw = gnss[gnss['MessageType'] == 'Raw']
# Epoch aggregation (per utcTimeMillis):
#   mean_cn0, cn0_std, min_elevation, mean_elevation
#   n_sats, n_low_elev (<20°), n_low_cn0 (<25 dB-Hz)
#   mean_pr_unc, frac_gps, frac_galileo
#   physics_risk (elevation-weighted uncertainty score)""", language="python")
        st.markdown("**Step 3 — Export lightweight CSVs for the dashboard:**")
        st.code("""data_errors.csv        # 20,886 epoch errors
data_cn0_elev.csv      # 10,000 sampled C/N0 vs elevation points
data_pu_bands.csv      # percentiles by 5 elevation bands
data_cn0_const.csv     # all 685,524 C/N0 observations by constellation
data_error_vs_cn0.csv  # per-epoch error vs mean_cn0 and sv_count""", language="python")

    tab_explorer, tab_err, tab_cn0, tab_pu, tab_ev = st.tabs([
        "🗂️ Data Explorer", "📉 Positioning Errors", "📡 C/N0 vs Elevation",
        "⚖️ Pseudorange + Physics Bridge", "🔗 Error vs Features"
    ])

    # ── Tab A: Explorer ──────────────────────────────────────────────────────
    with tab_explorer:
        st.markdown("### Raw Data Sample")
        err = load_errors()
        cn0 = load_cn0_elev()

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**data_errors.csv** — positioning error per epoch")
            st.dataframe(err.head(20).round(3), use_container_width=True, hide_index=True)
            st.caption(f"Total rows: {len(err):,} | Columns: {list(err.columns)}")
        with c2:
            st.markdown("**data_cn0_elev.csv** — C/N0 and elevation per signal observation")
            st.dataframe(cn0.head(20).round(2), use_container_width=True, hide_index=True)
            st.caption(f"Total rows: {len(cn0):,} | Columns: {list(cn0.columns)}")

        st.markdown("---")
        st.markdown("### Variable Guide (from Stage 3 dataset inventory)")
        var_guide = {
            "Cn0DbHz": ("Carrier-to-noise ratio (dB-Hz)", "14.2 – 48.4", "Primary signal quality indicator. High C/N0 ≠ LOS (key RAG finding)."),
            "SvElevationDegrees": ("Satellite elevation angle (°)", "0.3 – 83.4", "Low elevation (<15°) strongly linked to multipath and NLOS."),
            "RawPseudorangeUncertaintyMeters": ("Pseudorange measurement uncertainty (m)", "0.6 – 24", "Reliability flag: high uncertainty = degraded signal."),
            "ConstellationType": ("Constellation ID", "1=GPS, 3=GLONASS, 6=Galileo", "Used to compute frac_gps, frac_galileo features."),
            "WlsPosition[XYZ]": ("Smartphone WLS position in ECEF (m)", "—", "Compared to ground truth to compute positioning error."),
            "pos_error_m (derived)": ("3-D WLS positioning error vs ground truth (m)", "0 – 167", "Label computed from this: error > median → high-risk."),
        }
        for var, (desc, rng, note) in var_guide.items():
            with st.expander(f"**{var}** — {desc}"):
                st.markdown(f"- **Range:** {rng}")
                st.markdown(f"- **Note:** {note}")

    # ── Tab B: Positioning Errors ────────────────────────────────────────────
    with tab_err:
        st.markdown("### Positioning Error Distribution — 12 Sessions")
        err = load_errors()

        col_ctrl, col_stat = st.columns([2, 1])
        with col_ctrl:
            cap = st.slider("Display cap (m) — filters tail for readability", 5, 60, 20, 1,
                            key="err_cap")
            bins = st.slider("Histogram bin width (m)", 0.1, 2.0, 0.25, 0.05, key="err_bins")
        with col_stat:
            sub = err[err["error_m"] <= cap]
            med_val = float(err["error_m"].median())
            p95_val = float(err["error_m"].quantile(0.95))
            st.markdown('<div class="d-kpi-row" style="flex-direction:column;gap:.5rem">' +
                kpi_html(f"{med_val:.2f} m", "Median (12-session)", "b") +
                kpi_html(f"{p95_val:.2f} m", "p95 (12-session)", "a") +
                kpi_html(f"{float(err['error_m'].max()):.0f} m", "Maximum error", "r") +
            '</div>', unsafe_allow_html=True)

        bin_edges = np.arange(0, cap + bins, bins)
        counts, edges = np.histogram(err[err["error_m"] <= cap]["error_m"].values, bins=bin_edges)
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=(edges[:-1] + edges[1:]) / 2, y=counts,
            marker_color=BLUE, marker_opacity=0.78, name="Epoch count",
            hovertemplate="Error: %{x:.2f} m<br>Count: %{y}<extra></extra>",
        ))
        fig.add_vline(x=3.07, line_color=TEAL, line_dash="dash", line_width=2,
                      annotation_text="12-session median 3.07 m", annotation_font_color=TEAL,
                      annotation_position="top right")
        fig.add_vline(x=3.18, line_color=AMBER, line_dash="dot", line_width=2,
                      annotation_text="ML label threshold 3.18 m", annotation_font_color=AMBER,
                      annotation_position="top left")
        apply_dark_theme(fig, "Smartphone WLS Positioning Error Distribution (12 sessions, California)", 420)
        fig.update_layout(xaxis_title="Positioning Error (m)", yaxis_title="Epoch Count",
                          bargap=0.05)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(insight(
            "<b>Key observation:</b> Right-skewed distribution typical of degraded urban environments. "
            "Median ~3 m reflects acceptable open-sky performance, but the long tail (extending to 167 m) "
            "shows intermittent severe degradation from signal blockage, multipath, and NLOS. "
            "Nearly 1 in 20 epochs has error &gt;9 m — a direct reliability concern.", "b"),
            unsafe_allow_html=True)
        st.markdown(insight(
            "<b>Why this validates the ML approach:</b> The distribution is non-Gaussian. "
            "Traditional statistical filters assume Gaussian errors — they fail at the tail. "
            "ML classifiers learn the nonlinear boundary directly from data (RAG Claim ③).", "g"),
            unsafe_allow_html=True)

    # ── Tab C: C/N0 vs Elevation ─────────────────────────────────────────────
    with tab_cn0:
        st.markdown("### Signal Strength (C/N0) vs Satellite Elevation")
        cn0 = load_cn0_elev()

        c1, c2, c3 = st.columns([1.5, 1.5, 1])
        with c1:
            elev_thr = st.slider("NLOS zone threshold (°)", 5, 30, 15, 1, key="cn0_ethr")
        with c2:
            consts = st.multiselect("Constellations", ["GPS","Galileo","GLONASS"],
                                    default=["GPS","Galileo","GLONASS"], key="cn0_const")
        with c3:
            sample_n = st.slider("Points shown", 1000, 10000, 5000, 500, key="cn0_n")

        sub = cn0[cn0["Constellation"].isin(consts)] if consts else cn0
        sub = sub.sample(min(sample_n, len(sub)), random_state=42)

        col_map = {"GPS": BLUE, "Galileo": ORANGE, "GLONASS": GREEN}
        fig = go.Figure()
        for c_name, c_col in col_map.items():
            s = sub[sub["Constellation"] == c_name]
            if len(s) == 0:
                continue
            fig.add_trace(go.Scatter(
                x=s["SvElevationDegrees"], y=s["Cn0DbHz"],
                mode="markers", marker=dict(color=c_col, size=3, opacity=0.45),
                name=c_name,
                hovertemplate=f"{c_name}<br>Elev: %{{x:.1f}}°<br>C/N0: %{{y:.1f}} dB-Hz<extra></extra>",
            ))
        fig.add_vline(x=elev_thr, line_color=CORAL, line_dash="dash", line_width=2,
                      annotation_text=f"NLOS zone: <{elev_thr}°",
                      annotation_font_color=CORAL)
        fig.add_hline(y=25, line_color=AMBER, line_dash="dot", line_width=1.5,
                      annotation_text="Weak signal: 25 dB-Hz",
                      annotation_font_color=AMBER, annotation_position="bottom right")
        apply_dark_theme(fig, "C/N0 vs Satellite Elevation — Signal Quality Map", 440)
        fig.update_layout(xaxis_title="Elevation Angle (°)", yaxis_title="C/N0 (dB-Hz)")

        # Live stat
        below = sub[sub["SvElevationDegrees"] < elev_thr]
        high_cn0_below = below[below["Cn0DbHz"] > 30]
        st.plotly_chart(fig, use_container_width=True)

        c1s, c2s, c3s = st.columns(3)
        with c1s:
            st.metric("Signals below threshold", f"{len(below):,}", f"{len(below)/len(sub)*100:.1f}% of shown")
        with c2s:
            st.metric("High C/N0 despite low elevation", f"{len(high_cn0_below):,}",
                      f"{len(high_cn0_below)/max(len(below),1)*100:.1f}% of below-threshold")
        with c3s:
            st.metric("Mean C/N0 below threshold", f"{below['Cn0DbHz'].mean():.1f} dB-Hz" if len(below) else "—")

        st.markdown(insight(
            f"<b>RAG Claim ① confirmed:</b> {len(high_cn0_below):,} signals below {elev_thr}° elevation "
            "still show C/N0 &gt;30 dB-Hz — consistent with building reflections. "
            "A simple C/N0 threshold would pass these NLOS signals as reliable. "
            "Multi-feature classification is required.", "r"), unsafe_allow_html=True)

    # ── Tab D: Pseudorange Uncertainty + Physics Bridge ──────────────────────
    with tab_pu:
        st.markdown("### Pseudorange Uncertainty by Elevation Band")
        pu = load_pu_bands()

        # Box-style chart from percentile data
        bands_order = ["<15 deg (High Risk)","15-30 deg","30-45 deg","45-60 deg",">60 deg (Low Risk)"]
        band_colors = [CORAL, AMBER, BLUE, TEAL, GREEN]
        weights = [4.0, 3.0, 2.0, 1.5, 1.0]

        fig = go.Figure()
        for band, col, w in zip(bands_order, band_colors, weights):
            bd = pu[pu["band"] == band]
            p = {int(r["percentile"]): float(r["value"]) for _, r in bd.iterrows()}
            fig.add_trace(go.Box(
                name=band.replace(" deg", "°"),
                q1=[p.get(25, 0)], median=[p.get(50, 0)], q3=[p.get(75, 0)],
                lowerfence=[p.get(10, 0)], upperfence=[p.get(90, 0)],
                marker_color=col,
                line_color=col,
                boxmean=False,
                hovertemplate=(
                    f"<b>{band}</b><br>"
                    f"p10: {p.get(10,0):.2f} m<br>p25: {p.get(25,0):.2f} m<br>"
                    f"<b>Median: {p.get(50,0):.2f} m</b><br>"
                    f"p75: {p.get(75,0):.2f} m<br>p90: {p.get(90,0):.2f} m<extra></extra>"
                ),
            ))
        apply_dark_theme(fig, "Pseudorange Measurement Uncertainty by Elevation Band (SDC2023)", 420)
        fig.update_layout(yaxis_title="Pseudorange Uncertainty (m)",
                          xaxis_title="Elevation Band",
                          showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        # Band stat table
        tbl_rows = []
        for band, col_h, w in zip(bands_order, band_colors, weights):
            bd = pu[pu["band"] == band]
            p = {int(r["percentile"]): float(r["value"]) for _, r in bd.iterrows()}
            tbl_rows.append({"Elevation Band": band.replace(" deg","°"),
                             "Median PU (m)": round(p.get(50,0),2),
                             "p75 PU (m)": round(p.get(75,0),2),
                             "PINN Weight": w})
        st.dataframe(pd.DataFrame(tbl_rows), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("### ⚡ Physics Bridge — From Data to PINN Loss Weight")
        st.markdown(insight(
            "<b>This is the direct link between Part 2 (Data Analysis) and Part 3 (PINN).</b> "
            "The elevation-uncertainty gradient measured above is not just a chart — it is the "
            "data-driven prior embedded as a differentiable constraint in the PINN training loss.", "t"),
            unsafe_allow_html=True)

        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**PINN physics risk formula:**")
            st.latex(r"\text{risk} = \frac{n_{<15°} \times 4.0 + n_{15-45°} \times 2.0 + n_{>45°} \times 1.0}{n_{total} \times 4.0}")
            st.latex(r"L_{PINN} = L_{CE} + 0.25 \times \text{MSE}\!\left(\sigma(\text{logit}),\ \sigma(6 \cdot (\text{risk} - 0.55))\right)")

        with c2:
            st.markdown("**Live physics_risk calculator:**")
            n_total = st.number_input("Total satellites (n_sats)", 3, 30, 12, key="pr_n")
            n_lo = st.number_input("Satellites below 15° (n_below15)", 0, int(n_total), 3, key="pr_lo")
            n_hi = st.number_input("Satellites above 45° (n_above45)", 0, int(n_total - n_lo), 5, key="pr_hi")
            risk = physics_risk_score(int(n_total), int(n_lo), int(n_hi))
            colour = "r" if risk > 0.65 else "a" if risk > 0.50 else "g"
            st.markdown(f'<div class="d-kpi" style="margin-top:.5rem">'
                        f'<div class="kv {colour}">{risk:.3f}</div>'
                        f'<div class="kl">physics_risk score<br>'
                        f'{"⚠️ High risk" if risk>0.65 else "⚡ Medium risk" if risk>0.50 else "✅ Low risk"}'
                        f'</div></div>', unsafe_allow_html=True)
            n_mid = int(n_total) - int(n_lo) - int(n_hi)
            st.caption(f"Weighted: ({n_lo}×4.0 + {max(n_mid,0)}×2.0 + {n_hi}×1.0) / ({n_total}×4.0) = {risk:.3f}")

    # ── Tab E: Error vs Features ─────────────────────────────────────────────
    with tab_ev:
        st.markdown("### Positioning Error vs Signal Quality and Satellite Count")
        ev = load_error_vs_cn0()

        c1, c2 = st.columns(2)
        with c1:
            cn0_thr = st.slider("C/N0 threshold line (dB-Hz)", 20, 45, 30, 1, key="ev_cn0")
        with c2:
            err_cap2 = st.slider("Error cap for display (m)", 5, 25, 15, 1, key="ev_cap")

        sub_ev = ev[ev["error_m"] <= err_cap2]

        fig2 = make_subplots(rows=1, cols=2,
                             subplot_titles=["Positioning Error vs Mean C/N0",
                                             "Positioning Error vs Satellite Count"])
        fig2.add_trace(go.Scatter(
            x=sub_ev["cn0_mean"], y=sub_ev["error_m"],
            mode="markers", marker=dict(color=sub_ev["sv_count"], colorscale="Blues",
                                        size=4, opacity=0.55,
                                        colorbar=dict(title="Sat count", thickness=10, len=0.6)),
            name="Epochs",
            hovertemplate="C/N0: %{x:.1f} dB-Hz<br>Error: %{y:.2f} m<extra></extra>",
        ), row=1, col=1)
        fig2.add_vline(x=cn0_thr, line_color=AMBER, line_dash="dash", row=1, col=1,
                       annotation_text=f"{cn0_thr} dB-Hz", annotation_font_color=AMBER)

        fig2.add_trace(go.Scatter(
            x=sub_ev["sv_count"], y=sub_ev["error_m"],
            mode="markers", marker=dict(color=sub_ev["cn0_mean"], colorscale="Teal",
                                        size=4, opacity=0.55,
                                        colorbar=dict(title="C/N0", thickness=10, len=0.6,
                                                      x=1.02)),
            name="Epochs",
            hovertemplate="Sats: %{x}<br>Error: %{y:.2f} m<extra></extra>",
        ), row=1, col=2)

        apply_dark_theme(fig2, height=430)
        fig2.update_xaxes(title_text="Mean C/N0 (dB-Hz)", row=1, col=1,
                          gridcolor=PLOT_GRID, tickfont=dict(color=PLOT_TEXT))
        fig2.update_xaxes(title_text="Satellite Count", row=1, col=2,
                          gridcolor=PLOT_GRID, tickfont=dict(color=PLOT_TEXT))
        fig2.update_yaxes(title_text="Positioning Error (m)", row=1, col=1,
                          gridcolor=PLOT_GRID, tickfont=dict(color=PLOT_TEXT))
        fig2.update_yaxes(gridcolor=PLOT_GRID, tickfont=dict(color=PLOT_TEXT), row=1, col=2)

        # Live stats
        below_cn0 = sub_ev[sub_ev["cn0_mean"] < cn0_thr]
        above_cn0 = sub_ev[sub_ev["cn0_mean"] >= cn0_thr]

        st.plotly_chart(fig2, use_container_width=True)

        s1, s2, s3 = st.columns(3)
        s1.metric(f"Epochs with C/N0 < {cn0_thr}", f"{len(below_cn0):,}",
                  f"Median error: {below_cn0['error_m'].median():.2f} m")
        s2.metric(f"Epochs with C/N0 ≥ {cn0_thr}", f"{len(above_cn0):,}",
                  f"Median error: {above_cn0['error_m'].median():.2f} m")
        s3.metric("Correlation (C/N0 vs error)", f"{sub_ev['cn0_mean'].corr(sub_ev['error_m']):.3f}")

        st.markdown(insight(
            "<b>Why this motivates 11 features, not 1:</b> Even with the C/N0 threshold, "
            "there is wide scatter in both panels. C/N0 and satellite count together explain "
            "some variance, but many high-error epochs have normal C/N0 — confirming RAG Claim ①. "
            "The ML classifier uses all 11 features simultaneously.", "b"), unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: LAB 3 — ML EXPERIMENT
# ══════════════════════════════════════════════════════════════════════════════

FEATURE_INFO = {
    "mean_cn0":      ("Mean C/N0 (dB-Hz)", "Signal quality", "Average carrier-to-noise ratio across all satellites in epoch"),
    "cn0_std":       ("C/N0 Std Dev (dB-Hz)", "Signal quality", "Within-epoch spread of C/N0 — high spread = mixed LOS/NLOS"),
    "min_elevation": ("Min Elevation (°)", "Geometry", "Worst-case elevation angle — proxy for most at-risk satellite"),
    "mean_elevation":("Mean Elevation (°)", "Geometry", "Average sky view quality across epoch"),
    "n_sats":        ("Satellite Count", "Geometry", "Total visible satellites — PDOP sensitive to this"),
    "n_low_elev":    ("Sats below 20° elevation", "Geometry", "Count of low-elevation signals — multipath candidates"),
    "n_low_cn0":     ("Sats with C/N0 < 25 dB-Hz", "Signal quality", "Count of weak-signal satellites"),
    "mean_pr_unc":   ("Mean Pseudorange Uncertainty (m)", "Measurement", "Average measurement noise — strongest single predictor"),
    "frac_gps":      ("GPS Fraction", "Constellation", "Proportion of GPS satellites — constellation diversity"),
    "frac_galileo":  ("Galileo Fraction", "Constellation", "Proportion of Galileo satellites"),
    "physics_risk":  ("Physics Risk Score", "Physics prior", "Elevation-weighted risk: (<15°×4.0 + 15-45°×2.0 + >45°×1.0)/(n×4.0)"),
}

MLP_RESULTS = dict(accuracy=0.6709, f1=0.6674, precision=0.6744, recall=0.6606, auc=0.7316,
                   cm=[[2098, 982], [1045, 2034]])
PINN_RESULTS = dict(accuracy=0.6706, f1=0.6614, precision=0.6802, recall=0.6437, auc=0.7421,
                    cm=[[2148, 932], [1097, 1982]])

def page_ml():
    sec_header("🧠", "Lab 3 — ML Experiment: MLP + PINN")
    st.markdown(insight(
        "<b>Session 3 — Neural Networks:</b> This lab trains and evaluates two binary classifiers "
        "on 24,636 real-world GNSS epochs. The MLP is the Session 3 baseline. "
        "The PINN extends it with a physics loss derived from Part 2 data.", "b"),
        unsafe_allow_html=True)

    tab_feat, tab_arch, tab_results, tab_pos = st.tabs([
        "🔧 Feature Engineering", "🏗️ Model Architecture",
        "📈 Training & Results", "📍 Positioning Analysis"
    ])

    # ── Tab A: Feature Engineering ───────────────────────────────────────────
    with tab_feat:
        st.markdown("### 11 Input Features — Derived from Raw GNSS Signals")
        st.markdown(insight(
            "Features are computed at the <b>epoch level</b> — each row represents one second of driving, "
            "aggregating all satellite signals observed in that moment. "
            "This collapses ~30 raw signal rows into 11 numerical features.", "b"),
            unsafe_allow_html=True)

        # Feature table
        feat_rows = []
        for fname, (desc, ftype, note) in FEATURE_INFO.items():
            feat_rows.append({"Feature": fname, "Description": desc, "Type": ftype, "Derivation note": note})
        st.dataframe(pd.DataFrame(feat_rows), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("### Feature Distribution Explorer")

        ml = load_ml_data()
        feat_select = st.selectbox("Select feature to explore",
                                   list(FEATURE_INFO.keys()), key="feat_sel")

        c1, c2 = st.columns([2, 1])
        with c1:
            label0 = ml[ml["label"] == 0][feat_select].dropna()
            label1 = ml[ml["label"] == 1][feat_select].dropna()
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Histogram(x=label0, name="Low error (label=0)",
                                            marker_color=GREEN, opacity=0.65,
                                            nbinsx=40, histnorm="probability"))
            fig_dist.add_trace(go.Histogram(x=label1, name="High error (label=1)",
                                            marker_color=CORAL, opacity=0.65,
                                            nbinsx=40, histnorm="probability"))
            apply_dark_theme(fig_dist, f"Distribution of '{feat_select}' by label", 380)
            fig_dist.update_layout(barmode="overlay",
                                   xaxis_title=FEATURE_INFO[feat_select][0],
                                   yaxis_title="Proportion")
            st.plotly_chart(fig_dist, use_container_width=True)

        with c2:
            st.markdown(f"**{feat_select}**")
            st.markdown(f"*{FEATURE_INFO[feat_select][2]}*")
            corr = float(ml[feat_select].corr(ml["pos_error_m"]))
            st.metric("Correlation with positioning error", f"{corr:.3f}")
            st.metric("Mean (label=0)", f"{label0.mean():.3f}")
            st.metric("Mean (label=1)", f"{label1.mean():.3f}")
            sep = abs(label1.mean() - label0.mean()) / (label0.std() + 1e-9)
            st.metric("Class separation (Cohen's d)", f"{sep:.3f}")

        st.markdown("---")
        st.markdown("### Correlation Heatmap — All 11 Features vs Positioning Error")
        feat_cols = list(FEATURE_INFO.keys())
        corr_data = ml[feat_cols + ["pos_error_m"]].corr()
        sub_corr = corr_data.loc[feat_cols, feat_cols + ["pos_error_m"]]

        fig_heat = go.Figure(go.Heatmap(
            z=sub_corr.values, x=sub_corr.columns, y=sub_corr.index,
            colorscale=[[0, CORAL], [0.5, "rgba(20,50,90,0.8)"], [1, BLUE]],
            zmid=0, zmin=-0.6, zmax=0.6,
            text=np.round(sub_corr.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=9),
            hoverongaps=False,
        ))
        apply_dark_theme(fig_heat, "Feature × Feature + Error Correlation Matrix", 480)
        fig_heat.update_layout(xaxis=dict(tickangle=-35))
        st.plotly_chart(fig_heat, use_container_width=True)

    # ── Tab B: Architecture ──────────────────────────────────────────────────
    with tab_arch:
        st.markdown("### Model Architectures — MLP Baseline and PINN Extension")
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("""<div class="d-card" style="border-top:3px solid #1565c0">
            <h3>🔵 MLP — Session 3 Baseline</h3>
            <p>Standard 3-hidden-layer feedforward network implemented with <b>scikit-learn MLPClassifier</b>.</p>
            <ul>
            <li>Input: 11 scaled features (StandardScaler)</li>
            <li>Layer 1: 64 neurons · ReLU</li>
            <li>Layer 2: 32 neurons · ReLU</li>
            <li>Layer 3: 16 neurons · ReLU</li>
            <li>Output: 1 neuron · sigmoid</li>
            <li>Regularisation: L2 α=1e-4 (no dropout in sklearn MLP)</li>
            <li>Optimiser: Adam · lr=1e-3 · batch=128</li>
            <li>Loss: Binary cross-entropy</li>
            <li>Early stopping: val_fraction=0.15 · patience=20</li>
            </ul>
            </div>""", unsafe_allow_html=True)

            st.markdown('<span class="code-label">mlp_experiment.py — train_mlp()</span>',
                        unsafe_allow_html=True)
            st.code("""mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32, 16),
    activation='relu',
    solver='adam',
    alpha=1e-4,           # L2 regularisation
    batch_size=128,
    learning_rate_init=1e-3,
    max_iter=300,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=20,
)
mlp.fit(X_train_scaled, y_train)""", language="python")

        with c2:
            st.markdown("""<div class="d-card" style="border-top:3px solid #e65100">
            <h3>🟠 PINN — Physics-Informed Extension</h3>
            <p><b>Same backbone architecture</b> as MLP but implemented in <b>PyTorch</b> with an additional
            physics loss term that penalises predictions inconsistent with the elevation-risk prior from Part 2.</p>
            <ul>
            <li>Input: 11 scaled features + physics_risk score</li>
            <li>Layers: 64→32→16 · ReLU · Dropout(0.2)</li>
            <li>Physics loss: MSE between predicted prob and physics prior</li>
            <li>Physics prior: sigmoid(6×(risk−0.55))</li>
            <li>Loss weight λ=0.25 (25% physics, 75% data)</li>
            <li>Optimiser: Adam + CosineAnnealingLR</li>
            <li>Training: 150 epochs · batch=128</li>
            </ul>
            </div>""", unsafe_allow_html=True)

            st.markdown('<span class="code-label">ml_experiment.py — PINNClassifier + pinn_physics_loss()</span>',
                        unsafe_allow_html=True)
            st.code("""class PINNClassifier(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in,64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64,32),   nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32,16),   nn.ReLU(),
            nn.Linear(16,1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)  # raw logits

def pinn_physics_loss(logits, physics_risk, lam=0.25):
    pred_prob   = torch.sigmoid(logits)
    phys_target = torch.sigmoid(6.0 * (physics_risk - 0.55))
    return F.mse_loss(pred_prob, phys_target) * lam

# Training loop
loss = F.binary_cross_entropy_with_logits(logits, y_batch)
     + pinn_physics_loss(logits, physics_batch)""", language="python")

        st.markdown("---")
        st.markdown("### PINN Loss Formula")
        st.latex(r"L_{PINN} = \underbrace{L_{CE}}_{\text{data loss}} + 0.25 \times \underbrace{\text{MSE}\!\left(\sigma(\text{logit}),\ \sigma(6 \cdot (\text{risk} - 0.55))\right)}_{\text{physics loss}}")
        st.markdown(insight(
            "<b>What the physics loss does:</b> When the model's predicted probability of high error "
            "diverges from the elevation-risk prior, the physics term adds an extra gradient penalty. "
            "This acts as a regulariser grounded in domain physics — not arbitrary, but measured from data.", "a"),
            unsafe_allow_html=True)

        # Architecture comparison diagram
        st.markdown("### Architecture Comparison")
        fig_arch = go.Figure()
        layers = ["Input (11)", "Dense 64 ReLU", "Dense 32 ReLU", "Dense 16 ReLU", "Output sigmoid"]
        for i, layer in enumerate(layers):
            fig_arch.add_trace(go.Scatter(
                x=[0, 1], y=[i, i], mode="lines",
                line=dict(color=BLUE, width=3), showlegend=False))
            fig_arch.add_annotation(x=-0.05, y=i, text=layer,
                                    font=dict(color=PLOT_TEXT, size=11),
                                    showarrow=False, xanchor="right")
        fig_arch.add_trace(go.Scatter(
            x=[1.5], y=[2], mode="markers+text",
            marker=dict(color=ORANGE, size=20, symbol="diamond"),
            text=["Physics<br>Loss"], textposition="middle right",
            textfont=dict(color=ORANGE, size=10),
            showlegend=False, name="Physics loss (PINN only)"))
        fig_arch.add_annotation(x=1, y=1, ax=1.5, ay=2,
                                xref="x", yref="y", axref="x", ayref="y",
                                showarrow=True, arrowcolor=ORANGE,
                                arrowwidth=2, arrowhead=2,
                                text="PINN: adds physics gradient", font=dict(color=ORANGE, size=10))
        apply_dark_theme(fig_arch, "Neural Network Architecture — MLP vs PINN", 380)
        fig_arch.update_layout(xaxis=dict(visible=False), yaxis=dict(visible=False, range=[-0.5, 4.5]))
        st.plotly_chart(fig_arch, use_container_width=True)

    # ── Tab C: Results ───────────────────────────────────────────────────────
    with tab_results:
        st.markdown("### Classification Results — Test Set (6,159 epochs)")

        view = st.radio("View", ["MLP", "PINN", "Side-by-side"], horizontal=True, key="res_view")

        models_to_show = {
            "MLP": MLP_RESULTS, "PINN": PINN_RESULTS
        } if view == "Side-by-side" else {view: (MLP_RESULTS if view == "MLP" else PINN_RESULTS)}

        metrics = ["accuracy", "f1", "precision", "recall", "auc"]
        metric_labels = ["Accuracy", "F1 Score", "Precision", "Recall", "ROC-AUC"]
        colours_model = {"MLP": BLUE, "PINN": ORANGE}

        # Metrics bar chart
        fig_met = go.Figure()
        for mname, mres in models_to_show.items():
            vals = [mres[m] for m in metrics]
            fig_met.add_trace(go.Bar(
                name=mname, x=metric_labels, y=vals,
                marker_color=colours_model[mname], opacity=0.82,
                text=[f"{v:.3f}" for v in vals],
                textposition="outside", textfont=dict(color=PLOT_TEXT, size=10),
            ))
        apply_dark_theme(fig_met, "Classification Metrics Comparison (Test Set)", 380)
        fig_met.update_layout(yaxis=dict(range=[0, 0.87]), barmode="group",
                              yaxis_title="Score", bargap=0.2, bargroupgap=0.05)
        fig_met.add_hline(y=0.8, line_color=PLOT_GRID, line_dash="dot",
                          annotation_text="0.80 reference", annotation_font_color=PLOT_TEXT)
        st.plotly_chart(fig_met, use_container_width=True)

        # Metrics table
        tbl = {"Metric": metric_labels}
        for mname, mres in models_to_show.items():
            tbl[mname] = [f"{mres[m]:.4f}" for m in metrics]
        st.dataframe(pd.DataFrame(tbl), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("### Confusion Matrices")
        cm_cols = st.columns(len(models_to_show))
        for col, (mname, mres) in zip(cm_cols, models_to_show.items()):
            with col:
                cm = np.array(mres["cm"])
                total = cm.sum()
                pct = cm / total * 100
                labels = [["TN", "FP"], ["FN", "TP"]]
                annots = [[f"{cm[i,j]}<br>({pct[i,j]:.1f}%)" for j in range(2)] for i in range(2)]

                fig_cm = go.Figure(go.Heatmap(
                    z=cm, x=["Pred: Low Error", "Pred: High Error"],
                    y=["True: Low Error", "True: High Error"],
                    colorscale=[[0,"rgba(20,50,90,0.5)"],[1, colours_model[mname]]],
                    text=annots, texttemplate="%{text}",
                    textfont=dict(size=13, color="#e8f4ff"),
                    showscale=False,
                    hoverongaps=False,
                ))
                apply_dark_theme(fig_cm, f"{mname} — Confusion Matrix", 320)
                fig_cm.update_layout(xaxis=dict(tickfont=dict(size=10)),
                                     yaxis=dict(tickfont=dict(size=10)))
                st.plotly_chart(fig_cm, use_container_width=True, key=f"cm_{mname}")

        st.markdown("---")
        st.markdown("### PINN Training Curve + MLP Metrics")
        fig_path_07 = fig_path("fig_07_pinn_training_and_confusion.png")
        fig_path_06 = fig_path("fig_06_mlp_confusion_matrix.png")
        if os.path.exists(fig_path_07):
            st.image(fig_path_07, caption="fig_07 — PINN training loss curve (total, data, physics) + metrics + confusion matrix", use_container_width=True)
        if os.path.exists(fig_path_06):
            st.image(fig_path_06, caption="fig_06 — MLP classification metrics + confusion matrix", use_container_width=True)

        st.markdown(insight(
            "<b>Key insight — PINN advantage:</b> PINN achieves higher ROC-AUC (0.742 vs 0.732) "
            "and higher Precision (0.680 vs 0.674) despite similar Accuracy. "
            "The physics prior helps the model avoid false alarms on low-elevation epochs, "
            "which is exactly the scenario the physics loss was designed to handle.", "a"),
            unsafe_allow_html=True)

    # ── Tab D: Positioning Analysis ───────────────────────────────────────────
    with tab_pos:
        st.markdown("### Positioning Error Improvement — Before vs After ML Filtering")
        st.markdown(insight(
            "<b>How filtering works:</b> Epochs the classifier predicts as 'high error' (label=1) are excluded "
            "from the position solution. Only 'reliable' epochs (label=0) are retained. "
            "This tests whether the classifier's reliability ranking translates to real positioning gains.", "b"),
            unsafe_allow_html=True)

        st.markdown("#### Published Results (fixed at threshold=0.50)")
        st.markdown('<div class="d-kpi-row">' +
            kpi_html("3.18 m", "Baseline median error<br>(all 6,159 test epochs)", "r") +
            kpi_html("2.63 m", "MLP retained median<br>(−17.5% · 3,080 epochs kept)", "g") +
            kpi_html("2.64 m", "PINN retained median<br>(−17.0% · 3,080 epochs kept)", "t") +
            kpi_html("8.11 m", "Baseline p95", "r") +
            kpi_html("5.73 m", "MLP p95 (−29%)", "g") +
            kpi_html("5.72 m", "PINN p95 (−29%)", "t") +
        '</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### Interactive — Physics Risk Threshold Explorer")
        st.markdown(insight(
            "<b>What this explores:</b> Using the physics_risk score as a continuous predictor, "
            "adjust the threshold to see how filtering aggressiveness affects the retained set's "
            "error statistics. This demonstrates the concept behind confidence-based filtering — "
            "the actual ML model (at threshold=0.50) is shown as the published baseline above.", "t"),
            unsafe_allow_html=True)

        ml = load_ml_data()
        thr = st.slider("Physics risk threshold (retain epochs below this)", 0.30, 0.85, 0.55, 0.01,
                        key="pos_thr")

        retained = ml[ml["physics_risk"] < thr]
        excluded = ml[ml["physics_risk"] >= thr]
        all_med = float(ml["pos_error_m"].median())
        ret_med = float(retained["pos_error_m"].median()) if len(retained) > 0 else np.nan
        ret_p95 = float(retained["pos_error_m"].quantile(0.95)) if len(retained) > 0 else np.nan
        pct_change = (ret_med - all_med) / all_med * 100 if not np.isnan(ret_med) else 0

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Retained epochs", f"{len(retained):,}", f"{len(retained)/len(ml)*100:.1f}% of total")
        s2.metric("Retained median error", f"{ret_med:.2f} m" if not np.isnan(ret_med) else "—",
                  f"{pct_change:+.1f}% vs baseline")
        s3.metric("Retained p95", f"{ret_p95:.2f} m" if not np.isnan(ret_p95) else "—")
        s4.metric("Excluded (flagged) epochs", f"{len(excluded):,}")

        fig_ba = go.Figure()
        all_clip = np.clip(ml["pos_error_m"].values, 0, 20)
        ret_clip = np.clip(retained["pos_error_m"].values, 0, 20) if len(retained) > 0 else []

        fig_ba.add_trace(go.Histogram(x=all_clip, name="All epochs (baseline)",
                                      marker_color=CORAL, opacity=0.5, nbinsx=60,
                                      histnorm="probability"))
        if len(ret_clip) > 0:
            fig_ba.add_trace(go.Histogram(x=ret_clip, name=f"Retained (physics_risk < {thr:.2f})",
                                          marker_color=GREEN, opacity=0.6, nbinsx=60,
                                          histnorm="probability"))
        fig_ba.add_vline(x=all_med, line_color=CORAL, line_dash="dash",
                         annotation_text=f"Baseline median {all_med:.2f}m", annotation_font_color=CORAL)
        if not np.isnan(ret_med):
            fig_ba.add_vline(x=ret_med, line_color=GREEN, line_dash="dash",
                             annotation_text=f"Retained median {ret_med:.2f}m",
                             annotation_font_color=GREEN, annotation_position="top left")

        apply_dark_theme(fig_ba, "Before vs After Physics-Risk Filtering — Error Distributions", 420)
        fig_ba.update_layout(barmode="overlay", xaxis_title="Positioning Error (m)",
                             yaxis_title="Proportion", xaxis_range=[0, 20])
        st.plotly_chart(fig_ba, use_container_width=True)

        st.markdown("---")
        st.markdown("#### Published Before/After Figure (from ml_experiment.py)")
        fig_path_08 = fig_path("fig_08_before_after_positioning_error.png")
        if os.path.exists(fig_path_08):
            st.image(fig_path_08,
                     caption="fig_08 — Baseline vs MLP-retained vs PINN-retained positioning error distributions (test set, n=6,159)",
                     use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: CONNECTIONS
# ══════════════════════════════════════════════════════════════════════════════

def page_connections():
    # ── Pipeline-specific CSS ─────────────────────────────────────────────────
    st.markdown("""<style>
@keyframes flowSweep {
  from { background-position:-60px center; }
  to   { background-position: 60px center; }
}
@keyframes bridgePulse {
  0%,100% { opacity:.5; transform:scaleX(.97); }
  50%      { opacity:1;  transform:scaleX(1); }
}
@keyframes cpNodeIn {
  from { opacity:0; transform:translateY(14px) scale(.93); }
  to   { opacity:1; transform:translateY(0)    scale(1);   }
}
@keyframes resultGlow {
  0%,100% { box-shadow:0 0 0 rgba(0,0,0,0); }
  50%      { box-shadow:0 0 28px var(--gc); }
}

/* ── Section wrapper ── */
.cp-section {
  border-radius:16px; padding:1.4rem 1.5rem 1.1rem;
  margin-bottom:.55rem; position:relative; overflow:hidden;
  backdrop-filter:blur(8px);
}
.cp-section::before {
  content:''; position:absolute; top:0;left:0;right:0; height:1px;
  background:linear-gradient(90deg,transparent,var(--accent),transparent);
}
.cp-section.s1 {
  background:linear-gradient(148deg,rgba(34,211,238,.055) 0%,rgba(3,10,22,.04) 100%);
  border:1px solid rgba(34,211,238,.16); --accent:rgba(34,211,238,.6);
}
.cp-section.s2 {
  background:linear-gradient(148deg,rgba(74,222,128,.055) 0%,rgba(3,10,22,.04) 100%);
  border:1px solid rgba(74,222,128,.16); --accent:rgba(74,222,128,.6);
}
.cp-section.s3 {
  background:linear-gradient(148deg,rgba(249,115,22,.055) 0%,rgba(3,10,22,.04) 100%);
  border:1px solid rgba(249,115,22,.16); --accent:rgba(249,115,22,.6);
}

/* ── Section header ── */
.cp-hdr { display:flex; align-items:center; gap:.7rem; margin-bottom:1.1rem; }
.cp-pnum {
  font-family:'Orbitron','Space Grotesk',sans-serif;
  font-size:.55rem; font-weight:900; letter-spacing:2.5px;
  text-transform:uppercase; padding:.24rem .62rem; border-radius:20px;
  flex-shrink:0;
}
.s1 .cp-pnum { color:#22d3ee; background:rgba(34,211,238,.12); border:1px solid rgba(34,211,238,.24); }
.s2 .cp-pnum { color:#4ade80; background:rgba(74,222,128,.12); border:1px solid rgba(74,222,128,.24); }
.s3 .cp-pnum { color:#f97316; background:rgba(249,115,22,.12); border:1px solid rgba(249,115,22,.24); }
.cp-ptitle { font-family:'Space Grotesk',sans-serif; font-size:.92rem; font-weight:700; color:rgba(220,240,255,.92); }
.cp-stag {
  margin-left:auto; font-size:.58rem; font-weight:700; letter-spacing:1.5px;
  text-transform:uppercase; color:rgba(160,196,232,.38);
  border:1px solid rgba(160,196,232,.14); border-radius:20px; padding:.17rem .52rem;
  flex-shrink:0;
}

/* ── Node row ── */
.cp-row { display:flex; align-items:center; }

/* ── Individual node ── */
.cp-node {
  flex:1; border-radius:12px; padding:.92rem .75rem; text-align:center;
  position:relative; transition:all .28s; cursor:default;
  animation:cpNodeIn .45s ease both;
}
.s1 .cp-node { background:rgba(34,211,238,.055); border:1px solid rgba(34,211,238,.15); }
.s2 .cp-node { background:rgba(74,222,128,.055); border:1px solid rgba(74,222,128,.15); }
.s3 .cp-node { background:rgba(249,115,22,.055); border:1px solid rgba(249,115,22,.15); }
.s1 .cp-node:hover { background:rgba(34,211,238,.12); border-color:rgba(34,211,238,.38); transform:translateY(-6px); box-shadow:0 14px 32px rgba(34,211,238,.14); }
.s2 .cp-node:hover { background:rgba(74,222,128,.12); border-color:rgba(74,222,128,.38); transform:translateY(-6px); box-shadow:0 14px 32px rgba(74,222,128,.14); }
.s3 .cp-node:hover { background:rgba(249,115,22,.12); border-color:rgba(249,115,22,.38); transform:translateY(-6px); box-shadow:0 14px 32px rgba(249,115,22,.14); }

.cp-node-ico  { font-size:1.5rem; margin-bottom:.3rem; }
.cp-node-val  {
  font-family:'Orbitron','Space Grotesk',sans-serif;
  font-size:1.38rem; font-weight:900; line-height:1; margin-bottom:.26rem;
}
.s1 .cp-node-val { color:#22d3ee; text-shadow:0 0 18px rgba(34,211,238,.55); }
.s2 .cp-node-val { color:#4ade80; text-shadow:0 0 18px rgba(74,222,128,.55); }
.s3 .cp-node-val { color:#f97316; text-shadow:0 0 18px rgba(249,115,22,.55); }
.cp-node-ttl  { font-family:'Space Grotesk',sans-serif; font-size:.74rem; font-weight:700; color:rgba(220,240,255,.88); margin-bottom:.2rem; line-height:1.3; }
.cp-node-sub  { font-size:.61rem; color:rgba(160,196,232,.56); line-height:1.42; }

/* ── Connector arrow ── */
.cp-arr {
  width:34px; flex-shrink:0; display:flex; flex-direction:column;
  align-items:center; justify-content:center; gap:.25rem;
}
.cp-arr-track {
  width:100%; height:2px; border-radius:1px; position:relative; overflow:hidden;
}
.s1 .cp-arr-track { background:rgba(34,211,238,.20); }
.s2 .cp-arr-track { background:rgba(74,222,128,.20); }
.s3 .cp-arr-track { background:rgba(249,115,22,.20); }
.cp-arr-track::after {
  content:''; position:absolute; top:0; height:100%;
  width:60%; left:-60%;
  background:linear-gradient(90deg,transparent,rgba(255,255,255,.65),transparent);
  animation:flowSweep 1.6s linear infinite;
}
.cp-arr-tip { font-size:.82rem; line-height:1; }
.s1 .cp-arr-tip { color:rgba(34,211,238,.55); }
.s2 .cp-arr-tip { color:rgba(74,222,128,.55); }
.s3 .cp-arr-tip { color:rgba(249,115,22,.55); }

/* ── Output strip ── */
.cp-out {
  display:flex; align-items:flex-start; gap:.6rem;
  margin-top:.9rem; padding:.52rem .88rem; border-radius:8px;
  font-size:.70rem; line-height:1.55;
}
.s1 .cp-out { background:rgba(34,211,238,.055); border:1px solid rgba(34,211,238,.12); color:rgba(34,211,238,.82); }
.s2 .cp-out { background:rgba(74,222,128,.055); border:1px solid rgba(74,222,128,.12); color:rgba(74,222,128,.82); }
.s3 .cp-out { background:rgba(249,115,22,.055); border:1px solid rgba(249,115,22,.12); color:rgba(249,115,22,.82); }

/* ── Vertical connector ── */
.cp-vline {
  width:2px; height:36px; margin:0 auto;
  position:relative;
}
.cp-vline::after {
  content:''; position:absolute; bottom:-6px; left:50%;
  transform:translateX(-50%);
  border-left:5px solid transparent; border-right:5px solid transparent;
  border-top:8px solid var(--arrow-c);
}

/* ── Physics bridge ── */
.cp-bridge {
  display:flex; align-items:center; gap:1rem;
  padding:.9rem 1.35rem; border-radius:12px; margin:.3rem 0;
  background:linear-gradient(135deg,rgba(34,211,238,.06) 0%,rgba(249,115,22,.06) 100%);
  border:1px solid rgba(34,211,238,.14);
  border-left:4px solid #22d3ee; border-right:4px solid #f97316;
  position:relative; overflow:hidden;
}
.cp-bridge::after {
  content:''; position:absolute; inset:0;
  background:linear-gradient(90deg,transparent 0%,rgba(255,255,255,.03) 50%,transparent 100%);
  animation:bridgePulse 3s ease-in-out infinite;
}
.cp-br-icon { font-size:1.45rem; flex-shrink:0; position:relative; z-index:1; }
.cp-br-body { flex:1; position:relative; z-index:1; }
.cp-br-lbl {
  font-family:'Space Grotesk',sans-serif; font-size:.58rem; font-weight:800;
  letter-spacing:2px; text-transform:uppercase; color:rgba(34,211,238,.78); margin-bottom:.3rem;
}
.cp-br-txt { font-size:.78rem; color:rgba(200,228,255,.75); line-height:1.56; }
.cp-br-tags { display:flex; gap:.45rem; flex-wrap:wrap; margin-top:.48rem; }
.cp-br-tag {
  font-family:'Orbitron','Space Grotesk',sans-serif;
  font-size:.60rem; font-weight:700; padding:.2rem .58rem; border-radius:20px;
}
.cp-br-tag.r { background:rgba(239,68,68,.14); border:1px solid rgba(239,68,68,.28); color:#fca5a5; }
.cp-br-tag.a { background:rgba(245,158,11,.14); border:1px solid rgba(245,158,11,.28); color:#fcd34d; }
.cp-br-tag.g { background:rgba(74,222,128,.14); border:1px solid rgba(74,222,128,.28); color:#86efac; }

/* ── Key outcomes grid ── */
.cp-outcomes {
  display:grid; grid-template-columns:repeat(4,1fr); gap:.85rem; margin-top:1.2rem;
}
.cp-oc {
  border-radius:14px; padding:.95rem .85rem; text-align:center;
  position:relative; overflow:hidden; transition:all .28s;
  background:linear-gradient(145deg,rgba(255,255,255,.04),rgba(255,255,255,.02));
  border:1px solid rgba(255,255,255,.09);
}
.cp-oc::before {
  content:''; position:absolute; top:0;left:0;right:0; height:2.5px; border-radius:2px 2px 0 0;
}
.cp-oc.oc1 { --gc:rgba(34,211,238,.25); }
.cp-oc.oc1::before { background:linear-gradient(90deg,transparent,#22d3ee,transparent); }
.cp-oc.oc2 { --gc:rgba(74,222,128,.25); }
.cp-oc.oc2::before { background:linear-gradient(90deg,transparent,#4ade80,transparent); }
.cp-oc.oc3 { --gc:rgba(249,115,22,.25); }
.cp-oc.oc3::before { background:linear-gradient(90deg,transparent,#f97316,transparent); }
.cp-oc.oc4 { --gc:rgba(129,140,248,.25); }
.cp-oc.oc4::before { background:linear-gradient(90deg,transparent,#818cf8,transparent); }
.cp-oc:hover { transform:translateY(-5px); animation:resultGlow .8s ease-in-out infinite; border-color:rgba(255,255,255,.18); }

.cp-oc-val {
  font-family:'Orbitron','Space Grotesk',sans-serif;
  font-size:1.55rem; font-weight:900; line-height:1; margin-bottom:.3rem;
}
.oc1 .cp-oc-val { color:#22d3ee; text-shadow:0 0 22px rgba(34,211,238,.5); }
.oc2 .cp-oc-val { color:#4ade80; text-shadow:0 0 22px rgba(74,222,128,.5); }
.oc3 .cp-oc-val { color:#f97316; text-shadow:0 0 22px rgba(249,115,22,.5); }
.oc4 .cp-oc-val { color:#818cf8; text-shadow:0 0 22px rgba(129,140,248,.5); }
.cp-oc-lbl { font-family:'Space Grotesk',sans-serif; font-size:.70rem; font-weight:600; color:rgba(200,228,255,.78); line-height:1.42; }
.cp-oc-sub { font-size:.60rem; color:rgba(160,196,232,.48); margin-top:.22rem; }
</style>""", unsafe_allow_html=True)

    sec_header("🔗", "Connections — How the Three Parts Link")

    st.markdown(insight(
        "<b>The project is not three independent tasks.</b> Each part's output directly informs the next. "
        "The RAG claims motivated the 11-feature design. The data analysis quantified the physics prior. "
        "The PINN embedded that prior as a differentiable constraint.", "b"), unsafe_allow_html=True)

    # ── End-to-End Pipeline Flow ──────────────────────────────────────────────
    sec_header("🔀", "End-to-End Pipeline Flow")

    def _nd(ico, val, ttl, sub): return f"""
      <div class="cp-node">
        <div class="cp-node-ico">{ico}</div>
        <div class="cp-node-val">{val}</div>
        <div class="cp-node-ttl">{ttl}</div>
        <div class="cp-node-sub">{sub}</div>
      </div>"""

    def _arr(): return """
      <div class="cp-arr">
        <div class="cp-arr-tip">›</div>
        <div class="cp-arr-track"></div>
      </div>"""

    st.markdown(f"""
    <div style="font-family:'Space Grotesk',sans-serif">

    <!-- ══ PART 1 ══ -->
    <div class="cp-section s1">
      <div class="cp-hdr">
        <div class="cp-pnum">Part 01</div>
        <div class="cp-ptitle">RAG Literature Synthesis</div>
        <div class="cp-stag">Session 8 · NotebookLM</div>
      </div>
      <div class="cp-row">
        {_nd("📄","13","Research Papers","8 anchor + 5 second-tier uploaded to NotebookLM")}
        {_arr()}
        {_nd("🔍","6","Stage Queries","Systematic prompts: failure factors, AI methods, cross-paper claims")}
        {_arr()}
        {_nd("✅","4","Confirmed Claims","Cross-paper consensus verified across ≥ 2 independent studies")}
        {_arr()}
        {_nd("📋","4 RQs","Research Framework","Writing control sheet · citation anchors · core argument locked")}
      </div>
      <div class="cp-out">
        <span style="flex-shrink:0;font-size:.85rem">▶</span>
        <span><b>Output →</b> 4 cross-paper confirmed claims &nbsp;·&nbsp; paper role map &nbsp;·&nbsp;
        course concepts map &nbsp;·&nbsp; writing control sheet &nbsp;·&nbsp; 13-paper grounded knowledge base</span>
      </div>
    </div>

    <!-- V connector 1→2 -->
    <div style="text-align:center;margin:.2rem 0">
      <div class="cp-vline" style="background:linear-gradient(180deg,rgba(34,211,238,.4),rgba(74,222,128,.4));--arrow-c:rgba(74,222,128,.6)"></div>
    </div>

    <!-- ══ PART 2 ══ -->
    <div class="cp-section s2">
      <div class="cp-hdr">
        <div class="cp-pnum">Part 02</div>
        <div class="cp-ptitle">Dataset Analysis</div>
        <div class="cp-stag">SDC2023 · 12 Sessions · 20 Devices</div>
      </div>
      <div class="cp-row">
        {_nd("📡","685K","Raw GNSS Signals","12 California sessions · 20 smartphones · GPS / Galileo / GLONASS")}
        {_arr()}
        {_nd("⚙️","20,886","Error Epochs","WLS position vs ground truth · 3-D error matched per epoch")}
        {_arr()}
        {_nd("🧮","11","ML Features","C/N₀ stats · elevation angles · pseudorange uncertainty · physics risk")}
        {_arr()}
        {_nd("📐","1.6×","Physics Quantified","PU ratio &lt;15° vs &gt;60° — elevation-uncertainty curve measured")}
      </div>
      <div class="cp-out">
        <span style="flex-shrink:0;font-size:.85rem">▶</span>
        <span><b>Output →</b> 5 analysis figures &nbsp;·&nbsp; 11 epoch features &nbsp;·&nbsp;
        elevation-band uncertainty ratios &nbsp;·&nbsp; physics weights designed from measurement data</span>
      </div>
    </div>

    <!-- Physics Bridge -->
    <div class="cp-bridge">
      <div class="cp-br-icon">⚡</div>
      <div class="cp-br-body">
        <div class="cp-br-lbl">Physics Bridge — Part 2 ➜ Part 3</div>
        <div class="cp-br-txt">
          Elevation-band pseudorange uncertainty ratios measured from 685,524 observations become
          the PINN differentiable loss constraint — a <em>data-driven prior</em>, not an arbitrary assumption
        </div>
        <div class="cp-br-tags">
          <span class="cp-br-tag r">Below 15° → weight 4.0</span>
          <span class="cp-br-tag a">15 – 45° → weight 2.0</span>
          <span class="cp-br-tag g">Above 45° → weight 1.0</span>
        </div>
      </div>
      <div class="cp-br-icon">🛰️</div>
    </div>

    <!-- V connector 2→3 -->
    <div style="text-align:center;margin:.2rem 0">
      <div class="cp-vline" style="background:linear-gradient(180deg,rgba(74,222,128,.4),rgba(249,115,22,.4));--arrow-c:rgba(249,115,22,.6)"></div>
    </div>

    <!-- ══ PART 3 ══ -->
    <div class="cp-section s3">
      <div class="cp-hdr">
        <div class="cp-pnum">Part 03</div>
        <div class="cp-ptitle">ML Experiment — MLP + PINN</div>
        <div class="cp-stag">Session 3 · Neural Networks</div>
      </div>
      <div class="cp-row">
        {_nd("🗂️","24,636","Labelled Epochs","15 sessions · 75/25 stratified split · StandardScaler normalisation")}
        {_arr()}
        {_nd("🔵","0.732","MLP Baseline","64→32→16·ReLU · BCE loss · Adam · early stopping (sklearn)")}
        {_arr()}
        {_nd("🟠","0.742","PINN Extension","Same backbone + physics loss λ=0.25 · elevation-risk constraint")}
        {_arr()}
        {_nd("📍","−17.5%","Error Reduction","3.18→2.63 m median · −29% p95 · validated on 6,159 test epochs")}
      </div>
      <div class="cp-out">
        <span style="flex-shrink:0;font-size:.85rem">▶</span>
        <span><b>Output →</b> ROC-AUC 0.742 (PINN) &nbsp;·&nbsp; 17.5% median positioning error reduction &nbsp;·&nbsp;
        29% p95 reduction &nbsp;·&nbsp; physics-constrained learning validated on real urban driving data</span>
      </div>
    </div>

    <!-- ══ KEY OUTCOMES ══ -->
    <div style="text-align:center;font-size:.58rem;font-weight:800;letter-spacing:3px;
         text-transform:uppercase;color:rgba(160,196,232,.35);margin:1.3rem 0 .9rem">
      ◆ &nbsp;&nbsp; Key Project Outcomes &nbsp;&nbsp; ◆
    </div>
    <div class="cp-outcomes">
      <div class="cp-oc oc1">
        <div class="cp-oc-val">0.742</div>
        <div class="cp-oc-lbl">Best ROC-AUC<br>PINN Classifier</div>
        <div class="cp-oc-sub">6,159 test epochs</div>
      </div>
      <div class="cp-oc oc2">
        <div class="cp-oc-val">−17.5%</div>
        <div class="cp-oc-lbl">Median Positioning<br>Error Reduction</div>
        <div class="cp-oc-sub">3.18 m → 2.63 m</div>
      </div>
      <div class="cp-oc oc3">
        <div class="cp-oc-val">−29%</div>
        <div class="cp-oc-lbl">p95 Error<br>Reduction</div>
        <div class="cp-oc-sub">8.11 m → 5.73 m</div>
      </div>
      <div class="cp-oc oc4">
        <div class="cp-oc-val">4</div>
        <div class="cp-oc-lbl">Cross-Paper<br>Confirmed Claims</div>
        <div class="cp-oc-sub">from 13 GNSS papers</div>
      </div>
    </div>

    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Course concepts map ───────────────────────────────────────────────────
    st.markdown("### Course Concept Mapping — Session by Session")
    course_rows = [
        {"Session":"Session 3 — Neural Networks","Concept Applied":"MLP (3-layer: 64→32→16, ReLU, Adam)",
         "Where in Project":"Lab 3 — baseline classifier on 24,636 epochs",
         "Result":"Accuracy 67.1%, ROC-AUC 0.732, −17.5% median error"},
        {"Session":"Session 3 — Neural Networks","Concept Applied":"PINN (same backbone + physics loss)",
         "Where in Project":"Lab 3 — physics-constrained classifier",
         "Result":"ROC-AUC 0.742, Precision 68.0%, higher than MLP"},
        {"Session":"Session 8 — RAG","Concept Applied":"Retrieval-Augmented Generation via NotebookLM",
         "Where in Project":"Lab 1 — literature synthesis across 13 papers",
         "Result":"4 confirmed cross-paper claims; grounded, hallucination-free synthesis"},
        {"Session":"Session 9 — AI Pipelines","Concept Applied":"7-stage tool-chained workflow",
         "Where in Project":"Full project — each stage output feeds the next",
         "Result":"Reproducible, auditable research pipeline from literature → experiment → paper"},
        {"Session":"Session 3 — CNNs (context)","Concept Applied":"CNN-VMD NLOS detection (literature)",
         "Where in Project":"Lab 1 — CNN-VMD anchor paper (Anchor 7)",
         "Result":"NLOS errors at ~0.01 Hz — VMD can isolate them"},
        {"Session":"Session 6 — Transformers (context)","Concept Applied":"Not directly applied in experiment",
         "Where in Project":"Discussion — future work direction for sequence modelling over GNSS time series",
         "Result":"Identified as future-work opportunity"},
    ]
    st.dataframe(pd.DataFrame(course_rows), use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── RQ Answers ───────────────────────────────────────────────────────────
    st.markdown("### Research Question Answers — From Evidence Across All Three Labs")
    rq_answers = [
        ("RQ1", "Urban degradation mechanisms",
         "Lab 2 confirmed: median error 3.07 m, p95 9.15 m, max 167 m. "
         "Pseudorange uncertainty is ~1.6× higher below 15° than above 60°. "
         "Smartphone hardware (linear polarisation, duty-cycling) amplifies multipath absorption (Lab 1, Claim ④).",
         BLUE),
        ("RQ2", "Inadequacy of single-feature metrics",
         "Lab 2 (Tab C) showed that signals below 15° elevation frequently exceed C/N0 >30 dB-Hz due to building reflections. "
         "Lab 1 confirmed this across 4 anchor papers (Claim ①). "
         "C/N0 correlation with error is only r≈−0.14 — insufficient for classification alone.",
         CORAL),
        ("RQ3", "ML vs traditional filters",
         "Lab 3 MLP: ROC-AUC 0.732; PINN: 0.742. Both outperform a physics_risk-only filter (Lab 3 Tab D explorer). "
         "Literature comparison: GBDT 89% (Sun 2020), GA-BPNN reduces error from 25→4 m (Huang 2025). "
         "RAG Claim ③ confirmed across 4 papers.",
         GREEN),
        ("RQ4", "Down-weighting vs exclusion",
         "Retaining reliable epochs (label=0) achieves −17.5% median, −29% p95 without geometry degradation. "
         "Outright exclusion of all high-risk epochs would also remove many TP-but-useful epochs. "
         "RAG Claim ② confirmed: PDOP spikes when NLOS signals are discarded.",
         AMBER),
    ]
    for rq_id, title, answer, col in rq_answers:
        st.markdown(f"""<div class="d-card" style="border-left:4px solid {col}; border-radius:0 12px 12px 0">
        <h3>{rq_id} — {title}</h3>
        <p>{answer}</p>
        </div>""", unsafe_allow_html=True)

    # ── Central finding ───────────────────────────────────────────────────────
    st.markdown("""<div class="takeaway" style="margin-top:1.5rem">
    <div class="tk-lbl">Central Finding</div>
    <div class="tk-text">
    GNSS reliability prediction is tractable using <strong>11 epoch-level signal features</strong> derived from
    raw smartphone GNSS measurements. Both MLP and PINN achieve ~<strong>67% binary classification accuracy</strong>
    and ~<strong>17% median positioning error reduction</strong> on real urban driving data (SDC2023).
    The PINN's physics constraint — derived directly from the measured elevation-uncertainty relationship —
    improves ROC-AUC and Precision, confirming that domain physics can be embedded as a differentiable
    regulariser without sacrificing data fit.
    </div>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR + ROUTER
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Animated background (fixed layer behind all content) ─────────────────
    st.markdown("""
    <div class="gnss-bg">
      <div class="gnss-stars"></div>
      <div class="gnss-grid"></div>
      <div class="gnss-orbit-zone">
        <div class="gnss-ring r1"><span class="gnss-sat s1"></span></div>
        <div class="gnss-ring r2"><span class="gnss-sat s2"></span></div>
        <div class="gnss-ring r3"><span class="gnss-sat s3"></span></div>
      </div>
      <div class="gnss-pulse-zone">
        <div class="gnss-pw"></div>
        <div class="gnss-pw pw2"></div>
        <div class="gnss-pw pw3"></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        # ── Logos ─────────────────────────────────────────────────────────────
        lc1, lc2 = st.columns(2)
        logo1 = os.path.join(BASE, "BUAA.png")
        logo2 = os.path.join(BASE, "RCSSTEAP.jpg")
        if os.path.exists(logo1):
            with lc1: st.image(logo1, use_container_width=True)
        if os.path.exists(logo2):
            with lc2: st.image(logo2, use_container_width=True)

        # ── Lab title block ───────────────────────────────────────────────────
        st.markdown("""
        <div style="text-align:center;padding:.6rem 0 1rem;
             border-bottom:1px solid rgba(34,211,238,.12)">
          <div style="font-size:.55rem;font-weight:800;letter-spacing:3px;
               text-transform:uppercase;color:rgba(34,211,238,.45);margin-bottom:.35rem">
            ◆ Research Lab ◆
          </div>
          <div style="font-family:'Orbitron','Space Grotesk',sans-serif;
               font-size:.92rem;font-weight:900;letter-spacing:1.5px;
               background:linear-gradient(135deg,#22d3ee,#60a5fa,#a7f3d0);
               -webkit-background-clip:text;-webkit-text-fill-color:transparent;
               background-clip:text">
            PROJECT RESEARCH LAB
          </div>
          <div style="font-size:.68rem;color:rgba(160,196,232,.55);margin-top:.3rem;line-height:1.5">
            MASTA &nbsp;·&nbsp; AI &amp; Large Models<br>Beihang University (BUAA)
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Navigation ────────────────────────────────────────────────────────
        st.markdown("""
        <div style="font-size:.58rem;font-weight:800;letter-spacing:2.5px;
             text-transform:uppercase;color:rgba(34,211,238,.40);
             padding:.85rem 0 .4rem">
          ◈ &nbsp; Navigate
        </div>""", unsafe_allow_html=True)

        page = st.radio("Navigate", [
            "🏠  Home",
            "📚  Lab 1 — RAG Synthesis",
            "📊  Lab 2 — Dataset Analysis",
            "🧠  Lab 3 — ML Experiment",
            "🔗  Connections",
        ], label_visibility="collapsed")

        # ── Footer meta ───────────────────────────────────────────────────────
        st.markdown("""
        <div style="margin-top:1.4rem;border-top:1px solid rgba(34,211,238,.10);
             padding-top:.9rem">

          <div style="font-size:.60rem;font-weight:700;text-transform:uppercase;
               letter-spacing:1.5px;color:rgba(34,211,238,.38);margin-bottom:.5rem">
            ▸ Data Sources
          </div>
          <div style="font-size:.70rem;color:rgba(160,196,232,.50);line-height:1.65">
            SDC2023 · Smartphone Decimeter Challenge<br>
            685,524 raw GNSS observations<br>
            <code style="font-size:.62rem;color:rgba(34,211,238,.38)">8b4a2508-193f-4ac4-...</code>
          </div>

          <div style="font-size:.60rem;font-weight:700;text-transform:uppercase;
               letter-spacing:1.5px;color:rgba(34,211,238,.38);
               margin:.85rem 0 .5rem">
            ▸ Course Sessions
          </div>
          <div style="font-size:.70rem;color:rgba(160,196,232,.50);line-height:1.65">
            Session 3 &nbsp;·&nbsp; MLP / PINN<br>
            Session 8 &nbsp;·&nbsp; RAG<br>
            Session 9 &nbsp;·&nbsp; AI Pipeline
          </div>

          <div style="margin-top:1rem;padding:.55rem .75rem;
               background:rgba(34,211,238,.04);border:1px solid rgba(34,211,238,.10);
               border-radius:8px;font-size:.64rem;
               color:rgba(160,196,232,.45);line-height:1.6;text-align:center">
            Group 14 &nbsp;·&nbsp; Spring 2026<br>
            <span style="color:rgba(34,211,238,.35)">AI-Assisted GNSS Reliability</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    if "Home" in page:
        page_home()
    elif "Lab 1" in page:
        page_rag()
    elif "Lab 2" in page:
        page_data()
    elif "Lab 3" in page:
        page_ml()
    else:
        page_connections()


if __name__ == "__main__":
    main()
