import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Dashboard Deteksi Kapal Nelayan (YOLO)",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# KONFIGURASI ANGKA EVALUASI (Ganti sesuai hasil paper kalau sudah siap)
# ==============================================================================
PRECISION = 0.00   # contoh: 0.91
RECALL = 0.00      # contoh: 0.87
MAP_50 = 0.00      # contoh: 0.92
MAP_50_95 = 0.00   # contoh: 0.65

TOTAL_IMG = 236
TRAIN_IMG = 207
VALID_IMG = 19
TEST_IMG = 10
# ==============================================================================

# --- CUSTOM CSS: Dark Slate + Maritime Cyan Accents + Clean Animations ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --bg-main: #090d16;
        --bg-sidebar: #0d1422;
        --bg-card: rgba(15, 23, 42, 0.76);
        --bg-input: #162033;
        --border-subtle: rgba(148, 163, 184, 0.16);
        --border-accent: rgba(34, 211, 238, 0.42);
        --text-primary: #f8fafc;
        --text-secondary: #cbd5e1;
        --text-muted: #94a3b8;
        --accent: #22d3ee;
        --accent-2: #6366f1;
        --accent-soft: rgba(34, 211, 238, 0.12);
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: var(--text-primary) !important;
    }

    .stApp {
        background:
            radial-gradient(circle at 10% 8%, rgba(34, 211, 238, 0.10), transparent 34%),
            radial-gradient(circle at 90% 82%, rgba(99, 102, 241, 0.10), transparent 36%),
            radial-gradient(circle at 50% 0%, rgba(14, 165, 233, 0.06), transparent 45%),
            var(--bg-main) !important;
    }

    header[data-testid="stHeader"] {
        background: rgba(9, 13, 22, 0.84) !important;
        backdrop-filter: blur(12px);
        border-bottom: 1px solid var(--border-subtle);
    }
    header[data-testid="stHeader"] * {
        color: var(--text-secondary) !important;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1422 0%, #0a101d 100%) !important;
        border-right: 1px solid var(--border-subtle);
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] li,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: var(--text-primary) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: var(--text-muted) !important;
    }

    label[data-testid="stWidgetLabel"] p,
    div[data-testid="stRadio"] label p,
    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stMarkdownContainer"] h4 {
        color: var(--text-primary) !important;
    }
    [data-testid="stCaptionContainer"] p {
        color: var(--text-muted) !important;
    }

    @keyframes pulseDot {
        0%, 100% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.35); opacity: 0.55; }
    }
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(16, 185, 129, 0.10);
        border: 1px solid rgba(16, 185, 129, 0.35);
        color: #6ee7b7;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 999px;
        margin-bottom: 10px;
    }
    .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #34d399;
        box-shadow: 0 0 8px #34d399;
        animation: pulseDot 2s infinite ease-in-out;
    }

    @keyframes scanLine {
        0% { transform: translateY(0px); opacity: 0; }
        15% { opacity: 0.9; }
        85% { opacity: 0.9; }
        100% { transform: translateY(108px); opacity: 0; }
    }
    .yolo-scan-line {
        animation: scanLine 3.2s infinite ease-in-out;
    }

    .sidebar-card {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        padding: 14px 15px;
        margin: 12px 0;
    }
    .sidebar-card-title {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--accent);
        margin-bottom: 10px;
    }
    .meta-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 6px 0;
        border-bottom: 1px dashed rgba(148, 163, 184, 0.12);
        font-size: 0.82rem;
    }
    .meta-row:last-child {
        border-bottom: none;
        padding-bottom: 0;
    }
    .meta-key { color: var(--text-muted); }
    .meta-val { color: var(--text-primary); font-weight: 600; }

    .hero-card {
        position: relative;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 24px;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.94) 0%, rgba(12, 32, 54, 0.84) 60%, rgba(30, 41, 82, 0.68) 100%);
        border: 1px solid rgba(34, 211, 238, 0.24);
        border-radius: 20px;
        padding: 26px 30px;
        margin-bottom: 22px;
        box-shadow: 0 18px 42px rgba(0, 0, 0, 0.35);
    }
    .hero-left {
        flex: 1;
        min-width: 0;
    }
    .hero-right {
        flex-shrink: 0;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .hero-header-row {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 8px;
    }
    .hero-icon-box {
        width: 44px;
        height: 44px;
        border-radius: 12px;
        background: var(--accent-soft);
        border: 1px solid var(--border-accent);
        display: flex;
        align-items: center;
        justify-content: center;
        color: var(--accent);
        flex-shrink: 0;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: var(--text-primary);
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        color: var(--text-secondary);
        font-size: 0.94rem;
        margin: 0 0 16px 0;
        max-width: 640px;
        line-height: 1.5;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .pill {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid var(--border-subtle);
        color: var(--text-secondary);
        font-size: 0.78rem;
        font-weight: 600;
        padding: 5px 12px;
        border-radius: 999px;
    }
    .pill strong {
        color: var(--accent);
    }

    .ship-scene {
        width: 270px;
        padding: 12px;
        border-radius: 16px;
        background: rgba(9, 13, 22, 0.62);
        border: 1px solid rgba(34, 211, 238, 0.25);
        box-shadow: inset 0 0 24px rgba(34, 211, 238, 0.06);
    }
    @media (max-width: 900px) {
        .hero-card { flex-direction: column; align-items: flex-start; }
        .ship-scene { width: 100%; }
    }

    .kpi-card {
        position: relative;
        overflow: hidden;
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 15px;
        padding: 18px 20px;
        margin-bottom: 12px;
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .kpi-card::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, var(--accent), var(--accent-2));
        opacity: 0.85;
    }
    .kpi-card:hover {
        transform: translateY(-3px);
        border-color: rgba(34, 211, 238, 0.42);
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.28);
    }
    .kpi-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 8px;
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted);
    }
    .kpi-icon {
        color: var(--accent);
        background: rgba(34, 211, 238, 0.10);
        border: 1px solid rgba(34, 211, 238, 0.22);
        width: 30px;
        height: 30px;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: var(--text-primary);
        line-height: 1.1;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: var(--text-secondary);
        margin-top: 6px;
    }

    .glass-box {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 15px;
        padding: 18px 22px;
        margin-top: 12px;
    }
    .box-title {
        display: flex;
        align-items: center;
        gap: 8px;
        font-weight: 700;
        font-size: 0.94rem;
        color: var(--text-primary);
        margin-bottom: 8px;
    }
    .box-title svg {
        color: var(--accent);
    }

    [data-testid="stFileUploaderDropzone"] {
        background: linear-gradient(135deg, rgba(34, 211, 238, 0.07), rgba(15, 23, 42, 0.88)) !important;
        border: 1.5px dashed rgba(34, 211, 238, 0.44) !important;
        border-radius: 16px !important;
        padding: 28px 24px !important;
        transition: all 0.25s ease !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--accent) !important;
        background: linear-gradient(135deg, rgba(34, 211, 238, 0.13), rgba(15, 23, 42, 0.94)) !important;
        box-shadow: 0 0 0 4px rgba(34, 211, 238, 0.09), 0 12px 28px rgba(0, 0, 0, 0.30);
    }
    [data-testid="stFileUploaderDropzone"] svg {
        color: var(--accent) !important;
        fill: var(--accent) !important;
        width: 34px !important;
        height: 34px !important;
    }
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] div {
        color: var(--text-primary) !important;
    }
    [data-testid="stFileUploaderDropzone"] small {
        color: var(--text-muted) !important;
        font-size: 0.82rem !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background: rgba(34, 211, 238, 0.14) !important;
        color: var(--text-primary) !important;
        border: 1px solid rgba(34, 211, 238, 0.45) !important;
        border-radius: 10px !important;
        padding: 8px 18px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }
    [data-testid="stFileUploaderDropzone"] button:hover {
        background: var(--accent) !important;
        color: #090d16 !important;
        border-color: var(--accent) !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: var(--bg-card);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid var(--border-subtle);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        color: var(--text-muted) !important;
        font-weight: 600;
        border: none !important;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: var(--accent-soft) !important;
        color: var(--accent) !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: var(--accent) !important;
    }

    code {
        background: rgba(34, 211, 238, 0.10) !important;
        color: var(--accent) !important;
        border: 1px solid rgba(34, 211, 238, 0.22) !important;
        padding: 1px 6px !important;
        border-radius: 5px !important;
    }

    .sidebar-title {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 4px;
    }
    .sidebar-title svg { color: var(--accent); }

    .dash-footer {
        margin-top: 28px;
        padding-top: 14px;
        border-top: 1px solid var(--border-subtle);
        display: flex;
        justify-content: space-between;
        align-items: center;
        color: var(--text-muted);
        font-size: 0.78rem;
    }

    hr { border-color: var(--border-subtle) !important; }
    .block-container { padding-top: 1.5rem; padding-bottom: 1.8rem; }
</style>
""", unsafe_allow_html=True)

# --- SVG ICONS & ILUSTRASI KAPAL ---
SVG_SHIP_ICON = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 21c.6.5 1.2 1 2.5 1 2.5 0 2.5-2 5-2 1.3 0 1.9.5 2.5 1 .6.5 1.2 1 2.5 1 2.5 0 2.5-2 5-2 1.3 0 1.9.5 2.5 1"/><path d="M19.38 20A11.6 11.6 0 0 0 21 14l-9-4-9 4c0 2.9.94 5.34 2.81 7.76"/><path d="M19 13V7a2 2 0 0 0-2-2H7a2 2 0 0 0-2 2v6"/><path d="M12 10v4"/><path d="M12 2v3"/></svg>'
SVG_COMPASS = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>'
SVG_LAYERS = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>'
SVG_CHECK = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>'
SVG_INFO = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="16" y2="12"/><line x1="12" x2="12.01" y1="8" y2="8"/></svg>'
SVG_TARGET = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>'

SVG_HERO_BOAT_RAW = """
<div class="ship-scene">
  <svg viewBox="0 0 260 140" width="100%" height="140" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <linearGradient id="skyGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#0f2942"/>
        <stop offset="100%" stop-color="#091526"/>
      </linearGradient>
      <linearGradient id="seaGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#0ea5e9" stop-opacity="0.35"/>
        <stop offset="100%" stop-color="#0b1220" stop-opacity="0.95"/>
      </linearGradient>
      <linearGradient id="hullGrad" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0%" stop-color="#1e293b"/>
        <stop offset="100%" stop-color="#334155"/>
      </linearGradient>
      <linearGradient id="scanGrad" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0%" stop-color="#22d3ee" stop-opacity="0"/>
        <stop offset="50%" stop-color="#22d3ee" stop-opacity="0.85"/>
        <stop offset="100%" stop-color="#22d3ee" stop-opacity="0"/>
      </linearGradient>
    </defs>
    <rect x="0" y="0" width="260" height="140" rx="10" fill="url(#skyGrad)"/>
    <circle cx="215" cy="30" r="14" fill="#38bdf8" fill-opacity="0.16"/>
    <circle cx="215" cy="30" r="8" fill="#7dd3fc" fill-opacity="0.28"/>
    <g stroke="#38bdf8" stroke-opacity="0.08" stroke-width="1">
      <line x1="0" y1="35" x2="260" y2="35"/>
      <line x1="0" y1="70" x2="260" y2="70"/>
      <line x1="65" y1="0" x2="65" y2="140"/>
      <line x1="130" y1="0" x2="130" y2="140"/>
      <line x1="195" y1="0" x2="195" y2="140"/>
    </g>
    <path d="M0 100 Q32 94 65 100 T130 100 T195 100 T260 100 L260 140 L0 140 Z" fill="url(#seaGrad)"/>
    <path d="M0 112 Q35 106 70 112 T140 112 T210 112 T260 112" fill="none" stroke="#38bdf8" stroke-opacity="0.35" stroke-width="1.2"/>
    <path d="M0 124 Q30 119 60 124 T120 124 T180 124 T260 124" fill="none" stroke="#22d3ee" stroke-opacity="0.22" stroke-width="1"/>
    <g transform="translate(12, 4)">
      <line x1="122" y1="34" x2="122" y2="78" stroke="#cbd5e1" stroke-width="2.5"/>
      <path d="M122 36 L154 68 L122 68 Z" fill="#22d3ee" fill-opacity="0.22" stroke="#38bdf8" stroke-width="1.2"/>
      <line x1="122" y1="38" x2="90" y2="76" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="3,2"/>
      <path d="M122 34 L134 38 L122 42 Z" fill="#38bdf8"/>
      <rect x="92" y="64" width="32" height="16" rx="2.5" fill="#e2e8f0"/>
      <rect x="97" y="68" width="9" height="6" rx="1" fill="#0ea5e9"/>
      <rect x="109" y="68" width="9" height="6" rx="1" fill="#0ea5e9"/>
      <rect x="86" y="61" width="42" height="4" rx="1.5" fill="#38bdf8"/>
      <path d="M58 80 L176 80 L164 98 L72 98 Z" fill="url(#hullGrad)" stroke="#94a3b8" stroke-width="1.2"/>
      <path d="M62 85 L172 85" stroke="#22d3ee" stroke-width="2.2"/>
      <circle cx="88" cy="91" r="2.2" fill="#e2e8f0" fill-opacity="0.8"/>
      <circle cx="102" cy="91" r="2.2" fill="#e2e8f0" fill-opacity="0.8"/>
      <circle cx="116" cy="91" r="2.2" fill="#e2e8f0" fill-opacity="0.8"/>
    </g>
    <rect x="58" y="28" width="144" height="82" rx="4" fill="#22d3ee" fill-opacity="0.06" stroke="#22d3ee" stroke-width="1.2" stroke-dasharray="4,3"/>
    <g stroke="#22d3ee" stroke-width="2.6" fill="none">
      <path d="M58 40 L58 28 L70 28"/>
      <path d="M190 28 L202 28 L202 40"/>
      <path d="M58 98 L58 110 L70 110"/>
      <path d="M190 110 L202 110 L202 98"/>
    </g>
    <rect class="yolo-scan-line" x="58" y="28" width="144" height="2" fill="url(#scanGrad)"/>
    <rect x="58" y="13" width="96" height="15" rx="3" fill="#22d3ee"/>
    <text x="64" y="24" font-family="Plus Jakarta Sans, sans-serif" font-size="8.5" font-weight="800" fill="#090d16">kapal_nelayan</text>
  </svg>
</div>
"""

SVG_SIDEBAR_WAVE_RAW = """
<div style="margin-top:8px; margin-bottom:12px;">
  <svg viewBox="0 0 240 58" width="100%" height="58" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <linearGradient id="sbGrad" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#0ea5e9" stop-opacity="0.22"/>
        <stop offset="100%" stop-color="#6366f1" stop-opacity="0.16"/>
      </linearGradient>
    </defs>
    <rect width="240" height="58" rx="12" fill="url(#sbGrad)" stroke="rgba(34,211,238,0.22)"/>
    <path d="M0 40 Q30 30 60 40 T120 40 T180 40 T240 40 L240 58 L0 58 Z" fill="#22d3ee" fill-opacity="0.14"/>
    <path d="M0 46 Q30 38 60 46 T120 46 T180 46 T240 46" fill="none" stroke="#22d3ee" stroke-opacity="0.45" stroke-width="1.2"/>
    <g transform="translate(18, 12)" fill="none" stroke="#7dd3fc" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
      <path d="M2 22h28l-4 7H6l-4-7z" fill="#22d3ee" fill-opacity="0.28"/>
      <path d="M12 22v-9h8v9"/>
      <path d="M16 13V5"/>
      <path d="M16 6l8 5h-8"/>
    </g>
    <text x="64" y="27" font-family="Plus Jakarta Sans, sans-serif" font-size="11.5" font-weight="700" fill="#f8fafc">Maritime Vision</text>
    <text x="64" y="42" font-family="Plus Jakarta Sans, sans-serif" font-size="9.5" fill="#94a3b8">Object Detection • YOLO</text>
  </svg>
</div>
"""

# Rapatkan SVG menjadi satu baris agar tidak terbaca sebagai code block oleh Markdown
SVG_HERO_BOAT = "".join(line.strip() for line in SVG_HERO_BOAT_RAW.splitlines() if line.strip())
SVG_SIDEBAR_WAVE = "".join(line.strip() for line in SVG_SIDEBAR_WAVE_RAW.splitlines() if line.strip())

# --- DATA DATASET ---
df_split = pd.DataFrame({
    "Split": ["Train", "Valid", "Test"],
    "Jumlah Citra": [TRAIN_IMG, VALID_IMG, TEST_IMG],
    "Persentase (%)": [
        round(TRAIN_IMG / TOTAL_IMG * 100, 1),
        round(VALID_IMG / TOTAL_IMG * 100, 1),
        round(TEST_IMG / TOTAL_IMG * 100, 1),
    ],
    "Fungsi": [
        "Melatih bobot model deteksi objek",
        "Tuning hyperparameter & pantau overfitting",
        "Pengujian akhir performa model"
    ]
})

f1_score = (2 * PRECISION * RECALL / (PRECISION + RECALL)) if (PRECISION + RECALL) > 0 else 0.0

# --- SIDEBAR ---
with st.sidebar:
    st.markdown(f'<div class="sidebar-title">{SVG_COMPASS}<span>Navigasi & Info</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="status-badge"><span class="status-dot"></span>Dataset Ready • 236 Citra</div>', unsafe_allow_html=True)
    st.markdown(SVG_SIDEBAR_WAVE, unsafe_allow_html=True)

    st.markdown(f"""<div class="sidebar-card"><div class="sidebar-card-title">Ringkasan Proyek</div><div class="meta-row"><span class="meta-key">Objek</span><span class="meta-val">Kapal Nelayan</span></div><div class="meta-row"><span class="meta-key">Arsitektur</span><span class="meta-val">YOLO</span></div><div class="meta-row"><span class="meta-key">Total Data</span><span class="meta-val">{TOTAL_IMG} citra</span></div><div class="meta-row"><span class="meta-key">Format Label</span><span class="meta-val">.txt (YOLO)</span></div><div class="meta-row"><span class="meta-key">Mode</span><span class="meta-val">Laporan Statis</span></div></div>""", unsafe_allow_html=True)

    st.markdown(f"""<div class="sidebar-card"><div class="sidebar-card-title">Proporsi Split Data</div><div class="meta-row"><span class="meta-key">Train</span><span class="meta-val">{TRAIN_IMG} ({round(TRAIN_IMG/TOTAL_IMG*100, 1)}%)</span></div><div class="meta-row"><span class="meta-key">Valid</span><span class="meta-val">{VALID_IMG} ({round(VALID_IMG/TOTAL_IMG*100, 1)}%)</span></div><div class="meta-row"><span class="meta-key">Test</span><span class="meta-val">{TEST_IMG} ({round(TEST_IMG/TOTAL_IMG*100, 1)}%)</span></div></div>""", unsafe_allow_html=True)

    st.caption("Dashboard dokumentasi & visualisasi dataset deteksi kapal nelayan.")

# --- HERO HEADER ---
hero_html = f'<div class="hero-card"><div class="hero-left"><div class="hero-header-row"><div class="hero-icon-box">{SVG_SHIP_ICON}</div><h1 class="hero-title">Dashboard Deteksi Kapal Nelayan (YOLO)</h1></div><p class="hero-subtitle">Visualisasi distribusi dataset citra kapal, ringkasan metrik evaluasi model, dan galeri dokumentasi anotasi bounding box.</p><div class="badge-row"><span class="pill">Total Citra: <strong>{TOTAL_IMG}</strong></span><span class="pill">Train: <strong>{TRAIN_IMG}</strong> ({round(TRAIN_IMG/TOTAL_IMG*100,1)}%)</span><span class="pill">Valid: <strong>{VALID_IMG}</strong> ({round(VALID_IMG/TOTAL_IMG*100,1)}%)</span><span class="pill">Test: <strong>{TEST_IMG}</strong> ({round(TEST_IMG/TOTAL_IMG*100,1)}%)</span><span class="pill">Object Detection / YOLO</span></div></div><div class="hero-right">{SVG_HERO_BOAT}</div></div>'
st.markdown(hero_html, unsafe_allow_html=True)

# --- TABS ---
tab1, tab2, tab3 = st.tabs([
    ":material/bar_chart: Overview Dataset",
    ":material/track_changes: Evaluasi Model",
    ":material/image: Galeri Hasil"
])

PALETTE = ["#22d3ee", "#6366f1", "#38bdf8", "#818cf8"]

def style_plotly(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans", color="#e2e8f0"),
        title_font=dict(size=15, color="#f8fafc"),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    fig.update_xaxes(showgrid=False, linecolor="rgba(148,163,184,0.2)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)", linecolor="rgba(148,163,184,0.2)")
    return fig

# ==================== TAB 1: OVERVIEW DATASET ====================
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    kpi_items = [
        (c1, "Total Citra", f"{TOTAL_IMG}", "100% dataset berlabel", SVG_LAYERS),
        (c2, "Data Train", f"{TRAIN_IMG}", f"{round(TRAIN_IMG/TOTAL_IMG*100, 1)}% dari total", SVG_LAYERS),
        (c3, "Data Valid", f"{VALID_IMG}", f"{round(VALID_IMG/TOTAL_IMG*100, 1)}% dari total", SVG_CHECK),
        (c4, "Data Test", f"{TEST_IMG}", f"{round(TEST_IMG/TOTAL_IMG*100, 1)}% dari total", SVG_TARGET),
    ]
    for col, label, val, sub, icon in kpi_items:
        col.markdown(f'<div class="kpi-card"><div class="kpi-top"><span class="kpi-label">{label}</span><span class="kpi-icon">{icon}</span></div><div class="kpi-value">{val}</div><div class="kpi-sub">{sub}</div></div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        fig_bar = px.bar(
            df_split, x="Split", y="Jumlah Citra", text="Jumlah Citra",
            title="Distribusi Jumlah Citra per Split",
            color="Split", color_discrete_sequence=PALETTE
        )
        fig_bar.update_traces(textposition="outside", marker_line_width=0)
        fig_bar.update_layout(showlegend=False)
        st.plotly_chart(style_plotly(fig_bar), use_container_width=True)

    with col_right:
        fig_pie = px.pie(
            df_split, names="Split", values="Jumlah Citra", hole=0.58,
            title="Proporsi Pembagian Dataset",
            color="Split", color_discrete_sequence=PALETTE
        )
        fig_pie.update_traces(textinfo="percent+label", pull=[0.02, 0.04, 0.06])
        st.plotly_chart(style_plotly(fig_pie), use_container_width=True)

    st.markdown("#### Ringkasan Pembagian Dataset")
    st.dataframe(df_split, use_container_width=True, hide_index=True)

# ==================== TAB 2: EVALUASI MODEL ====================
with tab2:
    m1, m2, m3, m4, m5 = st.columns(5)
    metric_cards = [
        (m1, "Precision", f"{PRECISION:.2%}", "Akurasi prediksi positif"),
        (m2, "Recall", f"{RECALL:.2%}", "Cakupan objek terdeteksi"),
        (m3, "F1-Score", f"{f1_score:.2%}", "Rata-rata harmonis P & R"),
        (m4, "mAP@50", f"{MAP_50:.2%}", "Threshold IoU 0.50"),
        (m5, "mAP@50-95", f"{MAP_50_95:.2%}", "Rata-rata IoU 0.50–0.95"),
    ]
    for col, label, val, sub in metric_cards:
        col.markdown(f'<div class="kpi-card"><div class="kpi-top"><span class="kpi-label">{label}</span><span class="kpi-icon">{SVG_TARGET}</span></div><div class="kpi-value">{val}</div><div class="kpi-sub">{sub}</div></div>', unsafe_allow_html=True)

    df_metrics = pd.DataFrame({
        "Metrik": ["Precision", "Recall", "F1-Score", "mAP@50", "mAP@50-95"],
        "Nilai": [PRECISION, RECALL, f1_score, MAP_50, MAP_50_95]
    })

    g1, g2 = st.columns([1.25, 1])
    with g1:
        fig_metrics = px.bar(
            df_metrics, x="Metrik", y="Nilai", text_auto=".2%",
            range_y=[0, 1.1], title="Perbandingan Metrik Evaluasi",
            color="Metrik", color_discrete_sequence=["#22d3ee", "#38bdf8", "#818cf8", "#6366f1", "#06b6d4"]
        )
        fig_metrics.update_traces(textposition="outside")
        fig_metrics.update_layout(showlegend=False)
        st.plotly_chart(style_plotly(fig_metrics), use_container_width=True)

    with g2:
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=df_metrics["Nilai"].tolist() + [df_metrics["Nilai"].iloc[0]],
            theta=df_metrics["Metrik"].tolist() + [df_metrics["Metrik"].iloc[0]],
            fill="toself",
            fillcolor="rgba(34, 211, 238, 0.22)",
            line=dict(color="#22d3ee", width=2),
            name="Model YOLO"
        ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(148,163,184,0.2)"),
                angularaxis=dict(gridcolor="rgba(148,163,184,0.2)")
            ),
            title="Profil Keseimbangan Metrik",
            showlegend=False
        )
        st.plotly_chart(style_plotly(fig_radar), use_container_width=True)

    if MAP_50 == 0 and PRECISION == 0 and RECALL == 0:
        insight_text = "Untuk menampilkan nilai hasil paper pada grafik ini, ubah angka <code>PRECISION</code>, <code>RECALL</code>, <code>MAP_50</code>, dan <code>MAP_50_95</code> di bagian atas file <code>app.py</code>."
    elif MAP_50 >= 0.85:
        insight_text = f"Performa deteksi sangat baik (mAP@50: {MAP_50:.2%}, F1-Score: {f1_score:.2%}). Model konsisten mengenali objek kapal nelayan pada kondisi pengujian."
    elif MAP_50 >= 0.65:
        insight_text = f"Performa deteksi cukup baik (mAP@50: {MAP_50:.2%}, F1-Score: {f1_score:.2%}). Penambahan variasi dataset atau augmentasi dapat meningkatkan nilai mAP@50-95."
    else:
        insight_text = f"Nilai mAP@50 saat ini {MAP_50:.2%} (F1-Score: {f1_score:.2%}). Evaluasi ulang jumlah epoch, keseimbangan anotasi, atau ukuran dataset dapat membantu."

    st.markdown(f'<div class="glass-box"><div class="box-title">{SVG_INFO}<span>Catatan Evaluasi</span></div><span style="color:#cbd5e1; font-size:0.9rem;">{insight_text}</span></div>', unsafe_allow_html=True)

# ==================== TAB 3: GALERI HASIL ====================
with tab3:
    col_info, col_opt = st.columns([3, 1])
    with col_info:
        st.markdown("#### Dokumentasi Visual & Hasil Deteksi")
        st.caption("Unggah citra kapal (.jpg/.png) beserta file anotasi (.txt) jika ingin ditampilkan atau didokumentasikan.")
    with col_opt:
        grid_cols = st.radio("Tata Letak Grid", [1, 2], index=1, horizontal=True)

    uploaded = st.file_uploader(
        "Pilih satu atau beberapa gambar (opsional: sertakan file .txt label)",
        type=["png", "jpg", "jpeg", "txt"],
        accept_multiple_files=True
    )

    if uploaded:
        images = [f for f in uploaded if f.name.lower().endswith((".png", ".jpg", ".jpeg"))]
        labels = [f for f in uploaded if f.name.lower().endswith(".txt")]

        if images:
            cols = st.columns(grid_cols)
            for idx, file in enumerate(images):
                with cols[idx % grid_cols]:
                    st.image(file, caption=file.name, use_container_width=True)

        if labels:
            st.markdown("#### File Label Anotasi (.txt)")
            for lbl in labels:
                with st.expander(f"Isi anotasi: {lbl.name}"):
                    content = lbl.getvalue().decode("utf-8", errors="ignore")
                    st.code(content if content.strip() else "(File kosong / tidak ada objek)", language="text")
    else:
        guide_html = f'<div class="glass-box"><div class="box-title">{SVG_INFO}<span>Petunjuk Pengambilan & Unggah File</span></div><div style="color:#cbd5e1; font-size:0.9rem; line-height:1.7;">Dataset dibagi menjadi tiga folder utama: <code>train/</code>, <code>valid/</code>, dan <code>test/</code>. Di dalam masing-masing folder tersebut terdapat dua subfolder:<ul style="margin:6px 0 10px 18px; color:#94a3b8;"><li><code>images/</code> — berisi file citra kapal (format <code>.jpg</code> / <code>.jpeg</code> / <code>.png</code>).</li><li><code>labels/</code> — berisi file anotasi bounding box YOLO (format <code>.txt</code>) dengan nama yang sama seperti gambarnya.</li></ul><strong style="color:#f8fafc;">Cara unggah ke dashboard:</strong><br><span style="color:#94a3b8;">1. Klik <strong>Browse files</strong> (atau drag & drop) pada kotak di atas.<br>2. Buka salah satu folder (<code>train</code>, <code>valid</code>, atau <code>test</code>), lalu masuk ke folder <code>images/</code> untuk memilih gambar <code>.jpg</code>.<br>3. Pilih pasangan file gambar <code>.jpg</code> dan file label <code>.txt</code> dari folder <code>labels/</code> yang namanya sama (contoh: jika memilih <code>photo_23.jpg</code>, maka pilih juga <code>photo_23.txt</code>).</span></div></div>'
        st.markdown(guide_html, unsafe_allow_html=True)

# --- FOOTER ---
st.markdown('<div class="dash-footer"><span>Dashboard Deteksi Kapal Nelayan • YOLO</span><span>Dataset: 236 Citra Berlabel (Train / Valid / Test)</span></div>', unsafe_allow_html=True)
