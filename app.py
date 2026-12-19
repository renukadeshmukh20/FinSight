"""
FinSight  |  Financial Intelligence. Smarter Decisions.
A professional personal expense tracker built with Streamlit + Plotly.

Run it with:   streamlit run app.py
Each visitor's data is private to their own browser session (use Download backup to keep it).
Set the environment variable FINSIGHT_STORAGE=disk to save to a local ./data folder instead
(personal, single-user use only).
"""
from __future__ import annotations

import html
import json
import os
import uuid
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path

# =====================================================================
# 1. PAGE CONFIG  (must be the first Streamlit call)
# =====================================================================
st.set_page_config(
    page_title="FinSight | Expense Tracker",
    page_icon=":material/account_balance:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================
# 2. CONSTANTS & BRAND PALETTE
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent
# Storage: "session" (default) keeps every visitor's data private inside their own browser session.
# "disk" saves to ./data next to this file. Use it only for personal, single-user use on your own computer,
# because a hosted app would otherwise share one data folder between all visitors.
STORAGE_MODE = os.environ.get("FINSIGHT_STORAGE", "session").strip().lower()
PERSIST = STORAGE_MODE == "disk"
DATA_DIR = BASE_DIR / "data"
if PERSIST:
    DATA_DIR.mkdir(exist_ok=True)
TX_FILE = DATA_DIR / "transactions.csv"
BUDGET_FILE = DATA_DIR / "budgets.json"
GOAL_FILE = DATA_DIR / "goals.json"
SETTINGS_FILE = DATA_DIR / "settings.json"

# Sage  /  Blush  (soft, high-contrast)
PRIMARY = "#5A7A68"      # deep sage: buttons, key accents
DEEP = "#2F4037"         # dark forest: headings
SAGE = "#9FB8A6"      # sage (mid tone for charts and accents)
SAGE_DARK = "#6F907D"
BLUSH = "#F3DDD8"         # soft blush
CREAM = "#FAF6F3"
ROSE = "#E3B5AB"         # soft warning tone
ALERT = "#B5524A"        # over-budget tone
CLAY = "#B97A6D"         # terracotta: expenses, spending
WARN = "#C28B3C"         # amber: nearing a budget limit
INK = "#2F4037"          # main text colour
MUTED = "#5B6B62"        # secondary text colour
GRID = "#E6DDD6"

EXPENSE_CATEGORIES = [
    "Food & Dining", "Groceries", "Transport", "Shopping", "Bills & Utilities", "Rent",
    "Health", "Entertainment", "Education", "Travel", "Subscriptions", "Other",
]
INCOME_CATEGORIES = ["Salary", "Freelance", "Investments", "Gift", "Other Income"]
PAYMENT_METHODS = ["UPI", "Credit Card", "Debit Card", "Cash", "Net Banking", "Wallet"]
CURRENCIES = {"₹  INR": "₹", "$  USD": "$", "€  EUR": "€", "£  GBP": "£"}
PERIODS = ["This month", "Last month", "Last 3 months", "Last 6 months",
           "This year", "All time", "Custom"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

PALETTE = ["#5A7A68", "#B97A6D", "#2F4037", "#C4788A", "#4F7F86", "#A9833F",
           "#7A5C70", "#76874A", "#5F7490", "#8C6A56", "#8D6F96", "#6F907D"]   # all clearly visible on white
CATEGORY_COLORS = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(EXPENSE_CATEGORIES)}

TX_COLUMNS = ["id", "date", "type", "category", "description", "amount", "payment", "tags"]
DEFAULT_SETTINGS = {"currency": "₹", "alert_threshold": 80}
DEFAULT_BUDGETS = {c: 0 for c in EXPENSE_CATEGORIES}   # new users set their own budgets


# =====================================================================
# 3. DATA LAYER  (load / save / clean)
# =====================================================================
def new_id() -> str:
    return uuid.uuid4().hex[:8]


def _read_json(path: Path, default):
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return json.loads(json.dumps(default))  # deep copy of the default


def _write_json(path: Path, obj) -> None:
    if not PERSIST:
        return
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def clean_tx(df: pd.DataFrame) -> pd.DataFrame:
    """Make sure the transactions table always has the right columns and types."""
    df = df.copy()
    for col in TX_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[TX_COLUMNS]
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").round(2)
    df = df.dropna(subset=["date", "amount"])
    df = df[df["amount"] > 0].copy()
    df["type"] = df["type"].where(df["type"].isin(["Income", "Expense"]), "Expense")
    for col in ["category", "description", "payment", "tags"]:
        df[col] = df[col].fillna("").astype(str)
    df["category"] = df["category"].replace("", "Other")
    ids = df["id"].fillna("").astype(str)
    bad = ids.isin(["", "nan", "None"]) | ids.duplicated()
    if bad.any():
        ids = ids.copy()
        ids.loc[bad] = [new_id() for _ in range(int(bad.sum()))]
    df["id"] = ids
    return df.reset_index(drop=True)


def load_transactions() -> pd.DataFrame:
    if TX_FILE.exists():
        try:
            return clean_tx(pd.read_csv(TX_FILE))
        except Exception:  # corrupted file -> start clean instead of crashing
            pass
    return clean_tx(pd.DataFrame(columns=TX_COLUMNS))


def save_transactions(df: pd.DataFrame) -> None:
    df = clean_tx(df).sort_values("date", ascending=False, kind="stable").reset_index(drop=True)
    out = df.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    if PERSIST:
        out.to_csv(TX_FILE, index=False)
    st.session_state.tx = df


def save_budgets(b: dict) -> None:
    st.session_state.budgets = b
    _write_json(BUDGET_FILE, b)


def save_goals(g: list) -> None:
    st.session_state.goals = g
    _write_json(GOAL_FILE, g)


def save_settings(s: dict) -> None:
    st.session_state.settings = s
    _write_json(SETTINGS_FILE, s)


def init_state() -> None:
    """Load saved data in disk mode; otherwise every visitor starts with a clean, private workspace."""
    if "settings" not in st.session_state:
        saved = _read_json(SETTINGS_FILE, DEFAULT_SETTINGS) if PERSIST else {}
        st.session_state.settings = {**DEFAULT_SETTINGS, **saved}
    if "budgets" not in st.session_state:
        saved = _read_json(BUDGET_FILE, DEFAULT_BUDGETS) if PERSIST else {}
        st.session_state.budgets = {**DEFAULT_BUDGETS, **saved}
    if "goals" not in st.session_state:
        st.session_state.goals = _read_json(GOAL_FILE, []) if PERSIST else []
    if "tx" not in st.session_state:
        st.session_state.tx = load_transactions() if PERSIST else clean_tx(pd.DataFrame(columns=TX_COLUMNS))
    if "editor_ver" not in st.session_state:
        st.session_state.editor_ver = 0


def set_flash(msg: str) -> None:
    """Show a toast on the next run (survives st.rerun())."""
    st.session_state.flash = msg


def build_backup() -> str:
    """Everything the user has entered, as one JSON file they can keep and restore later."""
    tx = st.session_state.tx.copy()
    tx["date"] = tx["date"].dt.strftime("%Y-%m-%d")
    return json.dumps({
        "app": "FinSight", "version": 1, "exported": date.today().isoformat(),
        "settings": st.session_state.settings, "budgets": st.session_state.budgets,
        "goals": st.session_state.goals, "transactions": tx.to_dict(orient="records"),
    }, ensure_ascii=False, indent=2)


def restore_backup(raw: bytes) -> int:
    """Load a backup made by build_backup(). Returns the number of transactions restored."""
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or data.get("app") != "FinSight":
        raise ValueError("This is not a FinSight backup file.")
    tx = clean_tx(pd.DataFrame(data.get("transactions", [])))
    budgets = {c: max(float((data.get("budgets") or {}).get(c, 0) or 0), 0.0) for c in EXPENSE_CATEGORIES}
    goals = []
    for g in data.get("goals") or []:
        if isinstance(g, dict) and {"name", "target", "saved"} <= set(g):
            goals.append({"id": str(g.get("id") or new_id()), "name": str(g["name"]), "target": float(g["target"]),
                          "saved": float(g["saved"]), "deadline": str(g.get("deadline") or "")})
    raw_settings = data.get("settings") or {}
    currency = raw_settings.get("currency")
    threshold = int(raw_settings.get("alert_threshold", DEFAULT_SETTINGS["alert_threshold"]))
    settings = {"currency": currency if currency in CURRENCIES.values() else DEFAULT_SETTINGS["currency"],
                "alert_threshold": min(max(threshold, 50), 100)}
    save_transactions(tx)
    save_budgets(budgets)
    save_goals(goals)
    save_settings(settings)
    st.session_state.editor_ver += 1
    return len(tx)


# =====================================================================
# 4. HELPERS  (formatting, periods, maths)
# =====================================================================
def cur() -> str:
    return st.session_state.settings.get("currency", "₹")


def fmt(x: float, decimals: int = 0) -> str:
    """Money formatter. Uses Indian digit grouping (12,34,567) when currency is ₹."""
    sign = "-" if x < 0 else ""
    s = f"{abs(x):.{decimals}f}"
    whole, _, frac = s.partition(".")
    if cur() == "₹" and len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        whole = ",".join(parts + [tail])
    else:
        whole = f"{int(whole):,}"
    return f"{sign}{cur()}{whole}" + (f".{frac}" if frac else "")


def pct_change(now: float, before) -> float:
    if before is None or before == 0 or pd.isna(before):
        return float("nan")
    return (now - before) / before * 100


def esc(x) -> str:
    return html.escape(str(x))


def _lum(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))

    def lin(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def text_on(hex_color: str) -> str:
    """Pick white or dark text, whichever is easier to read on this colour."""
    lum = _lum(hex_color)
    white = 1.05 / (lum + 0.05)
    dark = (lum + 0.05) / (_lum(INK) + 0.05)
    return "#FFFFFF" if white >= dark else INK


def colors_for(labels) -> list:
    return [CATEGORY_COLORS.get(l, PALETTE[i % len(PALETTE)]) for i, l in enumerate(labels)]


def period_range(period: str, df: pd.DataFrame, custom=None):
    today = pd.Timestamp(date.today()).normalize()
    first = today.replace(day=1)
    if period == "This month":
        s, e = first, today
    elif period == "Last month":
        e = first - pd.Timedelta(days=1)
        s = e.replace(day=1)
    elif period == "Last 3 months":
        s, e = first - pd.DateOffset(months=2), today
    elif period == "Last 6 months":
        s, e = first - pd.DateOffset(months=5), today
    elif period == "This year":
        s, e = today.replace(month=1, day=1), today
    elif period == "All time":
        s = df["date"].min() if len(df) else first
        e = max(df["date"].max(), today) if len(df) else today
    elif period == "Custom" and custom:
        s, e = custom
    else:
        s, e = first, today
    return pd.Timestamp(s).normalize(), pd.Timestamp(e).normalize()


def previous_range(s: pd.Timestamp, e: pd.Timestamp):
    length = (e - s).days + 1
    pe = s - pd.Timedelta(days=1)
    ps = pe - pd.Timedelta(days=length - 1)
    return ps, pe


def slice_df(df: pd.DataFrame, s, e) -> pd.DataFrame:
    if s is None:
        return df.iloc[0:0]
    return df[(df["date"] >= s) & (df["date"] <= e)]


def monthly_summary(df: pd.DataFrame, n: int = 6) -> pd.DataFrame:
    end = pd.Timestamp(date.today()).to_period("M")
    idx = pd.period_range(end - (n - 1), end, freq="M")
    if df.empty:
        g = pd.DataFrame(0.0, index=idx, columns=["Income", "Expense"])
    else:
        d = df.assign(month=df["date"].dt.to_period("M"))
        g = d.pivot_table(index="month", columns="type", values="amount", aggfunc="sum", fill_value=0)
        for c in ("Income", "Expense"):
            if c not in g.columns:
                g[c] = 0.0
        g = g[["Income", "Expense"]].reindex(idx, fill_value=0.0)
    g.index.name = "month"
    return g.reset_index()


def budget_table(df: pd.DataFrame, budgets: dict, month: str) -> pd.DataFrame:
    m = df[(df["type"] == "Expense") & (df["date"].dt.strftime("%Y-%m") == month)]
    spent = m.groupby("category")["amount"].sum()
    rows = [{"category": c, "budget": float(b), "spent": float(spent.get(c, 0.0))}
            for c, b in budgets.items()]
    t = pd.DataFrame(rows, columns=["category", "budget", "spent"])
    t["pct"] = np.where(t["budget"] > 0, t["spent"] / t["budget"].where(t["budget"] > 0, 1) * 100, 0.0)
    return t


# =====================================================================
# 5. STYLING  (sage + blush, high-contrast text)
# =====================================================================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root{--primary:#5A7A68;--deep:#2F4037;--sage:#9FB8A6;--blush:#F3DDD8;--cream:#FAF6F3;
      --ink:#2F4037;--muted:#5B6B62;--line:#E6DDD6;}

/* ---------- base ---------- */
.stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp textarea,
.stApp button, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp td, .stApp th
{font-family:'Inter','Segoe UI',system-ui,sans-serif;}
.stApp{background:var(--cream);color:var(--ink);}
.block-container{padding-top:2rem;padding-bottom:2rem;max-width:1320px;}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu, footer{visibility:hidden;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5{color:var(--deep)!important;font-weight:600;letter-spacing:-.01em;}
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stWidgetLabel"] p,.stApp label p{color:var(--ink);}
.stApp [data-testid="stWidgetLabel"] p{font-weight:600;font-size:.82rem;letter-spacing:.02em;}
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] p{color:var(--muted)!important;}
hr{border-color:var(--line)!important;}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"]{background:#3F5648;border-right:none;}
section[data-testid="stSidebar"] *{color:#F3EEE9;}
.brand{display:flex;align-items:center;gap:.8rem;padding:.4rem .4rem 1.4rem .4rem;}
.brand-logo{width:40px;height:40px;background:#F3DDD8;color:#2F4037!important;display:flex;align-items:center;
            justify-content:center;font-size:1.25rem;font-weight:700;border-radius:0;}
.brand-name{font-size:1.25rem;font-weight:700;color:#FFFFFF!important;line-height:1.1;letter-spacing:.02em;}
.brand-tag{font-size:.7rem;color:#F3DDD8!important;letter-spacing:.08em;text-transform:uppercase;}
a[data-testid="stPageLink-NavLink"]{border-radius:0;padding:.6rem .9rem;margin-bottom:.15rem;border-left:3px solid transparent;transition:background .15s;}
a[data-testid="stPageLink-NavLink"]:hover{background:rgba(243,221,216,.14);}
a[data-testid="stPageLink-NavLink"][aria-current="page"]{background:#F3DDD8;border-left-color:#FFFFFF;}
a[data-testid="stPageLink-NavLink"][aria-current="page"] *{color:#2F4037!important;font-weight:600;}
.side-card{background:rgba(243,221,216,.10);border:1px solid rgba(243,221,216,.28);border-radius:0;padding:1rem;margin-top:1.4rem;}
.side-label{font-size:.68rem;letter-spacing:.12em;color:#F3DDD8!important;font-weight:600;}
.side-value{font-size:1.45rem;font-weight:700;color:#FFFFFF!important;margin:.15rem 0 .5rem 0;}
.side-sub{font-size:.76rem;color:#F3EEE9!important;margin-top:.45rem;}
.side-note{font-size:.74rem;color:#E4DDD6!important;line-height:1.45;margin:.9rem 0 .6rem 0;}
section[data-testid="stSidebar"] .stDownloadButton>button{background:var(--blush);}
section[data-testid="stSidebar"] .stDownloadButton>button:hover{background:#FFFFFF;}
section[data-testid="stSidebar"] .stDownloadButton>button p{color:var(--deep)!important;}
.side-track{height:6px;border-radius:0;background:rgba(255,255,255,.22);overflow:hidden;}
.side-fill{height:100%;border-radius:0;background:#F3DDD8;}

/* ---------- hero ---------- */
.hero{background:var(--blush);border-left:5px solid var(--primary);border-radius:0;padding:1.3rem 1.8rem;margin-bottom:1.3rem;}
.hero-title{color:var(--deep);font-size:1.65rem;font-weight:700;line-height:1.2;letter-spacing:-.01em;}
.hero-sub{color:#44564B;font-size:.95rem;margin-top:.3rem;}

/* ---------- cards ---------- */
div[class*="st-key-card_"]{background:#FFFFFF;border:1px solid var(--line);border-top:3px solid var(--sage);border-radius:0;
      padding:1.1rem 1.3rem;box-shadow:none;margin-bottom:.4rem;}
div[data-testid="stForm"]{border:none!important;padding:0!important;background:transparent!important;border-radius:0!important;}
.card-title{font-weight:600;font-size:1rem;color:var(--deep);letter-spacing:.01em;}
.card-sub{font-size:.82rem;color:var(--muted);margin-bottom:.4rem;}
.range-pill{display:inline-block;margin-top:1.75rem;background:var(--blush);color:var(--deep);
      font-weight:600;font-size:.82rem;padding:.5rem .9rem;border-radius:0;border-left:3px solid var(--primary);}

/* ---------- KPI ---------- */
.kpi{background:#FFFFFF;border:1px solid var(--line);border-left:4px solid var(--accent,#5A7A68);
     border-radius:0;padding:1rem 1.15rem;box-shadow:none;height:100%;}
.kpi-label{font-size:.72rem;font-weight:600;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);}
.kpi-value{font-size:1.6rem;font-weight:700;color:var(--deep);margin:.25rem 0;line-height:1.2;}
.kpi-delta{font-size:.78rem;font-weight:600;}
.kpi-delta.good{color:#2E7A5F;} .kpi-delta.bad{color:#B5524A;} .kpi-delta.flat{color:var(--muted);}

/* ---------- progress bars ---------- */
.pb{margin:.55rem 0 .9rem 0;}
.pb-head{display:flex;justify-content:space-between;font-size:.9rem;margin-bottom:.3rem;}
.pb-name{font-weight:600;color:var(--ink);} .pb-val{color:var(--muted);font-weight:500;}
.pb-track{height:8px;border-radius:0;background:#EEE8E2;overflow:hidden;}
.pb-fill{height:100%;border-radius:0;}
.pb-foot{font-size:.76rem;color:var(--muted);margin-top:.25rem;}

/* ---------- insights & list rows ---------- */
.insight{padding:.65rem .9rem;border-radius:0;background:var(--cream);border:1px solid var(--line);
         border-left:3px solid var(--sage);margin-bottom:.5rem;}
.insight-title{font-weight:600;color:var(--deep);font-size:.88rem;}
.insight-text{color:var(--ink);font-size:.86rem;line-height:1.45;}
.tx-row{display:flex;justify-content:space-between;align-items:center;padding:.6rem .2rem;border-bottom:1px solid var(--line);}
.tx-row:last-child{border-bottom:none;}
.tx-main{font-weight:600;color:var(--ink);font-size:.9rem;} .tx-meta{color:var(--muted);font-size:.76rem;}
.tx-amt{font-weight:700;font-size:.92rem;} .tx-amt.out{color:#B5524A;} .tx-amt.in{color:#2E7A5F;}

/* ---------- widgets ---------- */
.stButton>button,.stFormSubmitButton>button,.stDownloadButton>button{background:var(--primary);color:#FFFFFF;border:none;
      border-radius:0;padding:.55rem 1.2rem;font-weight:600;box-shadow:none;transition:background .15s;}
.stButton>button:hover,.stFormSubmitButton>button:hover,.stDownloadButton>button:hover{background:var(--deep);color:#FFFFFF;}
.stButton>button p,.stFormSubmitButton>button p,.stDownloadButton>button p{color:#FFFFFF!important;font-weight:600;font-size:.84rem;letter-spacing:.04em;}
div[data-baseweb="input"],div[data-baseweb="base-input"],div[data-baseweb="select"]>div,div[data-baseweb="textarea"]{
      background:#FFFFFF!important;border-color:#6F907D!important;border-radius:0!important;}
.stApp input,.stApp textarea{color:var(--ink)!important;-webkit-text-fill-color:var(--ink)!important;}
div[data-baseweb="select"] *{color:var(--ink);}
span[data-baseweb="tag"]{background:var(--primary)!important;border-radius:0!important;}
span[data-baseweb="tag"] *{color:#FFFFFF!important;}
div[data-baseweb="popover"],div[data-baseweb="popover"]>div{border-radius:0!important;}
div[data-baseweb="popover"] ul[role="listbox"]{background:#FFFFFF!important;}
div[data-baseweb="popover"] li{color:var(--ink)!important;}
div[data-baseweb="popover"] li:hover{background:var(--blush)!important;}
.stTabs [data-baseweb="tab-list"]{gap:.2rem;border-bottom:1px solid var(--line);}
.stTabs [data-baseweb="tab"]{padding:.6rem 1.1rem;border-radius:0;}
.stTabs [data-baseweb="tab"] p{color:var(--muted);font-weight:600;font-size:.88rem;}
.stTabs [aria-selected="true"] p{color:var(--deep)!important;font-weight:700;}
.stTabs [data-baseweb="tab-highlight"]{background:var(--primary)!important;height:3px;}
div[data-testid="stAlert"]{border-radius:0;}
div[data-testid="stExpander"]{background:#FFFFFF;border:1px solid var(--line);border-radius:0;}
div[data-testid="stExpander"] details{border-radius:0;}
/* ---------- always-light, high-visibility widgets (work even if the browser or app theme is dark) ---------- */
:root{color-scheme:light;}
.stApp [data-testid="stMarkdownContainer"] :is(p,li,strong,em,ol,ul){color:var(--ink);}
.stApp [data-testid="stWidgetLabel"] p,.stApp label p{font-size:.86rem;font-weight:600;color:var(--deep)!important;}
.stApp input,.stApp textarea{font-size:.95rem!important;font-weight:500;}
.stApp input::placeholder,.stApp textarea::placeholder{color:#66766C!important;-webkit-text-fill-color:#66766C!important;opacity:1;}
div[data-baseweb="input"]:focus-within,div[data-baseweb="select"]>div:focus-within,div[data-baseweb="textarea"]:focus-within{
      border-color:var(--primary)!important;box-shadow:0 0 0 3px rgba(90,122,104,.28)!important;}
[data-testid="stNumberInput"] button{background:var(--blush)!important;border-radius:0!important;}
[data-testid="stNumberInput"] button,[data-testid="stNumberInput"] button *{color:var(--deep)!important;fill:var(--deep)!important;}
div[data-baseweb="select"] svg,div[data-baseweb="input"] svg{fill:var(--deep)!important;color:var(--deep)!important;}
div[data-baseweb="select"] input{color:var(--ink)!important;-webkit-text-fill-color:var(--ink)!important;}
div[data-baseweb="popover"]>div,div[data-baseweb="popover"] ul{background:#FFFFFF!important;}
div[data-baseweb="popover"] *{color:var(--ink);}
div[data-baseweb="popover"] li[aria-selected="true"]{background:var(--blush)!important;}
div[data-baseweb="calendar"],div[data-baseweb="calendar"] *{background-color:#FFFFFF;color:var(--ink)!important;}
div[data-baseweb="calendar"] [aria-selected="true"],div[data-baseweb="calendar"] [aria-selected="true"] *{background-color:var(--primary)!important;color:#FFFFFF!important;}
[data-testid="stFileUploaderDropzone"]{background:#FFFFFF!important;border:1.5px dashed #6F907D!important;border-radius:0!important;}
[data-testid="stFileUploaderDropzone"] *{color:var(--ink);}
[data-testid="stFileUploaderDropzone"] button{background:var(--primary)!important;border-radius:0!important;}
[data-testid="stFileUploaderDropzone"] button,[data-testid="stFileUploaderDropzone"] button *{color:#FFFFFF!important;}
div[data-testid="stAlert"]{background:#FFFFFF!important;border:1px solid var(--line)!important;border-left:4px solid var(--primary)!important;}
div[data-testid="stAlert"] *{color:var(--ink)!important;}
div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]){border-left-color:#B5524A!important;}
div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]){border-left-color:#C28B3C!important;}
div[data-testid="stExpander"] summary,div[data-testid="stExpander"] summary *{color:var(--ink)!important;font-weight:600;}
[data-testid="stSlider"] *{color:var(--ink);}
div[data-testid="stToast"]{background:#2F4037!important;border-radius:0!important;}
div[data-testid="stToast"] *{color:#FFFFFF!important;}
.stButton>button:disabled,.stFormSubmitButton>button:disabled{background:#D9DFD6!important;box-shadow:none;}
.stButton>button:disabled p{color:#5B6B62!important;}
/* ---------- HARD OVERRIDES: a dark browser/app theme must never reach form controls or the menu ---------- */
:is([data-testid="stTextInput"],[data-testid="stNumberInput"],[data-testid="stDateInput"],[data-testid="stTimeInput"],
    [data-testid="stSelectbox"],[data-testid="stMultiSelect"],[data-testid="stTextArea"]) :is(div,input,textarea){
      background-color:#FFFFFF!important;}
:is([data-testid="stTextInput"],[data-testid="stNumberInput"],[data-testid="stDateInput"],[data-testid="stTimeInput"],
    [data-testid="stSelectbox"],[data-testid="stMultiSelect"],[data-testid="stTextArea"]) :is(div,input,textarea,span,p){
      color:var(--ink)!important;-webkit-text-fill-color:var(--ink);}
[data-testid="stMultiSelect"] span[data-baseweb="tag"],[data-testid="stMultiSelect"] span[data-baseweb="tag"] *{
      background-color:var(--primary)!important;color:#FFFFFF!important;-webkit-text-fill-color:#FFFFFF;}
[data-testid="stNumberInput"] button,[data-testid="stNumberInput"] button *{background-color:var(--blush)!important;}
div[data-baseweb="popover"] :is(div,ul,li){background-color:#FFFFFF!important;color:var(--ink)!important;}
div[data-baseweb="popover"] li:hover,div[data-baseweb="popover"] li[aria-selected="true"]{background-color:var(--blush)!important;}
label[data-baseweb="radio"] > div:first-child{background-color:#FFFFFF!important;border-color:#6F907D!important;}
label[data-baseweb="radio"]:has(input:checked) > div:first-child{background-color:var(--primary)!important;border-color:var(--primary)!important;}
label[data-baseweb="checkbox"] > span:first-of-type{background-color:#FFFFFF!important;border-color:#6F907D!important;}
label[data-baseweb="checkbox"]:has(input:checked) > span:first-of-type{background-color:var(--primary)!important;border-color:var(--primary)!important;}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] :is(p,li,strong,em,span){color:#F3EEE9!important;}
section[data-testid="stSidebar"] a:hover:not([aria-current="page"]){background-color:rgba(243,221,216,.16)!important;}
section[data-testid="stSidebar"] a[aria-current="page"]{background-color:#F3DDD8!important;}
section[data-testid="stSidebar"] a[aria-current="page"],section[data-testid="stSidebar"] a[aria-current="page"] *{color:#2F4037!important;font-weight:700;}
"""


THEME_TOML = """# FinSight theme: sage and blush, sharp corners, high-contrast text
[theme]
base = "light"
primaryColor = "#5A7A68"
backgroundColor = "#FAF6F3"
secondaryBackgroundColor = "#F3DDD8"
textColor = "#2F4037"
font = "sans serif"
baseRadius = "none"

[theme.sidebar]
backgroundColor = "#3F5648"
secondaryBackgroundColor = "#4C6656"
textColor = "#F3EEE9"
primaryColor = "#F3DDD8"

[browser]
gatherUsageStats = false
"""


def ensure_theme_file() -> None:
    """Streamlit reads its theme from .streamlit/config.toml when the server starts.
    If that file was forgotten at deployment, create it so the light theme applies after the next restart."""
    try:
        cfg = BASE_DIR / ".streamlit" / "config.toml"
        if not cfg.exists():
            cfg.parent.mkdir(exist_ok=True)
            cfg.write_text(THEME_TOML, encoding="utf-8")
    except OSError:
        pass


def inject_css() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# =====================================================================
# 6. UI BUILDING BLOCKS
# =====================================================================
def card(name: str):
    return st.container(key=f"card_{name}")


def card_title(title: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="card-title">{esc(title)}</div>'
        + (f'<div class="card-sub">{esc(sub)}</div>' if sub else ""),
        unsafe_allow_html=True,
    )


def hero(title: str, sub: str) -> None:
    st.markdown(
        f'<div class="hero"><div class="hero-title">{esc(title)}</div>'
        f'<div class="hero-sub">{esc(sub)}</div></div>',
        unsafe_allow_html=True,
    )


def kpi(label: str, value: str, delta=None, good_when_up: bool = True,
        accent: str = PRIMARY, note: str = "") -> None:
    delta_html = ""
    if delta is not None and not pd.isna(delta):
        up = delta >= 0
        cls = "flat" if abs(delta) < 0.05 else ("good" if up == good_when_up else "bad")
        arrow = "▲" if up else "▼"
        delta_html = f'<div class="kpi-delta {cls}">{arrow} {abs(delta):.1f}% vs previous period</div>'
    elif note:
        delta_html = f'<div class="kpi-delta flat">{esc(note)}</div>'
    st.markdown(
        f'<div class="kpi" style="--accent:{accent}"><div class="kpi-label">{esc(label)}</div>'
        f'<div class="kpi-value">{value}</div>{delta_html}</div>',
        unsafe_allow_html=True,
    )


def progress_html(label: str, spent: float, budget: float, threshold: int) -> str:
    pct = spent / budget * 100 if budget > 0 else 0
    colour = ALERT if pct >= 100 else (WARN if pct >= threshold else SAGE_DARK)
    if pct >= 100:
        msg = f"Over budget by {fmt(spent - budget)}"
    else:
        msg = f"{fmt(budget - spent)} left  ·  {pct:.0f}% used"
    return (
        f'<div class="pb"><div class="pb-head"><span class="pb-name">{esc(label)}</span>'
        f'<span class="pb-val">{fmt(spent)} / {fmt(budget)}</span></div>'
        f'<div class="pb-track"><div class="pb-fill" style="width:{min(pct, 100):.1f}%;background:{colour}"></div></div>'
        f'<div class="pb-foot">{msg}</div></div>'
    )


def insight_html(title: str, text: str) -> str:
    return (f'<div class="insight"><div class="insight-title">{esc(title)}</div>'
            f'<div class="insight-text">{esc(text)}</div></div>')


def tx_rows_html(df: pd.DataFrame) -> str:
    out = []
    for _, r in df.iterrows():
        is_exp = r["type"] == "Expense"
        sign = "-" if is_exp else "+"
        name = r["description"] or r["category"]
        out.append(
            f'<div class="tx-row"><div><div class="tx-main">{esc(name)}</div>'
            f'<div class="tx-meta">{esc(r["category"])} · {esc(r["payment"])} · {r["date"]:%d %b %Y}</div></div>'
            f'<div class="tx-amt {"out" if is_exp else "in"}">{sign}{fmt(r["amount"])}</div></div>'
        )
    return "".join(out)


def restore_widget(key: str) -> None:
    up = st.file_uploader("Restore from a FinSight backup (.json)", type="json", key=f"{key}_file")
    if up is not None and st.button("Restore backup", key=f"{key}_btn"):
        try:
            n = restore_backup(up.getvalue())
            set_flash(f"Backup restored: {n} transaction(s).")
            st.rerun()
        except Exception as ex:
            st.error(f"Could not restore that file: {ex}")


def empty_state() -> None:
    with card("empty"):
        st.markdown("### Welcome to FinSight")
        st.write("Track your spending, set budgets and see exactly where your money goes. Getting started takes a minute:")
        st.markdown("1. Open **Add Transaction** in the sidebar and record your first expense or income.\n"
                    "2. Set monthly limits under **Budgets & Goals**.\n"
                    "3. Come back here for charts and insights, or open **Settings** to change your currency.")
        if not PERSIST:
            st.caption("Your data stays private to this browser session and isn't saved on a server. "
                       "Use Download backup in the sidebar to keep it, and restore it below next time.")
        with st.expander("Returning? Restore a backup"):
            restore_widget("empty_restore")


# ----------------------------- charts --------------------------------
def style_fig(fig: go.Figure, height: int = 340, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=24, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=INK),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=SAGE, font=dict(color=INK, size=13)),
        legend=dict(font=dict(color=INK, size=12), bgcolor="rgba(0,0,0,0)"),
        showlegend=legend,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, zeroline=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED))
    return fig


def show_chart(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displayModeBar": False})


def donut(labels, values, colors, title: str, center_value: str, height: int = 340) -> go.Figure:
    """Donut chart with the total centred exactly inside the hole.

    The ring uses the default full-size domain and the centre label is anchored at the
    middle of the same plotting area (paper x=0.5, y=0.5), so the two can never drift apart.
    The legend sits outside the plot on the right; Plotly shrinks the plot area to fit it.
    """
    n = len(center_value)
    value_size = 22 if n <= 8 else (18 if n <= 11 else 15)   # shrink long numbers so they fit the hole
    fig = go.Figure(go.Pie(
        labels=list(labels), values=list(values), hole=0.62, sort=False, direction="clockwise",
        marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2.5)),
        textinfo="percent", textposition="inside", insidetextorientation="horizontal",
        textfont=dict(size=13, color=[text_on(c) for c in colors]),
        hovertemplate="<b>%{label}</b><br>" + cur() + "%{value:,.0f}  ·  %{percent}<extra></extra>",
    ))
    style_fig(fig, height)
    fig.update_layout(
        uniformtext_minsize=11, uniformtext_mode="hide",
        legend=dict(x=1.02, y=0.5, xanchor="left", yanchor="middle", font=dict(size=13, color=INK)),
        annotations=[dict(
            text=(f"<span style='font-size:12px;color:{MUTED}'>{title}</span><br>"
                  f"<b style='font-size:{value_size}px;color:{DEEP}'>{center_value}</b>"),
            x=0.5, y=0.5, xref="paper", yref="paper", xanchor="center", yanchor="middle",
            showarrow=False, align="center")],
    )
    return fig


def category_donut(exp: pd.DataFrame, key: str) -> None:
    g = exp.groupby("category")["amount"].sum().sort_values(ascending=False)
    fig = donut(g.index, g.values, colors_for(g.index), "Total spent", fmt(g.sum()))
    show_chart(fig, key)


def payment_donut(exp: pd.DataFrame, key: str) -> None:
    g = exp.groupby("payment")["amount"].sum().sort_values(ascending=False)
    fig = donut(g.index, g.values, [PALETTE[i % len(PALETTE)] for i in range(len(g))], "Methods", str(len(g)))
    show_chart(fig, key)


def monthly_chart(df: pd.DataFrame, n: int, key: str) -> None:
    g = monthly_summary(df, n)
    x = g["month"].dt.strftime("%b %y")
    fig = go.Figure()
    fig.add_bar(x=x, y=g["Income"], name="Income", marker_color=PRIMARY,
                hovertemplate="Income<br>" + cur() + "%{y:,.0f}<extra></extra>")
    fig.add_bar(x=x, y=g["Expense"], name="Expenses", marker_color=CLAY,
                hovertemplate="Expenses<br>" + cur() + "%{y:,.0f}<extra></extra>")
    fig.add_scatter(x=x, y=g["Income"] - g["Expense"], name="Net savings", mode="lines+markers",
                    line=dict(color=DEEP, width=3, dash="dot"),
                    marker=dict(size=9, color="#FFFFFF", line=dict(color=DEEP, width=2)),
                    hovertemplate="Net savings<br>" + cur() + "%{y:,.0f}<extra></extra>")
    style_fig(fig, 340)
    fig.update_layout(barmode="group", bargap=0.28, legend=dict(orientation="h", y=1.13, x=0))
    show_chart(fig, key)


def daily_chart(exp: pd.DataFrame, s, e, key: str) -> None:
    days = pd.date_range(s, e)
    ser = exp.groupby("date")["amount"].sum().reindex(days, fill_value=0.0)
    window, label = 7, "7-day average"
    if len(days) > 120:
        ser, window, label = ser.resample("W").sum(), 4, "4-week average"
    avg = ser.rolling(window, min_periods=1).mean()
    fig = go.Figure()
    fig.add_scatter(x=ser.index, y=ser.values, name="Spending", mode="lines", fill="tozeroy",
                    line=dict(color=CLAY, width=1.5), fillcolor="rgba(185,122,109,0.22)",
                    hovertemplate="%{x|%d %b}<br>" + cur() + "%{y:,.0f}<extra></extra>")
    fig.add_scatter(x=avg.index, y=avg.values, name=label, mode="lines",
                    line=dict(color=PRIMARY, width=3.2),
                    hovertemplate=label + "<br>" + cur() + "%{y:,.0f}<extra></extra>")
    style_fig(fig, 320)
    fig.update_layout(legend=dict(orientation="h", y=1.14, x=0), hovermode="x unified")
    show_chart(fig, key)


def cumulative_chart(df: pd.DataFrame, budgets: dict, key: str) -> None:
    today = pd.Timestamp(date.today()).normalize()
    ms = today.replace(day=1)
    me = ms + pd.offsets.MonthEnd(0)
    m = df[(df["type"] == "Expense") & (df["date"] >= ms) & (df["date"] <= today)]
    cum = m.groupby("date")["amount"].sum().reindex(pd.date_range(ms, today), fill_value=0.0).cumsum()
    total_budget = float(sum(budgets.values()))
    fig = go.Figure()
    if total_budget > 0:
        fig.add_scatter(x=[ms, me], y=[0, total_budget], name="Budget pace", mode="lines",
                        line=dict(color=CLAY, width=2.5, dash="dash"),
                        hovertemplate="Budget pace<br>" + cur() + "%{y:,.0f}<extra></extra>")
    fig.add_scatter(x=cum.index, y=cum.values, name="Actual spending", mode="lines", fill="tozeroy",
                    line=dict(color=PRIMARY, width=3.2), fillcolor="rgba(159,184,166,0.40)",
                    hovertemplate="%{x|%d %b}<br>" + cur() + "%{y:,.0f}<extra></extra>")
    style_fig(fig, 320)
    fig.update_layout(legend=dict(orientation="h", y=1.14, x=0), hovermode="x unified")
    show_chart(fig, key)


def weekday_chart(exp: pd.DataFrame, s, e, key: str) -> None:
    tot = exp.groupby(exp["date"].dt.day_name())["amount"].sum().reindex(WEEKDAYS, fill_value=0.0)
    counts = pd.Series(pd.date_range(s, e).day_name()).value_counts().reindex(WEEKDAYS, fill_value=1)
    avg = tot / counts.replace(0, 1)
    colours = [DEEP if v == avg.max() and v > 0 else "#7B9886" for v in avg.values]
    fig = go.Figure(go.Bar(x=[d[:3] for d in WEEKDAYS], y=avg.values, marker_color=colours,
                           hovertemplate="%{x}<br>Avg " + cur() + "%{y:,.0f}<extra></extra>"))
    style_fig(fig, 320, legend=False)
    fig.update_layout(bargap=0.3)
    show_chart(fig, key)


def heatmap_chart(exp: pd.DataFrame, key: str) -> None:
    pv = (exp.assign(month=exp["date"].dt.strftime("%Y-%m"))
          .pivot_table(index="category", columns="month", values="amount", aggfunc="sum", fill_value=0))
    pv = pv.loc[pv.sum(axis=1).sort_values(ascending=True).index]
    xs = [pd.to_datetime(c + "-01").strftime("%b %y") for c in pv.columns]
    fig = go.Figure(go.Heatmap(
        z=pv.values, x=xs, y=list(pv.index), xgap=3, ygap=3,
        colorscale=[[0, "#FAF6F3"], [0.5, "#9FB8A6"], [1, "#2F4037"]],
        texttemplate="%{z:,.0f}", textfont=dict(size=11),
        colorbar=dict(thickness=12, tickfont=dict(color=MUTED)),
        hovertemplate="%{y}<br>%{x}: " + cur() + "%{z:,.0f}<extra></extra>"))
    style_fig(fig, max(320, 34 * len(pv) + 80), legend=False)
    show_chart(fig, key)


def top_items_chart(exp: pd.DataFrame, key: str) -> None:
    name = exp["description"].str.strip().replace("", np.nan).fillna(exp["category"])
    g = exp.assign(name=name).groupby("name")["amount"].sum().sort_values(ascending=False).head(8)
    g = g.iloc[::-1]
    fig = go.Figure(go.Bar(x=g.values, y=list(g.index), orientation="h", marker_color=PRIMARY,
                           hovertemplate="%{y}<br>" + cur() + "%{x:,.0f}<extra></extra>"))
    style_fig(fig, 320, legend=False)
    fig.update_layout(bargap=0.3)
    fig.update_xaxes(showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    show_chart(fig, key)


def stacked_category_chart(exp: pd.DataFrame, key: str) -> None:
    pv = (exp.assign(month=exp["date"].dt.strftime("%Y-%m"))
          .pivot_table(index="month", columns="category", values="amount", aggfunc="sum", fill_value=0)
          .sort_index())
    xs = [pd.to_datetime(c + "-01").strftime("%b %y") for c in pv.index]
    fig = go.Figure()
    for cat in pv.sum().sort_values(ascending=False).index:
        fig.add_bar(x=xs, y=pv[cat], name=cat, marker_color=CATEGORY_COLORS.get(cat, PRIMARY),
                    hovertemplate=cat + "<br>" + cur() + "%{y:,.0f}<extra></extra>")
    style_fig(fig, 360)
    fig.update_layout(barmode="stack", bargap=0.3)
    show_chart(fig, key)


# =====================================================================
# 7. FILTER WIDGETS
# =====================================================================
def period_widgets(df: pd.DataFrame, key: str, col_a, col_b, default: str = "This month"):
    with col_a:
        period = st.selectbox("Period", PERIODS, index=PERIODS.index(default), key=f"{key}_period")
    custom = None
    if period == "Custom":
        with col_b:
            today = date.today()
            val = st.date_input("Date range", value=(today - timedelta(days=29), today), key=f"{key}_range")
            if isinstance(val, (tuple, list)) and len(val) == 2:
                custom = (pd.Timestamp(val[0]), pd.Timestamp(val[1]))
    s, e = period_range(period, df, custom)
    with col_b:
        if period != "Custom":
            st.markdown(f'<div class="range-pill">{s:%d %b %Y} → {e:%d %b %Y}</div>', unsafe_allow_html=True)
    ps = pe = None
    if period != "All time":
        ps, pe = previous_range(s, e)
    return s, e, ps, pe


# =====================================================================
# 8. INSIGHTS ENGINE
# =====================================================================
def build_insights(exp: pd.DataFrame, inc: pd.DataFrame, s, e, prev_total, df_all, budgets, threshold):
    items = []
    if exp.empty:
        return [insight_html("No spending found", "There are no expenses in this period yet.")]
    total = exp["amount"].sum()
    by_cat = exp.groupby("category")["amount"].sum().sort_values(ascending=False)
    items.append(insight_html("Top spending category",
                              f"{by_cat.index[0]} takes {by_cat.iloc[0] / total * 100:.0f}% of your spending ({fmt(by_cat.iloc[0])})."))
    chg = pct_change(total, prev_total)
    if not pd.isna(chg):
        items.append(insight_html("Spending trend",
                                  f"You spent {abs(chg):.0f}% {'less' if chg < 0 else 'more'} than in the previous period."))
    big = exp.loc[exp["amount"].idxmax()]
    items.append(insight_html("Largest single expense",
                              f"{fmt(big['amount'])} on {big['description'] or big['category']} ({big['date']:%d %b})."))
    wd = exp.groupby(exp["date"].dt.day_name())["amount"].sum()
    items.append(insight_html("Costliest weekday", f"{wd.idxmax()} is when you spend the most ({fmt(wd.max())} in total)."))
    today = pd.Timestamp(date.today()).normalize()
    if s == today.replace(day=1) and e == today:
        days_in_month = (today + pd.offsets.MonthEnd(0)).day
        proj = total / max(today.day, 1) * days_in_month
        total_budget = sum(budgets.values())
        extra = f" Your total monthly budget is {fmt(total_budget)}." if total_budget else ""
        items.append(insight_html("Month-end projection",
                                  f"At this pace you will spend about {fmt(proj)} this month.{extra}"))
    subs = exp[exp["category"] == "Subscriptions"]["amount"].sum()
    if subs > 0:
        items.append(insight_html("Recurring subscriptions", f"{fmt(subs)} went to subscriptions - review any you no longer use."))
    income_total = inc["amount"].sum()
    if income_total > 0:
        rate = (income_total - total) / income_total * 100
        if rate >= 20:
            msg = f"You saved {rate:.0f}% of your income. That is a healthy savings rate (20% or more)."
        elif rate >= 0:
            msg = f"You saved {rate:.0f}% of your income. Aim for 20% or more by trimming your top categories."
        else:
            msg = f"You spent {abs(rate):.0f}% more than you earned in this period. Review your biggest categories."
        items.append(insight_html("Savings rate", msg))
    bt = budget_table(df_all, budgets, f"{date.today():%Y-%m}")
    over = int((bt["pct"] >= 100).sum())
    near = int(((bt["pct"] >= threshold) & (bt["pct"] < 100)).sum())
    if over or near:
        items.append(insight_html("Budget alerts (this month)", f"{over} categories over budget and {near} close to the limit."))
    return items


# =====================================================================
# 9. PAGES
# =====================================================================
def page_dashboard() -> None:
    df = st.session_state.tx
    budgets = st.session_state.budgets
    threshold = st.session_state.settings["alert_threshold"]
    hero("Dashboard", f"Your financial snapshot  ·  {date.today():%A, %d %B %Y}")
    if df.empty:
        empty_state()
        return

    with card("dash_filters"):
        c1, c2, c3 = st.columns([1.1, 1.5, 2.4])
        s, e, ps, pe = period_widgets(df, "dash", c1, c2)
        with c3:
            cats = st.multiselect("Expense categories", list(EXPENSE_CATEGORIES),
                                  placeholder="All categories", key="dash_cats")

    def split(a, b):
        part = slice_df(df, a, b)
        ex = part[part["type"] == "Expense"]
        if cats:
            ex = ex[ex["category"].isin(cats)]
        return ex, part[part["type"] == "Income"]

    exp, inc = split(s, e)
    pexp, pinc = split(ps, pe) if ps is not None else (df.iloc[0:0], df.iloc[0:0])
    total_exp, total_inc = exp["amount"].sum(), inc["amount"].sum()
    net = total_inc - total_exp
    days = max((e - s).days + 1, 1)
    rate = net / total_inc * 100 if total_inc > 0 else float("nan")
    has_prev = ps is not None

    k = st.columns(5)
    with k[0]:
        kpi("Income", fmt(total_inc), pct_change(total_inc, pinc["amount"].sum()) if has_prev else None,
            True, SAGE)
    with k[1]:
        kpi("Expenses", fmt(total_exp), pct_change(total_exp, pexp["amount"].sum()) if has_prev else None,
            False, PRIMARY)
    with k[2]:
        pnet = pinc["amount"].sum() - pexp["amount"].sum()
        kpi("Net savings", fmt(net), pct_change(net, pnet) if has_prev and pnet > 0 else None,
            True, SAGE_DARK)
    with k[3]:
        kpi("Savings rate", "-" if pd.isna(rate) else f"{rate:.0f}%", None, True, CLAY,
            note="Target: 20% or more")
    with k[4]:
        kpi("Avg. daily spend", fmt(total_exp / days), pct_change(total_exp / days, pexp["amount"].sum() / days) if has_prev else None,
            False, DEEP)
    st.write("")

    r1a, r1b = st.columns([1.05, 1.35])
    with r1a:
        with card("dash_cat"):
            card_title("Spending by category", "Where your money goes")
            if exp.empty:
                st.info("No expenses in this period.")
            else:
                category_donut(exp, "dash_cat_donut")
    with r1b:
        with card("dash_monthly"):
            card_title("Income vs expenses", "Last 6 months")
            monthly_chart(df, 6, "dash_monthly_chart")

    r2a, r2b = st.columns([1.6, 1])
    with r2a:
        with card("dash_daily"):
            card_title("Daily spending trend", "Daily total with a moving average")
            if exp.empty:
                st.info("No expenses in this period.")
            else:
                daily_chart(exp, s, e, "dash_daily_chart")
    with r2b:
        with card("dash_pay"):
            card_title("Payment methods", "How you pay")
            if exp.empty:
                st.info("No expenses in this period.")
            else:
                payment_donut(exp, "dash_pay_donut")

    r3a, r3b = st.columns(2)
    with r3a:
        with card("dash_budget"):
            card_title("Budget status", f"{date.today():%B %Y}")
            bt = budget_table(df, budgets, f"{date.today():%Y-%m}")
            tb, ts = bt["budget"].sum(), bt["spent"].sum()
            if tb <= 0:
                st.info("No budgets set yet. Add monthly limits in Budgets & Goals to track your pace here.")
            else:
                st.markdown(progress_html("Overall budget", ts, tb, threshold), unsafe_allow_html=True)
                top = bt[bt["budget"] > 0].sort_values("pct", ascending=False).head(5)
                st.markdown("".join(progress_html(r.category, r.spent, r.budget, threshold)
                                    for r in top.itertuples()), unsafe_allow_html=True)
    with r3b:
        with card("dash_insights"):
            card_title("Smart insights", "Generated from your data")
            st.markdown("".join(build_insights(exp, inc, s, e, pexp["amount"].sum() if has_prev else None,
                                               df, budgets, threshold)), unsafe_allow_html=True)

    with card("dash_recent"):
        card_title("Recent transactions", "Your latest activity")
        st.markdown(tx_rows_html(df.sort_values("date", ascending=False).head(8)), unsafe_allow_html=True)


def page_add() -> None:
    hero("Add Transaction", "Record an expense or income in seconds")
    left, right = st.columns([1.5, 1])
    with left:
        with card("add_form"):
            card_title("New entry", "Fill in the details below")
            tx_type = st.radio("Type", ["Expense", "Income"], horizontal=True, key="add_type")
            cats = list(EXPENSE_CATEGORIES) if tx_type == "Expense" else INCOME_CATEGORIES
            with st.form("add_form_f", clear_on_submit=True):
                c1, c2 = st.columns(2)
                d = c1.date_input("Date", value=date.today())
                amount = c2.number_input(f"Amount ({cur()})", min_value=0.0, value=0.0, step=100.0, format="%.2f")
                c3, c4 = st.columns(2)
                category = c3.selectbox("Category", cats, )
                payment = c4.selectbox("Payment method", PAYMENT_METHODS)
                desc = st.text_input("Description", placeholder="e.g. Team lunch, electricity bill...")
                tags = st.text_input("Tags (comma separated)", placeholder="work, reimbursable")
                repeat = st.number_input("Repeat monthly for extra months", min_value=0, max_value=24, value=0, step=1,
                                         help="0 = one-time. Use it for rent, EMIs and subscriptions.")
                submitted = st.form_submit_button("Save transaction", width="stretch")
            if submitted:
                if amount <= 0:
                    st.error("Please enter an amount greater than zero.")
                else:
                    base = pd.Timestamp(d)
                    rows = [{"id": new_id(), "date": base + pd.DateOffset(months=i), "type": tx_type,
                             "category": category, "description": desc.strip(), "amount": amount,
                             "payment": payment, "tags": tags.strip()} for i in range(int(repeat) + 1)]
                    save_transactions(pd.concat([st.session_state.tx, pd.DataFrame(rows)], ignore_index=True))
                    n = len(rows)
                    st.success(f"Saved {n} {'entries' if n > 1 else 'entry'}: {tx_type.lower()} of {fmt(amount)} in {category}.")
    with right:
        df = st.session_state.tx
        today = pd.Timestamp(date.today()).normalize()
        month = df[df["date"].dt.strftime("%Y-%m") == f"{today:%Y-%m}"]
        with card("add_month"):
            card_title("This month so far", f"{today:%B %Y}")
            spent = month[month["type"] == "Expense"]["amount"].sum()
            earned = month[month["type"] == "Income"]["amount"].sum()
            st.markdown(f'<div class="kpi-value">{fmt(spent)}</div><div class="card-sub">spent  ·  {fmt(earned)} earned</div>',
                        unsafe_allow_html=True)
        with card("add_recent"):
            card_title("Latest entries")
            if df.empty:
                st.caption("Nothing recorded yet.")
            else:
                st.markdown(tx_rows_html(df.sort_values("date", ascending=False).head(5)), unsafe_allow_html=True)
        with card("add_tips"):
            card_title("Quick tips")
            st.markdown("- Use **Repeat monthly** for rent and subscriptions\n- Add **tags** to group related spending\n"
                        "- Review entries anytime in **Transactions**")


def page_transactions() -> None:
    hero("Transactions", "Search, edit, delete, import and export your records")
    df = st.session_state.tx
    if df.empty:
        empty_state()
        return

    with card("tx_filters"):
        c1, c2, c3 = st.columns([2, 1, 2])
        q = c1.text_input("Search", placeholder="Description, category or tag...", key="tx_q")
        typ = c2.selectbox("Type", ["All", "Expense", "Income"], key="tx_type")
        cats = c3.multiselect("Category", sorted(df["category"].unique()), placeholder="All categories", key="tx_cats")
        c4, c5 = st.columns([2, 1])
        rng = c4.date_input("Date range", value=(df["date"].min().date(), df["date"].max().date()), key="tx_range")
        sort = c5.selectbox("Sort by", ["Newest first", "Oldest first", "Highest amount", "Lowest amount"], key="tx_sort")

    v = df.copy()
    if q:
        hay = (v["description"] + " " + v["category"] + " " + v["tags"]).str.lower()
        v = v[hay.str.contains(q.strip().lower(), regex=False)]
    if typ != "All":
        v = v[v["type"] == typ]
    if cats:
        v = v[v["category"].isin(cats)]
    if isinstance(rng, (tuple, list)) and len(rng) == 2:
        v = slice_df(v, pd.Timestamp(rng[0]), pd.Timestamp(rng[1]))
    v = {"Newest first": v.sort_values("date", ascending=False),
         "Oldest first": v.sort_values("date", ascending=True),
         "Highest amount": v.sort_values("amount", ascending=False),
         "Lowest amount": v.sort_values("amount", ascending=True)}[sort]

    k = st.columns(3)
    with k[0]:
        kpi("Records shown", f"{len(v):,}", accent=SAGE)
    with k[1]:
        kpi("Expenses", fmt(v[v["type"] == "Expense"]["amount"].sum()), accent=PRIMARY)
    with k[2]:
        kpi("Income", fmt(v[v["type"] == "Income"]["amount"].sum()), accent=SAGE_DARK)
    st.write("")

    with card("tx_table"):
        card_title("Your records", "Double-click a cell to edit. Tick Delete to remove rows, then press Save changes.")
        view = v.copy()
        view.insert(0, "Delete", False)
        view["date"] = view["date"].dt.date
        view = view.set_index("id")
        all_cats = sorted(set(EXPENSE_CATEGORIES) | set(INCOME_CATEGORIES) | set(df["category"]))
        sig = abs(hash((q, typ, tuple(cats), str(rng), sort)))
        edited = st.data_editor(
            view, hide_index=True, width="stretch", num_rows="fixed",
            key=f"tx_editor_{st.session_state.editor_ver}_{sig}",
            column_config={
                "Delete": st.column_config.CheckboxColumn("Delete", width="small"),
                "date": st.column_config.DateColumn("Date", format="DD MMM YYYY", required=True),
                "type": st.column_config.SelectboxColumn("Type", options=["Expense", "Income"], required=True),
                "category": st.column_config.SelectboxColumn("Category", options=all_cats, required=True),
                "description": st.column_config.TextColumn("Description"),
                "amount": st.column_config.NumberColumn("Amount", min_value=0.01, format=f"{cur()}%.2f", required=True),
                "payment": st.column_config.SelectboxColumn("Payment", options=PAYMENT_METHODS),
                "tags": st.column_config.TextColumn("Tags"),
            },
        )
        b1, b2, _ = st.columns([1, 1, 3])
        if b1.button("Save changes", key="tx_save", width="stretch"):
            base = st.session_state.tx.set_index("id")
            to_delete = edited.index[edited["Delete"]]
            upd = edited[~edited["Delete"]].drop(columns="Delete").copy()
            upd["date"] = pd.to_datetime(upd["date"])
            for col in upd.columns:
                base.loc[upd.index, col] = upd[col]
            base = base.drop(index=to_delete)
            save_transactions(base.reset_index())
            st.session_state.editor_ver += 1
            set_flash(f"Saved. {len(to_delete)} record(s) deleted.")
            st.rerun()
        b2.download_button("Export CSV", v.assign(date=v["date"].dt.strftime("%Y-%m-%d")).to_csv(index=False),
                           file_name="finsight_transactions.csv", mime="text/csv", width="stretch")

    with st.expander("Import transactions from CSV"):
        st.caption("Required columns: date, amount. Optional: type, category, description, payment, tags.")
        up = st.file_uploader("Choose a CSV file", type="csv", key="tx_upload")
        if up is not None and st.button("Import file", key="tx_import"):
            try:
                new = clean_tx(pd.read_csv(up).assign(id=""))
                merged = pd.concat([st.session_state.tx, new], ignore_index=True)
                merged = merged.drop_duplicates(subset=["date", "type", "category", "description", "amount"])
                added = len(merged) - len(st.session_state.tx)
                save_transactions(merged)
                st.session_state.editor_ver += 1
                set_flash(f"Imported {added} new record(s).")
                st.rerun()
            except Exception as ex:
                st.error(f"Could not read that file: {ex}")


def budgets_tab() -> None:
    df = st.session_state.tx
    budgets = st.session_state.budgets
    threshold = st.session_state.settings["alert_threshold"]
    this_month = f"{date.today():%Y-%m}"
    months = sorted(set(df["date"].dt.strftime("%Y-%m")) | {this_month}, reverse=True) if not df.empty else [this_month]
    with card("bud_filter"):
        c1, _ = st.columns([1, 3])
        month = c1.selectbox("Month", months, format_func=lambda m: pd.Timestamp(m + "-01").strftime("%B %Y"), key="bud_month")
    bt = budget_table(df, budgets, month)
    total_b, total_s = bt["budget"].sum(), bt["spent"].sum()
    remaining = total_b - total_s
    if month == this_month:
        today = pd.Timestamp(date.today())
        left_days = (today + pd.offsets.MonthEnd(0)).day - today.day + 1
        safe = f"{fmt(max(remaining, 0) / left_days)}"
        safe_note = f"{left_days} days left this month"
    else:
        safe, safe_note = "-", "Only for the current month"
    k = st.columns(4)
    with k[0]:
        kpi("Total budget", fmt(total_b), accent=SAGE)
    with k[1]:
        kpi("Spent", fmt(total_s), accent=PRIMARY, note=f"{total_s / total_b * 100:.0f}% of budget" if total_b else "")
    with k[2]:
        kpi("Remaining" if remaining >= 0 else "Over budget", fmt(abs(remaining)), accent=SAGE_DARK)
    with k[3]:
        kpi("Safe daily spend", safe, accent=CLAY, note=safe_note)
    st.write("")

    items = [r for r in bt.itertuples() if r.budget > 0]
    if not items:
        st.info("You haven't set any budgets yet. Open Edit monthly budgets below and enter a limit for the categories you want to track.")
    else:
        a, b = st.columns(2)
        for col, chunk in ((a, items[0::2]), (b, items[1::2])):
            with col:
                with card(f"bud_list_{col is b}"):
                    card_title("Category budgets" if col is a else " ")
                    st.markdown("".join(progress_html(r.category, r.spent, r.budget, threshold)
                                        for r in chunk), unsafe_allow_html=True)

    if month == this_month:
        with card("bud_pace"):
            card_title("Spending pace", "Cumulative spending against an even budget pace for the month")
            cumulative_chart(df, budgets, "bud_cum_chart")

    with st.expander("Edit monthly budgets"):
        with st.form("bud_form"):
            cols = st.columns(3)
            new = {}
            for i, c in enumerate(EXPENSE_CATEGORIES):
                new[c] = cols[i % 3].number_input(c, min_value=0, value=int(budgets.get(c, 0)),
                                                  step=500, key=f"bud_{c}")
            if st.form_submit_button("Save budgets", width="stretch"):
                save_budgets({c: float(v) for c, v in new.items()})
                set_flash("Budgets updated.")
                st.rerun()


def goals_tab() -> None:
    goals = st.session_state.goals
    with card("goal_new"):
        card_title("New savings goal", "Emergency fund, a trip, a laptop - give it a target")
        with st.form("goal_form", clear_on_submit=True):
            c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
            name = c1.text_input("Goal name", placeholder="e.g. Emergency fund")
            target = c2.number_input(f"Target ({cur()})", min_value=0.0, value=0.0, step=1000.0)
            saved = c3.number_input(f"Saved so far ({cur()})", min_value=0.0, value=0.0, step=500.0)
            deadline = c4.date_input("Deadline", value=date.today() + timedelta(days=180))
            if st.form_submit_button("Add goal", width="stretch"):
                if not name.strip() or target <= 0:
                    st.error("Please give the goal a name and a target above zero.")
                else:
                    goals.append({"id": new_id(), "name": name.strip(), "target": target, "saved": saved,
                                  "deadline": deadline.isoformat()})
                    save_goals(goals)
                    set_flash("Goal added.")
                    st.rerun()
    if not goals:
        st.info("No goals yet. Create one above to start tracking your progress.")
        return
    for g in list(goals):
        with card(f"goal_{g['id']}"):
            pct = min(g["saved"] / g["target"] * 100, 100) if g["target"] else 0
            st.markdown(progress_html(g['name'], g["saved"], g["target"], 101).replace("left  ·", "to go  ·"),
                        unsafe_allow_html=True)
            left = max(g["target"] - g["saved"], 0)
            try:
                days_left = (pd.Timestamp(g["deadline"]) - pd.Timestamp(date.today())).days
            except Exception:
                days_left = 0
            if left <= 0:
                st.success("Goal reached!")
            elif days_left > 0:
                per_month = left / max(days_left / 30.4, 1)
                st.caption(f"{fmt(left)} to go  ·  {days_left} days left  ·  save about {fmt(per_month)} per month")
            else:
                st.caption(f"{fmt(left)} to go  ·  the deadline has passed")
            c1, c2, c3, _ = st.columns([1.2, 1, 1, 2])
            add = c1.number_input("Add funds", min_value=0.0, value=0.0, step=500.0, key=f"gadd_{g['id']}")
            c2.write("")
            if c2.button("Add", key=f"gbtn_{g['id']}", width="stretch") and add > 0:
                g["saved"] = float(g["saved"]) + add
                save_goals(goals)
                set_flash(f"Added {fmt(add)} to {g['name']}.")
                st.rerun()
            c3.write("")
            if c3.button("Delete", key=f"gdel_{g['id']}", width="stretch"):
                save_goals([x for x in goals if x["id"] != g["id"]])
                set_flash("Goal deleted.")
                st.rerun()


def page_budgets() -> None:
    hero("Budgets & Goals", "Set limits, watch your pace and save towards what matters")
    t1, t2 = st.tabs(["Monthly budgets", "Savings goals"])
    with t1:
        budgets_tab()
    with t2:
        goals_tab()


def page_analytics() -> None:
    df = st.session_state.tx
    hero("Analytics", "Dig deeper into trends, categories and habits")
    if df.empty:
        empty_state()
        return
    with card("an_filters"):
        c1, c2, _ = st.columns([1.1, 1.5, 2.4])
        s, e, _, _ = period_widgets(df, "an", c1, c2, default="Last 6 months")
    part = slice_df(df, s, e)
    exp, inc = part[part["type"] == "Expense"], part[part["type"] == "Income"]
    if exp.empty:
        st.info("No expenses in this period. Try a wider date range.")
        return

    t1, t2, t3, t4 = st.tabs(["Trends", "Categories", "Spending patterns", "Monthly report"])
    with t1:
        a, b = st.columns(2)
        with a:
            with card("an_t1"):
                card_title("Income, expenses & savings", "Last 12 months")
                monthly_chart(df, 12, "an_monthly")
        with b:
            with card("an_t2"):
                card_title("Spending pace this month", "Actual vs. even budget pace")
                cumulative_chart(df, st.session_state.budgets, "an_cum")
        with card("an_t3"):
            card_title("Category mix by month", "Stacked monthly spending")
            stacked_category_chart(exp, "an_stack")
    with t2:
        a, b = st.columns([1, 1.25])
        with a:
            with card("an_c1"):
                card_title("Share of spending")
                category_donut(exp, "an_donut")
        with b:
            with card("an_c2"):
                card_title("Category breakdown", "Totals, averages and share")
                stats = exp.groupby("category")["amount"].agg(["count", "sum", "mean", "max"]).sort_values("sum", ascending=False)
                stats["share"] = stats["sum"] / stats["sum"].sum() * 100
                tbl = stats.reset_index()
                tbl.columns = ["Category", "Transactions", "Total", "Average", "Largest", "Share"]
                st.dataframe(tbl, hide_index=True, width="stretch", column_config={
                    "Total": st.column_config.NumberColumn(format=f"{cur()}%.0f"),
                    "Average": st.column_config.NumberColumn(format=f"{cur()}%.0f"),
                    "Largest": st.column_config.NumberColumn(format=f"{cur()}%.0f"),
                    "Share": st.column_config.ProgressColumn("Share of spend", min_value=0, max_value=100, format="%.0f%%"),
                })
        with card("an_c3"):
            card_title("Category heatmap", "Darker = more spent")
            heatmap_chart(exp, "an_heat")
    with t3:
        a, b = st.columns(2)
        with a:
            with card("an_p1"):
                card_title("Average spend by weekday", "Your costliest day is highlighted")
                weekday_chart(exp, s, e, "an_weekday")
        with b:
            with card("an_p2"):
                card_title("Top spending items", "Grouped by description")
                top_items_chart(exp, "an_top")
        with card("an_p3"):
            card_title("Payment methods", "Share of spending by method")
            payment_donut(exp, "an_pay")
    with t4:
        months = part.assign(month=part["date"].dt.strftime("%Y-%m"))
        summ = months.pivot_table(index="month", columns="type", values="amount", aggfunc="sum", fill_value=0)
        for c in ("Income", "Expense"):
            if c not in summ.columns:
                summ[c] = 0.0
        summ = summ[["Income", "Expense"]]
        summ["Net"] = summ["Income"] - summ["Expense"]
        summ["Savings rate %"] = np.where(summ["Income"] > 0, summ["Net"] / summ["Income"].where(summ["Income"] > 0, 1) * 100, np.nan)
        summ = summ.reset_index().rename(columns={"month": "Month", "Expense": "Expenses"})
        with card("an_r1"):
            card_title("Monthly summary")
            st.dataframe(summ, hide_index=True, width="stretch", column_config={
                "Income": st.column_config.NumberColumn(format=f"{cur()}%.0f"),
                "Expenses": st.column_config.NumberColumn(format=f"{cur()}%.0f"),
                "Net": st.column_config.NumberColumn(format=f"{cur()}%.0f"),
                "Savings rate %": st.column_config.NumberColumn(format="%.0f%%"),
            })
            pv = (exp.assign(month=exp["date"].dt.strftime("%Y-%m"))
                  .pivot_table(index="category", columns="month", values="amount", aggfunc="sum", fill_value=0))
            pv["Total"] = pv.sum(axis=1)
            pv = pv.sort_values("Total", ascending=False).round(0)
            card_title("Expenses by category and month")
            st.dataframe(pv, width="stretch")
            d1, d2, _ = st.columns([1, 1, 2])
            d1.download_button("Summary CSV", summ.to_csv(index=False), "finsight_monthly_summary.csv", "text/csv", width="stretch")
            d2.download_button("Category CSV", pv.reset_index().to_csv(index=False), "finsight_category_report.csv", "text/csv", width="stretch")


def page_settings() -> None:
    hero("Settings", "Personalise FinSight and manage your data")
    settings = st.session_state.settings
    a, b = st.columns(2)
    with a:
        with card("set_pref"):
            card_title("Preferences")
            labels = list(CURRENCIES)
            idx = next((i for i, k in enumerate(labels) if CURRENCIES[k] == settings["currency"]), 0)
            choice = st.selectbox("Currency", labels, index=idx)
            thr = st.slider("Budget warning threshold (%)", 50, 100, int(settings["alert_threshold"]), step=5,
                            help="Budget bars turn rose-coloured once this share of the budget is used.")
            if st.button("Save preferences", key="set_save"):
                save_settings({"currency": CURRENCIES[choice], "alert_threshold": int(thr)})
                set_flash("Preferences saved.")
                st.rerun()
    with b:
        with card("set_data"):
            card_title("Your data")
            df = st.session_state.tx
            where = "saved in the data folder on this computer" if PERSIST else "kept only for this browser session"
            st.markdown(f"**{len(df):,}** transactions and **{len(st.session_state.goals)}** goals, {where}.")
            st.download_button("Download full backup (JSON)", build_backup(), "finsight_backup.json",
                               "application/json", width="stretch", key="set_backup")
            st.download_button("Download transactions (CSV)",
                               df.assign(date=df["date"].dt.strftime("%Y-%m-%d")).to_csv(index=False),
                               "finsight_transactions.csv", "text/csv", width="stretch", key="set_csv")
            restore_widget("set_restore")
    with card("set_danger"):
        card_title("Danger zone", "These actions cannot be undone")
        sure = st.checkbox("I understand that this permanently deletes my data", key="set_sure")
        c1, c2, _ = st.columns([1, 1, 3])
        if c1.button("Delete all transactions", key="set_del", disabled=not sure, width="stretch"):
            save_transactions(pd.DataFrame(columns=TX_COLUMNS))
            st.session_state.editor_ver += 1
            set_flash("All transactions deleted.")
            st.rerun()
        if c2.button("Clear budgets", key="set_rb", disabled=not sure, width="stretch"):
            save_budgets(dict(DEFAULT_BUDGETS))
            set_flash("Budgets cleared.")
            st.rerun()


# =====================================================================
# 10. APP SHELL  (sidebar navigation + routing)
# =====================================================================
def sidebar_summary() -> None:
    df = st.session_state.tx
    b = st.session_state.budgets
    month = f"{date.today():%Y-%m}"
    spent = df[(df["type"] == "Expense") & (df["date"].dt.strftime("%Y-%m") == month)]["amount"].sum() if not df.empty else 0.0
    total_b = float(sum(b.values()))
    pct = spent / total_b * 100 if total_b else 0
    sub = f"{pct:.0f}% of your {fmt(total_b)} budget" if total_b else "No budget set yet"
    track = (f'<div class="side-track"><div class="side-fill" style="width:{min(pct, 100):.0f}%"></div></div>'
             if total_b else "")
    st.markdown(
        f'<div class="side-card"><div class="side-label">THIS MONTH</div><div class="side-value">{fmt(spent)}</div>'
        f'{track}<div class="side-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )
    if not PERSIST:
        st.markdown('<div class="side-note">Your data is private to this browser session. '
                    'Download a backup to keep it.</div>', unsafe_allow_html=True)
    if not df.empty or st.session_state.goals:
        st.download_button("Download backup", build_backup(), "finsight_backup.json", "application/json",
                           width="stretch", key="side_backup")


def main() -> None:
    ensure_theme_file()
    init_state()
    inject_css()
    if "flash" in st.session_state:
        st.toast(st.session_state.pop("flash"), icon=":material/check_circle:")

    pages = [
        st.Page(page_dashboard, title="Dashboard", icon=":material/dashboard:", url_path="dashboard", default=True),
        st.Page(page_add, title="Add Transaction", icon=":material/add_circle:", url_path="add"),
        st.Page(page_transactions, title="Transactions", icon=":material/receipt_long:", url_path="transactions"),
        st.Page(page_budgets, title="Budgets & Goals", icon=":material/savings:", url_path="budgets"),
        st.Page(page_analytics, title="Analytics", icon=":material/monitoring:", url_path="analytics"),
        st.Page(page_settings, title="Settings", icon=":material/settings:", url_path="settings"),
    ]
    nav = st.navigation(pages, position="hidden")
    with st.sidebar:
        st.markdown('<div class="brand"><div class="brand-logo">F</div><div><div class="brand-name">FinSight</div>'
                    '<div class="brand-tag">Financial Intelligence</div></div></div>', unsafe_allow_html=True)
        for p in pages:
            st.page_link(p, width="stretch")
    nav.run()
    with st.sidebar:
        sidebar_summary()

    # ========================================
    # FOOTER
    # ========================================
    st.divider()
    st.caption("FinSight © 2026 | Financial Intelligence. Smarter Decisions.")


main()
