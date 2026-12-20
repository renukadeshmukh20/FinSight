"""
FinSight  |  Financial Intelligence. Smarter Decisions.
An all-in-one financial intelligence app for small businesses, startups and individuals
(Streamlit + Plotly, 100% open-source, no API fees).

Run it with:   streamlit run app.py
Users can log in or create an account; each account's history is saved privately in ./data/users/<id>/
and restored at the next login. Guests get a private session that is not saved.
Set the environment variable FINSIGHT_STORAGE=disk to save to a local ./data folder instead
(personal, single-user use only).
"""
from __future__ import annotations

import hashlib
import hmac
import html
import json
import os
import re
import secrets
import shutil
import time
import uuid
from datetime import date, timedelta
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path

# =====================================================================
# 1. PAGE CONFIG  (must be the first Streamlit call)
# =====================================================================
st.set_page_config(
    page_title="FinSight | Financial Intelligence",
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
USERS_DIR = DATA_DIR / "users"          # one private folder per account: data/users/<id>/
USERS_FILE = DATA_DIR / "users.json"    # usernames + salted password hashes (never plain text)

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
    "Health", "Entertainment", "Education", "Travel", "Subscriptions",
    "Payroll", "Marketing", "Software & Tools", "Office & Supplies", "Inventory & COGS", "Taxes & Fees", "Other",
]
INCOME_CATEGORIES = ["Sales", "Services", "Salary", "Freelance", "Investments", "Gift", "Other Income"]
PAYMENT_METHODS = ["UPI", "Credit Card", "Debit Card", "Cash", "Net Banking", "Wallet"]
CURRENCIES = {"₹  INR": "₹", "$  USD": "$", "€  EUR": "€", "£  GBP": "£"}
PERIODS = ["This month", "Last month", "Last 3 months", "Last 6 months",
           "This year", "All time", "Custom"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

PALETTE = ["#5A7A68", "#B97A6D", "#2F4037", "#C4788A", "#4F7F86", "#A9833F",
           "#7A5C70", "#76874A", "#5F7490", "#8C6A56", "#8D6F96", "#6F907D",
           "#A8566B", "#3E6E8E", "#9A7B2F", "#557A5F", "#7D5BA6", "#B0674A"]   # all clearly visible on white
CATEGORY_COLORS = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(EXPENSE_CATEGORIES)}

TX_COLUMNS = ["id", "date", "type", "category", "description", "amount", "payment", "tags", "customer", "source"]
DEFAULT_SETTINGS = {"currency": "₹", "alert_threshold": 80, "opening_balance": 0.0, "anomaly_z": 3.5}
DEFAULT_BUDGETS = {c: 0 for c in EXPENSE_CATEGORIES}   # new users set their own budgets


# =====================================================================
# 3. DATA LAYER  (load / save / clean)
# =====================================================================
def data_dir():
    """Folder holding the current user's saved data, or None when nothing should be saved (guest session)."""
    u = st.session_state.get("user")
    if u:
        d = USERS_DIR / u["uid"]
        d.mkdir(parents=True, exist_ok=True)
        return d
    return DATA_DIR if PERSIST else None


def persist_active() -> bool:
    return data_dir() is not None


def data_file(name: str):
    d = data_dir()
    return d / name if d is not None else None


def new_id() -> str:
    return uuid.uuid4().hex[:8]


def _read_json(path: Path, default):
    try:
        if path is not None and path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return json.loads(json.dumps(default))  # deep copy of the default


def _write_json(path: Path, obj) -> None:
    if path is None:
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
    for col in ["category", "description", "payment", "tags", "customer", "source"]:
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
    f = data_file("transactions.csv")
    if f is not None and f.exists():
        try:
            return clean_tx(pd.read_csv(f))
        except Exception:  # corrupted file -> start clean instead of crashing
            pass
    return clean_tx(pd.DataFrame(columns=TX_COLUMNS))


def save_transactions(df: pd.DataFrame) -> None:
    df = clean_tx(df).sort_values("date", ascending=False, kind="stable").reset_index(drop=True)
    out = df.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    f = data_file("transactions.csv")
    if f is not None:
        out.to_csv(f, index=False)
    st.session_state.tx = df


def save_budgets(b: dict) -> None:
    st.session_state.budgets = b
    _write_json(data_file("budgets.json"), b)


def save_goals(g: list) -> None:
    st.session_state.goals = g
    _write_json(data_file("goals.json"), g)


def save_settings(s: dict) -> None:
    st.session_state.settings = s
    _write_json(data_file("settings.json"), s)


def init_state() -> None:
    """Load saved data in disk mode; otherwise every visitor starts with a clean, private workspace."""
    if "settings" not in st.session_state:
        saved = _read_json(data_file("settings.json"), DEFAULT_SETTINGS) if persist_active() else {}
        st.session_state.settings = {**DEFAULT_SETTINGS, **saved}
    if "budgets" not in st.session_state:
        saved = _read_json(data_file("budgets.json"), DEFAULT_BUDGETS) if persist_active() else {}
        st.session_state.budgets = {**DEFAULT_BUDGETS, **saved}
    if "goals" not in st.session_state:
        st.session_state.goals = _read_json(data_file("goals.json"), []) if persist_active() else []
    if "tx" not in st.session_state:
        st.session_state.tx = load_transactions() if persist_active() else clean_tx(pd.DataFrame(columns=TX_COLUMNS))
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
                "alert_threshold": min(max(threshold, 50), 100),
                "opening_balance": float(raw_settings.get("opening_balance", 0) or 0),
                "anomaly_z": min(max(float(raw_settings.get("anomaly_z", 3.5) or 3.5), 2.0), 6.0)}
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
    st.markdown(f"<style>{CSS}{CSS_EXTRA}</style>", unsafe_allow_html=True)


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
        st.markdown("1. Open **Data Hub** to import statements, or **Add Transaction** to record your first expense or income.\n"
                    "2. Set monthly limits under **Budgets & Goals**.\n"
                    "3. Come back here for charts and insights, or open **Settings** to change your currency.")
        if not persist_active():
            st.caption("Your data stays private to this browser session and isn't saved on a server. "
                       "Use Download backup in the sidebar to keep it, and restore it below next time.")
        st.markdown("**New here?** Explore every feature with realistic example data, or bring your own files in the **Data Hub**.")
        demo_button("empty_demo")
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

    overview_strip(df)
    st.write("")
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
                c5, c6 = st.columns(2)
                customer = c5.text_input("Customer / client (optional)", placeholder="e.g. Acme Retail",
                                         help="Link income to a customer to see customer profitability. Link an expense to the same name for its direct cost.")
                source = c6.text_input("Account / source", value="Main account", help="Bank, card, wallet, cash box...")
                auto = st.checkbox("Auto-detect category from the description", value=True)
                repeat = st.number_input("Repeat monthly for extra months", min_value=0, max_value=24, value=0, step=1,
                                         help="0 = one-time. Use it for rent, EMIs and subscriptions.")
                submitted = st.form_submit_button("Save transaction", width="stretch")
            if submitted:
                if amount <= 0:
                    st.error("Please enter an amount greater than zero.")
                else:
                    base = pd.Timestamp(d)
                    guess = auto_category(desc, tx_type) if auto else None
                    if guess:
                        category = guess
                    rows = [{"id": new_id(), "date": base + pd.DateOffset(months=i), "type": tx_type,
                             "category": category, "description": desc.strip(), "amount": amount,
                             "payment": payment, "tags": tags.strip(), "customer": customer.strip(),
                             "source": source.strip()} for i in range(int(repeat) + 1)]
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
                "customer": st.column_config.TextColumn("Customer"),
                "source": st.column_config.TextColumn("Source"),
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
        st.caption("Required columns: date, amount. Optional: type, category, description, payment, tags, customer, source. For bank statements with different column names, use the Data Hub.")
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

    if st.button("Suggest budgets from my spending history", key="bud_suggest",
                 help="Sets each limit to 95% of your average spend over the last 3 full months."):
        sug = suggest_budgets(df)
        if not sug:
            st.warning("I need at least one full month of expenses to suggest budgets.")
        else:
            save_budgets({**DEFAULT_BUDGETS, **sug})
            for c in EXPENSE_CATEGORIES:
                st.session_state[f"bud_{c}"] = int(sug.get(c, 0))
            set_flash("Budgets suggested from your recent spending. Adjust them below if you like.")
            st.rerun()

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
                save_settings({**settings, "currency": CURRENCIES[choice], "alert_threshold": int(thr)})
                set_flash("Preferences saved.")
                st.rerun()
    with b:
        with card("set_data"):
            card_title("Your data")
            df = st.session_state.tx
            where = "saved to your account" if st.session_state.get("user") else ("saved in the data folder on this computer" if PERSIST else "kept only for this guest session")
            st.markdown(f"**{len(df):,}** transactions and **{len(st.session_state.goals)}** goals, {where}.")
            st.download_button("Download full backup (JSON)", build_backup(), "finsight_backup.json",
                               "application/json", width="stretch", key="set_backup")
            st.download_button("Download transactions (CSV)",
                               df.assign(date=df["date"].dt.strftime("%Y-%m-%d")).to_csv(index=False),
                               "finsight_transactions.csv", "text/csv", width="stretch", key="set_csv")
            restore_widget("set_restore")
    account_section()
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
# 9a. FINANCE ENGINE  (rules, forecasting, cash flow, anomalies, customers, health score)
# =====================================================================
RULES_EXP = {
    "Payroll": ["payroll", "wages", "salary paid", "staff"],
    "Marketing": ["ads", "ad campaign", "campaign", "marketing", "seo", "promotion"],
    "Software & Tools": ["aws", "hosting", "domain", "github", "software", "license", "slack", "notion"],
    "Inventory & COGS": ["inventory", "raw material", "supplier", "cogs", "packaging", "stock purchase"],
    "Taxes & Fees": ["gst", "tax", "tds", "bank charge", "bank charges", "penalty"],
    "Office & Supplies": ["stationery", "office supplies", "printer", "furniture", "supplies"],
    "Subscriptions": ["subscription", "spotify", "netflix", "prime", "membership", "zoom"],
    "Rent": ["rent", "lease"],
    "Food & Dining": ["restaurant", "cafe", "lunch", "dinner", "swiggy", "zomato", "coffee", "snacks"],
    "Groceries": ["grocery", "groceries", "bigbasket", "dmart", "vegetables", "supermarket"],
    "Transport": ["uber", "ola", "fuel", "petrol", "diesel", "taxi", "metro", "cab", "toll"],
    "Shopping": ["amazon", "flipkart", "myntra", "shopping"],
    "Bills & Utilities": ["electricity", "water bill", "internet", "broadband", "recharge", "phone bill"],
    "Health": ["doctor", "pharmacy", "medical", "hospital", "clinic"],
    "Entertainment": ["movie", "cinema", "gaming"],
    "Education": ["course", "tuition", "udemy", "books", "training"],
    "Travel": ["flight", "hotel", "irctc", "airbnb", "trip", "client visit"],
}
RULES_INC = {
    "Salary": ["salary"],
    "Freelance": ["freelance", "project payment"],
    "Investments": ["dividend", "interest earned", "mutual fund"],
    "Services": ["consulting", "service", "retainer"],
    "Sales": ["sale", "sales", "invoice", "order", "payment received"],
}
SEVERITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}
ANOMALY_COLS = ["key", "date", "category", "description", "amount", "kind", "reason", "severity", "score"]


def auto_category(desc, tx_type: str = "Expense"):
    """Guess a category from the words in a description. Returns None when nothing matches."""
    text = str(desc or "").lower().strip()
    if not text:
        return None
    for cat, words in (RULES_EXP if tx_type == "Expense" else RULES_INC).items():
        for w in words:
            if re.search(r"\b" + re.escape(w) + r"\b", text):
                return cat
    return None


def month_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Income and Expense per calendar month (continuous, gaps filled with 0)."""
    cols = ["Income", "Expense"]
    if df.empty:
        return pd.DataFrame(columns=cols, dtype=float, index=pd.PeriodIndex([], freq="M"))
    d = df.assign(month=df["date"].dt.to_period("M"))
    g = d.pivot_table(index="month", columns="type", values="amount", aggfunc="sum", fill_value=0)
    for c in cols:
        if c not in g.columns:
            g[c] = 0.0
    g = g[cols].astype(float)
    end = max(g.index.max(), pd.Period(date.today(), "M"))
    return g.reindex(pd.period_range(g.index.min(), end, freq="M"), fill_value=0.0)


def completed_months(df: pd.DataFrame) -> pd.DataFrame:
    mt = month_totals(df)
    return mt[mt.index < pd.Period(date.today(), "M")]


def current_balance(df: pd.DataFrame, settings: dict) -> float:
    """Opening balance + everything that has already happened (future-dated entries are ignored)."""
    today = pd.Timestamp(date.today()).normalize()
    h = df[df["date"] <= today]
    return float(settings.get("opening_balance", 0) or 0) + float(
        h[h["type"] == "Income"]["amount"].sum() - h[h["type"] == "Expense"]["amount"].sum())


def forecast_series(y, horizon: int):
    """Linear trend on the last 12 months with a widening confidence band.
    Returns (prediction, low, high, slope_per_month, sigma)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    k = min(n, 12)
    xs, ys = np.arange(n)[-k:], y[-k:]
    slope, intercept = np.polyfit(xs, ys, 1)
    resid = ys - (intercept + slope * xs)
    sigma = float(resid.std(ddof=2)) if k > 2 else 0.0
    steps = np.arange(1, horizon + 1)
    pred = np.maximum(intercept + slope * np.arange(n, n + horizon), 0.0)
    band = 1.28 * sigma * np.sqrt(1 + steps / k)
    return pred, np.maximum(pred - band, 0.0), pred + band, float(slope), sigma


def backtest_accuracy(y):
    """Hide the last 3 months, forecast them, and report how close we were (100% = perfect)."""
    y = np.asarray(y, dtype=float)
    errs = []
    for i in range(max(len(y) - 3, 3), len(y)):
        pred = forecast_series(y[:i], 1)[0][0]
        if y[i] > 0:
            errs.append(abs(pred - y[i]) / y[i])
    return float(np.clip((1 - np.mean(errs)) * 100, 0, 100)) if errs else None


def category_drivers(df: pd.DataFrame) -> pd.DataFrame:
    """Average monthly spend per category: latest months vs the months before (explains cost changes)."""
    exp = df[df["type"] == "Expense"]
    if exp.empty:
        return pd.DataFrame()
    d = exp.assign(month=exp["date"].dt.to_period("M"))
    d = d[d["month"] < pd.Period(date.today(), "M")]
    months = sorted(d["month"].unique())
    if len(months) < 2:
        return pd.DataFrame()
    k = min(3, len(months) // 2)
    a = d[d["month"].isin(months[-k:])].groupby("category")["amount"].sum() / k
    b = d[d["month"].isin(months[-2 * k:-k])].groupby("category")["amount"].sum() / k
    t = pd.DataFrame({"recent": a, "prior": b}).fillna(0.0)
    t["change"] = t["recent"] - t["prior"]
    return t.sort_values("change", ascending=False)


def suggest_budgets(df: pd.DataFrame) -> dict:
    d = df[df["type"] == "Expense"]
    d = d[d["date"].dt.to_period("M") < pd.Period(date.today(), "M")]
    months = sorted(d["date"].dt.to_period("M").unique())[-3:]
    if not months:
        return {}
    avg = d[d["date"].dt.to_period("M").isin(months)].groupby("category")["amount"].sum() / len(months)
    return {c: float(np.ceil(v * 0.95 / 100) * 100) for c, v in avg.items() if c in EXPENSE_CATEGORIES and v > 0}


def detect_anomalies(df: pd.DataFrame, z_thr: float = 3.5) -> pd.DataFrame:
    """Three checks: unusually large transactions, possible duplicates, and monthly category spikes."""
    exp = df[df["type"] == "Expense"]
    rows = []
    for cat, g in exp.groupby("category"):
        if len(g) < 5:
            continue
        med = g["amount"].median()
        mad = (g["amount"] - med).abs().median()
        sd = g["amount"].std()
        for r in g.itertuples():
            if mad > 0:
                z = 0.6745 * (r.amount - med) / mad
            else:
                z = (r.amount - g["amount"].mean()) / sd if sd and sd > 0 else 0.0
            if z >= z_thr and r.amount > med:
                rows.append({"key": r.id, "date": r.date, "category": cat, "description": r.description,
                             "amount": r.amount, "kind": "Unusually large",
                             "reason": f"{r.amount / med:.1f}x the typical {cat} expense ({fmt(med)}).",
                             "severity": "High" if z >= 2 * z_thr else "Medium", "score": float(z)})
    named = exp["description"].str.strip() != ""
    dup = exp[named & exp.duplicated(subset=["date", "category", "description", "amount"], keep="first")]
    for r in dup.itertuples():
        rows.append({"key": r.id, "date": r.date, "category": r.category, "description": r.description,
                     "amount": r.amount, "kind": "Possible duplicate",
                     "reason": "Same date, category, description and amount were recorded twice.",
                     "severity": "Medium", "score": 0.0})
    if not exp.empty:
        cur_p = pd.Period(date.today(), "M")
        pv = (exp.assign(month=exp["date"].dt.to_period("M"))
              .pivot_table(index="month", columns="category", values="amount", aggfunc="sum", fill_value=0))
        pv = pv[pv.index < cur_p]
        if len(pv) >= 5:
            avg_total = pv.sum(axis=1).mean()
            flagged = {(r["category"], pd.Period(r["date"], "M")) for r in rows}   # skip months already explained above
            for cat in pv.columns:
                for m in pv.index:
                    if (cat, m) in flagged:
                        continue
                    others = pv[cat].drop(m)
                    if others.mean() > 0 and pv.loc[m, cat] > others.mean() + 3 * max(others.std(), 1) \
                            and pv.loc[m, cat] > 2 * others.mean() and (pv.loc[m, cat] - others.mean()) > 0.03 * avg_total:
                        rows.append({"key": f"spike-{cat}-{m}", "date": m.to_timestamp(), "category": cat,
                                     "description": f"Monthly total for {m.strftime('%b %Y')}",
                                     "amount": float(pv.loc[m, cat]), "kind": "Category spike",
                                     "reason": f"{cat} cost {fmt(pv.loc[m, cat])} that month vs a usual {fmt(others.mean())}.",
                                     "severity": "Medium", "score": 0.0})
    if not rows:
        return pd.DataFrame(columns=ANOMALY_COLS)
    out = pd.DataFrame(rows, columns=ANOMALY_COLS).drop_duplicates(subset=["key", "kind"])
    out["_o"] = out["severity"].map(SEVERITY_ORDER)
    return out.sort_values(["_o", "date"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)


def detect_recurring(df: pd.DataFrame) -> pd.DataFrame:
    """Costs that repeat every month with a stable amount (rent, payroll, subscriptions...)."""
    exp = df[(df["type"] == "Expense") & (df["customer"].str.strip() == "")].copy()
    if exp.empty:
        return pd.DataFrame()
    exp["name"] = exp["description"].str.strip().replace("", np.nan).fillna(exp["category"])
    exp["month"] = exp["date"].dt.to_period("M")
    rows = []
    for name, g in exp.groupby("name"):
        m = g["month"].nunique()
        mean = g["amount"].mean()
        if m >= 3 and len(g) <= m * 1.5 and mean > 0 and g["amount"].std(ddof=0) / mean < 0.15:
            rows.append({"Cost": name, "Category": g["category"].mode().iloc[0], "Months seen": m,
                         "Typical amount": mean, "Yearly cost": mean * 12, "Last paid": g["date"].max()})
    return pd.DataFrame(rows).sort_values("Yearly cost", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def customer_table(df: pd.DataFrame) -> pd.DataFrame:
    """Revenue, direct cost, profit and a simple segment for each customer."""
    d = df[df["customer"].str.strip() != ""]
    inc = d[d["type"] == "Income"]
    if inc.empty:
        return pd.DataFrame()
    today = pd.Timestamp(date.today()).normalize()
    t = inc.groupby("customer").agg(revenue=("amount", "sum"), orders=("amount", "count"),
                                    first_date=("date", "min"), last_date=("date", "max"))
    t = t.join(d[d["type"] == "Expense"].groupby("customer")["amount"].sum().rename("cost")).fillna({"cost": 0.0})
    t["profit"] = t["revenue"] - t["cost"]
    t["margin"] = np.where(t["revenue"] > 0, t["profit"] / t["revenue"].where(t["revenue"] > 0, 1) * 100, 0.0)
    t["days_since"] = (today - t["last_date"]).dt.days
    t["share"] = t["revenue"] / t["revenue"].sum() * 100
    med, top_cut = t["revenue"].median(), t["revenue"].quantile(0.8)

    def seg(r):
        if (today - r["first_date"]).days <= 60 and r["orders"] <= 2:
            return "New"
        if r["revenue"] >= top_cut and r["days_since"] <= 60:
            return "Champion"
        if r["days_since"] > 90 and r["revenue"] >= med:
            return "At risk"
        return "Loyal" if r["orders"] >= 3 else "Occasional"

    t["segment"] = t.apply(seg, axis=1)
    return t.sort_values("revenue", ascending=False).reset_index()


def health_score(df: pd.DataFrame, budgets: dict, settings: dict) -> dict:
    """0-100 score from five explainable parts."""
    today = pd.Timestamp(date.today()).normalize()
    mt = month_totals(df)
    done = mt[mt.index < pd.Period(today, "M")]
    base = done.tail(3) if len(done) else mt.tail(1)
    n = max(len(base), 1)
    inc, exp_ = float(base["Income"].sum()), float(base["Expense"].sum())
    parts = []
    if inc > 0:
        margin = (inc - exp_) / inc * 100
        parts.append({"name": "Profitability", "score": float(np.clip(margin / 20 * 30, 0, 30)), "max": 30,
                      "detail": f"Profit margin is {margin:.0f}%. A margin of 20% or more earns full marks."})
    else:
        parts.append({"name": "Profitability", "score": 0.0, "max": 30, "detail": "No income recorded in this window."})
    bal, avg_exp = current_balance(df, settings), exp_ / n
    if avg_exp > 0:
        cover = bal / avg_exp
        parts.append({"name": "Cash cover", "score": float(np.clip(cover / 3 * 25, 0, 25)), "max": 25,
                      "detail": f"Your cash covers {max(cover, 0):.1f} months of expenses. 3 months or more earns full marks."})
    else:
        parts.append({"name": "Cash cover", "score": 12.5, "max": 25, "detail": "Add expenses to measure your cash cover."})
    if len(done) >= 4:
        k = min(3, len(done) // 2)
        rec, pri = done["Income"].tail(k).sum(), done["Income"].iloc[-2 * k:-k].sum()
        g = (rec - pri) / pri * 100 if pri > 0 else 0.0
        parts.append({"name": "Revenue momentum", "score": 10 + float(np.clip(g, -20, 20)) / 20 * 10, "max": 20,
                      "detail": f"Income is {'up' if g >= 0 else 'down'} {abs(g):.0f}% versus the previous {k} months."})
    else:
        parts.append({"name": "Revenue momentum", "score": 10.0, "max": 20,
                      "detail": "Needs 4+ full months of data. Neutral score for now."})
    bt = budget_table(df, budgets, f"{today:%Y-%m}")
    bt = bt[bt["budget"] > 0]
    if len(bt):
        ok = int((bt["pct"] < 100).sum())
        parts.append({"name": "Budget discipline", "score": ok / len(bt) * 15, "max": 15,
                      "detail": f"{ok} of {len(bt)} budgeted categories are within their limit this month."})
    else:
        parts.append({"name": "Budget discipline", "score": 7.5, "max": 15, "detail": "Set budgets to unlock this part of the score."})
    an = detect_anomalies(df, float(settings.get("anomaly_z", 3.5)))
    cnt = int((an["date"] >= today - pd.Timedelta(days=90)).sum()) if len(an) else 0
    parts.append({"name": "Spending stability", "score": max(10 - cnt * 2.5, 0.0), "max": 10,
                  "detail": f"{cnt} unusual transaction(s) in the last 90 days."})
    total = float(sum(p["score"] for p in parts))
    label = "Excellent" if total >= 80 else "Good" if total >= 65 else "Fair" if total >= 45 else "Needs attention"
    basis = f"Based on the last {n} {'month' if n == 1 else 'months'} of data" + ("" if len(done) else " (current month so far)")
    return {"total": total, "label": label, "parts": parts, "basis": basis}


def recommendations(df: pd.DataFrame, budgets: dict, settings: dict) -> list:
    """Plain-language actions. Every item says what we saw (why) and what to do (action)."""
    recs = []

    def add(p, title, why, action):
        recs.append({"priority": p, "title": title, "why": why, "action": action})

    today = pd.Timestamp(date.today()).normalize()
    mt = completed_months(df)
    base = mt.tail(3) if len(mt) else month_totals(df).tail(1)
    n = max(len(base), 1)
    inc, exp_ = float(base["Income"].sum()), float(base["Expense"].sum())
    if inc > 0:
        margin = (inc - exp_) / inc * 100
        if margin < 0:
            add("High", "You are spending more than you earn",
                f"Over the last {n} month(s) expenses were {fmt(exp_)} against income of {fmt(inc)} (margin {margin:.0f}%).",
                "Cut your fastest-growing cost first and review pricing or how quickly customers pay.")
        elif margin < 10:
            add("Medium", "Profit margin is thin",
                f"Margin is {margin:.0f}% ({fmt(inc - exp_)} profit on {fmt(inc)} income).",
                "Aim for 15-20%: trim one top category by 5-10% or raise prices on low-margin work.")
    drv = category_drivers(df)
    if not drv.empty and drv.iloc[0]["change"] > 0 and drv.iloc[0]["recent"] > 0:
        r = drv.iloc[0]
        pct = f" ({r['change'] / r['prior'] * 100:.0f}%)" if r["prior"] > 0 else ""
        add("Medium", f"{drv.index[0]} is your fastest-growing cost",
            f"Average monthly spend rose by {fmt(r['change'])}{pct} compared with the previous period.",
            "Review the latest invoices in this category, renegotiate, or cap it with a budget.")
    bal = current_balance(df, settings)
    if exp_ > 0:
        cover = bal / (exp_ / n)
        if cover < 1:
            add("High", "Less than one month of cash cover",
                f"Cash of {fmt(bal)} covers only {max(cover, 0):.1f} months of expenses.",
                "Chase overdue payments, delay non-essential spend and open the Cash Flow page for a stress test.")
        elif cover < 3:
            add("Medium", "Cash cover is below 3 months",
                f"Cash of {fmt(bal)} covers {cover:.1f} months of expenses.", "Build a buffer of at least 3 months of costs.")
    ct = customer_table(df)
    if not ct.empty and len(ct) > 1 and ct.iloc[0]["share"] > 40:
        add("Medium", "One customer drives most of your income",
            f"{ct.iloc[0]['customer']} accounts for {ct.iloc[0]['share']:.0f}% of customer revenue.",
            "Diversify: win two or three more customers of a similar size to reduce risk.")
    if not ct.empty:
        risk = ct[ct["segment"] == "At risk"]
        if len(risk):
            add("Medium", f"{len(risk)} valuable customer(s) have gone quiet",
                f"{', '.join(risk['customer'].head(3))} paid before but not in the last 90 days.",
                "Reach out with a check-in or offer. Winning them back is cheaper than finding new customers.")
    an = detect_anomalies(df, float(settings.get("anomaly_z", 3.5)))
    if len(an):
        recent = an[an["date"] >= today - pd.Timedelta(days=90)]
        if len(recent):
            add("High" if (recent["severity"] == "High").any() else "Medium",
                f"{len(recent)} unusual transaction(s) need a look",
                f"Largest: {fmt(recent['amount'].max())} ({recent.iloc[0]['kind'].lower()}).",
                "Open Anomalies and confirm each one is expected or dispute it.")
    rec_costs = detect_recurring(df)
    if not rec_costs.empty and exp_ > 0:
        fixed = rec_costs["Typical amount"].sum()
        add("Low", "Review your fixed monthly commitments",
            f"{len(rec_costs)} recurring costs total about {fmt(fixed)} per month ({fmt(fixed * 12)} a year).",
            "Cancel or renegotiate anything you no longer fully use.")
    if sum(budgets.values()) == 0:
        add("Low", "Set budgets to control spending", "No category budgets are set, so overspending cannot be flagged.",
            "Open Budgets & Goals and press Suggest budgets from my spending history.")
    if len(mt) >= 3:
        pi, pe = forecast_series(mt["Income"].values, 3)[0], forecast_series(mt["Expense"].values, 3)[0]
        if (pi - pe).sum() < 0:
            add("High", "Forecast shows a loss over the next 3 months",
                f"Projected income {fmt(pi.sum())} vs projected expenses {fmt(pe.sum())}.",
                "Use the Forecast what-if sliders to find the cost cut or revenue lift that gets you back to profit.")
    if not recs:
        add("Low", "Your finances look healthy", "No major risks were found in your data.",
            "Keep recording transactions so forecasts stay accurate.")
    return sorted(recs, key=lambda r: SEVERITY_ORDER[r["priority"]])


def exec_summary(part: pd.DataFrame, s, e, z: float = 3.5) -> list:
    exp, inc = part[part["type"] == "Expense"], part[part["type"] == "Income"]
    ti, te = inc["amount"].sum(), exp["amount"].sum()
    if ti == 0 and te == 0:
        return ["No transactions in this period."]
    net = ti - te
    out = [f"Between {s:%d %b %Y} and {e:%d %b %Y}, income was {fmt(ti)} and expenses were {fmt(te)}, "
           f"a net {'profit' if net >= 0 else 'loss'} of {fmt(abs(net))}" + (f" ({net / ti * 100:.0f}% margin)." if ti > 0 else ".")]
    if te > 0:
        top = exp.groupby("category")["amount"].sum().sort_values(ascending=False)
        out.append(f"{top.index[0]} is the largest cost at {fmt(top.iloc[0])} ({top.iloc[0] / te * 100:.0f}% of expenses).")
    ct = customer_table(part)
    if not ct.empty:
        out.append(f"{ct.iloc[0]['customer']} is the top customer with {fmt(ct.iloc[0]['revenue'])} ({ct.iloc[0]['share']:.0f}% of customer revenue).")
    an = detect_anomalies(part, z)
    if len(an):
        out.append(f"{len(an)} unusual transaction(s) were flagged for review.")
    return out


def answer_question(q: str, df: pd.DataFrame) -> str:
    """Rule-based Q&A over the user's own data. No API, no cost, nothing leaves the app."""
    ql = q.lower()
    for key, label in (("last month", "Last month"), ("this year", "This year"), ("last 3 months", "Last 3 months"),
                       ("last 6 months", "Last 6 months"), ("all time", "All time"), ("overall", "All time")):
        if key in ql:
            period = label
            break
    else:
        period = "This month"
    s, e = period_range(period, df)
    part = slice_df(df, s, e)
    exp, inc = part[part["type"] == "Expense"], part[part["type"] == "Income"]
    when = f"{period.lower()} ({s:%d %b} to {e:%d %b %Y})"
    cat = next((c for c in EXPENSE_CATEGORIES + INCOME_CATEGORIES
                if c != "Other" and (c.lower() in ql or (len(c.split()[0]) >= 4 and c.split()[0].lower() in ql))), None)
    has = lambda *w: any(x in ql for x in w)
    if has("customer", "client") and has("top", "best", "biggest", "most", "highest"):
        ct = customer_table(part)
        if ct.empty:
            return "I could not find customer names in this period. Add a customer when you record income."
        r = ct.iloc[0]
        return f"**{r['customer']}** is your top customer in {when}: {fmt(r['revenue'])} revenue, {fmt(r['profit'])} profit ({r['share']:.0f}% of customer revenue)."
    if has("anomal", "unusual", "suspicious", "strange"):
        an = detect_anomalies(df, float(st.session_state.settings.get("anomaly_z", 3.5)))
        if an.empty:
            return "No unusual transactions were found."
        top = "\n".join(f"- {r['date']:%d %b %Y}: {r['description'] or r['category']} - {fmt(r['amount'])} ({r['kind'].lower()})" for _, r in an.head(3).iterrows())
        return f"I found **{len(an)}** unusual item(s). The most important:\n{top}"
    if has("forecast", "predict", "next month", "projection"):
        mt = completed_months(df)
        if len(mt) < 3:
            return "I need at least 3 full months of data to forecast."
        pi, pe = forecast_series(mt["Income"].values, 1)[0][0], forecast_series(mt["Expense"].values, 1)[0][0]
        return f"Next month I expect income of **{fmt(pi)}**, expenses of **{fmt(pe)}** and a {'profit' if pi >= pe else 'loss'} of **{fmt(abs(pi - pe))}**."
    if has("cash", "balance", "runway"):
        bal = current_balance(df, st.session_state.settings)
        return f"Your cash balance today is **{fmt(bal)}** (opening balance plus all recorded activity)."
    if has("biggest", "largest", "highest", "top") and has("expense", "spend", "cost", "purchase"):
        if exp.empty:
            return f"No expenses found for {when}."
        r = exp.loc[exp["amount"].idxmax()]
        return f"Your largest expense in {when} was **{fmt(r['amount'])}** on {r['description'] or r['category']} ({r['date']:%d %b %Y})."
    if has("profit", "saving", "saved", "net", "surplus"):
        net = inc["amount"].sum() - exp["amount"].sum()
        return f"Net result for {when}: **{fmt(net)}** ({'profit' if net >= 0 else 'loss'}), from {fmt(inc['amount'].sum())} income and {fmt(exp['amount'].sum())} expenses."
    if has("income", "revenue", "earn", "sales", "sold") and cat not in EXPENSE_CATEGORIES:
        return f"Income for {when}: **{fmt(inc['amount'].sum())}** across {len(inc)} transaction(s)."
    if has("average", "avg", "per day", "daily"):
        days = max((e - s).days + 1, 1)
        return f"You spent about **{fmt(exp['amount'].sum() / days)}** per day in {when}."
    if cat or has("spend", "spent", "expense", "cost", "paid"):
        sub = exp[exp["category"] == cat] if cat else exp
        tot = exp["amount"].sum()
        share = f" That is {sub['amount'].sum() / tot * 100:.0f}% of all spending." if cat and tot > 0 else ""
        return f"You spent **{fmt(sub['amount'].sum())}**{' on ' + cat if cat else ''} in {when}, across {len(sub)} transaction(s).{share}"
    return ("I can answer questions like *How much did I spend on marketing last month?*, *What is my profit this year?*, "
            "*Who is my top customer?*, *Show unusual transactions*, *What is my forecast for next month?* or *What is my cash balance?*")


# ---------------------- demo data, report builders, upload parsing ----------------------
def load_demo_data() -> int:
    """12 months of realistic business data (customers, recurring costs, a few planted anomalies)."""
    if (st.session_state.tx["tags"] == "demo").any():
        return 0
    rng = np.random.default_rng(7)
    today = pd.Timestamp(date.today()).normalize()
    start = today.replace(day=1) - pd.DateOffset(months=11)
    pay = ["UPI", "Net Banking", "Credit Card", "Debit Card"]
    rows = []

    def add(d, typ, cat, desc, amt, cust="", method=None):
        if d > today:
            return
        method = method or str(rng.choice(pay))
        src = "Credit Card" if method == "Credit Card" else ("Petty Cash" if method == "Cash" else "Business Account")
        rows.append({"id": new_id(), "date": d, "type": typ, "category": cat, "description": desc,
                     "amount": round(float(amt), 2), "payment": method, "tags": "demo", "customer": cust, "source": src})

    clients = {"Acme Retail": (50000, .95), "Bluewave Traders": (34000, .9), "Cedar Cafe": (15000, .8),
               "Delta Logistics": (24000, .85), "Evergreen Foods": (12000, .6), "Zenith Tech": (38000, .9)}
    day = pd.Timedelta
    for m in range(12):
        ms = start + pd.DateOffset(months=m)
        growth = 1 + 0.025 * m
        for name, (base, p) in clients.items():
            if name == "Zenith Tech" and m >= 7:
                continue
            if rng.random() < p:
                inv = base * growth * rng.uniform(.85, 1.15)
                d = ms + day(days=int(rng.integers(2, 26)))
                add(d, "Income", "Services" if name == "Zenith Tech" else "Sales", f"Invoice - {name}", inv, name, "Net Banking")
                add(d + day(days=3), "Expense", "Inventory & COGS", f"Supplier purchase for {name}", inv * rng.uniform(.2, .3), name)
        if m >= 10:
            add(ms + day(days=6), "Income", "Services", "Invoice - Fresh Co", 42000, "Fresh Co", "Net Banking")
        add(ms, "Expense", "Rent", "Office rent", 20000, "", "Net Banking")
        add(ms + day(days=27), "Expense", "Payroll", "Payroll", 40000 + m * 800, "", "Net Banking")
        add(ms + day(days=4), "Expense", "Software & Tools", "Cloud hosting", 6200, "", "Credit Card")
        add(ms + day(days=9), "Expense", "Subscriptions", "Zoom subscription", 1499, "", "Credit Card")
        add(ms + day(days=11), "Expense", "Marketing", "Google Ads campaign", rng.uniform(7000, 11000), "", "Credit Card")
        add(ms + day(days=14), "Expense", "Bills & Utilities", "Electricity bill", rng.uniform(3500, 5000), "", "UPI")
        add(ms + day(days=15), "Expense", "Bills & Utilities", "Internet broadband", 1800, "", "UPI")
        add(ms + day(days=17), "Expense", "Office & Supplies", "Office supplies", rng.uniform(800, 2500), "", "Cash")
        add(ms + day(days=19), "Expense", "Travel", "Client visit travel", rng.uniform(1500, 4500), "", "Credit Card")
        add(ms + day(days=21), "Expense", "Food & Dining", "Team lunch", rng.uniform(1200, 2800), "", "UPI")
        add(ms + day(days=24), "Expense", "Taxes & Fees", "Bank charges", rng.uniform(300, 700), "", "Net Banking")
        if m == 9:
            add(ms + day(days=12), "Expense", "Marketing", "Festival ad campaign", 68000, "", "Credit Card")
        if m == 10:
            for _ in range(2):
                add(ms + day(days=13), "Expense", "Software & Tools", "Annual design software license", 14999, "", "Credit Card")
    new = clean_tx(pd.DataFrame(rows))
    save_transactions(pd.concat([st.session_state.tx, new], ignore_index=True))
    st.session_state.editor_ver += 1
    if not float(st.session_state.settings.get("opening_balance", 0) or 0):
        save_settings({**st.session_state.settings, "opening_balance": 250000.0})
    if sum(st.session_state.budgets.values()) == 0:
        save_budgets({**DEFAULT_BUDGETS, "Payroll": 46000.0, "Rent": 20000.0, "Marketing": 11000.0,
                      "Software & Tools": 8000.0, "Travel": 5000.0, "Food & Dining": 3000.0, "Bills & Utilities": 7000.0})
    return len(new)


def build_excel(sheets: dict):
    try:
        bio = BytesIO()
        with pd.ExcelWriter(bio, engine="openpyxl") as xw:
            for name, d in sheets.items():
                d.to_excel(xw, sheet_name=name[:31], index=False)
        return bio.getvalue()
    except Exception:
        return None


def _html_table(d: pd.DataFrame) -> str:
    return d.to_html(index=False, escape=True, border=0, classes="t") if len(d) else "<p class='m'>Nothing to show.</p>"


def build_report_html(df: pd.DataFrame, s, e, z: float = 3.5) -> str:
    part = slice_df(df, s, e)
    exp, inc = part[part["type"] == "Expense"], part[part["type"] == "Income"]
    ti, te = inc["amount"].sum(), exp["amount"].sum()
    cat = exp.groupby("category")["amount"].agg(["count", "sum"]).sort_values("sum", ascending=False)
    cat_t = pd.DataFrame({"Category": cat.index, "Transactions": cat["count"].values,
                          "Total": [fmt(v) for v in cat["sum"]],
                          "Share": [f"{v / te * 100:.0f}%" if te else "-" for v in cat["sum"]]})
    ct = customer_table(part)
    cu_t = pd.DataFrame({"Customer": ct["customer"], "Revenue": [fmt(v) for v in ct["revenue"]],
                         "Profit": [fmt(v) for v in ct["profit"]], "Margin": [f"{v:.0f}%" for v in ct["margin"]],
                         "Segment": ct["segment"]}) if not ct.empty else pd.DataFrame()
    an = detect_anomalies(part, z)
    an_t = pd.DataFrame({"Date": an["date"].dt.strftime("%d %b %Y"), "Item": an["description"].replace("", "-"),
                         "Amount": [fmt(v) for v in an["amount"]], "Why": an["reason"]}) if len(an) else pd.DataFrame()
    items = "".join(f"<li>{esc(x)}</li>" for x in exec_summary(part, s, e, z))
    kp = "".join(f"<div class='k'><div class='l'>{esc(l)}</div><div class='v'>{esc(v)}</div></div>"
                 for l, v in (("Income", fmt(ti)), ("Expenses", fmt(te)), ("Net", fmt(ti - te)),
                              ("Margin", f"{(ti - te) / ti * 100:.0f}%" if ti else "-")))
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>FinSight report</title><style>
body{{font-family:Inter,Segoe UI,sans-serif;color:{INK};background:#fff;max-width:900px;margin:2rem auto;padding:0 1rem}}
h1{{color:{DEEP};margin-bottom:0}} h2{{color:{DEEP};border-bottom:2px solid {BLUSH};padding-bottom:.2rem;margin-top:2rem}}
.m{{color:{MUTED}}} .row{{display:flex;gap:12px;margin:1rem 0}} .k{{flex:1;border:1px solid {GRID};border-left:4px solid {PRIMARY};padding:.6rem .9rem}}
.l{{font-size:.75rem;color:{MUTED};text-transform:uppercase}} .v{{font-size:1.3rem;font-weight:700}}
table.t{{border-collapse:collapse;width:100%;font-size:.9rem}} .t th{{background:{BLUSH};text-align:left;padding:6px 8px}}
.t td{{padding:6px 8px;border-bottom:1px solid {GRID}}} @media print{{body{{margin:0}}}}</style></head><body>
<h1>FinSight Financial Report</h1><div class="m">{s:%d %b %Y} to {e:%d %b %Y} &middot; generated {date.today():%d %b %Y}</div>
<div class="row">{kp}</div><h2>Executive summary</h2><ul>{items}</ul>
<h2>Spending by category</h2>{_html_table(cat_t)}<h2>Customer profitability</h2>{_html_table(cu_t)}
<h2>Items flagged for review</h2>{_html_table(an_t)}
<p class="m">Generated automatically by FinSight. Use your browser's Print &rarr; Save as PDF for a PDF copy.</p></body></html>"""


def _num(series: pd.Series) -> pd.Series:
    t = series.astype(str).str.strip().str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    return pd.to_numeric(t.str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")


def _guess(cols, keys) -> str:
    for c in cols:
        if any(k in str(c).lower() for k in keys):
            return str(c)
    return "(none)"


def standardise_upload(raw: pd.DataFrame, m: dict, source: str, dayfirst: bool, auto_cat: bool) -> pd.DataFrame:
    """Turn any bank/accounting export into FinSight's format using the user's column mapping."""
    zero = pd.Series(0.0, index=raw.index)
    col = lambda k: raw[m[k]] if m[k] != "(none)" else None
    if m["mode"] == "debit_credit":
        deb = _num(col("debit")).fillna(0).abs() if col("debit") is not None else zero
        cre = _num(col("credit")).fillna(0).abs() if col("credit") is not None else zero
        amount = cre - deb
    else:
        a = _num(col("amount")) if col("amount") is not None else zero
        amount = a if m["mode"] == "neg_expense" else -a
    out = pd.DataFrame(index=raw.index)
    out["date"] = pd.to_datetime(col("date"), dayfirst=dayfirst, errors="coerce") if col("date") is not None else pd.NaT
    out["type"] = np.where(amount >= 0, "Income", "Expense")
    out["amount"] = amount.abs()
    out["description"] = col("desc").fillna("").astype(str) if col("desc") is not None else ""
    out["category"] = col("cat").fillna("").astype(str) if col("cat") is not None else ""
    if auto_cat:
        guess = [auto_category(d, t) for d, t in zip(out["description"], out["type"])]
        out["category"] = [c if c.strip() not in ("", "Other") else (g or c) for c, g in zip(out["category"], guess)]
    out["category"] = [c or ("Other Income" if t == "Income" else "Other") for c, t in zip(out["category"], out["type"])]
    out["customer"] = col("cust").fillna("").astype(str) if col("cust") is not None else ""
    out["source"] = source
    return clean_tx(out.assign(id="", payment="", tags=""))


# =====================================================================
# 9b. NEW PAGES
# =====================================================================
def demo_button(key: str) -> None:
    if st.button("Load sample business data", key=key,
                 help="12 months of realistic example data (customers, costs, a few oddities) to explore every feature."):
        n = load_demo_data()
        set_flash(f"Loaded {n} sample transactions." if n else "Sample data is already loaded.")
        st.rerun()


def need_data(msg: str) -> None:
    with card("need_data"):
        st.markdown("### Not enough data yet")
        st.write(msg)
        demo_button("need_demo")


def score_bar_html(name: str, score: float, mx: float, detail: str) -> str:
    pct = score / mx * 100 if mx else 0
    colour = SAGE_DARK if pct >= 70 else (WARN if pct >= 40 else ALERT)
    return (f'<div class="pb"><div class="pb-head"><span class="pb-name">{esc(name)}</span>'
            f'<span class="pb-val">{score:.0f} / {mx:.0f}</span></div><div class="pb-track">'
            f'<div class="pb-fill" style="width:{pct:.0f}%;background:{colour}"></div></div>'
            f'<div class="pb-foot">{esc(detail)}</div></div>')


def rec_html(r: dict) -> str:
    cls = {"High": "fs-high", "Medium": "fs-med", "Low": "fs-low"}[r["priority"]]
    return (f'<div class="fs-rec"><div class="fs-rec-title"><span class="fs-badge {cls}">{r["priority"].upper()}</span>{esc(r["title"])}</div>'
            f'<div class="fs-rec-why"><b>Why:</b> {esc(r["why"])}</div>'
            f'<div class="fs-rec-act"><b>Do this:</b> {esc(r["action"])}</div></div>')


def overview_strip(df: pd.DataFrame) -> None:
    """Dashboard header: one unified view of health, cash, risk and outlook."""
    settings = st.session_state.settings
    hs = health_score(df, st.session_state.budgets, settings)
    bal = current_balance(df, settings)
    today = pd.Timestamp(date.today()).normalize()
    base = completed_months(df).tail(3)
    avg_exp = base["Expense"].mean() if len(base) else 0.0
    an = detect_anomalies(df, float(settings.get("anomaly_z", 3.5)))
    recent = int((an["date"] >= today - pd.Timedelta(days=30)).sum()) if len(an) else 0
    mt = completed_months(df)
    k = st.columns(4)
    colour = SAGE_DARK if hs["total"] >= 65 else (WARN if hs["total"] >= 45 else ALERT)
    with k[0]:
        kpi("Financial health", f"{hs['total']:.0f}/100", accent=colour, note=hs["label"] + "  (see Health & Advisor)")
    with k[1]:
        kpi("Cash balance", fmt(bal), accent=SAGE_DARK,
            note=f"{bal / avg_exp:.1f} months of expenses" if avg_exp > 0 else "Set opening balance in Cash Flow")
    with k[2]:
        kpi("Needs review", str(recent), accent=ALERT if recent else SAGE,
            note="unusual items in last 30 days" if recent else "Nothing unusual lately")
    with k[3]:
        if len(mt) >= 3:
            nxt = forecast_series(mt["Income"].values, 1)[0][0] - forecast_series(mt["Expense"].values, 1)[0][0]
            kpi("Next month outlook", fmt(nxt), accent=SAGE_DARK if nxt >= 0 else ALERT,
                note="expected profit" if nxt >= 0 else "expected loss")
        else:
            kpi("Next month outlook", "-", accent=SAGE, note="Needs 3+ full months")


def page_advisor() -> None:
    hero("Health & Advisor", "Your financial health score, explained in plain language, plus clear next steps")
    df = st.session_state.tx
    if df.empty:
        empty_state()
        return
    hs = health_score(df, st.session_state.budgets, st.session_state.settings)
    t1, t2, t3 = st.tabs(["Health score", "Recommended actions", "Ask FinSight"])
    with t1:
        a, b = st.columns([1, 1.4])
        with a:
            with card("hs_gauge"):
                card_title("Overall score", hs["label"])
                fig = go.Figure(go.Indicator(
                    mode="gauge+number", value=hs["total"], number=dict(font=dict(color=DEEP, size=46)),
                    gauge=dict(axis=dict(range=[0, 100], tickcolor=MUTED), bar=dict(color=PRIMARY),
                               steps=[dict(range=[0, 45], color="#F0D5D0"), dict(range=[45, 65], color="#F3E6CC"),
                                      dict(range=[65, 100], color="#DCE8DF")])))
                style_fig(fig, 260, legend=False)
                show_chart(fig, "hs_gauge_chart")
                st.caption(hs["basis"])
        with b:
            with card("hs_parts"):
                card_title("What makes up your score", "Each part is explained, nothing is a black box")
                st.markdown("".join(score_bar_html(p["name"], p["score"], p["max"], p["detail"]) for p in hs["parts"]),
                            unsafe_allow_html=True)
    with t2:
        recs = recommendations(df, st.session_state.budgets, st.session_state.settings)
        st.caption("Sorted by urgency. Every recommendation shows the data behind it.")
        st.markdown("".join(rec_html(r) for r in recs), unsafe_allow_html=True)
    with t3:
        with card("ask_card"):
            card_title("Ask a question about your money", "Answers come from your own data. Free, private, instant.")
            st.session_state.setdefault("ask_q", "")

            def _set(q):
                st.session_state.ask_q = q
            ex = ["How much did I spend last month?", "What is my profit this year?", "Who is my top customer?",
                  "Show unusual transactions", "What is my forecast for next month?"]
            cols = st.columns(len(ex))
            for c, q in zip(cols, ex):
                c.button(q, key=f"ask_ex_{q}", on_click=_set, args=(q,), width="stretch")
            q = st.text_input("Your question", key="ask_q", placeholder="e.g. How much did I spend on marketing this year?")
            if q.strip():
                st.markdown(answer_question(q, df))


def _fc_trace(fig, hx, hy, fx, pred, lo, hi, name, colour, fill):
    fig.add_scatter(x=hx, y=hy, name=f"{name} (actual)", mode="lines+markers", line=dict(color=colour, width=3),
                    hovertemplate=name + "<br>" + cur() + "%{y:,.0f}<extra></extra>")
    fig.add_scatter(x=list(fx) + list(fx)[::-1], y=list(hi) + list(lo)[::-1], fill="toself", fillcolor=fill,
                    line=dict(width=0), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[hx[-1]] + list(fx), y=[hy[-1]] + list(pred), name=f"{name} (forecast)", mode="lines+markers",
                    line=dict(color=colour, width=3, dash="dash"), hovertemplate=name + " forecast<br>" + cur() + "%{y:,.0f}<extra></extra>")


def page_forecast() -> None:
    hero("Forecast", "Predict income, expenses and profit, then test what-if scenarios")
    df = st.session_state.tx
    mt = completed_months(df)
    if len(mt) < 3:
        need_data("Forecasting needs at least 3 full months of data. Import your history in the Data Hub, or try the sample data.")
        return
    with card("fc_ctrl"):
        c1, c2, c3 = st.columns(3)
        horizon = c1.slider("Months to forecast", 3, 12, 6, key="fc_h")
        rev_adj = c2.slider("What-if: income change (%)", -50, 50, 0, 5, key="fc_rev")
        exp_adj = c3.slider("What-if: expense change (%)", -50, 50, 0, 5, key="fc_exp")
    pi, li, ui, si, _ = forecast_series(mt["Income"].values, horizon)
    pe, le, ue, se, _ = forecast_series(mt["Expense"].values, horizon)
    fi, fe = 1 + rev_adj / 100, 1 + exp_adj / 100
    pi, li, ui, pe, le, ue = pi * fi, li * fi, ui * fi, pe * fe, le * fe, ue * fe
    last = mt.index[-1]
    hx = [p.strftime("%b %y") for p in mt.index]
    fx = [(last + i).strftime("%b %y") for i in range(1, horizon + 1)]
    profit = pi - pe
    acc_i, acc_e = backtest_accuracy(mt["Income"].values), backtest_accuracy(mt["Expense"].values)
    accs = [a for a in (acc_i, acc_e) if a is not None]
    k = st.columns(4)
    with k[0]:
        kpi("Next month income", fmt(pi[0]), accent=SAGE)
    with k[1]:
        kpi("Next month expenses", fmt(pe[0]), accent=CLAY)
    with k[2]:
        kpi("Next month profit", fmt(profit[0]), accent=SAGE_DARK if profit[0] >= 0 else ALERT)
    with k[3]:
        kpi(f"Profit over {horizon} months", fmt(profit.sum()), accent=SAGE_DARK if profit.sum() >= 0 else ALERT,
            note=f"Backtest accuracy {np.mean(accs):.0f}%" if accs else "Accuracy needs 6+ months")
    st.write("")
    a, b = st.columns([1.5, 1])
    with a:
        with card("fc_chart"):
            card_title("Income and expenses forecast", "Dashed lines are predictions, shaded area is the likely range")
            fig = go.Figure()
            _fc_trace(fig, hx, mt["Income"].values, fx, pi, li, ui, "Income", PRIMARY, "rgba(90,122,104,0.18)")
            _fc_trace(fig, hx, mt["Expense"].values, fx, pe, le, ue, "Expenses", CLAY, "rgba(185,122,109,0.18)")
            style_fig(fig, 360)
            fig.update_layout(legend=dict(orientation="h", y=1.14, x=0), hovermode="x unified")
            show_chart(fig, "fc_main")
    with b:
        with card("fc_profit"):
            card_title("Projected profit by month")
            fig = go.Figure(go.Bar(x=fx, y=profit, marker_color=[PRIMARY if v >= 0 else ALERT for v in profit],
                                   hovertemplate="%{x}<br>" + cur() + "%{y:,.0f}<extra></extra>"))
            style_fig(fig, 360, legend=False)
            show_chart(fig, "fc_profit_chart")
    with card("fc_why"):
        card_title("Why the forecast looks like this", "How it works and what is driving it")
        lines = [f"**Income** is trending {'up' if si >= 0 else 'down'} by about **{fmt(abs(si))} per month**; "
                 f"**expenses** are trending {'up' if se >= 0 else 'down'} by about **{fmt(abs(se))} per month**.",
                 "The model fits a straight-line trend to your last 12 full months. The shaded band widens further out because "
                 "uncertainty grows with time. Accuracy is measured by hiding your last 3 months and checking how close we got."]
        drv = category_drivers(df)
        if not drv.empty:
            up = drv[drv["change"] > 0].head(3)
            if len(up):
                lines.append("**Biggest cost increases:** " + ", ".join(f"{c} (+{fmt(r['change'])}/month)" for c, r in up.iterrows()) + ".")
        if rev_adj or exp_adj:
            lines.append(f"**Scenario applied:** income {rev_adj:+d}% and expenses {exp_adj:+d}%.")
        st.markdown("\n\n".join(lines))
        out = pd.DataFrame({"Month": fx, "Income": pi.round(0), "Expenses": pe.round(0), "Profit": profit.round(0)})
        st.dataframe(out, hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format=f"{cur()}%.0f") for c in ("Income", "Expenses", "Profit")})
        st.download_button("Download forecast (CSV)", out.to_csv(index=False), "finsight_forecast.csv", "text/csv")


def page_cashflow() -> None:
    hero("Cash Flow", "Know your balance, your runway and the day cash could run short")
    df = st.session_state.tx
    if df.empty:
        empty_state()
        return
    s = st.session_state.settings
    with card("cf_ctrl"):
        c1, c2, c3, c4 = st.columns(4)
        ob = c1.number_input(f"Opening balance ({cur()})", value=float(s.get("opening_balance", 0.0)), step=10000.0,
                             key="cf_open", help="Cash you had before your first recorded transaction.")
        horizon = c2.slider("Projection (days)", 30, 180, 90, 10, key="cf_h")
        drop = c3.slider("Stress test: income drop (%)", 0, 60, 20, 5, key="cf_drop")
        buf_m = c4.slider("Safety buffer (months of costs)", 0.5, 6.0, 1.0, 0.5, key="cf_buf")
    if float(ob) != float(s.get("opening_balance", 0.0)):
        save_settings({**s, "opening_balance": float(ob)})
        st.rerun()
    today = pd.Timestamp(date.today()).normalize()
    hist = df[df["date"] <= today]
    if hist.empty:
        need_data("All your transactions are dated in the future. Add past transactions to see your cash flow.")
        return
    bal_now = current_balance(df, st.session_state.settings)
    net = hist.assign(v=np.where(hist["type"] == "Income", hist["amount"], -hist["amount"])).groupby("date")["v"].sum()
    days = pd.date_range(hist["date"].min(), today)
    bal = float(ob) + net.reindex(days, fill_value=0.0).cumsum()
    look = hist[hist["date"] > today - pd.Timedelta(days=90)]
    span = max(min(90, (today - hist["date"].min()).days + 1), 1)
    d_in, d_out = look[look["type"] == "Income"]["amount"].sum() / span, look[look["type"] == "Expense"]["amount"].sum() / span
    steps = np.arange(1, horizon + 1)
    fut = pd.date_range(today + pd.Timedelta(days=1), periods=horizon)
    base_p = bal_now + (d_in - d_out) * steps
    stress_p = bal_now + (d_in * (1 - drop / 100) - d_out) * steps
    buffer = buf_m * d_out * 30
    monthly_net = (d_in - d_out) * 30
    stress_net = (d_in * (1 - drop / 100) - d_out) * 30

    def runway(b, n):
        return "Cash positive" if n >= 0 else f"{max(b, 0) / -n:.1f} months"

    k = st.columns(4)
    with k[0]:
        kpi("Cash today", fmt(bal_now), accent=SAGE_DARK if bal_now >= 0 else ALERT)
    with k[1]:
        kpi("Monthly net cash", fmt(monthly_net), accent=SAGE_DARK if monthly_net >= 0 else ALERT, note="Average of the last 90 days")
    with k[2]:
        kpi("Runway", runway(bal_now, monthly_net), accent=SAGE)
    with k[3]:
        kpi(f"Runway if income -{drop}%", runway(bal_now, stress_net), accent=WARN)
    st.write("")
    with card("cf_chart"):
        card_title("Cash balance: history and projection", "Projection uses your last 90 days of average inflow and outflow")
        fig = go.Figure()
        fig.add_scatter(x=bal.index, y=bal.values, name="Actual balance", mode="lines", line=dict(color=PRIMARY, width=3),
                        fill="tozeroy", fillcolor="rgba(159,184,166,0.30)", hovertemplate="%{x|%d %b %Y}<br>" + cur() + "%{y:,.0f}<extra></extra>")
        fig.add_scatter(x=fut, y=base_p, name="Projected", mode="lines", line=dict(color=DEEP, width=3, dash="dash"))
        fig.add_scatter(x=fut, y=stress_p, name=f"Stress test (income -{drop}%)", mode="lines", line=dict(color=ALERT, width=2.5, dash="dot"))
        if buffer > 0:
            fig.add_hline(y=buffer, line=dict(color=WARN, width=1.5, dash="dash"), annotation_text="Safety buffer",
                          annotation_font_color=WARN)
        style_fig(fig, 380)
        fig.update_layout(legend=dict(orientation="h", y=1.12, x=0), hovermode="x unified")
        show_chart(fig, "cf_main")
    a, b = st.columns([1.3, 1])
    with a:
        with card("cf_weekly"):
            card_title("Weekly cash in vs cash out", "Last 12 weeks")
            wk = hist[hist["date"] > today - pd.Timedelta(days=84)]
            if wk.empty:
                st.info("No activity in the last 12 weeks.")
            else:
                pv = (wk.assign(week=wk["date"].dt.to_period("W").dt.start_time)
                      .pivot_table(index="week", columns="type", values="amount", aggfunc="sum", fill_value=0))
                for c in ("Income", "Expense"):
                    if c not in pv.columns:
                        pv[c] = 0.0
                fig = go.Figure()
                fig.add_bar(x=pv.index, y=pv["Income"], name="Cash in", marker_color=PRIMARY)
                fig.add_bar(x=pv.index, y=pv["Expense"], name="Cash out", marker_color=CLAY)
                fig.add_scatter(x=pv.index, y=pv["Income"] - pv["Expense"], name="Net", mode="lines+markers", line=dict(color=DEEP, width=2.5))
                style_fig(fig, 320)
                fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.14, x=0))
                show_chart(fig, "cf_weekly_chart")
    with b:
        with card("cf_actions"):
            card_title("What this means", "Plain-language reading of your cash position")
            notes = []
            hit = np.where(stress_p < buffer)[0]
            if bal_now < 0:
                notes.append(insight_html("Balance is negative", "You are overdrawn. Prioritise collecting receivables and pausing non-essential spend."))
            if hit.size and monthly_net < 0:
                notes.append(insight_html("Cash is falling", f"At this pace you drop below your safety buffer around {fut[hit[0]]:%d %b %Y}."))
            elif hit.size:
                notes.append(insight_html("Stress test warning", f"If income fell {drop}%, you would dip below your buffer around {fut[hit[0]]:%d %b %Y}."))
            else:
                notes.append(insight_html("You are resilient", f"Even with income down {drop}%, cash stays above your buffer for {horizon} days."))
            if monthly_net > 0:
                notes.append(insight_html("Positive cash flow", f"You add about {fmt(monthly_net)} to your cash each month."))
            fut_rows = df[(df["date"] > today) & (df["date"] <= today + pd.Timedelta(days=horizon))]
            if len(fut_rows):
                fo = fut_rows[fut_rows["type"] == "Expense"]["amount"].sum()
                fi_ = fut_rows[fut_rows["type"] == "Income"]["amount"].sum()
                notes.append(insight_html("Already scheduled", f"{len(fut_rows)} future-dated entries: {fmt(fi_)} in, {fmt(fo)} out."))
            st.markdown("".join(notes), unsafe_allow_html=True)


def page_anomalies() -> None:
    hero("Anomaly Detection", "Unusual spending and suspicious transactions, flagged automatically")
    df = st.session_state.tx
    if df.empty:
        empty_state()
        return
    if "reviewed" not in st.session_state:
        st.session_state.reviewed = set()
    t1, t2 = st.tabs(["Alerts", "Recurring costs"])
    with t1:
        with card("ano_ctrl"):
            c1, c2 = st.columns([1, 2])
            z = c1.slider("Sensitivity (lower = more alerts)", 2.0, 6.0, float(st.session_state.settings.get("anomaly_z", 3.5)),
                          0.5, key="ano_z")
            if float(z) != float(st.session_state.settings.get("anomaly_z", 3.5)):
                save_settings({**st.session_state.settings, "anomaly_z": float(z)})
            c2.caption("FinSight compares each expense with the typical amount for its category, looks for the same item "
                       "entered twice, and spots months where a category cost far more than usual. Each alert explains why it was raised.")
        found = detect_anomalies(df, float(z))
        if len(found):
            found = found[~found["key"].isin(st.session_state.reviewed)]
        k = st.columns(3)
        with k[0]:
            kpi("Open alerts", str(len(found)), accent=ALERT if len(found) else SAGE)
        with k[1]:
            kpi("High severity", str(int((found["severity"] == "High").sum())) if len(found) else "0", accent=ALERT)
        with k[2]:
            kpi("Amount to review", fmt(found["amount"].sum()) if len(found) else fmt(0), accent=WARN)
        st.write("")
        exp = df[df["type"] == "Expense"]
        with card("ano_chart"):
            card_title("Every expense over time", "Red dots were flagged")
            fig = go.Figure()
            fig.add_scatter(x=exp["date"], y=exp["amount"], mode="markers", name="Normal", marker=dict(color=SAGE, size=7, opacity=.65),
                            hovertemplate="%{x|%d %b %Y}<br>" + cur() + "%{y:,.0f}<extra></extra>")
            fl = found[found["kind"] != "Category spike"] if len(found) else found
            if len(fl):
                fig.add_scatter(x=fl["date"], y=fl["amount"], mode="markers", name="Flagged",
                                marker=dict(color=ALERT, size=12, line=dict(color="#fff", width=1.5)), text=fl["reason"],
                                hovertemplate="%{x|%d %b %Y}<br>" + cur() + "%{y:,.0f}<br>%{text}<extra></extra>")
            style_fig(fig, 320)
            fig.update_layout(legend=dict(orientation="h", y=1.14, x=0))
            show_chart(fig, "ano_scatter")
        with card("ano_table"):
            card_title("Alerts to review", "Tick Reviewed once you have checked an item")
            if found.empty:
                st.success("No open alerts. Everything looks normal at this sensitivity.")
            else:
                v = found[["key", "date", "kind", "category", "description", "amount", "reason", "severity"]].copy()
                v["date"] = v["date"].dt.date
                v.insert(0, "Reviewed", False)
                ed = st.data_editor(v.set_index("key"), width="stretch", hide_index=True, key=f"ano_ed_{len(st.session_state.reviewed)}",
                                    disabled=[c for c in v.columns if c not in ("Reviewed", "key")],
                                    column_config={"Reviewed": st.column_config.CheckboxColumn(width="small"),
                                                   "amount": st.column_config.NumberColumn("Amount", format=f"{cur()}%.0f"),
                                                   "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                                                   "kind": "Type", "reason": "Why it was flagged"})
                b1, b2, _ = st.columns([1, 1, 3])
                if b1.button("Mark ticked as reviewed", key="ano_mark", width="stretch"):
                    st.session_state.reviewed |= set(ed.index[ed["Reviewed"]])
                    st.rerun()
                b2.download_button("Download alerts", found.to_csv(index=False), "finsight_alerts.csv", "text/csv", width="stretch")
    with t2:
        rc = detect_recurring(df)
        if rc.empty:
            st.info("No recurring costs found yet. They appear once an expense repeats for 3+ months at a stable amount.")
        else:
            te = df[df["type"] == "Expense"]["amount"].sum()
            k = st.columns(3)
            with k[0]:
                kpi("Recurring costs", str(len(rc)), accent=SAGE)
            with k[1]:
                kpi("Committed per month", fmt(rc["Typical amount"].sum()), accent=CLAY)
            with k[2]:
                kpi("Committed per year", fmt(rc["Yearly cost"].sum()), accent=DEEP)
            with card("rc_table"):
                card_title("Fixed commitments", "Review each one: do you still need it at this price?")
                st.dataframe(rc, hide_index=True, width="stretch", column_config={
                    "Typical amount": st.column_config.NumberColumn(format=f"{cur()}%.0f"),
                    "Yearly cost": st.column_config.NumberColumn(format=f"{cur()}%.0f"),
                    "Last paid": st.column_config.DateColumn(format="DD MMM YYYY")})


def page_customers() -> None:
    hero("Customer Profitability", "See who really drives your profit and who needs attention")
    df = st.session_state.tx
    if df.empty:
        empty_state()
        return
    with card("cu_filters"):
        c1, c2, _ = st.columns([1.1, 1.5, 2.4])
        s, e, _, _ = period_widgets(df, "cu", c1, c2, default="Last 6 months")
    part = slice_df(df, s, e)
    ct = customer_table(part)
    if ct.empty:
        with card("cu_empty"):
            st.markdown("### No customer data in this period")
            st.write("Type a **Customer / client** name when you record income (and on costs that belong to that customer) "
                     "or include a customer column when importing. FinSight then ranks customers by profit.")
            demo_button("cu_demo")
        return
    top3 = ct["share"].head(3).sum()
    k = st.columns(4)
    with k[0]:
        kpi("Active customers", str(len(ct)), accent=SAGE)
    with k[1]:
        kpi("Top customer share", f"{ct.iloc[0]['share']:.0f}%", accent=ALERT if ct.iloc[0]["share"] > 40 else SAGE_DARK, note=str(ct.iloc[0]["customer"]))
    with k[2]:
        kpi("Top 3 share", f"{top3:.0f}%", accent=CLAY, note="Concentration risk")
    with k[3]:
        kpi("Avg revenue / customer", fmt(ct["revenue"].mean()), accent=DEEP)
    st.write("")
    a, b = st.columns([1.5, 1])
    with a:
        with card("cu_pareto"):
            card_title("Revenue by customer", "Bars = revenue, line = cumulative share (the 80/20 view)")
            cum = ct["revenue"].cumsum() / ct["revenue"].sum() * 100
            fig = go.Figure()
            fig.add_bar(x=ct["customer"], y=ct["revenue"], name="Revenue", marker_color=PRIMARY,
                        hovertemplate="%{x}<br>" + cur() + "%{y:,.0f}<extra></extra>")
            fig.add_scatter(x=ct["customer"], y=cum, name="Cumulative %", yaxis="y2", mode="lines+markers", line=dict(color=CLAY, width=2.5))
            style_fig(fig, 340)
            fig.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 105], ticksuffix="%", showgrid=False),
                              legend=dict(orientation="h", y=1.14, x=0))
            show_chart(fig, "cu_pareto_chart")
    with b:
        with card("cu_seg"):
            card_title("Customer segments")
            g = ct["segment"].value_counts()
            seg_col = {"Champion": PRIMARY, "Loyal": SAGE_DARK, "New": "#4F7F86", "Occasional": SAGE, "At risk": ALERT}
            show_chart(donut(g.index, g.values, [seg_col.get(x, SAGE) for x in g.index], "Customers", str(len(ct)), 340), "cu_seg_chart")
    with card("cu_tbl"):
        card_title("Customer scorecard", "Profit = revenue minus costs you linked to that customer")
        tbl = ct[["customer", "segment", "revenue", "cost", "profit", "margin", "orders", "days_since", "share"]].copy()
        tbl.columns = ["Customer", "Segment", "Revenue", "Direct cost", "Profit", "Margin %", "Orders", "Days since last order", "Share %"]
        st.dataframe(tbl, hide_index=True, width="stretch", column_config={
            "Revenue": st.column_config.NumberColumn(format=f"{cur()}%.0f"),
            "Direct cost": st.column_config.NumberColumn(format=f"{cur()}%.0f"),
            "Profit": st.column_config.NumberColumn(format=f"{cur()}%.0f"),
            "Margin %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%"),
            "Share %": st.column_config.NumberColumn(format="%.0f%%")})
        st.caption("Champion: top 20% by revenue and active in the last 60 days. At risk: above-median revenue but silent for 90+ days. "
                   "New: first order in the last 60 days.")
        notes = []
        if ct.iloc[0]["share"] > 40 and len(ct) > 1:
            notes.append(insight_html("Dependency risk", f"{ct.iloc[0]['customer']} brings {ct.iloc[0]['share']:.0f}% of customer revenue. Losing them would hurt badly."))
        risk = ct[ct["segment"] == "At risk"]
        if len(risk):
            notes.append(insight_html("Win-back opportunity", f"{', '.join(risk['customer'])} used to buy but have been quiet for 90+ days."))
        best = ct.sort_values("margin", ascending=False).iloc[0]
        notes.append(insight_html("Most profitable relationship", f"{best['customer']} has the best margin at {best['margin']:.0f}%."))
        st.markdown("".join(notes), unsafe_allow_html=True)
    with card("cu_drill"):
        card_title("Drill into one customer")
        who = st.selectbox("Customer", list(ct["customer"]), key="cu_pick")
        rows = part[part["customer"] == who]
        mm = rows.assign(month=rows["date"].dt.strftime("%Y-%m")).pivot_table(index="month", columns="type", values="amount", aggfunc="sum", fill_value=0)
        fig = go.Figure()
        for c, col in (("Income", PRIMARY), ("Expense", CLAY)):
            if c in mm.columns:
                fig.add_bar(x=mm.index, y=mm[c], name=c, marker_color=col)
        style_fig(fig, 280)
        fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.14, x=0))
        show_chart(fig, "cu_drill_chart")
        st.markdown(tx_rows_html(rows.sort_values("date", ascending=False).head(6)), unsafe_allow_html=True)


def page_reports() -> None:
    hero("Reports", "Executive-ready reports generated in one click")
    df = st.session_state.tx
    if df.empty:
        empty_state()
        return
    with card("rp_filters"):
        c1, c2, _ = st.columns([1.1, 1.5, 2.4])
        s, e, _, _ = period_widgets(df, "rp", c1, c2, default="Last month")
    part = slice_df(df, s, e)
    z = float(st.session_state.settings.get("anomaly_z", 3.5))
    exp, inc = part[part["type"] == "Expense"], part[part["type"] == "Income"]
    with card("rp_sum"):
        card_title("Executive summary", "Written automatically from your data")
        st.markdown("\n".join(f"- {x}" for x in exec_summary(part, s, e, z)))
    a, b = st.columns(2)
    with a:
        with card("rp_cat"):
            card_title("Spending by category")
            if exp.empty:
                st.caption("No expenses in this period.")
            else:
                g = exp.groupby("category")["amount"].agg(["count", "sum"]).sort_values("sum", ascending=False).reset_index()
                g.columns = ["Category", "Transactions", "Total"]
                st.dataframe(g, hide_index=True, width="stretch", column_config={"Total": st.column_config.NumberColumn(format=f"{cur()}%.0f")})
    with b:
        with card("rp_pl"):
            card_title("Profit & loss by month")
            pl = month_totals(part)
            pl = pl[(pl.index >= s.to_period("M")) & (pl.index <= e.to_period("M"))].copy()
            pl["Profit"] = pl["Income"] - pl["Expense"]
            pl = pl.reset_index().rename(columns={"index": "Month", "month": "Month", "Expense": "Expenses"})
            pl["Month"] = pl["Month"].astype(str)
            st.dataframe(pl, hide_index=True, width="stretch", column_config={
                c: st.column_config.NumberColumn(format=f"{cur()}%.0f") for c in ("Income", "Expenses", "Profit")})
    with card("rp_dl"):
        card_title("Download", "Share with your accountant, investors or team")
        html_doc = build_report_html(df, s, e, z)
        d1, d2, d3, _ = st.columns([1, 1, 1, 1])
        d1.download_button("Report (HTML / print to PDF)", html_doc, f"finsight_report_{e:%Y%m%d}.html", "text/html", width="stretch")
        d2.download_button("Transactions (CSV)", part.assign(date=part["date"].dt.strftime("%Y-%m-%d")).to_csv(index=False),
                           "finsight_period.csv", "text/csv", width="stretch")
        sheets = {"Transactions": part.assign(date=part["date"].dt.date), "By category": exp.groupby("category")["amount"].sum().reset_index()}
        ct = customer_table(part)
        if not ct.empty:
            sheets["Customers"] = ct
        xl = build_excel(sheets)
        if xl:
            d3.download_button("Excel workbook", xl, f"finsight_{e:%Y%m%d}.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")


def _hub_import() -> None:
    st.caption("Upload bank statements, UPI exports or accounting sheets (CSV or Excel). FinSight maps the columns, cleans the data and merges everything into one view.")
    files = st.file_uploader("Drop one or more files", type=["csv", "xlsx", "xls"], accept_multiple_files=True, key="hub_files")
    if not files:
        return
    o1, o2 = st.columns(2)
    dayfirst = o1.checkbox("Dates are day-first (31/12/2026)", value=True, key="hub_dayfirst")
    auto = o2.checkbox("Auto-categorise from descriptions", value=True, key="hub_auto")
    frames = []
    for i, f in enumerate(files):
        try:
            raw = pd.read_csv(f) if f.name.lower().endswith(".csv") else pd.read_excel(f)
        except Exception as ex:
            st.error(f"Could not read {f.name}: {ex}")
            continue
        raw.columns = [str(c) for c in raw.columns]
        opts = ["(none)"] + list(raw.columns)
        pick = lambda label, keys, k: st.selectbox(label, opts, index=opts.index(_guess(raw.columns, keys)), key=f"hub_{i}_{k}")
        with st.expander(f"{f.name}  -  {len(raw):,} rows", expanded=len(files) == 1):
            source = st.text_input("Account / source name", value=Path(f.name).stem, key=f"hub_{i}_src")
            c1, c2, c3 = st.columns(3)
            with c1:
                mdate = pick("Date column", ["date", "txn", "posted"], "date")
            with c2:
                mdesc = pick("Description column", ["desc", "narration", "particular", "details", "remark", "merchant"], "desc")
            with c3:
                mode = st.radio("How are amounts stored?", ["Single column, negative = expense", "Single column, positive = expense",
                                                            "Separate debit and credit columns"], key=f"hub_{i}_mode")
            m = {"date": mdate, "desc": mdesc, "amount": "(none)", "debit": "(none)", "credit": "(none)"}
            d1, d2, d3 = st.columns(3)
            if mode.startswith("Separate"):
                with d1:
                    m["debit"] = pick("Debit (money out)", ["debit", "withdraw", "dr"], "debit")
                with d2:
                    m["credit"] = pick("Credit (money in)", ["credit", "deposit", "cr"], "credit")
                m["mode"] = "debit_credit"
            else:
                with d1:
                    m["amount"] = pick("Amount column", ["amount", "amt", "value"], "amt")
                m["mode"] = "neg_expense" if "negative" in mode else "pos_expense"
            with d3:
                m["cust"] = pick("Customer column (optional)", ["customer", "client", "party"], "cust")
            m["cat"] = pick("Category column (optional)", ["category"], "cat")
            if mdate == "(none)":
                st.warning("Choose the date column to import this file.")
                continue
            try:
                std = standardise_upload(raw, m, source.strip() or f.name, dayfirst, auto)
            except Exception as ex:
                st.error(f"Could not interpret this file with the chosen columns: {ex}")
                continue
            st.caption(f"{len(std):,} valid rows ready. Preview:")
            st.dataframe(std.drop(columns=["id", "payment", "tags"]).head(5), hide_index=True, width="stretch")
            frames.append(std)
    if frames:
        total = sum(len(x) for x in frames)
        if st.button(f"Import {total:,} rows", key="hub_go", type="primary"):
            merged = pd.concat([st.session_state.tx] + frames, ignore_index=True)
            merged = merged.drop_duplicates(subset=["date", "type", "category", "description", "amount"])
            added = len(merged) - len(st.session_state.tx)
            save_transactions(merged)
            st.session_state.editor_ver += 1
            set_flash(f"Imported {added} new record(s) from {len(frames)} file(s).")
            st.rerun()


def page_datahub() -> None:
    hero("Data Hub", "Bring every account, statement and spreadsheet into one place")
    t1, t2, t3 = st.tabs(["Import statements", "Sample data & template", "Where your money sits"])
    with t1:
        _hub_import()
    with t2:
        a, b = st.columns(2)
        with a:
            with card("hub_demo"):
                card_title("Try it with sample data", "12 months of a small business: customers, costs, a few oddities")
                demo_button("hub_demo_btn")
        with b:
            with card("hub_tpl"):
                card_title("CSV template", "Fill it in Excel and import it, or use it as a guide")
                tpl = pd.DataFrame([{"date": "2026-12-01", "type": "Income", "category": "Sales", "description": "Invoice - Acme Retail",
                                     "amount": 50000, "payment": "Net Banking", "tags": "", "customer": "Acme Retail", "source": "Business Account"},
                                    {"date": "2026-12-03", "type": "Expense", "category": "Marketing", "description": "Google Ads campaign",
                                     "amount": 9000, "payment": "Credit Card", "tags": "", "customer": "", "source": "Credit Card"}])
                st.download_button("Download template", tpl.to_csv(index=False), "finsight_template.csv", "text/csv", width="stretch")
    with t3:
        df = st.session_state.tx
        if df.empty:
            empty_state()
            return
        today = pd.Timestamp(date.today()).normalize()
        h = df[df["date"] <= today].assign(source=lambda x: x["source"].replace("", "Unassigned"))
        g = h.pivot_table(index="source", columns="type", values="amount", aggfunc="sum", fill_value=0)
        for c in ("Income", "Expense"):
            if c not in g.columns:
                g[c] = 0.0
        g["Net"] = g["Income"] - g["Expense"]
        g["Transactions"] = h.groupby("source").size()
        with card("hub_src"):
            card_title("All your accounts in one view", "Net movement per account or source")
            show_chart(donut(g.index, g["Expense"].values, [PALETTE[i % len(PALETTE)] for i in range(len(g))], "Sources", str(len(g)), 300), "hub_src_donut")
            st.dataframe(g.reset_index(), hide_index=True, width="stretch", column_config={
                c: st.column_config.NumberColumn(format=f"{cur()}%.0f") for c in ("Income", "Expense", "Net")})


def page_about() -> None:
    hero("Why FinSight", "Ten real business problems, and how each one is solved")
    rows = [
        ("Lack of financial visibility", "Data Hub merges bank, card, UPI and cash records into one place; the Dashboard opens with health, cash, risk and outlook.", "Dashboard, Data Hub"),
        ("Poor expense management", "Auto-categorisation, budgets with alerts, one-click budget suggestions and a recurring-cost finder.", "Budgets & Goals, Anomalies"),
        ("Inaccurate forecasting", "Trend forecast with a likely range, backtested accuracy and what-if sliders.", "Forecast"),
        ("Cash flow issues", "Live balance, runway, stress test and the date cash could run short.", "Cash Flow"),
        ("No data-driven decisions", "Ranked recommendations and a question box that answers from your own numbers.", "Health & Advisor"),
        ("Undetected anomalies", "Automatic checks for oversized spend, duplicates and category spikes, with a review workflow.", "Anomalies"),
        ("Poor customer profitability analysis", "Profit and margin per customer, 80/20 chart and segments (Champion, At risk, New).", "Customers"),
        ("Unexplained insights", "Every score, alert and recommendation states the data behind it and the action to take.", "Health & Advisor, Forecast"),
        ("Slow manual reporting", "Executive summary and report generated in seconds; export HTML/PDF, CSV or Excel.", "Reports"),
        ("High cost of tools", "Built on free open-source tools with no API fees. Runs on your computer or free hosting, and data stays in your session.", "Whole app"),
    ]
    with card("about_tbl"):
        md = "| # | Problem | How FinSight solves it | Where |\n|---|---|---|---|\n"
        md += "\n".join(f"| {i} | **{p}** | {h} | {w} |" for i, (p, h, w) in enumerate(rows, 1))
        st.markdown(md)
    with card("about_start"):
        card_title("Quick start")
        st.markdown("1. Open **Data Hub** and import your statements, or load the sample data.\n"
                    "2. Check **Dashboard** and **Health & Advisor** for the big picture.\n"
                    "3. Use **Forecast** and **Cash Flow** to plan ahead.\n"
                    "4. Review **Anomalies** and **Customers**, then export from **Reports**.")


CSS_EXTRA = """
.fs-badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.7rem;font-weight:700;letter-spacing:.05em;margin-right:8px;color:#fff;}
.fs-high{background:#B5524A;} .fs-med{background:#C28B3C;} .fs-low{background:#6F907D;}
.fs-rec{background:#fff;border:1px solid var(--line);border-left:5px solid var(--primary);padding:.8rem 1rem;margin-bottom:.7rem;}
.fs-rec-title{font-weight:700;color:var(--deep);margin-bottom:.25rem;}
.fs-rec-why{color:var(--muted);font-size:.9rem;} .fs-rec-act{color:var(--ink);font-size:.92rem;margin-top:.3rem;}
.side-group{font-size:.68rem;letter-spacing:.12em;color:#C9D6CD;margin:.9rem 0 .2rem .4rem;font-weight:700;}
"""


# =====================================================================
# 9c. ACCOUNTS  (sign up, log in, password recovery, saved history per user)
# =====================================================================
PBKDF_ITERS = 200_000          # slow on purpose: makes stolen password hashes hard to crack
MAX_FAILS, LOCK_SECONDS = 5, 300


def _load_users() -> dict:
    try:
        return json.loads(USERS_FILE.read_text(encoding="utf-8")) if USERS_FILE.exists() else {}
    except (OSError, ValueError):
        return {}


def _save_users(users: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = USERS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(users, indent=2), encoding="utf-8")
    tmp.replace(USERS_FILE)


def _hash(secret: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", secret.encode("utf-8"), bytes.fromhex(salt), PBKDF_ITERS).hex()


def _norm_key(key: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", key.upper())


def _new_recovery_key() -> str:
    k = secrets.token_hex(6).upper()
    return "-".join(k[i:i + 4] for i in (0, 4, 8))


def _lock_wait(rec: dict) -> int:
    return int(rec.get("locked_until", 0) - time.time())


def _register_failure(users: dict, k: str) -> None:
    rec = users[k]
    rec["fails"] = rec.get("fails", 0) + 1
    if rec["fails"] >= MAX_FAILS:
        rec["fails"], rec["locked_until"] = 0, time.time() + LOCK_SECONDS
    _save_users(users)


def _set_password(rec: dict, password: str, renew_key: bool = True) -> str:
    """Store a new password hash. With renew_key=True also issues a fresh recovery key and returns it."""
    rec["salt"] = secrets.token_hex(16)
    rec["hash"] = _hash(password, rec["salt"])
    rec["fails"], rec["locked_until"] = 0, 0
    if not renew_key:
        return ""
    key = _new_recovery_key()
    rec["rsalt"] = secrets.token_hex(16)
    rec["rhash"] = _hash(_norm_key(key), rec["rsalt"])
    return key


def _check_new_password(pw: str, pw2: str) -> str:
    if len(pw) < 8:
        return "Password must be at least 8 characters."
    return "" if pw == pw2 else "The two passwords do not match."


def create_account(username: str, password: str):
    """Returns (user dict or None, error message, recovery key)."""
    name = username.strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,30}", name):
        return None, "Username must be 3-30 characters: letters, numbers, dot, dash or underscore.", ""
    if len(password) < 8:
        return None, "Password must be at least 8 characters.", ""
    users = _load_users()
    if name.lower() in users:
        return None, "That username is already taken.", ""
    rec = {"name": name, "uid": secrets.token_hex(8), "created": date.today().isoformat()}
    key = _set_password(rec, password)
    users[name.lower()] = rec
    _save_users(users)
    return {"uid": rec["uid"], "name": name}, "", key


def authenticate(username: str, password: str):
    """Returns (user dict or None, error message). Locks the account for 5 minutes after 5 wrong tries."""
    users, k = _load_users(), username.strip().lower()
    rec = users.get(k)
    if rec is None:
        _hash(password, "00" * 16)           # similar timing whether or not the user exists
        return None, "Incorrect username or password."
    wait = _lock_wait(rec)
    if wait > 0:
        return None, f"Too many failed attempts. Try again in {wait // 60 + 1} minute(s)."
    if hmac.compare_digest(_hash(password, rec["salt"]), rec["hash"]):
        rec["fails"] = 0
        _save_users(users)
        return {"uid": rec["uid"], "name": rec["name"]}, ""
    _register_failure(users, k)
    return None, "Incorrect username or password."


def reset_password(username: str, key: str, new_password: str):
    """Returns (new recovery key or None, error message)."""
    users, k = _load_users(), username.strip().lower()
    rec = users.get(k)
    if rec is None:
        return None, "Username or recovery key is incorrect."
    wait = _lock_wait(rec)
    if wait > 0:
        return None, f"Too many failed attempts. Try again in {wait // 60 + 1} minute(s)."
    if not hmac.compare_digest(_hash(_norm_key(key), rec["rsalt"]), rec["rhash"]):
        _register_failure(users, k)
        return None, "Username or recovery key is incorrect."
    new_key = _set_password(rec, new_password)
    _save_users(users)
    return new_key, ""


def change_password(name: str, old: str, new: str) -> str:
    """Returns an error message, or an empty string on success."""
    user, msg = authenticate(name, old)
    if not user:
        return msg
    users = _load_users()
    _set_password(users[name.lower()], new, renew_key=False)
    _save_users(users)
    return ""


def delete_account(name: str, uid: str) -> None:
    users = _load_users()
    users.pop(name.lower(), None)
    _save_users(users)
    shutil.rmtree(USERS_DIR / uid, ignore_errors=True)


def auth_ok() -> bool:
    if PERSIST:                               # legacy single-user disk mode: no login needed
        return True
    return bool(st.session_state.get("auth_done")) and not st.session_state.get("show_login")


def finish_login(user: dict, carry: bool = False) -> None:
    """Start a fresh session for this user. With carry=True a guest's current data moves into the new account."""
    carried = None
    if carry and st.session_state.get("auth_done") and st.session_state.get("user") is None and "tx" in st.session_state:
        carried = {k: st.session_state[k] for k in ("tx", "budgets", "goals", "settings") if k in st.session_state}
    for k in list(st.session_state.keys()):
        if not str(k).startswith("lg_"):
            del st.session_state[k]
    st.session_state.user, st.session_state.auth_done = user, True
    if carried:
        init_state()
        save_transactions(carried["tx"])
        save_budgets(carried["budgets"])
        save_goals(carried["goals"])
        save_settings(carried["settings"])


def logout() -> None:
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.rerun()


def login_page() -> None:
    st.markdown("<style>[data-testid='stSidebar'],[data-testid='stSidebarCollapsedControl'],"
                "[data-testid='collapsedControl']{display:none!important}</style>", unsafe_allow_html=True)
    from_guest = bool(st.session_state.get("auth_done")) and st.session_state.get("user") is None
    _, mid, _ = st.columns([1, 1.5, 1])
    with mid:
        hero("Welcome to FinSight", "Log in to pick up exactly where you left off")
        with card("login"):
            t1, t2, t3 = st.tabs(["Log in", "Create account", "Forgot password"])
            with t1:
                with st.form("lg_login"):
                    u = st.text_input("Username", key="lg_user")
                    p = st.text_input("Password", type="password", key="lg_pass")
                    go = st.form_submit_button("Log in", type="primary", width="stretch")
                if go:
                    user, msg = authenticate(u, p)
                    if user:
                        finish_login(user)
                        st.rerun()
                    st.error(msg)
            with t2:
                if from_guest:
                    st.info("The data from your current guest session will be moved into the new account.")
                with st.form("lg_signup"):
                    nu = st.text_input("Choose a username", key="lg_new_user")
                    np1 = st.text_input("Password (8+ characters)", type="password", key="lg_new_pass")
                    np2 = st.text_input("Confirm Password", type="password", key="lg_new_pass2")
                    go = st.form_submit_button("Create account", type="primary", width="stretch")
                if go:
                    err = _check_new_password(np1, np2)
                    user, msg, key = (None, err, "") if err else create_account(nu, np1)
                    if user:
                        finish_login(user, carry=True)
                        st.session_state.recovery_notice = key
                        st.rerun()
                    st.error(msg)
            with t3:
                st.caption("Use the recovery key you were shown when you created your account.")
                with st.form("lg_reset"):
                    ru = st.text_input("Username", key="lg_ru")
                    rk = st.text_input("Recovery key", placeholder="XXXX-XXXX-XXXX", key="lg_rk")
                    rp1 = st.text_input("New password (8+ characters)", type="password", key="lg_rp1")
                    rp2 = st.text_input("Repeat new password", type="password", key="lg_rp2")
                    go = st.form_submit_button("Reset password", width="stretch")
                if go:
                    err = _check_new_password(rp1, rp2)
                    new_key, msg = (None, err) if err else reset_password(ru, rk, rp1)
                    if new_key:
                        st.success("Password changed. Log in with it now. Your new recovery key is below; the old one no longer works.")
                        st.code(new_key, language=None)
                    else:
                        st.error(msg)
        if from_guest:
            if st.button("Back to my guest session", key="lg_back", width="stretch"):
                st.session_state.show_login = False
                st.rerun()
        elif st.button("Continue as guest (data is not saved)", key="lg_guest", width="stretch"):
            st.session_state.user, st.session_state.auth_done = None, True
            st.rerun()
        st.caption("Accounts are stored on the machine running FinSight. Passwords are hashed and never kept in plain text.")


def recovery_screen() -> None:
    key = st.session_state.recovery_notice
    hero("Your account is ready", "One last step: save your recovery key")
    with card("recovery"):
        st.markdown("If you forget your password, this key is the **only** way to reset it. It will not be shown again.")
        st.code(key, language=None)
        st.download_button("Download recovery key", f"FinSight recovery key for {st.session_state.user['name']}: {key}\n",
                           "finsight_recovery_key.txt", "text/plain")
        if st.button("I have saved it, continue", key="rec_done", type="primary"):
            del st.session_state["recovery_notice"]
            st.rerun()


def account_box() -> None:
    u = st.session_state.get("user")
    if u:
        st.markdown(f'<div class="side-note">Signed in as <b>{esc(u["name"])}</b>. Your history is saved to your account.</div>',
                    unsafe_allow_html=True)
        if st.button("Log out", key="side_logout", width="stretch"):
            logout()
    elif not PERSIST:
        if st.button("Log in or create account", key="side_login", width="stretch",
                     help="Save your data and get it back every time you log in."):
            st.session_state.show_login = True
            st.rerun()


def account_section() -> None:
    u = st.session_state.get("user")
    if not u:
        return
    with card("set_account"):
        card_title("Account", f"Signed in as {u['name']}")
        if st.button("Log out", key="set_logout"):
            logout()
        with st.expander("Change password"):
            with st.form("set_pw_form"):
                old = st.text_input("Current password", type="password")
                n1 = st.text_input("New password (8+ characters)", type="password")
                n2 = st.text_input("Repeat new password", type="password")
                if st.form_submit_button("Change password"):
                    err = _check_new_password(n1, n2) or change_password(u["name"], old, n1)
                    st.error(err) if err else st.success("Password changed.")
        with st.expander("Delete my account"):
            pw = st.text_input("Confirm your password", type="password", key="set_del_pw")
            if st.button("Delete account and all saved data", key="set_del_acct"):
                user, msg = authenticate(u["name"], pw)
                if user:
                    delete_account(u["name"], u["uid"])
                    logout()
                st.error(msg)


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
    if not persist_active():
        st.markdown('<div class="side-note">Guest session: your data is not saved. '
                    'Log in or create an account to keep it.</div>', unsafe_allow_html=True)
    if not df.empty or st.session_state.goals:
        st.download_button("Download backup", build_backup(), "finsight_backup.json", "application/json",
                           width="stretch", key="side_backup")


def main() -> None:
    ensure_theme_file()
    inject_css()
    if not auth_ok():
        login_page()
        return
    if "recovery_notice" in st.session_state:
        recovery_screen()
        return
    init_state()
    if "flash" in st.session_state:
        st.toast(st.session_state.pop("flash"), icon=":material/check_circle:")

    pages = [
        st.Page(page_dashboard, title="Dashboard", icon=":material/dashboard:", url_path="dashboard", default=True),
        st.Page(page_add, title="Add Transaction", icon=":material/add_circle:", url_path="add"),
        st.Page(page_transactions, title="Transactions", icon=":material/receipt_long:", url_path="transactions"),
        st.Page(page_budgets, title="Budgets & Goals", icon=":material/savings:", url_path="budgets"),
        st.Page(page_analytics, title="Analytics", icon=":material/monitoring:", url_path="analytics"),
        st.Page(page_advisor, title="Health & Advisor", icon=":material/health_and_safety:", url_path="advisor"),
        st.Page(page_forecast, title="Forecast", icon=":material/trending_up:", url_path="forecast"),
        st.Page(page_cashflow, title="Cash Flow", icon=":material/account_balance_wallet:", url_path="cashflow"),
        st.Page(page_anomalies, title="Anomalies", icon=":material/warning:", url_path="anomalies"),
        st.Page(page_customers, title="Customers", icon=":material/groups:", url_path="customers"),
        st.Page(page_reports, title="Reports", icon=":material/description:", url_path="reports"),
        st.Page(page_datahub, title="Data Hub", icon=":material/cloud_upload:", url_path="datahub"),
        st.Page(page_settings, title="Settings", icon=":material/settings:", url_path="settings"),
        st.Page(page_about, title="Why FinSight", icon=":material/info:", url_path="about"),
    ]
    groups = {"dashboard": "TRACK", "analytics": "INTELLIGENCE", "reports": "MANAGE"}
    nav = st.navigation(pages, position="hidden")
    with st.sidebar:
        st.markdown('<div class="brand"><div class="brand-logo">F</div><div><div class="brand-name">FinSight</div>'
                    '<div class="brand-tag">Financial Intelligence</div></div></div>', unsafe_allow_html=True)
        for p in pages:
            if p.url_path in groups:
                st.markdown(f'<div class="side-group">{groups[p.url_path]}</div>', unsafe_allow_html=True)
            st.page_link(p, width="stretch")
    nav.run()
    with st.sidebar:
        sidebar_summary()
        account_box()

    # ========================================
    # FOOTER
    # ========================================
    st.divider()
    st.caption("FinSight © 2026 | Financial Intelligence. Smarter Decisions.")


main()
