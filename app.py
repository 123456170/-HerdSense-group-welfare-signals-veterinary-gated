"""
HerdSense — Livestock Behavior Monitoring Platform (single-file Streamlit reference build).

Run:  streamlit run app.py

Live simulation camera modes:
  * "Real barn photo (plate)"  — uses an operator-provided photograph (barn_camera.jpg next to
    app.py, in data/, or saved via Governance → Barn photo plate) as a static camera plate and
    projects the LIVE tracker / pose / trajectories / zones / HUD onto it. The photograph's own
    frozen reference boxes stay visible as part of the plate and are labeled as such.
  * "Barn camera (realistic)"  — procedurally rendered photoreal-style synthetic CCTV view.
  * "Analytic top-down"        — schematic overhead view used for zone analytics.
  * "📷 Original image" export — current frame with every overlay and the HUD removed
    (in photo mode this is your clean photograph).

Honesty & governance:
  * Behavioral decision-support ONLY. This tool does not diagnose disease or pain.
    Any health concern requires assessment by a licensed veterinarian.
  * No individual animal identification: track IDs are session-ephemeral; alerts reference
    group + zone, never identity. Ear-tag / biometric re-ID is intentionally not implemented.
  * Synthetic demo data is CC0 and generated in-app. Operator photographs are loaded only from
    your local disk with an explicit rights/consent confirmation; nothing is uploaded anywhere.
  * Storage: PostgreSQL if LIVESTOCK_DATABASE_URL is set and psycopg2 is available,
    otherwise local SQLite. No API keys, no network calls required at runtime.
"""
from __future__ import annotations

import io
import json
import math
import os
import random
import sqlite3
import threading
import time
import uuid
import zipfile
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None
try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
except Exception:
    torch = None
    nn = None
try:
    import psycopg2  # type: ignore
    from psycopg2.extras import RealDictCursor  # type: ignore
except Exception:
    psycopg2 = None
    RealDictCursor = None

# ---------------------------------------------------------------------------------- constants
W, H = 1024, 576
SW, SH = 320, 180
DATA_DIR = "data"
WINDOW = 15
CLASS_NAMES = ["Resting", "Walking", "Feeding", "Drinking"]
CLASS_COLORS = ["#8FD14F", "#F2B33D", "#4CC3FF", "#9D8CFF"]
TRACK_COLORS = ["#F2B33D", "#4CC3FF", "#8FD14F", "#E86FFF", "#2DD4BF", "#9D8CFF"]
ZONE_COLORS = {"feed": "#F2B33D", "water": "#4CC3FF", "rest": "#8FD14F", "alley": "#C9B98F"}
BREEDS = {0: ((234, 230, 221), (36, 32, 29)),
          1: ((158, 112, 70), (104, 70, 42)),
          2: ((146, 82, 52), (92, 50, 32))}
PENS = {
    "A": {"label": "Pen A · Lactating group", "n": 18, "barn": "Barn 2", "camera": "CAM-02"},
    "B": {"label": "Pen B · Heifers", "n": 12, "barn": "Barn 2", "camera": "CAM-04"},
}
KINDS = {
    "low_movement":  {"metric": "activity", "dir": "low",  "hours": None,           "label": "Low group movement"},
    "feed_drop":     {"metric": "feed",     "dir": "low",  "hours": (5, 9, 15, 19), "label": "Reduced feeding presence"},
    "night_restless":{"metric": "rest",     "dir": "low",  "hours": (21, 5),        "label": "Night restlessness"},
    "surge":         {"metric": "activity", "dir": "high", "hours": None,           "label": "Activity surge"},
    "water_crowd":   {"metric": "water",    "dir": "high", "hours": None,           "label": "Water-zone crowding"},
}
SCENARIOS = {
    "heat":     {"label": "Heat-stress pattern",    "dur": 240, "hour": 13,   "expected": "anomaly",
                 "kinds": ["water_crowd", "low_movement", "night_restless"],
                 "note": "Group slows, clusters at water; night rest fragments. Sets context 13:00."},
    "reduce":   {"label": "Reduced group activity", "dur": 200, "hour": 10,   "expected": "anomaly",
                 "kinds": ["low_movement", "feed_drop"],
                 "note": "Sustained locomotion + feeding drop. Sets context 10:00."},
    "disturb":  {"label": "Pen disturbance",        "dur": 60,  "hour": None, "expected": "anomaly",
                 "kinds": ["surge"], "note": "Short locomotion burst, then suppression."},
    "night":    {"label": "Night restlessness",     "dur": 200, "hour": 22,   "expected": "anomaly",
                 "kinds": ["night_restless"], "note": "Rest bouts fragment after 22:00. Sets context 22:00."},
    "isolate":  {"label": "Single animal isolated", "dur": 220, "hour": None, "expected": "no_group_alert",
                 "kinds": [], "note": "One animal rests apart. Group baselines may NOT flag this — a known limitation."},
    "delivery": {"label": "Feed delivery (benign)", "dur": 30,  "hour": 6,    "expected": "benign",
                 "kinds": [], "note": "Transient feeding rush. Should NOT alert (false-positive probe). Sets 06:05."},
}
TARGETS = {
    "Detection F1": (0.90, "ge"), "Detection precision": (0.92, "ge"), "Detection recall": (0.88, "ge"),
    "Track continuity": (0.90, "ge"), "ID switches / 1k frames": (6.0, "le"), "IDF1": (0.85, "ge"),
    "Activity accuracy": (0.85, "ge"), "Activity macro F1": (0.82, "ge"), "Holdout ECE": (0.10, "le"),
    "Alert false-positive rate": (0.10, "le"), "Alert sensitivity": (0.80, "ge"),
    "Frame latency p95 (ms)": (200.0, "le"),
}
PLOT = dict(paper_bgcolor="#17140F", plot_bgcolor="#1D1913", font=dict(color="#F5E9D0", family="Sora, system-ui"),
            margin=dict(l=44, r=18, t=42, b=36), legend=dict(bgcolor="rgba(0,0,0,0)"),
            xaxis=dict(gridcolor="#2E2820", zerolinecolor="#2E2820"),
            yaxis=dict(gridcolor="#2E2820", zerolinecolor="#2E2820"))
HEAT_SCALE = [[0, "#1D1913"], [0.45, "#8A5A2B"], [1, "#F2B33D"]]
VET_LINE = ("Behavioral decision-support only — not a diagnosis of disease or pain. "
            "Health concerns require assessment by a licensed veterinarian.")
VIEW_PHOTO = "Real barn photo (plate)"
VIEW_CAM = "Barn camera (realistic)"
VIEW_TOP = "Analytic top-down"

COLS = {
    "meta": ("k", "v"),
    "videos": ("id", "name", "barn", "camera", "pen", "kind", "license", "consent", "uploaded_at",
               "path", "n_frames", "status", "notes", "scenario", "hour"),
    "windows": ("id", "pen", "ts", "hour", "day_idx", "activity", "rest", "feed", "water", "crowd", "source"),
    "scenarios": ("id", "pen", "kind", "expected", "kinds", "start_tick", "end_tick", "started_at", "ended_at", "note"),
    "alerts": ("id", "pen", "ts", "sim_ts", "kind", "severity", "status", "z", "detail", "metrics",
               "scenario_id", "source", "reviewed_at", "reviewer_note", "resolution"),
    "alert_frames": ("alert_id", "idx", "jpeg"),
    "audit": ("id", "ts", "actor", "action", "detail"),
    "eval_state": ("pen", "js"),
}

# ---------------------------------------------------------------------------------- utilities
def now_iso() -> str: return datetime.now().isoformat(timespec="seconds")
def uid() -> str: return uuid.uuid4().hex[:16]
def clamp(x, a, b): return max(a, min(b, x))
def jdump(o) -> str: return json.dumps(o, default=lambda x: x.item() if hasattr(x, "item") else str(x))
def hour_of(minutes: int) -> int: return (minutes // 60) % 24
def fmt_clock(minutes: int) -> str:
    return f"Day {minutes // 1440 + 1} · {hour_of(minutes):02d}:{minutes % 60:02d}"
def dark(c, f): return tuple(int(max(0, min(255, v * f))) for v in c) + (255,)
def hexrgb(h): return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))

def fig_layout(fig, title=None, height=None, **overrides):
    """Merge-safe layout: never passes the same keyword twice to update_layout."""
    lay = {k: (dict(v) if isinstance(v, dict) else v) for k, v in PLOT.items()}
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(lay.get(k), dict):
            lay[k].update(v)
        else:
            lay[k] = v
    if title is not None: lay["title"] = title
    if height is not None: lay["height"] = height
    fig.update_layout(**lay)
    return fig

def ucw(fn, *a, **k):
    try: return fn(*a, use_container_width=True, **k)
    except TypeError: return fn(*a, **k)
def show_fig(fig): ucw(st.plotly_chart, fig, config={"displayModeBar": False})
def show_df(df, height=None):
    k = dict(hide_index=True)
    if height: k["height"] = height
    ucw(st.dataframe, df, **k)
def chip(text, kind="ok"):
    colors = {"ok": ("#8FD14F", "rgba(143,209,79,.12)"), "warn": ("#F2B33D", "rgba(242,179,61,.12)"),
              "bad": ("#FF5D5D", "rgba(255,93,93,.12)"), "info": ("#4CC3FF", "rgba(76,195,255,.12)"),
              "vio": ("#9D8CFF", "rgba(157,140,255,.12)")}
    c, bg = colors.get(kind, colors["ok"])
    return f'<span class="hs-chip" style="color:{c};border-color:{c};background:{bg}">{text}</span>'
def vet_banner():
    st.markdown(f'<div class="hs-vet">⚕️ <b>Veterinary gate.</b> {VET_LINE}</div>', unsafe_allow_html=True)
def footer_note():
    st.caption("HerdSense · synthetic-first reference build · group-level behavior only · no individual re-identification · " + VET_LINE)

# ---------------------------------------------------------------------------------- storage
class Store:
    def __init__(self):
        self.lock = threading.Lock()
        self.mode = "sqlite"
        self.detail = "local SQLite (data/herdsense.db)"
        url = os.environ.get("LIVESTOCK_DATABASE_URL", "").strip()
        self.conn = None
        if url and psycopg2 is not None:
            try:
                self.conn = psycopg2.connect(url)
                self.conn.autocommit = True
                self.mode = "postgresql"
                self.detail = "PostgreSQL (LIVESTOCK_DATABASE_URL)"
            except Exception as e:
                self.detail = f"SQLite fallback (PostgreSQL unreachable: {type(e).__name__})"
        if self.conn is None:
            os.makedirs(DATA_DIR, exist_ok=True)
            self.conn = sqlite3.connect(os.path.join(DATA_DIR, "herdsense.db"), check_same_thread=False)
            self.conn.row_factory = sqlite3.Row
        self.ph = "%s" if self.mode == "postgresql" else "?"
        self._schema()

    def _sql(self, s: str) -> str: return s.replace("?", self.ph) if self.mode == "postgresql" else s

    def ex(self, sql: str, params: tuple = ()):
        with self.lock:
            cur = self.conn.cursor()
            cur.execute(self._sql(sql), params)
            if self.mode == "sqlite": self.conn.commit()
            cur.close()

    def many(self, sql: str, rows: list):
        if not rows: return
        with self.lock:
            cur = self.conn.cursor()
            cur.executemany(self._sql(sql), rows)
            if self.mode == "sqlite": self.conn.commit()
            cur.close()

    def q(self, sql: str, params: tuple = ()) -> list[dict]:
        with self.lock:
            cur = self.conn.cursor(cursor_factory=RealDictCursor) if self.mode == "postgresql" else self.conn.cursor()
            cur.execute(self._sql(sql), params)
            rows = cur.fetchall()
            cur.close()
            return [dict(r) for r in rows]

    def _schema(self):
        blob = "BYTEA" if self.mode == "postgresql" else "BLOB"
        for s in [
            "CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT)",
            "CREATE TABLE IF NOT EXISTS videos(id TEXT PRIMARY KEY, name TEXT, barn TEXT, camera TEXT, pen TEXT, kind TEXT, license TEXT, consent INTEGER, uploaded_at TEXT, path TEXT, n_frames INTEGER, status TEXT, notes TEXT, scenario TEXT, hour INTEGER)",
            "CREATE TABLE IF NOT EXISTS windows(id TEXT PRIMARY KEY, pen TEXT, ts TEXT, hour INTEGER, day_idx INTEGER, activity REAL, rest REAL, feed REAL, water REAL, crowd REAL, source TEXT)",
            "CREATE TABLE IF NOT EXISTS scenarios(id TEXT PRIMARY KEY, pen TEXT, kind TEXT, expected TEXT, kinds TEXT, start_tick INTEGER, end_tick INTEGER, started_at TEXT, ended_at TEXT, note TEXT)",
            "CREATE TABLE IF NOT EXISTS alerts(id TEXT PRIMARY KEY, pen TEXT, ts TEXT, sim_ts TEXT, kind TEXT, severity TEXT, status TEXT, z REAL, detail TEXT, metrics TEXT, scenario_id TEXT, source TEXT, reviewed_at TEXT, reviewer_note TEXT, resolution TEXT)",
            f"CREATE TABLE IF NOT EXISTS alert_frames(alert_id TEXT, idx INTEGER, jpeg {blob})",
            "CREATE TABLE IF NOT EXISTS audit(id TEXT PRIMARY KEY, ts TEXT, actor TEXT, action TEXT, detail TEXT)",
            "CREATE TABLE IF NOT EXISTS eval_state(pen TEXT PRIMARY KEY, js TEXT)",
        ]:
            self.ex(s)

def ins(store: Store, table: str, values):
    cols = COLS[table]
    if len(values) != len(cols):
        raise ValueError(f"INSERT {table}: expected {len(cols)} values, got {len(values)}")
    ph = ",".join("?" for _ in cols)
    store.ex(f"INSERT INTO {table}({','.join(cols)}) VALUES ({ph})", tuple(values))

def ins_many(store: Store, table: str, rows: list):
    if not rows: return
    cols = COLS[table]
    for r in rows:
        if len(r) != len(cols):
            raise ValueError(f"INSERT {table}: expected {len(cols)} values, got {len(r)}")
    ph = ",".join("?" for _ in cols)
    store.many(f"INSERT INTO {table}({','.join(cols)}) VALUES ({ph})", rows)

def audit(store: Store, action: str, detail: str, actor: str = "reviewer"):
    ins(store, "audit", (uid(), now_iso(), actor, action, detail))

# ---------------------------------------------------------------------------------- fonts / layout
_FONTS: dict = {}
def font(sz: int, mono: bool = False, bold: bool = False) -> Any:
    key = (sz, mono, bold)
    if key in _FONTS: return _FONTS[key]
    names = (["consola.ttf", "DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"] if mono
             else (["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"])
             + ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"])
    f = None
    for n in names:
        try: f = ImageFont.truetype(n, sz); break
        except Exception: continue
    if f is None:
        try: f = ImageFont.load_default(size=sz)
        except TypeError: f = ImageFont.load_default()
    _FONTS[key] = f
    return f

def layout(pen: str) -> dict:
    rest = (0.03, 0.20, 0.30, 0.92) if pen == "A" else (0.03, 0.25, 0.30, 0.85)
    rows = 6 if pen == "A" else 4
    stalls = []
    for r in range(rows):
        for c in range(3):
            x = rest[0] + 0.018 + (c + 0.5) * (rest[2] - rest[0] - 0.036) / 3
            y = rest[1] + 0.02 + (r + 0.5) * (rest[3] - rest[1] - 0.04) / rows
            stalls.append((x * W, y * H))
    return {
        "zones": {"feed": (0.10, 0.03, 0.90, 0.125), "water": (0.875, 0.27, 0.985, 0.72),
                  "rest": rest, "alley": (0.32, 0.14, 0.86, 0.95)},
        "stalls": stalls, "stall_rows": rows,
        "feed_slots": [float(x) for x in np.linspace(0.13, 0.87, 20)],
        "troughs": [(0.905, 0.30, 0.965, 0.44), (0.905, 0.55, 0.965, 0.69)],
        "lamps": [(0.22, 0.16), (0.58, 0.45), (0.84, 0.86), (0.40, 0.90)],
    }

def zone_of(x: float, y: float, lay: dict) -> str:
    nx, ny = x / W, y / H
    for name in ("feed", "water", "rest"):
        r = lay["zones"][name]
        if r[0] <= nx <= r[2] and r[1] <= ny <= r[3]: return name
    return "alley"

def ell_pts(cx, cy, rx, ry, ang, n=18):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    x, y = rx * np.cos(t), ry * np.sin(t)
    ca, sa = math.cos(ang), math.sin(ang)
    return list(zip(cx + x * ca - y * sa, cy + x * sa + y * ca))

def iou(b1, b2) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1]); a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-9)

def center(b): return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])

def rect_uv(r, steps: int = 8):
    pts = []
    for i in range(steps + 1): pts.append((r[0] + (r[2] - r[0]) * i / steps, r[1]))
    for i in range(steps + 1): pts.append((r[2], r[1] + (r[3] - r[1]) * i / steps))
    for i in range(steps + 1): pts.append((r[2] - (r[2] - r[0]) * i / steps, r[3]))
    for i in range(steps + 1): pts.append((r[0], r[3] - (r[3] - r[1]) * i / steps))
    return pts

# ---------------------------------------------------------------------------------- procedural camera projection
CAM_K = 2.6
CAM_FAR = 1.0 / (1.0 + CAM_K)
CAM_TDEN = 1.0 - CAM_FAR
CAM_NEAR, CAM_HORIZON = 0.97, 0.35
Z_PX = 95.0

def proj(u: float, v: float, z: float = 0.0):
    vc = 1.0 - float(v)
    s = 1.0 / (1.0 + CAM_K * vc)
    t = (1.0 - s) / CAM_TDEN
    y = H * (CAM_NEAR - (CAM_NEAR - CAM_HORIZON) * t) - float(z) * Z_PX * s
    x = W * 0.5 + (float(u) - 0.5) * W * 1.30 * s
    return x, y, s

def proj_rect(r, steps: int = 10):
    return [proj(u, v)[:2] for u, v in rect_uv(r, steps)]

def _nf(noise, u, v, freq, off=0.0):
    iu = (((u * freq + off) % 1.0) * 255).astype(np.int32)
    iv = (((v * freq * 1.7 + off) % 1.0) * 255).astype(np.int32)
    return noise[iv, iu]

@st.cache_resource(show_spinner=False)
def get_camera_assets(pen: str) -> dict:
    lay = layout(pen)
    rng = np.random.default_rng(21 if pen == "A" else 22)
    noise = rng.random((256, 256)).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    t = (CAM_NEAR - yy / H) / (CAM_NEAR - CAM_HORIZON)
    s = np.maximum(1.0 - CAM_TDEN * t, 1e-3)
    vc = (1.0 / s - 1.0) / CAM_K
    v = 1.0 - vc
    u = 0.5 + (xx - W * 0.5) / (W * 1.30 * s)

    tex = 0.50 * _nf(noise, u, v, 3.0) + 0.32 * _nf(noise, u, v, 11.0, .37) + 0.18 * _nf(noise, u, v, 47.0, .71)
    lum = 0.70 + 0.34 * tex
    col = np.stack([100 * lum, 94 * lum, 85 * lum], -1).astype(np.float32)
    col[_nf(noise, u, v, 5.0, .13) < 0.30] *= 0.76
    groove = (np.abs(np.sin(u * np.pi * 16)) < 0.035) | (np.abs(np.sin(v * np.pi * 11)) < 0.035)
    col[groove] *= 0.80

    def inrect(r): return (u >= r[0]) & (u <= r[2]) & (v >= r[1]) & (v <= r[3])
    rm = inrect(lay["zones"]["rest"])
    straw = 0.62 + 0.55 * _nf(noise, u, v, 130.0, .9)
    col[rm] = np.stack([162 * straw, 134 * straw, 82 * straw], -1)[rm]
    fm = inrect(lay["zones"]["feed"])
    hay = 0.66 + 0.52 * _nf(noise, u, v, 95.0, .21)
    col[fm] = np.stack([128 * hay, 106 * hay, 64 * hay], -1)[fm]
    wm = inrect(lay["zones"]["water"])
    col[wm] *= np.array([0.68, 0.76, 0.92], np.float32)
    for r in (lay["zones"]["feed"], lay["zones"]["rest"], lay["zones"]["water"]):
        edge = (((np.abs(u - r[0]) < 0.004) | (np.abs(u - r[2]) < 0.004)) & (v >= r[1]) & (v <= r[3])) | \
               (((np.abs(v - r[1]) < 0.004) | (np.abs(v - r[3]) < 0.004)) & (u >= r[0]) & (u <= r[2]))
        col[edge] = 0.55 * col[edge] + 0.45 * np.array([206, 166, 62], np.float32)
    col[(u < 0.0) | (u > 1.0)] *= 0.5

    wall = yy < CAM_HORIZON * H
    wy = np.clip(yy / (CAM_HORIZON * H), 0, 1)
    wcol = np.stack([26 + 30 * wy, 23 + 26 * wy, 20 + 21 * wy], -1)
    wcol[(np.abs(np.sin(xx / W * np.pi * 15)) < 0.07)] *= 1.22
    col[wall] = wcol[wall]

    img = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).convert("RGBA")
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, CAM_HORIZON * H - 7, W, CAM_HORIZON * H + 5], fill=(22, 18, 15, 255))
    d.rectangle([0, 0.052 * H, W, 0.072 * H], fill=(18, 15, 12, 255))
    d.rectangle([0, 0.295 * H, W, 0.309 * H], fill=(20, 17, 13, 255))

    windows = []
    for wx in np.linspace(0.15, 0.85, 5):
        x0, x1 = wx * W - 48, wx * W + 48
        y0, y1 = 0.095 * H, 0.255 * H
        d.rectangle([x0, y0, x1, y1], fill=(255, 234, 190, 255))
        for k in range(6):
            yy2 = y0 + (y1 - y0) * k / 6
            d.line([x0, yy2, x1, yy2], fill=(238, 214, 168, 255), width=2)
        d.rectangle([x0, y0, x1, y1], outline=(38, 32, 25, 255), width=5)
        d.line([(x0 + x1) / 2, y0, (x0 + x1) / 2, y1], fill=(52, 44, 34, 255), width=4)
        windows.append(((x0 + x1) / 2, (y0 + y1) / 2))

    fr = lay["zones"]["feed"]
    d.polygon(proj_rect((fr[0], fr[1], fr[2], fr[3]), 12), fill=(78, 74, 68, 255), outline=(30, 26, 21, 255))
    d.polygon(proj_rect((fr[0] + .012, fr[1] + .018, fr[2] - .012, fr[3] - .012), 12), fill=(150, 122, 70, 255))
    hr = np.random.default_rng(5)
    for _ in range(260):
        hu = hr.uniform(fr[0] + .02, fr[2] - .02); hv = hr.uniform(fr[1] + .02, fr[3] - .02)
        hx, hy, hs = proj(hu, hv)
        ln = hr.uniform(3, 9) * hs; an = hr.uniform(0, math.pi)
        d.line([hx, hy, hx + ln * math.cos(an), hy + ln * math.sin(an) * .4], fill=(196, 162, 88, 220),
               width=max(1, int(2 * hs)))

    for tr in lay["troughs"]:
        d.polygon(proj_rect(tr, 8), fill=(48, 52, 56, 255), outline=(24, 26, 28, 255))
        d.polygon(proj_rect((tr[0] + .008, tr[1] + .012, tr[2] - .008, tr[3] - .012), 8), fill=(52, 108, 138, 255))
        for k in range(4):
            lv = tr[1] + (tr[3] - tr[1]) * (k + .5) / 4
            p1 = proj(tr[0] + .012, lv); p2 = proj(tr[2] - .012, lv)
            d.line([p1[:2], p2[:2]], fill=(150, 214, 244, 130), width=2)

    def post(uu, vv, hgt=1.15):
        b = proj(uu, vv, 0); tp = proj(uu, vv, hgt)
        d.line([b[:2], tp[:2]], fill=(58, 54, 48, 255), width=max(2, int(6 * b[2])))
        d.line([(b[0] - 1, b[1]), (tp[0] - 1, tp[1])], fill=(158, 152, 140, 200), width=max(1, int(2 * b[2])))
        return tp
    rr = lay["zones"]["rest"]
    for c in range(4):
        uu = rr[0] + .018 + c * (rr[2] - rr[0] - .036) / 3
        tops = [post(uu, rr[1] + (rr[3] - rr[1]) * k / 8) for k in range(9)]
        for k in range(1, len(tops)):
            d.line([tops[k - 1][:2], tops[k][:2]], fill=(120, 114, 102, 230), width=2)
    for uu in (0.315, 0.868):
        tops = [post(uu, 0.14 + 0.80 * k / 10, 1.25) for k in range(11)]
        for k in range(1, len(tops)):
            d.line([tops[k - 1][:2], tops[k][:2]], fill=(140, 134, 120, 235), width=3)
            d.line([(tops[k - 1][0], tops[k - 1][1] + 14 * tops[k - 1][2]),
                    (tops[k][0], tops[k][1] + 14 * tops[k][2])], fill=(112, 106, 94, 200), width=2)

    lamps = []
    for lu, lv in lay["lamps"]:
        lp = proj(lu, lv, 3.3)
        d.rectangle([lp[0] - 20 * lp[2], lp[1] - 6 * lp[2], lp[0] + 20 * lp[2], lp[1] + 4 * lp[2]],
                    fill=(34, 30, 25, 255), outline=(96, 88, 72, 255))
        d.ellipse([lp[0] - 12 * lp[2], lp[1] - 3 * lp[2], lp[0] + 12 * lp[2], lp[1] + 7 * lp[2]],
                  fill=(255, 226, 168, 255))
        lamps.append((lp[0], lp[1]))

    glow = np.zeros((H, W, 3), np.float32)
    shafts = np.zeros((H, W, 3), np.float32)
    for lx, ly in lamps:
        glow += np.exp(-(((xx - lx) ** 2 + (yy - ly) ** 2) / (2 * 78.0 ** 2)))[..., None] * \
                np.array([255, 198, 112], np.float32) * 0.30
    for wx, wy2 in windows:
        glow += np.exp(-(((xx - wx) ** 2 + (yy - wy2) ** 2) / (2 * 86.0 ** 2)))[..., None] * \
                np.array([255, 228, 172], np.float32) * 0.20
        spread = 26 + np.maximum(yy - wy2, 0) * 0.34
        beam = np.exp(-(((xx - (wx + (yy - wy2) * 0.22)) ** 2) / (2 * spread ** 2)))
        fade = np.clip((yy - wy2) / 240.0, 0, 1) * np.clip(1.25 - (yy - wy2) / 430.0, 0, 1)
        shafts += (beam * fade)[..., None] * np.array([255, 226, 168], np.float32) * 0.16

    rad = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    vig = np.clip(1.06 - 0.44 * rad ** 2, 0.42, 1.0)
    vig *= np.where((yy.astype(np.int32) % 3) == 0, 0.972, 1.0)
    vig = vig[..., None].astype(np.float32)
    grain = [rng.integers(-8, 9, (H, W, 1)).astype(np.int16) for _ in range(3)]

    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    fills = {"feed": (242, 179, 61, 46), "water": (76, 195, 255, 56), "rest": (143, 209, 79, 40)}
    labels = {"feed": "FEED BUNK", "water": "WATER", "rest": "REST STALLS"}
    for name, fl in fills.items():
        r = lay["zones"][name]
        od.polygon(proj_rect(r, 10), fill=fl, outline=fl[:3] + (190,))
        lp = proj((r[0] + r[2]) / 2, r[1] + 0.02)
        od.text((lp[0] - 34, lp[1] - 8), labels[name], font=font(12, mono=True, bold=True), fill=fl[:3] + (235,))

    return {"bg": img, "overlay": ov, "glow": glow, "shafts": shafts, "vig": vig, "grain": grain, "lay": lay}

@lru_cache(maxsize=64)
def _shadow_sprite(w: int, h: int) -> Image.Image:
    base = Image.new("L", (128, 48), 0)
    ImageDraw.Draw(base).ellipse([5, 5, 123, 43], fill=165)
    base = base.filter(ImageFilter.GaussianBlur(7))
    sh = Image.new("RGBA", (128, 48), (12, 9, 7, 0))
    sh.putalpha(base)
    return sh.resize((max(4, w), max(2, h)), Image.BILINEAR)

@lru_cache(maxsize=1400)
def _cow_sprite(breed: int, patch_seed: int, lying: bool, head_down: bool,
                s_q: float, ang_q: float, flip: int, phase: int, moving: bool, fs_q: float) -> Image.Image:
    s = s_q; body_ang = ang_q; fs = fs_q
    L = 112 * s * fs
    stand_h = 128 * s
    w = int(max(28, L + 100 * s)); h = int(max(28, stand_h + 74 * s))
    ox, oy = w / 2.0, h - 12.0
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    coat, patch = BREEDS[breed]
    ca, sa_ = math.cos(body_ang), math.sin(body_ang)
    dirv = np.array([ca * flip, sa_ * flip])
    perp = np.array([-sa_ * flip, ca * flip])
    ph = phase / 1.3
    if lying:
        cy = oy - 30 * s; rx = L * 0.53; ry = 27 * s
    else:
        cy = oy - 100 * s; rx = L * 0.50; ry = 26 * s
    if not lying:
        for lo, side, p0 in [(0.34, -1, 0), (0.34, 1, math.pi), (-0.34, -1, math.pi), (-0.34, 1, 0)]:
            swing = math.sin(ph + p0) * 8 * s if moving else 0
            hipx = ox + dirv[0] * L * lo + perp[0] * side * 5 * s
            hipy = cy + ry * 0.5
            hoofx = hipx + dirv[0] * swing + perp[0] * side * 2 * s
            hoovy = oy - abs(swing) * 0.22
            d.line([hipx, hipy, hoofx, hoovy], fill=dark(coat, 0.52), width=max(2, int(8 * s)))
            d.ellipse([hoofx - 3.4 * s, hoovy - 2.4 * s, hoofx + 3.4 * s, hoovy + 2.4 * s], fill=(26, 22, 18, 255))
    rear = np.array([ox, cy]) - dirv * rx
    tip = rear - dirv * 16 * s + np.array([0, 24 * s + math.sin(ph * 0.5) * 3 * s])
    d.line([tuple(rear), tuple(tip)], fill=dark(patch, 0.95), width=max(1, int(4 * s)))
    d.ellipse([tip[0] - 4 * s, tip[1] - 3 * s, tip[0] + 4 * s, tip[1] + 5 * s], fill=dark(patch, 0.75))

    body = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(body).polygon(ell_pts(ox, cy, rx, ry, body_ang, 28), fill=coat + (255,))
    pl = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    pd_ = ImageDraw.Draw(pl)
    prng = np.random.default_rng(patch_seed)
    for _ in range(4):
        dx = prng.uniform(-rx * .62, rx * .62); dy = prng.uniform(-ry * .5, ry * .5)
        pr = prng.uniform(.16, .30) * rx; pr2 = prng.uniform(.38, .62) * ry
        cxp = ox + ca * dx - sa_ * dy; cyp = cy + sa_ * dx + ca * dy
        pd_.polygon(ell_pts(cxp, cyp, pr, pr2, body_ang, 16), fill=patch + (255,))
    pl.putalpha(ImageChops.multiply(pl.getchannel("A"), body.getchannel("A")))
    body.alpha_composite(pl)
    img.alpha_composite(body)

    neck = np.array([ox, cy]) + dirv * (rx * 0.86)
    hc = np.array([ox, cy]) + dirv * (rx + 17 * s) + np.array([0, (12 * s if not lying else -8 * s)])
    if head_down: hc = hc + np.array([0, 30 * s])
    d.line([tuple(neck), tuple(hc)], fill=coat + (255,), width=max(3, int(23 * s)))
    d.polygon(ell_pts(hc[0], hc[1], 21 * s, 13 * s, body_ang, 18), fill=coat + (255,))
    mz = hc + dirv * 16 * s
    d.polygon(ell_pts(mz[0], mz[1], 9 * s, 7 * s, body_ang, 14), fill=dark(coat, 0.5))
    for side in (-1, 1):
        ec = hc - dirv * 7 * s + perp * side * 14 * s
        d.polygon(ell_pts(ec[0], ec[1], 8 * s, 4 * s, body_ang + side * .5, 10), fill=dark(coat, 0.68))
    eye = hc + dirv * 4 * s + perp * 6 * s
    d.ellipse([eye[0] - 1.8 * s, eye[1] - 1.8 * s, eye[0] + 1.8 * s, eye[1] + 1.8 * s], fill=(16, 12, 10, 255))
    d.ellipse([eye[0] - .6 * s, eye[1] - 1.2 * s, eye[0] + .2 * s, eye[1] - .4 * s], fill=(230, 226, 214, 200))

    arr = np.asarray(img).astype(np.float32)
    yv = np.arange(h, dtype=np.float32)[:, None]
    grad = 0.52 + 0.66 * np.clip((oy - yv) / (stand_h if not lying else 62 * s), 0, 1)
    arr[..., :3] *= grad[..., None]
    rim = np.clip(arr[..., 3] - np.roll(arr[..., 3], 3, axis=0), 0, 255) / 255.0
    arr[..., :3] += rim[..., None] * np.array([76, 62, 36], np.float32)
    arr[..., :3] += np.random.default_rng(patch_seed + 7).normal(0, 4.2, (h, w, 1)).astype(np.float32)
    arr[..., :3] = np.clip(arr[..., :3], 0, 255)
    return Image.fromarray(arr.astype(np.uint8))

# ---------------------------------------------------------------------------------- top-down assets
@st.cache_resource(show_spinner=False)
def get_assets(pen: str) -> dict:
    lay = layout(pen)
    rng = np.random.default_rng(11 if pen == "A" else 12)
    img = Image.new("RGBA", (W, H), (58, 49, 38, 255))
    d = ImageDraw.Draw(img, "RGBA")
    a = lay["zones"]["alley"]
    d.rectangle([a[0]*W, a[1]*H, a[2]*W, a[3]*H], fill=(74, 66, 56, 255))
    for gx in np.linspace(a[0], a[2], 6): d.line([gx*W, a[1]*H, gx*W, a[3]*H], fill=(60, 53, 44, 255), width=2)
    for gy in np.linspace(a[1], a[3], 5): d.line([a[0]*W, gy*H, a[2]*W, gy*H], fill=(60, 53, 44, 255), width=2)
    r = lay["zones"]["rest"]
    d.rectangle([r[0]*W, r[1]*H, r[2]*W, r[3]*H], fill=(107, 88, 54, 255))
    for _ in range(420):
        x = rng.uniform(r[0], r[2]) * W; y = rng.uniform(r[1], r[3]) * H
        an = rng.uniform(0, math.pi); ln = rng.uniform(3, 9)
        d.line([x, y, x + ln*math.cos(an), y + ln*math.sin(an)], fill=(140, 116, 70, 120), width=1)
    rows = lay["stall_rows"]
    for rr2 in range(rows):
        for cc in range(3):
            x0 = (r[0]+0.018)*W + cc*(r[2]-r[0]-0.036)*W/3
            y0 = (r[1]+0.02)*H + rr2*(r[3]-r[1]-0.04)*H/rows
            x1 = x0 + (r[2]-r[0]-0.036)*W/3 - 4
            y1 = y0 + (r[3]-r[1]-0.04)*H/rows - 4
            d.rectangle([x0, y0, x1, y1], fill=(118, 97, 60, 255), outline=(44, 36, 24, 255), width=2)
    f = lay["zones"]["feed"]
    d.rectangle([f[0]*W, f[1]*H, f[2]*W, f[3]*H], fill=(74, 66, 56, 255), outline=(36, 29, 18, 255), width=3)
    for x in np.linspace(f[0]+0.01, f[2]-0.01, 90):
        y = rng.uniform(f[1]+0.015, f[3]-0.015) * H
        d.line([x*W, y, x*W + rng.uniform(4, 10), y + rng.uniform(-2, 2)], fill=(201, 143, 59, 230), width=3)
    for tr in lay["troughs"]:
        d.rounded_rectangle([tr[0]*W, tr[1]*H, tr[2]*W, tr[3]*H], 8, fill=(46, 110, 142, 255), outline=(28, 66, 86, 255), width=3)
        for k in range(3):
            yy2 = (tr[1] + (k+1)*(tr[3]-tr[1])/4) * H
            d.arc([(tr[0]+0.008)*W, yy2-6, (tr[2]-0.008)*W, yy2+6], 200, 340, fill=(127, 212, 255, 160), width=2)
    d.rectangle([6, 6, W-6, H-6], outline=(36, 29, 18, 255), width=5)
    d.rectangle([12, 12, W-12, H-12], outline=(90, 76, 52, 160), width=1)
    d.text((0.34*W, 0.965*H), f"BARN 2 · PEN {pen} · TOP-DOWN", font=font(13, mono=True), fill=(201, 185, 143, 90))
    for lx, ly in lay["lamps"]:
        d.ellipse([lx*W-5, ly*H-5, lx*W+5, ly*H+5], fill=(30, 25, 17, 255), outline=(120, 100, 60, 255))
    arr = np.asarray(img.convert("RGB")).astype(np.int16) + rng.integers(-4, 5, (H, W, 3), dtype=np.int16)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
    fills = {"feed": (242, 179, 61, 34), "water": (76, 195, 255, 44), "rest": (143, 209, 79, 26)}
    labels = {"feed": "FEED BUNK", "water": "WATER", "rest": "REST STALLS"}
    for name, fl in fills.items():
        z = lay["zones"][name]
        od.rectangle([z[0]*W, z[1]*H, z[2]*W, z[3]*H], fill=fl, outline=fl[:3] + (150,), width=2)
        od.text((z[0]*W+8, z[1]*H+6), labels[name], font=font(12, mono=True, bold=True), fill=fl[:3] + (220,))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    glow = np.zeros((H, W, 3), np.float32)
    for lx, ly in lay["lamps"]:
        glow += np.exp(-(((xx-lx*W)**2 + (yy-ly*H)**2) / (2*95.0**2)))[..., None] * \
                np.array([255, 190, 90], np.float32) * 0.22
    rad = np.sqrt(((xx-W/2)/(W/2))**2 + ((yy-H/2)/(H/2))**2)
    vig = np.clip(1.0 - 0.32*rad**2, 0.62, 1.0)[..., None].astype(np.float32)
    return {"bg": img, "overlay": ov, "glow": glow, "vig": vig, "lay": lay}

# ---------------------------------------------------------------------------------- operator photo plate
PHOTO_NAMES = ("barn_camera.jpg", "barn_camera.jpeg", "barn_camera.png", "barn_camera.webp")

def find_photo_path() -> Optional[str]:
    cands = []
    env = os.environ.get("HERDSENSE_BARN_PHOTO", "").strip()
    if env: cands.append(env)
    cands += [os.path.join(DATA_DIR, n) for n in PHOTO_NAMES] + [os.path.join(".", n) for n in PHOTO_NAMES]
    for c in cands:
        if c and os.path.exists(c): return c
    return None

@st.cache_resource(show_spinner=False)
def get_photo_assets() -> Optional[dict]:
    """Loads the operator-provided barn photograph as a static camera plate (cover-cropped to W×H)."""
    path = find_photo_path()
    if not path: return None
    try:
        img = Image.open(path).convert("RGBA")
    except Exception:
        return None
    sw, sh = img.size
    if sw < 8 or sh < 8: return None
    scale = max(W / sw, H / sh)
    img = img.resize((int(sw * scale + .5), int(sh * scale + .5)), Image.LANCZOS)
    nw, nh = img.size
    x0, y0 = (nw - W) // 2, (nh - H) // 2
    img = img.crop((x0, y0, x0 + W, y0 + H))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rad = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    vig = np.clip(1.03 - 0.22 * rad ** 2, 0.62, 1.0)[..., None].astype(np.float32)
    rng = np.random.default_rng(31)
    grain = [rng.integers(-6, 7, (H, W, 1)).astype(np.int16) for _ in range(3)]
    # Bilinear anchors mapping world (u,v) onto the photograph's aisle perspective.
    return {"bg": img, "vig": vig, "grain": grain, "path": path,
            "A00": (0.30, 0.26), "A10": (0.96, 0.20), "A01": (0.00, 0.98), "A11": (0.99, 0.82)}

def photo_proj(A: dict, u: float, v: float, z: float = 0.0):
    u = clamp(float(u), -0.05, 1.05); v = clamp(float(v), -0.05, 1.05)
    nx = (A["A00"][0] * (1 - u) * (1 - v) + A["A10"][0] * u * (1 - v) +
          A["A01"][0] * (1 - u) * v + A["A11"][0] * u * v)
    ny = (A["A00"][1] * (1 - u) * (1 - v) + A["A10"][1] * u * (1 - v) +
          A["A01"][1] * (1 - u) * v + A["A11"][1] * u * v)
    vv = clamp(v, 0, 1)
    s = 0.25 + 0.75 * vv
    return nx * W, ny * H - float(z) * (0.16 + 0.42 * vv) * H / 1.45, s

def photo_box(A: dict, tbox, lying: bool):
    c = center(tbox); u, v = c[0] / W, c[1] / H
    x, y, _ = photo_proj(A, u, v, 0)
    vv = clamp(v, 0, 1)
    bw = (0.10 + 0.26 * vv) * W * (1.25 if lying else 1.0)
    bh = (0.16 + 0.42 * vv) * H * (0.55 if lying else 1.0)
    return x - bw / 2, y - bh, x + bw / 2, y

# ---------------------------------------------------------------------------------- simulator
def fresh_sums() -> dict:
    return {"sp": 0.0, "mx": 0.0, "path": 0.0, "n": 0, "lie": 0,
            "z": {"feed": 0, "water": 0, "rest": 0, "alley": 0},
            "st": {"REST": 0, "WALK": 0, "FEED": 0, "DRINK": 0}}

@dataclass
class Animal:
    uid: int
    x: float; y: float; ang: float
    state: str = "REST"; plan: Optional[str] = None
    target: Optional[tuple] = None
    timer: int = 40
    speed_base: float = 1.0
    gait: float = 0.0
    lying: bool = True
    stall: tuple = (100.0, 300.0)
    feed_slot: float = 0.3
    breed: int = 0
    patch_seed: int = 0
    cur_speed: float = 0.0
    pred: int = 0; conf: float = 0.0
    sums: dict = field(default_factory=fresh_sums)

class HerdSim:
    def __init__(self, pen: str, n: int, seed: int, store: Optional[Store] = None):
        self.pen, self.seed, self.store = pen, seed, store
        self.rng = np.random.default_rng(seed + (0 if pen == "A" else 1000))
        self.lay = layout(pen)
        self.animals: list[Animal] = []
        for i in range(n): self.add_animal(i)
        self.minutes = 5 * 60 + 40
        self.tick = 0
        self.scenario: Optional[dict] = None
        self.cooldown: dict = {}
        self.persist: dict = {k: 0 for k in KINDS}
        self.water_max = 0
        self.event = "Herd initialized · group baseline day"
        self._last_delivery = None

    def add_animal(self, i: int):
        st_pt = self.lay["stalls"][i % len(self.lay["stalls"])]
        self.animals.append(Animal(
            uid=i, x=st_pt[0] + self.rng.uniform(-6, 6), y=st_pt[1] + self.rng.uniform(-6, 6),
            ang=self.rng.uniform(0, 2 * math.pi), timer=int(self.rng.integers(20, 90)),
            speed_base=float(self.rng.uniform(0.9, 1.25)), gait=float(self.rng.uniform(0, 6)),
            stall=st_pt, feed_slot=self.lay["feed_slots"][i % 20],
            breed=int(self.rng.choice([0, 0, 0, 1, 2])), patch_seed=int(self.rng.integers(0, 99999))))

    def set_n(self, n: int):
        while len(self.animals) < n: self.add_animal(len(self.animals))
        while len(self.animals) > n: self.animals.pop()

    def inject(self, kind: str, set_clock: bool = True) -> Optional[str]:
        spec = SCENARIOS[kind]
        if set_clock and spec["hour"] is not None:
            day = self.minutes // 1440
            self.minutes = day * 1440 + spec["hour"] * 60 + (5 if kind == "delivery" else 0)
        sid = None
        if self.store is not None:
            sid = uid()
            ins(self.store, "scenarios",
                (sid, self.pen, kind, spec["expected"], jdump(spec["kinds"]), self.tick,
                 self.tick + spec["dur"], now_iso(), None, spec["note"]))
        self.scenario = {"kind": kind, "id": sid, "until": self.tick + spec["dur"], "started": self.tick}
        self.event = f"Scenario injected: {spec['label']} ({spec['dur']*2} sim-min)"
        return sid

    def end_scenario(self):
        if self.scenario and self.store is not None and self.scenario["id"]:
            self.store.ex("UPDATE scenarios SET ended_at=? WHERE id=?", (now_iso(), self.scenario["id"]))
        self.scenario = None
        self.event = "Scenario ended · returning to baseline behavior"

    def mods(self, h: int) -> dict:
        m = dict(speed=1.0, rest_dur=1.0, feed_w=1.0, water_w=1.0, walk_w=1.0, feed_dur=1.0)
        if not self.scenario: return m
        k = self.scenario["kind"]; phase = self.tick - self.scenario["started"]
        night = h >= 21 or h < 5
        if k == "heat":
            m.update(speed=0.55, water_w=5.0, feed_w=0.5)
            if night: m["rest_dur"] = 0.6
        elif k == "reduce": m.update(speed=0.42, rest_dur=1.9, feed_w=0.4, walk_w=0.5)
        elif k == "disturb":
            if phase < 30: m.update(speed=2.8, walk_w=4.0)
            else: m.update(speed=0.8)
        elif k == "night":
            if night: m.update(rest_dur=0.3, walk_w=3.0)
        elif k == "delivery": m.update(feed_w=7.0, speed=1.25, feed_dur=1.4)
        return m

    def weights(self, h: int, m: dict) -> dict:
        night = h >= 21 or h < 5
        w = dict(REST=0.80 if night else 0.34, FEED=0.05 if night else 0.22,
                 DRINK=0.03 if night else 0.08, WALK=0.12 if night else 0.36)
        if (6 <= h <= 8) or (16 <= h <= 18): w["FEED"] *= 2.5
        w["FEED"] *= m["feed_w"]; w["DRINK"] *= m["water_w"]; w["WALK"] *= m["walk_w"]
        s = sum(w.values())
        return {k: v / s for k, v in w.items()}

    def _point_for(self, state: str, a: Animal) -> tuple:
        if state == "REST": return a.stall
        if state == "FEED": return (a.feed_slot * W, (0.125 + 0.03) * H)
        if state == "DRINK":
            t = self.lay["troughs"][a.uid % 2]
            return (0.885 * W, (t[1] + t[3]) / 2 * H)
        return (float(self.rng.uniform(0.34, 0.84) * W), float(self.rng.uniform(0.18, 0.93) * H))

    def _choose(self, a: Animal, w: dict, m: dict):
        s = str(self.rng.choice(list(w.keys()), p=list(w.values())))
        pt = self._point_for(s, a)
        if math.hypot(pt[0] - a.x, pt[1] - a.y) > 8:
            a.plan, a.state, a.target, a.timer, a.lying = s, "WALK", pt, 400, False
        else:
            self._enter(a, s, m)

    def _enter(self, a: Animal, s: str, m: dict):
        a.state, a.plan, a.target = s, None, None
        if s == "REST":
            a.timer = int(self.rng.integers(40, 140) * m["rest_dur"]); a.lying = True
            a.x, a.y = a.stall[0] + self.rng.uniform(-4, 4), a.stall[1] + self.rng.uniform(-4, 4)
        elif s == "FEED":
            a.timer = int(self.rng.integers(25, 70) * m["feed_dur"]); a.lying = False; a.ang = -math.pi / 2
        elif s == "DRINK":
            a.timer = int(self.rng.integers(8, 20)); a.lying = False; a.ang = 0.0
        else:
            a.timer = 400; a.lying = False; a.target = self._point_for("WALK", a)

    def step(self, opts: dict):
        self.tick += 1
        self.minutes += 2
        h = hour_of(self.minutes)
        if self.scenario and self.tick >= self.scenario["until"]: self.end_scenario()
        day = self.minutes // 1440
        if (h in (6, 16)) and (self.minutes % 60 < 2) and not self.scenario and self._last_delivery != (day, h):
            self._last_delivery = (day, h)
            self.inject("delivery", set_clock=False)
        m = self.mods(h); w = self.weights(h, m)
        water_now = 0
        for a in self.animals:
            px, py = a.x, a.y
            if self.scenario and self.scenario["kind"] == "isolate" and a.uid == 0:
                a.state, a.lying = "REST", True
                a.x, a.y = self.lay["stalls"][-1]
                a.timer = max(1, self.scenario["until"] - self.tick)
            a.timer -= 1
            if a.state == "WALK" and a.target is not None:
                dx, dy = a.target[0] - a.x, a.target[1] - a.y
                dist = math.hypot(dx, dy); v = 1.5 * a.speed_base * m["speed"]
                if dist <= v + 1:
                    a.x, a.y = a.target
                    self._enter(a, a.plan or "WALK", m)
                else:
                    a.ang = math.atan2(dy, dx)
                    a.x += dx / dist * v; a.y += dy / dist * v
                    a.gait += v * 0.35
                if a.timer <= 0: self._choose(a, w, m)
            elif a.state == "REST":
                a.x += math.sin(self.tick * 0.1 + a.uid) * 0.05
                if a.timer <= 0: self._choose(a, w, m)
            elif a.state in ("FEED", "DRINK"):
                a.ang += math.sin(self.tick * 0.2 + a.uid) * 0.01
                a.x += math.sin(self.tick * 0.15 + a.uid) * 0.1
                if a.timer <= 0: self._choose(a, w, m)
            else:
                self._choose(a, w, m)
            a.x = clamp(a.x, 0.02 * W, 0.98 * W); a.y = clamp(a.y, 0.05 * H, 0.96 * H)
            a.cur_speed = math.hypot(a.x - px, a.y - py)
            z = zone_of(a.x, a.y, self.lay)
            if z == "water": water_now += 1
            s = a.sums
            s["sp"] += a.cur_speed; s["mx"] = max(s["mx"], a.cur_speed); s["path"] += a.cur_speed
            s["n"] += 1; s["lie"] += int(a.lying); s["z"][z] += 1; s["st"][a.state] += 1
        self.water_max = max(self.water_max, water_now)
        dets, truths = [], []
        for a in self.animals:
            tb = (a.x - 26, a.y - 17, a.x + 26, a.y + 17)
            truths.append({"uid": a.uid, "box": tb, "state": a.state})
            if self.rng.random() < opts.get("miss", 0.06): continue
            j = opts.get("noise", 3.0)
            dets.append((tb[0] + self.rng.normal(0, j), tb[1] + self.rng.normal(0, j),
                         tb[2] + self.rng.normal(0, j), tb[3] + self.rng.normal(0, j)))
        if self.rng.random() < opts.get("fp", 0.02):
            fx, fy = self.rng.uniform(0.34, 0.84) * W, self.rng.uniform(0.2, 0.9) * H
            dets.append((fx - 22, fy - 14, fx + 22, fy + 14))
        return dets, truths

# ---------------------------------------------------------------------------------- tracker
class Track:
    def __init__(self, tid: int, box):
        self.id = tid
        self.box = np.array(box, float)
        self.vel = np.zeros(2)
        self.hits, self.miss = 1, 0
        self.confirmed = False
        self.traj: deque = deque(maxlen=140)
        self.traj.append(center(self.box))
        self.color = TRACK_COLORS[tid % len(TRACK_COLORS)]
        self.prev_truth: Optional[int] = None

class Tracker:
    def __init__(self, scale: float = 1.0):
        self.tracks: list[Track] = []
        self.next_id = 1
        self.dist_thr = 55 * scale
        self.max_age = 10

    def update(self, dets: list) -> list[Track]:
        for t in self.tracks:
            t.box[:2] += t.vel; t.box[2:] += t.vel
        pairs = []
        for i, t in enumerate(self.tracks):
            for j, dbox in enumerate(dets):
                v = iou(t.box, dbox)
                if v > 0.12: pairs.append((v, i, j))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for v, i, j in pairs:
            if i in used_t or j in used_d: continue
            self._match(self.tracks[i], dets[j]); used_t.add(i); used_d.add(j)
        for i, t in enumerate(self.tracks):
            if i in used_t: continue
            best, bj = 1e9, None
            for j, dbox in enumerate(dets):
                if j in used_d: continue
                dd = float(np.linalg.norm(center(t.box) - center(dbox)))
                if dd < self.dist_thr and dd < best: best, bj = dd, j
            if bj is not None:
                self._match(t, dets[bj]); used_t.add(i); used_d.add(bj)
        for i, t in enumerate(self.tracks):
            if i not in used_t: t.miss += 1
        self.tracks = [t for t in self.tracks if t.miss <= self.max_age]
        for j, dbox in enumerate(dets):
            if j not in used_d:
                self.tracks.append(Track(self.next_id, dbox)); self.next_id += 1
        return self.tracks

    def _match(self, t: Track, dbox):
        old = center(t.box); nb = np.array(dbox, float)
        t.box = 0.7 * nb + 0.3 * t.box
        new = center(t.box)
        t.vel = 0.55 * t.vel + 0.45 * (new - old)
        t.hits += 1; t.miss = 0
        t.confirmed = t.hits >= 2
        t.traj.append(new)

# ---------------------------------------------------------------------------------- classifier
def make_dataset(rng, n_per=1050):
    X, y = [], []
    def dwell(rest, feed, water, alley):
        v = np.clip(np.array([rest, feed, water, alley]) + rng.normal(0, 0.03, 4), 0.001, None)
        return v / v.sum()
    for cls in range(4):
        for _ in range(n_per):
            if cls == 0:
                ms, mx, pa = abs(rng.normal(.05, .03)), abs(rng.normal(.12, .05)), abs(rng.normal(.04, .02))
                dw = dwell(rng.normal(.88, .07), .02, .01, .06); ly = clamp(rng.normal(.85, .1), 0, 1)
            elif cls == 1:
                ms, mx, pa = abs(rng.normal(.72, .18)), abs(rng.normal(1.0, .2)), abs(rng.normal(.7, .15))
                dw = dwell(.12, .12, .08, rng.normal(.68, .12)); ly = clamp(rng.normal(.02, .03), 0, 1)
            elif cls == 2:
                ms, mx, pa = abs(rng.normal(.10, .05)), abs(rng.normal(.25, .08)), abs(rng.normal(.08, .04))
                dw = dwell(.05, rng.normal(.82, .08), .03, .10); ly = 0.0
            else:
                ms, mx, pa = abs(rng.normal(.09, .04)), abs(rng.normal(.2, .07)), abs(rng.normal(.07, .03))
                dw = dwell(.05, .02, rng.normal(.78, .1), .15); ly = 0.0
            X.append([ms, mx, pa, dw[0], dw[1], dw[2], dw[3], ly]); y.append(cls)
    X = np.clip(np.array(X, np.float32) + rng.normal(0, .02, (len(X), 8)).astype(np.float32), 0, None)
    return X, np.array(y, np.int64)

def macro_f1(conf: np.ndarray) -> float:
    f1s = []
    for c in range(conf.shape[0]):
        tp = conf[c, c]; fp = conf[:, c].sum() - tp; fn = conf[c, :].sum() - tp
        p = tp / (tp + fp + 1e-9); r = tp / (tp + fn + 1e-9)
        f1s.append(2 * p * r / (p + r + 1e-9))
    return float(np.mean(f1s))

def ece_score(probs: np.ndarray, y: np.ndarray) -> float:
    conf = probs.max(1); pred = probs.argmax(1); acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, 11); e = 0.0
    for i in range(10):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() > 0: e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)

@st.cache_resource(show_spinner=False)
def build_classifier() -> dict:
    rng = np.random.default_rng(7)
    X, y = make_dataset(rng)
    idx = rng.permutation(len(X)); tr, te = idx[:int(.75 * len(idx))], idx[int(.75 * len(idx)):]
    if torch is not None:
        torch.manual_seed(7); torch.set_num_threads(2)
        model = nn.Sequential(nn.Linear(8, 48), nn.ReLU(), nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 4))
        opt = torch.optim.Adam(model.parameters(), lr=3e-3); lossf = nn.CrossEntropyLoss()
        Xt = torch.from_numpy(X[tr]); yt = torch.from_numpy(y[tr])
        for _ in range(70):
            perm = torch.randperm(len(Xt))
            for b in range(0, len(Xt), 256):
                sel = perm[b:b + 256]
                opt.zero_grad(); loss = lossf(model(Xt[sel]), yt[sel]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            probs = torch.softmax(model(torch.from_numpy(X[te])), 1).numpy()
        def predict(Xn):
            with torch.no_grad():
                p = torch.softmax(model(torch.from_numpy(np.asarray(Xn, np.float32))), 1).numpy()
            return p.argmax(1), p
        backend = "PyTorch MLP · CPU"
    else:
        def rules(Xn):
            Xn = np.asarray(Xn, np.float32)
            lab = np.full(len(Xn), 1, int)
            lab[(Xn[:, 7] > .5) | (Xn[:, 3] > .55)] = 0
            lab[(lab == 1) & (Xn[:, 4] > .45)] = 2
            lab[(lab == 1) & (Xn[:, 5] > .45)] = 3
            p = np.full((len(Xn), 4), .05); p[np.arange(len(Xn)), lab] = .85
            return lab, p
        probs = rules(X[te])[1]; predict = rules
        backend = "Rule fallback (install torch for MLP)"
    pred = probs.argmax(1)
    conf = np.zeros((4, 4), int)
    for t, p in zip(y[te], pred): conf[t, p] += 1
    info = {"acc": float((pred == y[te]).mean()), "f1": macro_f1(conf), "ece": ece_score(probs, y[te]),
            "n_train": int(len(tr)), "n_test": int(len(te)), "backend": backend,
            "per_class_f1": [float(2 * conf[c, c] / (conf[c, :].sum() + conf[:, c].sum() + 1e-9)) for c in range(4)]}
    return {"predict": predict, "info": info, "backend": backend}

def features_from_sums(s: dict) -> list:
    n = max(1, s["n"])
    return [s["sp"] / n / 2.0, s["mx"] / 4.0, s["path"] / (n * 2.0),
            s["z"]["rest"] / n, s["z"]["feed"] / n, s["z"]["water"] / n, s["z"]["alley"] / n, s["lie"] / n]

# ---------------------------------------------------------------------------------- renderers
def _night_factor(sim, opts) -> float:
    h = hour_of(sim.minutes); light = opts.get("light", "Auto")
    if light == "Night": return 1.0
    if light == "Day": return 0.0
    return 1.0 if (h >= 21 or h < 5) else (0.5 if h in (5, 20) else 0.0)

def _draw_pose_world(d, sim, a, projector):
    dirv = np.array([math.cos(a.ang), math.sin(a.ang)])
    perp = np.array([-math.sin(a.ang), math.cos(a.ang)])
    u0, v0 = a.x / W, a.y / H
    def P(du2, dv2, z):
        p = np.array([u0, v0]) + dirv * du2 + perp * dv2
        return projector(p[0], p[1], z)[:2]
    back_z = 0.62 if a.lying else 1.32
    head_z = 0.30 if a.state == "FEED" else (0.72 if a.lying else 1.05)
    kp = [P(0.052, 0, head_z), P(0.040, 0, head_z + 0.12), P(0.022, 0, back_z),
          P(0.0, 0, back_z), P(-0.026, 0, back_z - 0.06)]
    hoof = [P(0.022, -0.014, 0), P(0.022, 0.014, 0), P(-0.022, -0.014, 0), P(-0.022, 0.014, 0)]
    for i in range(1, len(kp)):
        d.line([kp[i - 1], kp[i]], fill=(163, 230, 53, 225), width=2)
    for hk, anch in zip(hoof, [kp[2], kp[2], kp[4], kp[4]]):
        d.line([anch, hk], fill=(163, 230, 53, 165), width=1)
    for p in kp + hoof:
        d.ellipse([p[0] - 2.4, p[1] - 2.4, p[0] + 2.4, p[1] + 2.4], fill=(163, 230, 53, 255))

def render_photo(sim: HerdSim, tracker: Tracker, opts: dict, fps: float, lat: float,
                 small: bool, hud: bool = True) -> Image.Image:
    """Operator photograph as static plate + live synthetic analytics overlays."""
    A = get_photo_assets()
    if A is None:
        return render_camera(sim, tracker, opts, fps, lat, small, hud)
    img = A["bg"].copy()
    d = ImageDraw.Draw(img, "RGBA")
    nf = _night_factor(sim, opts)
    lay = sim.lay

    if opts.get("zones", False):
        fills = {"feed": (242, 179, 61, 42), "water": (76, 195, 255, 52), "rest": (143, 209, 79, 38)}
        labels = {"feed": "FEED BUNK", "water": "WATER", "rest": "REST STALLS"}
        for name, fl in fills.items():
            poly = [photo_proj(A, pu, pv)[:2] for pu, pv in rect_uv(lay["zones"][name], 8)]
            d.polygon(poly, fill=fl, outline=fl[:3] + (190,))
            lp = photo_proj(A, (lay["zones"][name][0] + lay["zones"][name][2]) / 2, lay["zones"][name][1] + 0.02)
            d.text((lp[0] - 34, lp[1] - 10), labels[name], font=font(12, mono=True, bold=True), fill=fl[:3] + (235,))

    if opts.get("trails", True):
        tl = int(opts.get("traj_len", 60))
        for t in tracker.tracks:
            if not t.confirmed: continue
            pts = [photo_proj(A, p[0] / W, p[1] / H, 0.02)[:2] for p in list(t.traj)[-tl:]]
            base = hexrgb(t.color)
            for i in range(1, len(pts)):
                d.line([pts[i - 1], pts[i]], fill=base + (int(24 + 150 * i / len(pts)),), width=2)

    for a in sorted(sim.animals, key=lambda z: z.y):
        gx, gy, gs = photo_proj(A, a.x / W, a.y / H, 0)
        sw2 = int(60 * gs); sh2 = int(16 * gs)
        d.ellipse([gx - sw2 / 2, gy - sh2 / 2, gx + sw2 / 2, gy + sh2 / 2], fill=(10, 8, 6, 70))
        if opts.get("pose", True):
            _draw_pose_world(d, sim, a, lambda u, v, z: photo_proj(A, u, v, z))

    if opts.get("boxes", True):
        for t in tracker.tracks:
            c = center(t.box)
            a = min(sim.animals, key=lambda z: (z.x - c[0]) ** 2 + (z.y - c[1]) ** 2)
            x1, y1, x2, y2 = photo_box(A, t.box, a.lying)
            col = hexrgb(t.color) + (255,)
            if t.confirmed:
                d.rectangle([x1, y1, x2, y2], outline=col, width=2)
                d.rectangle([x1, y1 - 17, x1 + 46, y1 - 1], fill=(10, 9, 7, 215))
                d.text((x1 + 5, y1 - 16), f"T{t.id:02d}", font=font(12, mono=True, bold=True), fill=col)
                if opts.get("classes", True):
                    cc = hexrgb(CLASS_COLORS[a.pred]) + (255,)
                    d.ellipse([x2 - 11, y1 + 3, x2 - 3, y1 + 11], fill=cc, outline=(12, 10, 8, 255))
            else:
                for cx, cy, sx2, sy2 in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
                    d.line([cx, cy, cx + 9 * sx2, cy], fill=(255, 93, 93, 210), width=2)
                    d.line([cx, cy, cx, cy + 9 * sy2], fill=(255, 93, 93, 210), width=2)

    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    arr *= A["vig"]
    arr *= float(opts.get("exposure", 1.0))
    if nf > 0: arr *= (1 - nf * np.array([0.55, 0.48, 0.22], np.float32))
    if opts.get("ir", False):
        g = arr.mean(2, keepdims=True)
        arr = g * np.array([0.30, 1.0, 0.45], np.float32)
    arr += A["grain"][sim.tick % 3] * (float(opts.get("grain", 6)) / 6.0) * (1.0 + 0.8 * nf)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")

    if hud:
        d = ImageDraw.Draw(img, "RGBA")
        d.rectangle([0, 0, W, 30], fill=(8, 8, 8, 170))
        d.rectangle([0, H - 26, W, H], fill=(8, 8, 8, 175))
        if sim.tick % 20 < 12:
            d.ellipse([12, 10, 22, 20], fill=(255, 60, 60, 255))
        d.text((30, 7), f"REC · PHOTO PLATE · {PENS[sim.pen]['barn']} · PEN {sim.pen}",
               font=font(13, mono=True, bold=True), fill=(238, 238, 232, 255))
        stamp = datetime.now().strftime("%Y-%m-%d") + "  " + fmt_clock(sim.minutes) + ("  NIGHT" if nf > .4 else "  DAY")
        cw = d.textlength(stamp, font=font(14, mono=True, bold=True))
        d.text(((W - cw) / 2, 7), stamp, font=font(14, mono=True, bold=True), fill=(255, 214, 130, 255))
        cc = [0, 0, 0, 0]
        for a in sim.animals: cc[a.pred] += 1
        right = f"{len(sim.animals)} head  R{cc[0]} W{cc[1]} F{cc[2]} D{cc[3]}"
        rw = d.textlength(right, font=font(13, mono=True))
        d.text((W - rw - 12, 7), right, font=font(13, mono=True), fill=(206, 214, 200, 255))
        d.text((12, H - 21), sim.event[:92], font=font(12, mono=True), fill=(200, 206, 194, 255))
        perf = f"1024x576 · {fps:.0f} fps · {lat:.0f} ms"
        pw = d.textlength(perf, font=font(12, mono=True))
        d.text((W - pw - 12, H - 21), perf, font=font(12, mono=True), fill=(150, 226, 130, 255))
        d.text((W - 330, 34), "PLATE: OPERATOR PHOTO (FROZEN REF BOXES) · LIVE OVERLAYS SYNTHETIC · NOT DIAGNOSTIC",
               font=font(10, mono=True), fill=(240, 240, 230, 120))
        if sim.scenario:
            spec = SCENARIOS[sim.scenario["kind"]]
            rem = max(0, sim.scenario["until"] - sim.tick) * 2
            txt = f"SCENARIO · {spec['label']} · {rem} sim-min left · expected: {spec['expected']}"
            tw = d.textlength(txt, font=font(13, mono=True, bold=True))
            d.rounded_rectangle([(W - tw) / 2 - 12, H - 58, (W + tw) / 2 + 12, H - 32], 12,
                                fill=(242, 179, 61, 46), outline=(242, 179, 61, 210))
            d.text(((W - tw) / 2, H - 54), txt, font=font(13, mono=True, bold=True), fill=(255, 222, 150, 255))
    if small: img = img.resize((SW, SH), Image.LANCZOS)
    return img

def render_camera(sim: HerdSim, tracker: Tracker, opts: dict, fps: float, lat: float,
                  small: bool, hud: bool = True) -> Image.Image:
    A = get_camera_assets(sim.pen)
    img = A["bg"].copy()
    if opts.get("zones", False): img.alpha_composite(A["overlay"])
    d = ImageDraw.Draw(img, "RGBA")
    nf = _night_factor(sim, opts)

    if opts.get("trails", True):
        tl = int(opts.get("traj_len", 60))
        for t in tracker.tracks:
            if not t.confirmed: continue
            pts = [proj(p[0] / W, p[1] / H)[:2] for p in list(t.traj)[-tl:]]
            base = hexrgb(t.color)
            for i in range(1, len(pts)):
                d.line([pts[i - 1], pts[i]], fill=base + (int(24 + 150 * i / len(pts)),), width=2)

    for a in sorted(sim.animals, key=lambda z: z.y):
        u, v = a.x / W, a.y / H
        sx, sy, s = proj(u, v, 0)
        du, dv = math.cos(a.ang) * 0.03, math.sin(a.ang) * 0.03
        pf = proj(u + du, v + dv, 0); pr = proj(u - du, v - dv, 0)
        ax, ay = pf[0] - pr[0], pf[1] - pr[1]
        ang = math.atan2(ay, ax); flip = 1
        if abs(ang) > math.pi / 2:
            ang -= math.pi if ang > 0 else -math.pi
            flip = -1
        ang = clamp(ang, -0.48, 0.48)
        fs = clamp(math.hypot(ax, ay) / max(1e-6, 0.06 * W * 1.30 * s), 0.5, 1.2)
        spr = _cow_sprite(a.breed, a.patch_seed, bool(a.lying), a.state == "FEED",
                          round(s / 0.04) * 0.04, round(ang / 0.08) * 0.08, flip,
                          int(a.gait * 1.3) % 8, a.cur_speed > 0.3, round(fs / 0.1) * 0.1)
        if opts.get("dof", True):
            spr = spr.filter(ImageFilter.GaussianBlur(0.3 + 1.15 * (1.0 - v)))
        sw_, sh_ = int(126 * s * fs), int(46 * s)
        img.alpha_composite(_shadow_sprite(max(6, sw_), max(3, sh_)),
                            (int(sx - sw_ / 2 + 7 * s), int(sy - sh_ * 0.55)))
        img.alpha_composite(spr, (int(sx - spr.width / 2), int(sy - (spr.height - 12))))
        if opts.get("pose", True):
            _draw_pose_world(d, sim, a, lambda u2, v2, z: proj(u2, v2, z))

    if opts.get("boxes", True):
        for t in tracker.tracks:
            corners = [proj(t.box[0] / W, t.box[1] / H), proj(t.box[2] / W, t.box[1] / H),
                       proj(t.box[2] / W, t.box[3] / H), proj(t.box[0] / W, t.box[3] / H)]
            xs = [c[0] for c in corners]; ys = [c[1] for c in corners]
            sc = float(np.mean([c[2] for c in corners]))
            x1, x2 = min(xs), max(xs); y2 = max(ys); y1 = min(ys) - 1.45 * Z_PX * sc
            col = hexrgb(t.color) + (255,)
            if t.confirmed:
                d.rectangle([x1, y1, x2, y2], outline=col, width=2)
                d.rectangle([x1, y1 - 17, x1 + 46, y1 - 1], fill=(10, 9, 7, 215))
                d.text((x1 + 5, y1 - 16), f"T{t.id:02d}", font=font(12, mono=True, bold=True), fill=col)
                if opts.get("classes", True):
                    c = center(t.box)
                    a = min(sim.animals, key=lambda z: (z.x - c[0]) ** 2 + (z.y - c[1]) ** 2)
                    cc = hexrgb(CLASS_COLORS[a.pred]) + (255,)
                    d.ellipse([x2 - 11, y1 + 3, x2 - 3, y1 + 11], fill=cc, outline=(12, 10, 8, 255))
            else:
                for cx, cy, sx2, sy2 in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
                    d.line([cx, cy, cx + 9 * sx2, cy], fill=(255, 93, 93, 210), width=2)
                    d.line([cx, cy, cx, cy + 9 * sy2], fill=(255, 93, 93, 210), width=2)

    for i in range(46):
        px = (i * 137.5 + sim.tick * 0.7 * (1 + i % 3)) % W
        py = H * 0.30 + ((i * 89.3 + sim.tick * 0.4 * (1 + i % 2)) % (H * 0.60))
        r = 0.9 + (i % 3) * 0.5
        d.ellipse([px - r, py - r, px + r, py + r], fill=(255, 236, 202, 34 + (i % 5) * 10))

    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    arr *= A["vig"]
    arr *= float(opts.get("exposure", 1.0))
    if nf > 0: arr *= (1 - nf * np.array([0.55, 0.48, 0.22], np.float32))
    arr += A["shafts"] * (1.0 - nf) * 0.95
    arr += A["glow"] * (0.30 + 0.70 * nf)
    if opts.get("ir", False):
        g = arr.mean(2, keepdims=True)
        arr = g * np.array([0.30, 1.0, 0.45], np.float32)
    arr += A["grain"][sim.tick % 3] * (float(opts.get("grain", 6)) / 6.0) * (1.0 + 0.8 * nf)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")

    if hud:
        d = ImageDraw.Draw(img, "RGBA")
        d.rectangle([0, 0, W, 30], fill=(8, 8, 8, 170))
        d.rectangle([0, H - 26, W, H], fill=(8, 8, 8, 175))
        if sim.tick % 20 < 12:
            d.ellipse([12, 10, 22, 20], fill=(255, 60, 60, 255))
        d.text((30, 7), f"REC · {PENS[sim.pen]['camera']} · {PENS[sim.pen]['barn']} · PEN {sim.pen}",
               font=font(13, mono=True, bold=True), fill=(238, 238, 232, 255))
        stamp = datetime.now().strftime("%Y-%m-%d") + "  " + fmt_clock(sim.minutes) + ("  NIGHT" if nf > .4 else "  DAY")
        cw = d.textlength(stamp, font=font(14, mono=True, bold=True))
        d.text(((W - cw) / 2, 7), stamp, font=font(14, mono=True, bold=True), fill=(255, 214, 130, 255))
        cc = [0, 0, 0, 0]
        for a in sim.animals: cc[a.pred] += 1
        right = f"{len(sim.animals)} head  R{cc[0]} W{cc[1]} F{cc[2]} D{cc[3]}"
        rw = d.textlength(right, font=font(13, mono=True))
        d.text((W - rw - 12, 7), right, font=font(13, mono=True), fill=(206, 214, 200, 255))
        d.text((12, H - 21), sim.event[:92], font=font(12, mono=True), fill=(200, 206, 194, 255))
        perf = f"1024x576 · {fps:.0f} fps · {lat:.0f} ms"
        pw = d.textlength(perf, font=font(12, mono=True))
        d.text((W - pw - 12, H - 21), perf, font=font(12, mono=True), fill=(150, 226, 130, 255))
        d.text((W - 268, 34), "SYNTHETIC RENDER · BEHAVIOR ONLY · NOT DIAGNOSTIC",
               font=font(10, mono=True), fill=(226, 226, 214, 105))
        if sim.scenario:
            spec = SCENARIOS[sim.scenario["kind"]]
            rem = max(0, sim.scenario["until"] - sim.tick) * 2
            txt = f"SCENARIO · {spec['label']} · {rem} sim-min left · expected: {spec['expected']}"
            tw = d.textlength(txt, font=font(13, mono=True, bold=True))
            d.rounded_rectangle([(W - tw) / 2 - 12, H - 58, (W + tw) / 2 + 12, H - 32], 12,
                                fill=(242, 179, 61, 46), outline=(242, 179, 61, 210))
            d.text(((W - tw) / 2, H - 54), txt, font=font(13, mono=True, bold=True), fill=(255, 222, 150, 255))
    if small: img = img.resize((SW, SH), Image.LANCZOS)
    return img

def render_topdown(sim: HerdSim, tracker: Tracker, opts: dict, fps: float, lat: float,
                   small: bool, hud: bool = True) -> Image.Image:
    assets = get_assets(sim.pen)
    img = assets["bg"].copy()
    if opts.get("zones", True): img.alpha_composite(assets["overlay"])
    d = ImageDraw.Draw(img, "RGBA")
    if opts.get("trails", True):
        tl = int(opts.get("traj_len", 60))
        for t in tracker.tracks:
            if not t.confirmed: continue
            pts = list(t.traj)[-tl:]
            base = hexrgb(t.color)
            for i in range(1, len(pts)):
                d.line([tuple(pts[i - 1]), tuple(pts[i])], fill=base + (int(30 + 170 * i / len(pts)),), width=2)
    for a in sorted(sim.animals, key=lambda z: z.y):
        body, patch = BREEDS[a.breed]
        ca, sa = math.cos(a.ang), math.sin(a.ang)
        dirv = np.array([ca, sa]); perp = np.array([-sa, ca]); pos = np.array([a.x, a.y])
        rx, ry = (23, 18) if a.lying else (26, 14)
        d.polygon(ell_pts(a.x + 4, a.y + 5, rx, ry, a.ang), fill=(20, 16, 10, 110))
        if not a.lying:
            for lo, side, ph in [(12, -1, 0), (12, 1, math.pi), (-12, -1, math.pi), (-12, 1, 0)]:
                swing = math.sin(a.gait + ph) * 5 if a.cur_speed > 0.3 else 0
                hoof = pos + dirv * (lo + swing) + perp * side * (ry + 3)
                hip = pos + dirv * lo + perp * side * ry * 0.7
                d.line([tuple(hip), tuple(hoof)], fill=(50, 42, 32, 255), width=3)
                d.ellipse([hoof[0] - 2, hoof[1] - 2, hoof[0] + 2, hoof[1] + 2], fill=(30, 25, 18, 255))
        d.polygon(ell_pts(a.x, a.y, rx, ry, a.ang), fill=body + (255,), outline=(60, 50, 38, 255))
        prng = np.random.default_rng(a.patch_seed)
        for _ in range(3):
            dx, dy, pr = prng.uniform(-rx * .5, rx * .5), prng.uniform(-ry * .5, ry * .5), prng.uniform(5, 9)
            c = pos + dirv * dx + perp * dy
            d.polygon(ell_pts(c[0], c[1], pr, pr * .7, a.ang, 12), fill=patch + (255,))
        hc = pos + dirv * (rx + 8)
        tb = pos - dirv * (rx + 2); tt = tb - dirv * 12 + perp * math.sin(sim.tick * 0.05 + a.uid) * 4
        d.line([tuple(tb), tuple(tt)], fill=patch + (255,), width=2)
        d.ellipse([tt[0] - 3, tt[1] - 3, tt[0] + 3, tt[1] + 3], fill=patch + (255,))
        d.polygon(ell_pts(hc[0], hc[1], 10, 7, a.ang, 14), fill=body + (255,), outline=(60, 50, 38, 255))
        for side in (-1, 1):
            ec = hc - dirv * 2 + perp * side * 7
            d.ellipse([ec[0] - 2.5, ec[1] - 2.5, ec[0] + 2.5, ec[1] + 2.5], fill=patch + (255,))
        if opts.get("pose", True):
            kp = [hc + dirv * 10, hc, pos + dirv * 12, pos, pos - dirv * 20]
            for i in range(1, len(kp)):
                d.line([tuple(kp[i - 1]), tuple(kp[i])], fill=(163, 230, 53, 220), width=1)
            for p in kp:
                d.ellipse([p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2], fill=(163, 230, 53, 255))
        if opts.get("classes", True):
            cc = hexrgb(CLASS_COLORS[a.pred])
            p = pos + np.array([0, -ry - 10])
            d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=cc + (255,), outline=(20, 16, 10, 255))
    nf = _night_factor(sim, opts)
    arr = np.asarray(img.convert("RGB")).astype(np.float32) * assets["vig"]
    if nf > 0:
        arr *= (1 - nf * np.array([0.5, 0.45, 0.2], np.float32)); arr += assets["glow"] * nf
    if opts.get("ir", False):
        g = arr.mean(2, keepdims=True); arr = g * np.array([0.3, 1.0, 0.45], np.float32)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    d = ImageDraw.Draw(img, "RGBA")
    if opts.get("boxes", True):
        for t in tracker.tracks:
            x1, y1, x2, y2 = t.box
            col = hexrgb(t.color) + (255,)
            if t.confirmed:
                d.rounded_rectangle([x1, y1, x2, y2], 6, outline=col, width=2)
                d.rounded_rectangle([x1, y1 - 19, x1 + 42, y1 - 2], 5, fill=(16, 13, 9, 210))
                d.text((x1 + 6, y1 - 18), f"T{t.id:02d}", font=font(12, mono=True, bold=True), fill=col)
    if hud:
        d.rectangle([0, 0, W, 30], fill=(12, 10, 7, 185))
        d.ellipse([12, 10, 22, 20], fill=(255, 93, 93, 255))
        d.text((30, 7), f"LIVE · ANALYTIC TOP-DOWN · PEN {sim.pen}", font=font(13, mono=True, bold=True), fill=(245, 233, 208, 255))
        clock = fmt_clock(sim.minutes)
        cw = d.textlength(clock, font=font(15, mono=True, bold=True))
        d.text(((W - cw) / 2, 6), clock, font=font(15, mono=True, bold=True), fill=(242, 179, 61, 255))
        d.rectangle([0, H - 26, W, H], fill=(12, 10, 7, 185))
        d.text((12, H - 21), sim.event[:95], font=font(12, mono=True), fill=(201, 185, 143, 255))
        perf = f"{fps:.0f} fps · {lat:.0f} ms/frame"
        pw = d.textlength(perf, font=font(12, mono=True))
        d.text((W - pw - 12, H - 21), perf, font=font(12, mono=True), fill=(143, 209, 79, 255))
    if small: img = img.resize((SW, SH), Image.LANCZOS)
    return img

def render(sim, tracker, opts, fps=0.0, lat=0.0, small=False, hud=True) -> Image.Image:
    v = str(opts.get("view", VIEW_CAM))
    if v.startswith("Real barn photo"): return render_photo(sim, tracker, opts, fps, lat, small, hud)
    if v.startswith("Barn"): return render_camera(sim, tracker, opts, fps, lat, small, hud)
    return render_topdown(sim, tracker, opts, fps, lat, small, hud)

def frame_jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO(); img.convert("RGB").save(buf, "JPEG", quality=74); return buf.getvalue()

def frame_png(img: Image.Image) -> bytes:
    buf = io.BytesIO(); img.convert("RGB").save(buf, "PNG"); return buf.getvalue()

def frames_to_gif(frames: list, duration: int = 110) -> bytes:
    pil = [Image.fromarray(f) if isinstance(f, np.ndarray) else f for f in frames]
    buf = io.BytesIO()
    pil[0].save(buf, "GIF", save_all=True, append_images=pil[1:], duration=duration, loop=0, optimize=False)
    return buf.getvalue()

def capture_evidence(pen: str, kind: str, n: int = 12) -> list:
    sim = HerdSim(pen, PENS[pen]["n"], seed=99, store=None)
    sim.inject(kind)
    tr = Tracker()
    opts = dict(default_opts(), traj_len=50)
    frames = []
    for i in range(72):
        dets, _ = sim.step(opts); tr.update(dets)
        if i % max(1, 72 // n) == 0 and len(frames) < n:
            frames.append(np.asarray(render(sim, tr, opts, small=True).convert("RGB")))
    return frames

# ---------------------------------------------------------------------------------- seeding
def group_metrics(sim: HerdSim) -> dict:
    n = max(1, len(sim.animals))
    act, rest, feed, water = [], [], [], []
    for a in sim.animals:
        s = a.sums; k = max(1, s["n"])
        act.append(s["sp"] / k / 2.0); rest.append(s["st"]["REST"] / k)
        feed.append(s["z"]["feed"] / k); water.append(s["z"]["water"] / k)
    return {"activity": float(np.mean(act)), "rest": float(np.mean(rest)), "feed": float(np.mean(feed)),
            "water": float(np.mean(water)), "crowd": float(sim.water_max / n)}

def diurnal_metrics_from_calibration(pen: str) -> dict:
    sim = HerdSim(pen, PENS[pen]["n"], seed=5, store=None)
    opts = {"noise": 3.0, "miss": 0.06, "fp": 0.02}
    per_hour = {h: [] for h in range(24)}
    for _ in range(720):
        sim.step(opts)
        if sim.tick % WINDOW == 0:
            per_hour[hour_of(sim.minutes)].append(group_metrics(sim))
            for a in sim.animals: a.sums = fresh_sums()
            sim.water_max = 0
    out = {}
    for h, rows in per_hour.items():
        if not rows: rows = [{"activity": .3, "rest": .6, "feed": .1, "water": .05, "crowd": .1}]
        out[h] = {m: (float(np.mean([r[m] for r in rows])), max(0.025, float(np.std([r[m] for r in rows]))))
                  for m in ("activity", "rest", "feed", "water", "crowd")}
    return out

def empty_eval() -> dict:
    return {"det_tp": 0, "det_fp": 0, "det_fn": 0, "sw": 0, "tf_matched": 0, "tf_truth": 0, "tf_track": 0,
            "map": {}, "conf": [[0] * 4 for _ in range(4)], "cls_n": 0, "frames": 0, "lat_mean": 0.0, "lat_p95": 0.0}

def seed_if_needed(store: Store):
    if store.q("SELECT v FROM meta WHERE k='seeded_v1'"): return
    for t in ("alert_frames", "alerts", "scenarios", "windows", "videos", "audit", "eval_state"):
        store.ex(f"DELETE FROM {t}")
    rng = np.random.default_rng(7)
    now = datetime.now()
    rows = []
    for pen in ("A", "B"):
        cal = diurnal_metrics_from_calibration(pen)
        for d in range(30):
            drift = 0.03 * math.sin(d / 4.5)
            for h in range(24):
                ts = (now - timedelta(days=30 - d)).replace(hour=h, minute=0, second=0, microsecond=d)
                vals = {}
                for m in ("activity", "rest", "feed", "water", "crowd"):
                    mu, sd = cal[h][m]
                    vals[m] = float(clamp(mu + rng.normal(0, sd * 1.35) + (drift if m == "activity" else 0), 0.0, 1.6))
                rows.append((uid(), pen, ts.isoformat(timespec="seconds"), h, d,
                             vals["activity"], vals["rest"], vals["feed"], vals["water"], vals["crowd"], "seed"))
    def patch(pen, day, hours, mult):
        nonlocal rows
        rows = [r if not (r[1] == pen and r[4] == day and r[3] in hours) else
                (r[0], r[1], r[2], r[3], r[4], r[5] * mult.get("activity", 1), r[6] * mult.get("rest", 1),
                 r[7] * mult.get("feed", 1), r[8] * mult.get("water", 1), r[9], r[10]) for r in rows]
    patch("A", 21, range(11, 20), {"activity": .55, "water": 3.0, "rest": .85})
    patch("A", 26, (14, 15), {"activity": 2.4})
    patch("B", 14, (22, 23), {"rest": .55, "activity": 1.6})
    patch("B", 15, range(0, 5), {"rest": .55, "activity": 1.6})
    patch("A", 29, range(16, 20), {"feed": .35, "activity": .7})
    patch("A", 28, (6,), {"activity": 1.5})
    ins_many(store, "windows", rows)

    def scen(pen, kind, day, h0, h1):
        sid = uid(); spec = SCENARIOS[kind]
        t0 = (now - timedelta(days=30 - day)).replace(hour=h0, minute=0, second=0, microsecond=0)
        t1 = (now - timedelta(days=30 - day)).replace(hour=h1, minute=0, second=0, microsecond=0)
        if h1 < h0: t1 += timedelta(days=1)
        ins(store, "scenarios", (sid, pen, kind, spec["expected"], jdump(spec["kinds"]), 0, spec["dur"],
                                 t0.isoformat(timespec="seconds"), t1.isoformat(timespec="seconds"), spec["note"]))
        return sid, t0

    def alert(pen, kind, sid, t0, severity, status, z, detail, resolution=None, note=None):
        aid = uid()
        mets = {"activity": {"v": .3, "b": .6, "z": -z}, "rest": {"v": .6, "b": .5, "z": 1.0},
                "feed": {"v": .1, "b": .2, "z": -1.2}, "water": {"v": .05, "b": .05, "z": .2}}
        ins(store, "alerts", (aid, pen, t0.isoformat(timespec="seconds"), t0.strftime("Day %d · %H:%M"),
                              kind, severity, status, float(z), detail, jdump(mets), sid, "seed",
                              t0.isoformat(timespec="seconds") if status != "pending" else None, note, resolution))
        frames = capture_evidence(pen, {"low_movement": "reduce", "surge": "disturb",
                                        "night_restless": "night", "feed_drop": "reduce"}.get(kind, "reduce"), n=12)
        ins_many(store, "alert_frames", [(aid, i, frame_jpeg(Image.fromarray(f))) for i, f in enumerate(frames)])

    s1, t1 = scen("A", "heat", 21, 11, 19)
    alert("A", "low_movement", s1, t1 + timedelta(hours=2), "high", "escalated", 4.6,
          "Group movement index fell to 0.31 vs hour-of-day baseline 0.68 (z=-4.6), sustained 3 windows during a heat-stress pattern. Water-zone crowding co-occurred. Referred for on-site check.",
          note="Referred for licensed veterinary assessment (behavioral signal only).")
    s2, t2 = scen("A", "disturb", 26, 14, 15)
    alert("A", "surge", s2, t2 + timedelta(minutes=20), "medium", "acknowledged", 5.1,
          "Locomotion burst: activity index 1.02 vs baseline 0.41 (z=+5.1) for 3 windows, consistent with an unfamiliar pen event. Suppression followed. Acknowledged after footage review.")
    s3, t3 = scen("B", "night", 14, 22, 4)
    alert("B", "night_restless", s3, t3 + timedelta(hours=1), "medium", "escalated", 4.2,
          "Resting fraction 0.44 vs night baseline 0.79 (z=-4.2) across 3 windows in Pen B. Fragmented rest bouts. Referred for licensed veterinary assessment.")
    s4, t4 = scen("A", "delivery", 28, 6, 7)
    alert("A", "surge", s4, t4 + timedelta(minutes=10), "low", "dismissed", 3.4,
          "Transient activity rise coinciding with scheduled feed delivery. Reviewed footage confirms benign feeding rush.",
          resolution="Benign transient — feed delivery", note="False positive retained for evaluation honesty.")
    s5, t5 = scen("A", "reduce", 29, 16, 19)
    alert("A", "feed_drop", s5, t5 + timedelta(hours=1), "medium", "pending", 3.9,
          "Feeding presence 0.09 vs expected 0.26 at evening feed peak (z=-3.9), sustained 3 windows. Requires review of footage and on-site observation. Not a diagnosis.")

    for name, kind, pen in [("heatstress_noon_synthetic.mp4", "heat", "A"),
                            ("feed_delivery_morning_synthetic.mp4", "delivery", "A"),
                            ("night_restlessness_synthetic.mp4", "night", "B")]:
        ins(store, "videos", (uid(), name, "Barn 2", PENS[pen]["camera"], pen, "synthetic", "CC0 · generated in-app",
                              1, now_iso(), "", 72, "ready",
                              "Synthetic scenario clip (no real animals, no consent required).",
                              kind, SCENARIOS[kind]["hour"] or 12))
    for pen in ("A", "B"): ins(store, "eval_state", (pen, jdump(empty_eval())))
    audit(store, "seed", "Seeded 30 days of herd history, 5 reviewable alerts with evidence, 3 synthetic clips.", actor="system")
    ins(store, "meta", ("seeded_v1", now_iso()))

@st.cache_resource(show_spinner=False)
def get_resources() -> SimpleNamespace:
    store = Store()
    seed_if_needed(store)
    clf = build_classifier()
    baselines: dict = {}
    df = pd.DataFrame(store.q("SELECT pen,hour,activity,rest,feed,water,crowd FROM windows WHERE source='seed'"))
    for pen in ("A", "B"):
        baselines[pen] = {}
        sub = df[df.pen == pen]
        for h in range(24):
            hh = sub[sub.hour == h]
            baselines[pen][h] = {}
            for m in ("activity", "rest", "feed", "water", "crowd"):
                v = hh[m].to_numpy(float)
                med = float(np.median(v)) if len(v) else 0.3
                mad = float(np.median(np.abs(v - med))) if len(v) else 0.05
                baselines[pen][h][m] = (med, max(0.02, mad))
    return SimpleNamespace(store=store, clf=clf, baselines=baselines, seed=7)

# ---------------------------------------------------------------------------------- evaluation
def update_eval(ev: dict, dets: list, truths: list, tracks: list[Track]):
    pairs = []
    for i, dbox in enumerate(dets):
        for j, t in enumerate(truths):
            dd = float(np.linalg.norm(center(dbox) - center(t["box"])))
            if dd < 42: pairs.append((dd, i, j))
    pairs.sort()
    ud, ut = set(), set()
    for dd, i, j in pairs:
        if i in ud or j in ut: continue
        ud.add(i); ut.add(j)
    ev["det_tp"] += len(ud); ev["det_fp"] += len(dets) - len(ud); ev["det_fn"] += len(truths) - len(ut)
    matched = 0
    for t in tracks:
        if not t.confirmed: continue
        best, bu = 0.2, None
        for tr in truths:
            v = iou(t.box, tr["box"])
            if v > best: best, bu = v, tr["uid"]
        if bu is not None:
            matched += 1
            if t.prev_truth is not None and t.prev_truth != bu: ev["sw"] += 1
            t.prev_truth = bu
            ev["map"].setdefault(str(t.id), {})
            ev["map"][str(t.id)][str(bu)] = ev["map"][str(t.id)].get(str(bu), 0) + 1
    ev["tf_matched"] += matched
    ev["tf_truth"] += len(truths)
    ev["tf_track"] += sum(1 for t in tracks if t.confirmed)
    ev["frames"] += 1

def idf1_from_map(mapping: dict, truth_frames: int) -> float:
    truth_best: dict = {}
    for votes in mapping.values():
        for t, c in votes.items(): truth_best[t] = max(truth_best.get(t, 0), c)
    idtp = sum(truth_best.values())
    total_track = sum(sum(v.values()) for v in mapping.values())
    idfp = total_track - idtp
    idfn = max(0, truth_frames - idtp)
    return float(2 * idtp / (2 * idtp + idfp + idfn + 1e-9)) if idtp else 0.0

# ---------------------------------------------------------------------------------- engine
def ss() -> Any: return st.session_state

def default_opts() -> dict:
    return {"view": VIEW_CAM, "speed": 2, "n": 18, "noise": 3.0, "miss": 0.06, "fp": 0.02,
            "traj_len": 60, "zthr": 3.0, "persist": 3, "pose": True, "boxes": True, "trails": True,
            "zones": False, "classes": True, "ir": False, "adaptive": False, "light": "Auto",
            "grain": 6, "dof": True, "exposure": 1.0}

def read_opts() -> dict:
    s = ss(); d = default_opts(); out = {}
    for k in d:
        key = "herd_n_w" if k == "n" else k + "_w"
        out[k] = s.get(key, d[k])
    return out

def init_session(res: SimpleNamespace):
    s = ss()
    if s.get("inited"): return
    s.running = True
    s.seed = res.seed
    s.sims = {p: HerdSim(p, PENS[p]["n"], s.seed + (0 if p == "A" else 1000), res.store) for p in ("A", "B")}
    s.trackers = {p: Tracker() for p in ("A", "B")}
    s.rings = {p: deque(maxlen=48) for p in ("A", "B")}
    s.evs = {}
    for p in ("A", "B"):
        row = res.store.q("SELECT js FROM eval_state WHERE pen=?", (p,))
        s.evs[p] = json.loads(row[0]["js"]) if row else empty_eval()
    s.adapt = {p: {} for p in ("A", "B")}
    s.events = deque(maxlen=6)
    s.lat = deque(maxlen=240)
    s.frame_times = deque(maxlen=60)
    s.last_frame = None
    s.snapshot = None
    s.clean_shot = None
    s.sel_alert = None
    s.sel_video = None
    s.trash_alert = None
    s.gif_cache = {}
    s.analysis = {}
    s.step_req = False
    s.last_pen = "A"
    with st.spinner("Pre-rolling the herd so the dashboard opens mid-action…"):
        opts = default_opts()
        if get_photo_assets() is not None: opts["view"] = VIEW_PHOTO
        for p in ("A", "B"): advance_pen(p, 240, opts, res, ring_every=8)
    s.events.append("🐄 Demo herd live — barn camera running. Inject a scenario or grab the original frame.")
    s.inited = True

def advance_pen(pen: str, steps: int, opts: dict, res: SimpleNamespace, ring_every: int = 2):
    s = ss()
    sim, tr, ev, ring = s.sims[pen], s.trackers[pen], s.evs[pen], s.rings[pen]
    if pen == s.get("pen_sel", "A"): sim.set_n(int(opts["n"]))
    for _ in range(steps):
        dets, truths = sim.step(opts)
        tr.update(dets)
        update_eval(ev, dets, truths, tr.tracks)
        if sim.tick % 3 == 0:
            X = np.array([features_from_sums(a.sums) for a in sim.animals], np.float32)
            lab, pr = res.clf["predict"](X)
            for a, l, pp in zip(sim.animals, lab, pr): a.pred, a.conf = int(l), float(pp.max())
        if sim.tick % ring_every == 0:
            ring.append(np.asarray(render(sim, tr, opts, small=True).convert("RGB")))
        if sim.tick % WINDOW == 0: close_window(pen, sim, ev, opts, res)

def close_window(pen: str, sim: HerdSim, ev: dict, opts: dict, res: SimpleNamespace):
    store = res.store
    X = np.array([features_from_sums(a.sums) for a in sim.animals], np.float32)
    lab, pr = res.clf["predict"](X)
    conf = np.array(ev["conf"])
    for a, l, pp in zip(sim.animals, lab, pr):
        a.pred, a.conf = int(l), float(pp.max())
        truth = int(np.argmax([a.sums["st"][k] for k in ("REST", "WALK", "FEED", "DRINK")]))
        conf[truth, int(l)] += 1
        ev["cls_n"] += 1
    ev["conf"] = conf.tolist()
    mets = group_metrics(sim)
    h = hour_of(sim.minutes)
    ins(store, "windows", (uid(), pen, now_iso(), h, sim.minutes // 1440 + 1,
                           mets["activity"], mets["rest"], mets["feed"], mets["water"], mets["crowd"], "live"))
    ad = ss().adapt[pen].setdefault(h, {})
    for m, v in mets.items(): ad[m] = 0.9 * ad.get(m, v) + 0.1 * v
    zmap = {}
    for kind, spec in KINDS.items():
        m = spec["metric"]
        med, mad = res.baselines[pen][h][m]
        if opts["adaptive"] and m in ad: med = 0.75 * med + 0.25 * ad[m]
        scale = 1.4826 * mad + 1e-6
        z = (mets[m] - med) / scale
        zmap[m] = {"v": float(mets[m]), "b": float(med), "z": float(z)}
        gate = spec["hours"]; ok = True
        if gate == (21, 5): ok = h >= 21 or h < 5
        elif gate is not None: ok = (gate[0] <= h <= gate[1]) or (gate[2] <= h <= gate[3])
        score = -z if spec["dir"] == "low" else z
        sim.persist[kind] = sim.persist[kind] + 1 if (ok and score > opts["zthr"]) else 0
        if sim.persist[kind] >= int(opts["persist"]) and sim.tick >= sim.cooldown.get(kind, 0):
            sev = "high" if score >= 6 else "medium" if score >= 4.2 else "low"
            create_alert(pen, kind, sev, score, zmap, sim, res)
            sim.cooldown[kind] = sim.tick + 160
            sim.persist[kind] = 0
    if ss().lat:
        ev["lat_mean"] = float(np.mean(ss().lat)); ev["lat_p95"] = float(np.percentile(list(ss().lat), 95))
    if len(ev["map"]) > 400: ev["map"] = dict(list(ev["map"].items())[-400:])
    store.ex("UPDATE eval_state SET js=? WHERE pen=?", (jdump(ev), pen))
    for a in sim.animals: a.sums = fresh_sums()
    sim.water_max = 0

def create_alert(pen: str, kind: str, sev: str, score: float, zmap: dict, sim: HerdSim, res: SimpleNamespace):
    spec = KINDS[kind]; m = spec["metric"]
    v, b = zmap[m]["v"], zmap[m]["b"]
    detail = (f"{spec['label']}: {m} index {v:.2f} vs hour-of-day baseline {b:.2f} "
              f"(z={zmap[m]['z']:+.1f}), sustained {int(ss().get('persist_w', 3))} windows in Pen {pen}. "
              f"Review the evidence clip and observe on site. {VET_LINE}")
    aid = uid()
    sid = sim.scenario["id"] if sim.scenario else None
    ins(res.store, "alerts", (aid, pen, now_iso(), fmt_clock(sim.minutes), kind, sev, "pending", float(score),
                              detail, jdump(zmap), sid, "live", None, None, None))
    ring = list(ss().rings[pen])
    if ring:
        idx = np.linspace(0, len(ring) - 1, min(24, len(ring))).astype(int)
        ins_many(res.store, "alert_frames",
                 [(aid, i, frame_jpeg(Image.fromarray(ring[ii]))) for i, ii in enumerate(idx)])
    sim.event = f"⚠ {spec['label']} flagged · z={score:.1f} · evidence attached"
    ss().events.append(f"🚨 {spec['label']} · Pen {pen} · severity {sev} · review queue updated")
    audit(res.store, "alert_created", f"{kind} pen {pen} z={score:.2f}", actor="detector")

# ---------------------------------------------------------------------------------- chrome
def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&family=IBM+Plex+Mono:wght@400;600&display=swap');
:root{--amber:#F2B33D;--green:#8FD14F;--sky:#4CC3FF;--red:#FF5D5D;--vio:#9D8CFF;--cream:#F5E9D0;--mut:#C9B98F;--line:#322A1C;}
html,body,[class*="css"]{font-family:'Sora',system-ui,sans-serif;}
.stApp{background:
 radial-gradient(1100px 700px at 88% -10%, rgba(242,179,61,.09), transparent 60%),
 radial-gradient(900px 650px at -8% 108%, rgba(143,209,79,.08), transparent 55%),
 radial-gradient(700px 500px at 55% 115%, rgba(76,195,255,.05), transparent 60%),
 linear-gradient(160deg,#171208 0%,#14110C 45%,#100E0B 100%);color:var(--cream);}
header[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:4.0rem;padding-bottom:3rem;max-width:1460px;}
#MainMenu,footer{visibility:hidden;}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#1C1710,#151109);border-right:1px solid #2E2618;min-width:326px;max-width:348px;}
*::-webkit-scrollbar{width:10px;height:10px;}
*::-webkit-scrollbar-track{background:#1B1610;border-radius:8px;}
*::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#F2B33D,#8a6a2f);border-radius:8px;border:2px solid #1B1610;}
*::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#FFD98A,#F2B33D);}
*{scrollbar-color:#8a6a2f #1B1610;}
.hs-word{font-weight:800;font-size:26px;letter-spacing:.5px;background:linear-gradient(90deg,#F2B33D,#FFD98A 55%,#8FD14F);-webkit-background-clip:text;background-clip:text;color:transparent;}
.hs-sub{color:var(--mut);font-size:12.5px;margin-top:2px;}
.hs-title{font-weight:800;font-size:24px;margin:2px 0 2px 0;}
.hs-chip{display:inline-flex;align-items:center;gap:6px;padding:2px 11px;border-radius:999px;font-size:12px;border:1px solid;font-family:'IBM Plex Mono',monospace;margin-right:6px;white-space:nowrap;}
.hs-led{display:inline-block;width:9px;height:9px;border-radius:50%;background:#8FD14F;box-shadow:0 0 10px #8FD14F;animation:hsp 1.6s infinite;}
@keyframes hsp{0%,100%{opacity:1}50%{opacity:.3}}
.hs-vet{border:1px solid rgba(255,93,93,.4);background:rgba(255,93,93,.07);border-radius:12px;padding:10px 14px;font-size:13px;color:#FFC9C9;margin:8px 0;}
.hs-event{font-family:'IBM Plex Mono',monospace;font-size:12px;color:var(--mut);}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--line)!important;border-radius:14px!important;background:linear-gradient(180deg,rgba(255,255,255,.028),rgba(255,255,255,.012));box-shadow:0 8px 24px rgba(0,0,0,.35);}
[data-testid="stMetric"]{background:linear-gradient(180deg,rgba(255,255,255,.03),rgba(255,255,255,.012));border:1px solid var(--line);border-radius:12px;padding:10px 14px;}
[data-testid="stMetricLabel"]{color:var(--mut)!important;}
[data-testid="stMetricValue"]{font-family:'IBM Plex Mono',monospace;font-size:22px;}
.stButton>button,.stDownloadButton>button{border-radius:10px;border:1px solid #3A3020;background:#221C12;color:var(--cream);transition:all .15s ease;font-weight:600;}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--amber);color:#FFD98A;transform:translateY(-1px);box-shadow:0 4px 14px rgba(242,179,61,.15);}
.stButton>button[kind="primary"]{background:linear-gradient(135deg,#F2B33D,#D98E2B);color:#201607;border:none;font-weight:800;}
.stButton>button[kind="primary"]:hover{color:#201607;box-shadow:0 6px 18px rgba(242,179,61,.35);}
button[role="tab"][aria-selected="true"]{color:var(--amber)!important;}
.stImage img{border-radius:12px;border:1px solid var(--line);}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;}
.stCaption,small{color:var(--mut)!important;}
hr{border-color:var(--line);}
</style>""", unsafe_allow_html=True)

def hero(title: str, sub: str, extra: str = ""):
    st.markdown(f'<div class="hs-word">🐄 HerdSense</div><div class="hs-sub">Barn behavior observatory · Willow Creek Dairy · Barn 2</div>'
                f'<div class="hs-title">{title}</div><div class="hs-sub">{sub}</div><div style="margin:6px 0 10px 0">{extra}</div>',
                unsafe_allow_html=True)

def sidebar(res: SimpleNamespace) -> tuple[str, str, dict]:
    s = ss()
    with st.sidebar:
        st.markdown('<div class="hs-word">🐄 HerdSense</div><div class="hs-sub">group welfare signals · veterinary-gated</div>', unsafe_allow_html=True)
        st.divider()
        page = st.radio("Navigate", ["🎥 Live Monitor", "📼 Video Library", "🚨 Welfare Alerts",
                                     "📈 Herd Trends", "🧪 Evaluation", "🛡️ Governance"],
                        key="nav_page", label_visibility="collapsed")
        pen_label = st.selectbox("Active pen", ["A", "B"], format_func=lambda p: PENS[p]["label"], key="pen_sel")
        if s.get("last_pen") != pen_label:
            s["herd_n_w"] = len(s.sims[pen_label].animals); s.last_pen = pen_label
        if "herd_n_w" not in s: s["herd_n_w"] = len(s.sims[pen_label].animals)
        if "view_w" not in s:
            s["view_w"] = VIEW_PHOTO if get_photo_assets() is not None else VIEW_CAM
        if st.button("⏸ Pause simulation" if s.running else "▶ Resume simulation",
                     key="play_btn", type="primary", use_container_width=True):
            s.running = not s.running
            audit(res.store, "sim_toggle", "paused" if not s.running else "resumed")
        st.markdown("##### 🎛 Camera & simulation (live)")
        st.selectbox("Camera view", [VIEW_PHOTO, VIEW_CAM, VIEW_TOP], key="view_w")
        st.slider("Sim speed (ticks / frame)", 1, 6, 2, key="speed_w")
        st.slider("Herd size (active pen)", 6, 24, key="herd_n_w")
        st.slider("Exposure", 0.6, 1.6, 1.0, 0.05, key="exposure_w")
        st.slider("Sensor grain", 0, 14, 6, key="grain_w")
        st.slider("Detector jitter (px)", 0.0, 8.0, 3.0, 0.5, key="noise_w")
        st.slider("Missed-detection rate", 0.0, 0.25, 0.06, 0.01, key="miss_w")
        st.slider("False-detection rate", 0.0, 0.08, 0.02, 0.005, key="fp_w")
        st.slider("Trajectory length", 10, 120, 60, 5, key="traj_len_w")
        st.slider("Alert z-threshold", 2.0, 5.0, 3.0, 0.1, key="zthr_w")
        st.slider("Persistence (windows)", 2, 6, 3, key="persist_w")
        c1, c2 = st.columns(2)
        with c1:
            st.toggle("Pose skeleton", True, key="pose_w")
            st.toggle("Track boxes", True, key="boxes_w")
            st.toggle("Trajectories", True, key="trails_w")
            st.toggle("Depth of field", True, key="dof_w")
        with c2:
            st.toggle("Zone overlay", False, key="zones_w")
            st.toggle("Class dots", True, key="classes_w")
            st.toggle("IR night view", False, key="ir_w")
            st.toggle("Adaptive baseline", False, key="adaptive_w")
        st.selectbox("Lighting", ["Auto", "Day", "Night"], key="light_w")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("↺ Reset herd", use_container_width=True):
                p = pen_label
                s.sims[p] = HerdSim(p, int(s.get("herd_n_w", PENS[p]["n"])), s.seed + (0 if p == "A" else 1000), res.store)
                s.trackers[p] = Tracker(); s.rings[p].clear(); s.evs[p] = empty_eval()
                audit(res.store, "reset_herd", f"pen {p}")
                s.events.append(f"↺ Pen {p} herd reset — ephemeral track IDs restarted")
        with b2:
            if st.button("🎲 Randomize", use_container_width=True):
                s.seed = random.randint(1, 99999)
                for p in ("A", "B"):
                    s.sims[p] = HerdSim(p, len(s.sims[p].animals), s.seed + (0 if p == "A" else 1000), res.store)
                    s.trackers[p] = Tracker(); s.rings[p].clear()
                audit(res.store, "randomize", f"seed {s.seed}")
                s.events.append(f"🎲 New herd seed {s.seed} — layout & behavior re-rolled")
        st.divider()
        st.markdown(chip(f"🗄 {res.store.mode}", "ok" if res.store.mode == "postgresql" else "info")
                    + chip("🧠 " + ("torch" if torch is not None else "rules"), "vio")
                    + chip("👁 OpenCV" if cv2 is not None else "👁 no cv2", "ok" if cv2 is not None else "warn")
                    + chip("📷 plate" if get_photo_assets() is not None else "📷 no plate",
                           "ok" if get_photo_assets() is not None else "warn")
                    + chip(f"seed {s.seed}", "info"), unsafe_allow_html=True)
        st.caption("Track IDs are session-ephemeral. No ear-tag or biometric re-identification. " + VET_LINE)
    return page, pen_label, read_opts()

# ---------------------------------------------------------------------------------- page: live
def page_live(res: SimpleNamespace, pen: str, opts: dict):
    s = ss(); sim = s.sims[pen]; tr = s.trackers[pen]
    photo = get_photo_assets()
    pend = res.store.q("SELECT COUNT(*) AS c FROM alerts WHERE status='pending'")[0]["c"]
    status = chip('<span class="hs-led"></span> LIVE', "ok") if s.running else chip("⏸ PAUSED", "warn")
    status += chip(fmt_clock(sim.minutes), "info") + chip(PENS[pen]["label"], "vio")
    status += chip(f"{pend} pending review", "bad" if pend else "ok")
    status += chip(opts["view"], "info")
    if sim.scenario: status += chip("scenario: " + SCENARIOS[sim.scenario["kind"]]["label"], "warn")
    hero("Live Monitor", "Detection → tracking → pose → activity → group baselines → reviewable alerts", status)
    if str(opts["view"]).startswith("Real barn photo") and photo is None:
        st.warning("No barn photograph found. Save one as `barn_camera.jpg` next to app.py (or in `data/`), "
                   "or upload it under Governance → “Barn photo plate”. Falling back to the procedural camera for now.")
    left, right = st.columns([0.66, 0.34], gap="large")
    with left:
        ph = st.empty()
        frame = s.last_frame if s.last_frame is not None else render(sim, tr, opts)
        if str(opts["view"]).startswith("Real barn photo") and photo is not None:
            cap = (f"Operator photo plate · {os.path.basename(photo['path'])} · frozen reference boxes belong to the plate; "
                   f"moving boxes / pose / trails are the live synthetic tracker")
        else:
            cap = f"{PENS[pen]['barn']} · {PENS[pen]['camera']} · procedurally rendered synthetic footage (CC0, no real animals)"
        ph.image(frame, caption=cap)
        c1, c2, c3, c4 = st.columns([1, 1.15, 1, 1.15])
        with c1:
            if st.button("⏭ Step +30 min", use_container_width=True, disabled=s.running): s.step_req = True
        with c2:
            if st.button("📷 Original image", use_container_width=True, type="primary"):
                clean = dict(opts); clean.update(boxes=False, pose=False, trails=False, zones=False, classes=False)
                s.clean_shot = frame_png(render(sim, tr, clean, small=False, hud=False))
                audit(res.store, "original_frame_export", f"pen {pen} {fmt_clock(sim.minutes)} view={opts['view']}")
        with c3:
            if st.button("🖼 Annotated", use_container_width=True):
                s.snapshot = frame_png(s.last_frame if s.last_frame is not None else frame)
        with c4:
            if sim.scenario and st.button("⏹ End scenario", use_container_width=True): sim.end_scenario()
        if s.clean_shot:
            with st.container(border=True):
                st.markdown("**📷 Original frame** — every overlay and the HUD removed · 1024×576 PNG "
                            + ("(your photograph, untouched)" if str(opts['view']).startswith('Real barn photo') and photo else "(clean synthetic render, CC0)"))
                st.image(s.clean_shot)
                d1, d2 = st.columns([1.4, 1])
                with d1:
                    st.download_button("⬇ Download original image (PNG)", s.clean_shot,
                                       file_name=f"herdsense_original_pen{pen}_{sim.tick}.png",
                                       mime="image/png", type="primary", use_container_width=True)
                with d2:
                    if st.button("✕ Clear", use_container_width=True): s.clean_shot = None; st.rerun()
        if s.snapshot:
            st.download_button("⬇ Download annotated snapshot (PNG)", s.snapshot,
                               file_name=f"herdsense_annotated_pen{pen}.png", mime="image/png")
        st.markdown(f'<div class="hs-event">▸ {sim.event}</div>', unsafe_allow_html=True)
        tab1, tab2 = st.tabs(["🐄 Active tracks", "📉 Rolling windows vs baseline"])
        with tab1:
            rows = []
            for t in tr.tracks:
                if not t.confirmed: continue
                c = center(t.box)
                a = min(sim.animals, key=lambda z: (z.x - c[0]) ** 2 + (z.y - c[1]) ** 2)
                rows.append({"Track": f"T{t.id:02d}", "Activity (pred)": CLASS_NAMES[a.pred],
                             "Confidence": round(a.conf, 2), "Zone": zone_of(a.x, a.y, sim.lay),
                             "Speed px/tick": round(float(np.linalg.norm(t.vel)), 2), "Frames": t.hits})
            show_df(pd.DataFrame(rows) if rows else pd.DataFrame([{"Track": "—", "Activity (pred)": "acquiring…"}]), height=250)
            st.caption("Ephemeral session IDs — group + zone reporting only, never identity.")
        with tab2:
            wdf = pd.DataFrame(res.store.q("SELECT ts,hour,activity,rest,feed,water FROM windows WHERE pen=? AND source='live' ORDER BY ts DESC LIMIT 40", (pen,)))
            if len(wdf):
                wdf = wdf.iloc[::-1].reset_index(drop=True)
                med = np.array([res.baselines[pen][int(h)]["activity"][0] for h in wdf.hour])
                band = np.array([1.5 * 1.4826 * res.baselines[pen][int(h)]["activity"][1] for h in wdf.hour])
                fig = go.Figure()
                fig.add_trace(go.Scatter(y=med + band, mode="lines", line=dict(width=0), showlegend=False))
                fig.add_trace(go.Scatter(y=med - band, mode="lines", line=dict(width=0), fill="tonexty",
                                         fillcolor="rgba(143,209,79,.12)", name="baseline band"))
                fig.add_trace(go.Scatter(y=wdf.activity, name="Activity index", line=dict(color="#F2B33D", width=2.5)))
                fig.add_trace(go.Scatter(y=wdf.rest, name="Resting fraction", line=dict(color="#8FD14F", width=2, dash="dot")))
                fig.add_trace(go.Scatter(y=wdf.feed, name="Feed presence", line=dict(color="#4CC3FF", width=2, dash="dot")))
                fig_layout(fig, "Live group metrics · hour-of-day baseline band", 280)
                show_fig(fig)
            else:
                st.info("Windows appear within seconds of simulation.")
    with right:
        mets = group_metrics(sim); h = hour_of(sim.minutes); base = res.baselines[pen][h]
        with st.container(border=True):
            st.markdown("**Herd now**")
            a1, a2 = st.columns(2)
            a1.metric("Activity index", f"{mets['activity']:.2f}", f"{mets['activity']-base['activity'][0]:+.2f} vs base", delta_color="off")
            a2.metric("Resting", f"{mets['rest']*100:.0f}%", f"{(mets['rest']-base['rest'][0])*100:+.0f} pts", delta_color="off")
            a3, a4 = st.columns(2)
            a3.metric("At feed", f"{mets['feed']*100:.0f}%", f"{(mets['feed']-base['feed'][0])*100:+.0f} pts", delta_color="off")
            a4.metric("At water", f"{mets['water']*100:.0f}%", f"{(mets['water']-base['water'][0])*100:+.0f} pts", delta_color="off")
        cc = [0, 0, 0, 0]
        for a in sim.animals: cc[a.pred] += 1
        fig = go.Figure(go.Pie(labels=CLASS_NAMES, values=cc, hole=.62, marker=dict(colors=CLASS_COLORS),
                               textinfo="label+percent", textfont=dict(size=11)))
        fig_layout(fig, "Activity mix (classifier)", 250, showlegend=False)
        show_fig(fig)
        zc = {"feed": 0, "water": 0, "rest": 0, "alley": 0}
        for a in sim.animals: zc[zone_of(a.x, a.y, sim.lay)] += 1
        fig = go.Figure(go.Bar(x=list(zc.keys()), y=list(zc.values()),
                               marker_color=[ZONE_COLORS[k] for k in zc], text=list(zc.values()), textposition="outside"))
        fig_layout(fig, "Zone occupancy (head)", 220)
        show_fig(fig)
        with st.container(border=True):
            st.markdown("**🧪 Inject scenario** *(synthetic, labeled for evaluation)*")
            for kind in ("heat", "reduce", "disturb", "night", "isolate", "delivery"):
                spec = SCENARIOS[kind]
                if st.button(spec["label"], key=f"scen_{kind}", use_container_width=True, disabled=sim.scenario is not None):
                    sim.inject(kind)
                    s.events.append(f"🧪 {spec['label']} injected · expected outcome: {spec['expected']}")
                    audit(res.store, "scenario_inject", f"{kind} pen {pen}")
                st.caption(spec["note"])
    footer_note()
    return ph

# ---------------------------------------------------------------------------------- page: library
def page_library(res: SimpleNamespace, pen: str, opts: dict):
    hero("Video Library", "Upload & organize authorized barn footage · synthetic CC0 scenarios · consent-gated analysis")
    vet_banner()
    s = ss(); store = res.store
    left, right = st.columns([0.42, 0.58], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**⬆ Upload authorized footage**")
            with st.form("upload_form", clear_on_submit=True):
                f = st.file_uploader("Barn video (mp4 / avi / mov / mkv, ≤200 MB)", type=["mp4", "avi", "mov", "mkv"])
                barn = st.selectbox("Barn", ["Barn 2", "Barn 1", "Quarantine pen"])
                cam = st.selectbox("Camera", ["CAM-02 overhead", "CAM-01 side", "Handheld"])
                upen = st.selectbox("Pen", ["A", "B"], format_func=lambda p: PENS[p]["label"])
                uhour = st.slider("Recorded hour of day", 0, 23, 12)
                notes = st.text_input("Notes (optional)")
                consent = st.checkbox("I confirm this footage was recorded with farm authorization and appropriate consent, and I have the right to process it here.")
                ok = st.form_submit_button("Register & save", type="primary", use_container_width=True)
            if ok:
                if f is None: st.error("Choose a video file first.")
                elif not consent: st.error("Authorization consent is required before footage can be registered.")
                elif f.size > 200 * 1024 * 1024: st.error("File exceeds the 200 MB demo cap.")
                else:
                    os.makedirs(os.path.join(DATA_DIR, "uploads"), exist_ok=True)
                    vid = uid(); path = os.path.join(DATA_DIR, "uploads", f"{vid}_{f.name}")
                    with open(path, "wb") as fh: fh.write(f.getbuffer())
                    ins(store, "videos", (vid, f.name, barn, cam, upen, "upload", "operator-authorized", 1,
                                          now_iso(), path, 0, "registered", notes, "", uhour))
                    audit(store, "video_registered", f"{f.name} barn={barn} cam={cam} consent=1")
                    s.sel_video = vid
                    s.events.append(f"📼 Registered {f.name} — ready for analysis")
    with right:
        vids = store.q("SELECT * FROM videos ORDER BY uploaded_at DESC")
        kinds = st.multiselect("Kind", ["synthetic", "upload"], default=["synthetic", "upload"], key="lib_kind")
        c1, c2 = st.columns([1, 1.4])
        with c1: barn_f = st.selectbox("Barn filter", ["All"] + sorted({v["barn"] for v in vids}), key="lib_barn")
        with c2: search = st.text_input("Search filename / notes", key="lib_search")
        rows = [v for v in vids if v["kind"] in kinds and (barn_f == "All" or v["barn"] == barn_f)
                and (search.lower() in (v["name"] + (v["notes"] or "")).lower()) and v["status"] != "deleted"]
        show_df(pd.DataFrame([{"Name": v["name"], "Kind": v["kind"], "Barn": v["barn"], "Pen": v["pen"],
                               "License": v["license"], "Status": v["status"], "Registered": v["uploaded_at"][:16]}
                              for v in rows]) if rows else pd.DataFrame([{"Name": "no matches"}]), height=240)
        if rows:
            pick = st.selectbox("Open clip", [v["name"] for v in rows], key="lib_pick")
            s.sel_video = next(v["id"] for v in rows if v["name"] == pick)
    vid = s.sel_video
    row = store.q("SELECT * FROM videos WHERE id=?", (vid,)) if vid else []
    if row:
        v = row[0]
        with st.container(border=True):
            st.markdown(f"**🎞 {v['name']}** &nbsp; " + chip(v["kind"], "vio" if v["kind"] == "synthetic" else "info")
                        + chip(v["license"], "ok") + chip(f"consent {'✓' if v['consent'] else '✗'}", "ok" if v["consent"] else "bad")
                        + chip(v["status"], "warn"), unsafe_allow_html=True)
            st.caption(f"{v['barn']} · {v['camera']} · Pen {v['pen']} · recorded hour {v['hour']:02d}:00 · {v['notes'] or ''}")
            ph = st.empty()
            c1, c2, c3, c4 = st.columns(4)
            with c1: preview = st.button("▶ Preview", use_container_width=True)
            with c2: analyze = st.button("🔬 Analyze", use_container_width=True, disabled=v["kind"] != "upload")
            with c3:
                if st.button("🗑 Delete", use_container_width=True):
                    store.ex("UPDATE videos SET status='deleted' WHERE id=?", (vid,))
                    audit(store, "video_deleted", v["name"]); s.sel_video = None; st.rerun()
            with c4:
                if v["kind"] == "synthetic":
                    key = f"gif_{vid}"
                    if key not in s.gif_cache:
                        s.gif_cache[key] = frames_to_gif(capture_evidence(v["pen"], v["scenario"], n=24))
                    st.download_button("⬇ Clip GIF", s.gif_cache[key], file_name=v["name"].replace(".mp4", ".gif"),
                                       mime="image/gif", use_container_width=True)
            if preview:
                if v["kind"] == "synthetic":
                    frames = capture_evidence(v["pen"], v["scenario"], n=24)
                    for fr in frames: ph.image(fr); time.sleep(0.08)
                    ph.image(frames[-1], caption="Synthetic scenario preview · CC0")
                elif cv2 is not None and v["path"] and os.path.exists(v["path"]):
                    cap = cv2.VideoCapture(v["path"])
                    try:
                        for _ in range(24):
                            okf, fr = cap.read()
                            if not okf: break
                            ph.image(cv2.cvtColor(cv2.resize(fr, (SW * 2, SH * 2)), cv2.COLOR_BGR2RGB)); time.sleep(0.06)
                    finally:
                        cap.release()
                else:
                    st.warning("Preview unavailable (file missing or OpenCV not installed).")
            if analyze and v["kind"] == "upload":
                if cv2 is None: st.warning("OpenCV is required for uploaded-video analysis. Install opencv-python-headless.")
                elif not os.path.exists(v["path"]): st.error("Stored file missing (retention purge?).")
                else:
                    result = analyze_upload(v, res)
                    if result:
                        s.analysis[vid] = result
                        store.ex("UPDATE videos SET status=?, n_frames=? WHERE id=?", ("analyzed", result["frames"], vid))
                        audit(store, "video_analyzed", f"{v['name']} tracks={result['tracks']} alerts={result['alerts']}")
            if vid in s.analysis:
                r = s.analysis[vid]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Frames processed", r["frames"]); m2.metric("Tracks", r["tracks"])
                m3.metric("Windows", len(r["windows"])); m4.metric("Alerts raised", r["alerts"])
                wdf = pd.DataFrame(r["windows"])
                if len(wdf):
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(y=wdf.motion, name="Motion index", line=dict(color="#F2B33D", width=2.5)))
                    fig.add_trace(go.Scatter(y=wdf.rest, name="Low-motion fraction", line=dict(color="#8FD14F", width=2, dash="dot")))
                    fig.add_trace(go.Scatter(y=wdf.feed, name="Feed-zone presence", line=dict(color="#4CC3FF", width=2, dash="dot")))
                    fig_layout(fig, "Clip activity timeline (within-clip baseline)", 260)
                    show_fig(fig)
                    st.download_button("⬇ Analysis CSV", wdf.to_csv(index=False).encode(), file_name="clip_analysis.csv", mime="text/csv")
                st.caption("Uploaded clips use OpenCV motion proposals (demo-grade) and within-clip baselines; posture is unavailable, so activity labels are reduced-fidelity. Production: RTMPose (Apache-2.0) + licensed livestock pose data.")
    deleted = store.q("SELECT * FROM videos WHERE status='deleted' ORDER BY uploaded_at DESC LIMIT 1")
    if deleted and st.button(f"↩ Undo delete: {deleted[0]['name']}"):
        store.ex("UPDATE videos SET status='registered' WHERE id=?", (deleted[0]["id"],))
        audit(store, "video_restored", deleted[0]["name"]); st.rerun()
    footer_note()

def analyze_upload(v: dict, res: SimpleNamespace) -> Optional[dict]:
    cap = cv2.VideoCapture(v["path"])
    if not cap.isOpened():
        st.error("Could not decode this video container."); return None
    prog = st.progress(0.0, text="Analyzing motion proposals…")
    mog = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=36, detectShadows=False)
    kernel = np.ones((3, 3), np.uint8)
    tr = Tracker(scale=0.625); lay = layout(v["pen"])
    per_track: dict = {}; windows, evidence = [], []; alerts_n = 0
    total = int(min(400, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 400)); fi = 0
    try:
        while fi < total:
            okf, fr = cap.read()
            if not okf: break
            fr = cv2.resize(fr, (640, 360))
            mask = mog.apply(fr)
            if fi > 20:
                mask = cv2.threshold(mask, 25, 255, cv2.THRESH_BINARY)[1]
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                dets = []
                for c in cnts:
                    if cv2.contourArea(c) > 350:
                        x, y, w_, h_ = cv2.boundingRect(c); dets.append((x, y, x + w_, y + h_))
                tracks = tr.update(dets)
                for t in tracks:
                    if not t.confirmed: continue
                    c = center(t.box)
                    rec = per_track.setdefault(t.id, {"prev": c, "sp": 0.0, "n": 0,
                                                      "z": {"feed": 0, "water": 0, "rest": 0, "alley": 0}})
                    sp = float(np.linalg.norm(c - rec["prev"])); rec["prev"] = c
                    rec["sp"] += sp; rec["n"] += 1
                    rec["z"][zone_of(c[0] / 640 * W, c[1] / 360 * H, lay)] += 1
                if fi % 45 == 0:
                    evidence.append(cv2.cvtColor(cv2.resize(fr, (SW, SH)), cv2.COLOR_BGR2RGB))
                if fi % 30 == 0 and per_track:
                    motion = float(np.mean([r["sp"] / max(1, r["n"]) for r in per_track.values()])) / 6.4
                    rest = float(np.mean([1.0 if r["sp"] / max(1, r["n"]) < 0.5 else 0.0 for r in per_track.values()]))
                    feed = float(np.mean([r["z"]["feed"] / max(1, r["n"]) for r in per_track.values()]))
                    water = float(np.mean([r["z"]["water"] / max(1, r["n"]) for r in per_track.values()]))
                    windows.append({"frame": fi, "motion": motion, "rest": rest, "feed": feed, "water": water})
                    for r in per_track.values():
                        r["sp"] = 0.0; r["n"] = 0; r["z"] = {k: 0 for k in r["z"]}
            fi += 1
            prog.progress(fi / total, text=f"Analyzing frame {fi}/{total}")
    finally:
        cap.release(); prog.empty()
    if len(windows) >= 4:
        arr = np.array([w["motion"] for w in windows])
        med = float(np.median(arr)); mad = max(0.02, float(np.median(np.abs(arr - med))))
        persist = 0
        for w in windows:
            z = (w["motion"] - med) / (1.4826 * mad)
            persist = persist + 1 if abs(z) > 3.0 else 0
            if persist >= 2 and alerts_n < 3:
                kind = "surge" if z > 0 else "low_movement"
                aid = uid()
                detail = (f"Within-clip deviation in uploaded footage '{v['name']}': motion index {w['motion']:.2f} "
                          f"vs clip median {med:.2f} (z={z:+.1f}). Demo-grade motion proposals — verify on site. {VET_LINE}")
                ins(res.store, "alerts", (aid, v["pen"], now_iso(), f"clip frame {w['frame']}", kind,
                                          "medium" if abs(z) < 5 else "high", "pending", float(abs(z)), detail,
                                          jdump({"activity": {"v": w["motion"], "b": med, "z": float(z)}}),
                                          None, "upload", None, None, None))
                ins_many(res.store, "alert_frames",
                         [(aid, i, frame_jpeg(Image.fromarray(f))) for i, f in enumerate(evidence[-12:])])
                alerts_n += 1; persist = 0
    if not per_track:
        st.warning("No reliable motion detected — clip may be static or low-contrast. No tracks were reported (honest abstention).")
    return {"frames": fi, "tracks": len(per_track), "windows": windows, "alerts": alerts_n}

# ---------------------------------------------------------------------------------- page: alerts
def alert_truth_map(store: Store) -> dict:
    scens = {r["id"]: r for r in store.q("SELECT * FROM scenarios")}
    out = {}
    for a in store.q("SELECT id,kind,scenario_id FROM alerts"):
        s = scens.get(a["scenario_id"])
        if s is None: out[a["id"]] = "FP"
        elif s["expected"] == "anomaly": out[a["id"]] = "TP" if a["kind"] in json.loads(s["kinds"]) else "FP"
        else: out[a["id"]] = "FP"
    return out

def page_alerts(res: SimpleNamespace, pen: str, opts: dict):
    hero("Welfare Alerts", "Reviewable queue with video evidence · acknowledge / dismiss / escalate to veterinarian")
    vet_banner()
    s = ss(); store = res.store
    alerts = store.q("SELECT * FROM alerts ORDER BY ts DESC LIMIT 200")
    truth = alert_truth_map(store)
    pend = sum(1 for a in alerts if a["status"] == "pending")
    fp = sum(1 for a in alerts if truth.get(a["id"]) == "FP")
    tp = sum(1 for a in alerts if truth.get(a["id"]) == "TP")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Pending", pend)
    m2.metric("Acknowledged", sum(1 for a in alerts if a["status"] == "acknowledged"))
    m3.metric("Escalated to vet", sum(1 for a in alerts if a["status"] == "escalated"))
    m4.metric("Dismissed", sum(1 for a in alerts if a["status"] == "dismissed"))
    m5.metric("Truth FP rate", f"{fp/max(1,tp+fp)*100:.0f}%", f"{fp} FP / {tp} TP", delta_color="off")
    c1, c2, c3, c4 = st.columns([1.3, 1, 0.8, 1.4])
    with c1: f_status = st.multiselect("Status", ["pending", "acknowledged", "escalated", "dismissed"],
                                      default=["pending", "acknowledged", "escalated"], key="filt_status")
    with c2: f_sev = st.multiselect("Severity", ["high", "medium", "low"], default=["high", "medium", "low"], key="filt_sev")
    with c3: f_pen = st.selectbox("Pen", ["Both", "A", "B"], key="filt_pen")
    with c4: f_search = st.text_input("Search kind / detail", key="filt_search")
    if st.button("✓ Acknowledge all pending · low severity"):
        n = 0
        for a in alerts:
            if a["status"] == "pending" and a["severity"] == "low":
                store.ex("UPDATE alerts SET status='acknowledged', reviewed_at=? WHERE id=?", (now_iso(), a["id"])); n += 1
        audit(store, "bulk_ack", f"{n} low-severity alerts"); st.rerun()
    if s.trash_alert and st.button(f"↩ Undo delete alert ({s.trash_alert['row']['kind']})"):
        r = s.trash_alert["row"]
        ins(store, "alerts", (r["id"], r["pen"], r["ts"], r["sim_ts"], r["kind"], r["severity"], r["status"],
                              r["z"], r["detail"], r["metrics"], r["scenario_id"], r["source"],
                              r["reviewed_at"], r["reviewer_note"], r["resolution"]))
        ins_many(store, "alert_frames", s.trash_alert["frames"])
        audit(store, "alert_restored", r["id"]); s.trash_alert = None; st.rerun()
    if s.sel_alert:
        row = store.q("SELECT * FROM alerts WHERE id=?", (s.sel_alert,))
        if not row: s.sel_alert = None
        else:
            a = row[0]
            frames = [bytes(r["jpeg"]) for r in store.q("SELECT jpeg FROM alert_frames WHERE alert_id=? ORDER BY idx", (a["id"],))]
            sev_kind = {"high": "bad", "medium": "warn", "low": "info"}[a["severity"]]
            with st.container(border=True):
                st.markdown(f"### {KINDS.get(a['kind'], {}).get('label', a['kind'])} · Pen {a['pen']} &nbsp; "
                            + chip(a["severity"], sev_kind) + chip(a["status"], "ok" if a["status"] != "pending" else "warn")
                            + chip(f"z = {a['z']:.1f}", "vio")
                            + chip(truth.get(a["id"], "?") + " vs scenario truth", "ok" if truth.get(a["id"]) == "TP" else "bad")
                            + chip(a["source"], "info"), unsafe_allow_html=True)
                st.caption(f"{a['ts'][:16]} · sim {a['sim_ts']}")
                st.write(a["detail"])
                if frames:
                    strip = st.columns(6)
                    for col, i in zip(strip, np.linspace(0, len(frames) - 1, 6).astype(int)):
                        col.image(Image.open(io.BytesIO(frames[i])))
                    ph = st.empty()
                    c1, c2, _ = st.columns([1, 1, 2])
                    with c1:
                        if st.button("▶ Replay evidence", key=f"replay_{a['id']}", use_container_width=True):
                            for fb in frames: ph.image(Image.open(io.BytesIO(fb))); time.sleep(0.09)
                            ph.image(Image.open(io.BytesIO(frames[-1])), caption="Evidence replay complete")
                    with c2:
                        if a["id"] not in s.gif_cache:
                            s.gif_cache[a["id"]] = frames_to_gif([np.asarray(Image.open(io.BytesIO(fb)).convert("RGB")) for fb in frames])
                        st.download_button("⬇ Evidence GIF", s.gif_cache[a["id"]], file_name=f"evidence_{a['id']}.gif",
                                           mime="image/gif", use_container_width=True)
                try:
                    zm = json.loads(a["metrics"])
                    fig = go.Figure(go.Bar(x=list(zm.keys()), y=[v["z"] for v in zm.values()],
                                           marker_color=["#FF5D5D" if abs(v["z"]) > 3 else "#4CC3FF" for v in zm.values()],
                                           text=[f"{v['z']:+.1f}" for v in zm.values()], textposition="outside"))
                    fig.add_hline(y=3, line_dash="dot", line_color="#F2B33D")
                    fig.add_hline(y=-3, line_dash="dot", line_color="#F2B33D")
                    fig_layout(fig, "Metric deviations vs hour-of-day baseline (robust z)", 240)
                    show_fig(fig)
                except Exception:
                    pass
                note = st.text_area("Reviewer note", value=a["reviewer_note"] or "", key=f"note_{a['id']}")
                reason = st.selectbox("Dismissal reason", ["Benign transient — feed delivery", "Benign transient — management event",
                                                           "Camera / lighting artifact", "Other (explain in note)"], key=f"reason_{a['id']}")
                b1, b2, b3, b4, b5, b6 = st.columns(6)
                with b1:
                    if st.button("💾 Save note", use_container_width=True):
                        store.ex("UPDATE alerts SET reviewer_note=? WHERE id=?", (note, a["id"]))
                        audit(store, "note_saved", a["id"]); st.rerun()
                with b2:
                    if st.button("✓ Acknowledge", use_container_width=True):
                        store.ex("UPDATE alerts SET status='acknowledged', reviewed_at=?, reviewer_note=? WHERE id=?", (now_iso(), note, a["id"]))
                        audit(store, "acknowledge", a["id"]); st.rerun()
                with b3:
                    if st.button("✗ Dismiss", use_container_width=True):
                        store.ex("UPDATE alerts SET status='dismissed', reviewed_at=?, resolution=?, reviewer_note=? WHERE id=?",
                                 (now_iso(), reason, note, a["id"]))
                        audit(store, "dismiss", f"{a['id']} · {reason}"); st.rerun()
                with b4:
                    if st.button("⚕ Escalate to vet", type="primary", use_container_width=True):
                        vn = (note + "\n" if note else "") + "Referred for licensed veterinary assessment (behavioral signal only — not a diagnosis)."
                        store.ex("UPDATE alerts SET status='escalated', reviewed_at=?, reviewer_note=? WHERE id=?", (now_iso(), vn, a["id"]))
                        audit(store, "escalate_vet", a["id"]); st.rerun()
                with b5:
                    if a["status"] != "pending" and st.button("↩ Reopen", use_container_width=True):
                        store.ex("UPDATE alerts SET status='pending', reviewed_at=NULL, resolution=NULL WHERE id=?", (a["id"],))
                        audit(store, "reopen", a["id"]); st.rerun()
                with b6:
                    if st.button("🗑 Delete", use_container_width=True):
                        s.trash_alert = {"row": a, "frames": [(a["id"], i, fb) for i, fb in enumerate(frames)]}
                        store.ex("DELETE FROM alert_frames WHERE alert_id=?", (a["id"],))
                        store.ex("DELETE FROM alerts WHERE id=?", (a["id"],))
                        audit(store, "alert_deleted", a["id"]); s.sel_alert = None; st.rerun()
    shown = [a for a in alerts if a["status"] in f_status and a["severity"] in f_sev
             and (f_pen == "Both" or a["pen"] == f_pen) and (f_search.lower() in (a["kind"] + a["detail"]).lower())]
    st.markdown(f"**Queue · {len(shown)} shown**")
    for a in shown[:40]:
        sev_kind = {"high": "bad", "medium": "warn", "low": "info"}[a["severity"]]
        with st.container(border=True):
            c1, c2 = st.columns([0.72, 0.28])
            with c1:
                st.markdown(f"**{KINDS.get(a['kind'], {}).get('label', a['kind'])}** · Pen {a['pen']} · {a['ts'][:16]} &nbsp; "
                            + chip(a["severity"], sev_kind) + chip(a["status"], "warn" if a["status"] == "pending" else "ok")
                            + chip(f"z {a['z']:.1f}", "vio")
                            + chip(truth.get(a["id"], "?"), "ok" if truth.get(a["id"]) == "TP" else "bad"), unsafe_allow_html=True)
                st.caption(a["detail"][:170] + "…")
            with c2:
                b1, b2, b3 = st.columns(3)
                with b1:
                    if st.button("Review", key=f"sel_{a['id']}", use_container_width=True):
                        s.sel_alert = a["id"]; st.rerun()
                with b2:
                    if a["status"] == "pending" and st.button("✓", key=f"ack_{a['id']}", use_container_width=True, help="Acknowledge"):
                        store.ex("UPDATE alerts SET status='acknowledged', reviewed_at=? WHERE id=?", (now_iso(), a["id"]))
                        audit(store, "acknowledge", a["id"]); st.rerun()
                with b3:
                    if st.button("⚕", key=f"esc_{a['id']}", use_container_width=True, help="Escalate to veterinarian"):
                        store.ex("UPDATE alerts SET status='escalated', reviewed_at=?, reviewer_note=? WHERE id=?",
                                 (now_iso(), "Referred for licensed veterinary assessment (behavioral signal only).", a["id"]))
                        audit(store, "escalate_vet", a["id"]); st.rerun()
    footer_note()

# ---------------------------------------------------------------------------------- page: trends
def page_trends(res: SimpleNamespace, pen: str, opts: dict):
    hero("Herd Trends", "Group-level history · hour-of-day baselines · anomaly episodes · never individual identities")
    store = res.store
    c1, c2, c3, c4 = st.columns(4)
    with c1: days = st.selectbox("Range (days)", [7, 14, 30], index=2, key="tr_range")
    with c2: tpen = st.selectbox("Pen", ["Both", "A", "B"], key="tr_pen")
    with c3: st.toggle("Live refresh", False, key="tr_live_w")
    with c4: st.button("↻ Refresh", use_container_width=True)
    cutoff = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
    pens = ["A", "B"] if tpen == "Both" else [tpen]
    df = pd.DataFrame(store.q("SELECT * FROM windows WHERE ts>? ORDER BY ts", (cutoff,)))
    df = df[df.pen.isin(pens)] if len(df) else df
    if not len(df):
        st.info("No windows in range."); return
    df["ts"] = pd.to_datetime(df.ts)
    al = pd.DataFrame(store.q("SELECT * FROM alerts WHERE ts>?", (cutoff,)))
    if len(al):
        al["ts"] = pd.to_datetime(al.ts); al = al[al.pen.isin(pens)]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Mean activity index", f"{df.activity.mean():.2f}")
    k2.metric("Mean resting fraction", f"{df.rest.mean()*100:.0f}%")
    k3.metric("Alerts in range", len(al))
    mad = max(.02, float((df.activity - df.activity.median()).abs().median()))
    k4.metric("Anomaly hours (|z|>3)", int((np.abs((df.activity - df.activity.median()) / (1.4826 * mad)) > 3).sum()))
    fig = go.Figure()
    for p, col in zip(pens, ["#F2B33D", "#4CC3FF"]):
        sub = df[df.pen == p].set_index("ts").activity.resample("3h").mean()
        fig.add_trace(go.Scatter(x=sub.index, y=sub.values, name=f"Pen {p} activity (3h mean)", line=dict(color=col, width=2.2)))
    if len(al):
        fig.add_trace(go.Scatter(x=al.ts, y=[df.activity.max() * 1.02] * len(al), mode="markers", name="Alert raised",
                                 marker=dict(color="#FF5D5D", symbol="diamond", size=9),
                                 text=al.kind + " · " + al.severity, hoverinfo="text+x"))
    sc = pd.DataFrame(store.q("SELECT * FROM scenarios WHERE started_at>?", (cutoff,)))
    if len(sc):
        for _, r in sc.iterrows():
            if r["pen"] in pens and r["expected"] == "anomaly":
                fig.add_vrect(x0=r["started_at"], x1=r["ended_at"] or now_iso(), fillcolor="#F2B33D", opacity=0.07, line_width=0)
    fig_layout(fig, "Activity index · shaded bands = labeled anomaly scenarios", 330)
    show_fig(fig)
    daily = df.assign(date=df.ts.dt.date).groupby(["date", "pen"])[["rest", "feed", "water"]].mean().reset_index()
    fig = go.Figure()
    for m, col, nm in [("rest", "#8FD14F", "Resting"), ("feed", "#4CC3FF", "Feed presence"), ("water", "#9D8CFF", "Water presence")]:
        sub = daily[daily.pen == pens[0]]
        fig.add_trace(go.Scatter(x=sub.date, y=sub[m], name=nm, stackgroup="one", line=dict(color=col, width=1.5)))
    fig_layout(fig, f"Daily behavioral budget · Pen {pens[0]}", 280)
    show_fig(fig)
    hp = df[df.pen == pens[0]].copy()
    hp["date"] = hp.ts.dt.strftime("%m-%d")
    piv = hp.pivot_table(index="hour", columns="date", values="activity", aggfunc="mean").fillna(0)
    fig = go.Figure(go.Heatmap(z=piv.values, x=list(piv.columns), y=list(piv.index), colorscale=HEAT_SCALE,
                               colorbar=dict(title="activity")))
    fig_layout(fig, f"Hour-of-day activity heatmap · Pen {pens[0]} (diurnal rhythm)", 340,
               yaxis=dict(autorange="reversed", gridcolor="#2E2820"))
    show_fig(fig)
    if len(al):
        st.markdown("**Alert history in range**")
        show_df(al[["ts", "pen", "kind", "severity", "status", "z"]].assign(ts=al.ts.dt.strftime("%m-%d %H:%M"), z=al.z.round(1)), height=220)
    footer_note()

# ---------------------------------------------------------------------------------- page: evaluation
def compute_alert_outcomes(store: Store) -> dict:
    scens = store.q("SELECT * FROM scenarios")
    alerts = store.q("SELECT id,kind,scenario_id,pen FROM alerts")
    by_sc: dict = {}; tp = fp = 0
    for a in alerts:
        s = next((x for x in scens if x["id"] == a["scenario_id"]), None)
        if s is None: fp += 1; continue
        by_sc.setdefault(s["id"], []).append(a)
        if s["expected"] == "anomaly" and a["kind"] in json.loads(s["kinds"]): tp += 1
        else: fp += 1
    fn = 0
    for s in scens:
        if s["expected"] == "anomaly" and s["ended_at"] and not any(
                a["kind"] in json.loads(s["kinds"]) for a in by_sc.get(s["id"], [])): fn += 1
    return {"tp": tp, "fp": fp, "fn": fn, "fpr": fp / max(1, tp + fp),
            "precision": tp / max(1, tp + fp), "sensitivity": tp / max(1, tp + fn), "by_sc": by_sc}

def page_eval(res: SimpleNamespace, pen: str, opts: dict):
    hero("Evaluation", "Synthetic-ground-truth benchmarking · detection · tracking continuity · activity classification · alert false positives")
    st.caption("All metrics are computed against synthetic ground truth in this demo. They validate the pipeline, not real-world clinical performance. External benchmarks (MOT-style protocols, licensed animal-pose datasets) are the production next step.")
    s = ss(); store = res.store; evs = s.evs
    det_tp = sum(e["det_tp"] for e in evs.values()); det_fp = sum(e["det_fp"] for e in evs.values()); det_fn = sum(e["det_fn"] for e in evs.values())
    prec = det_tp / max(1, det_tp + det_fp); rec = det_tp / max(1, det_tp + det_fn); f1 = 2 * prec * rec / max(1e-9, prec + rec)
    tf_truth = sum(e["tf_truth"] for e in evs.values()); tf_match = sum(e["tf_matched"] for e in evs.values())
    frames = sum(e["frames"] for e in evs.values()); sw = sum(e["sw"] for e in evs.values())
    merged_map: dict = {}
    for e in evs.values():
        for t, votes in e["map"].items():
            merged_map.setdefault(t, {})
            for u, c in votes.items(): merged_map[t][u] = merged_map[t].get(u, 0) + c
    conf = np.sum([np.array(e["conf"]) for e in evs.values()], axis=0)
    acc = float(np.trace(conf) / max(1, conf.sum()))
    out = compute_alert_outcomes(store)
    lat_p95 = float(np.percentile(list(s.lat), 95)) if s.lat else 0.0
    info = res.clf["info"]
    actual = {"Detection F1": f1, "Detection precision": prec, "Detection recall": rec,
              "Track continuity": tf_match / max(1, tf_truth), "ID switches / 1k frames": sw / max(1, frames) * 1000,
              "IDF1": idf1_from_map(merged_map, tf_truth), "Activity accuracy": acc,
              "Activity macro F1": macro_f1(conf) if conf.sum() else 0.0, "Holdout ECE": info["ece"],
              "Alert false-positive rate": out["fpr"], "Alert sensitivity": out["sensitivity"],
              "Frame latency p95 (ms)": lat_p95}
    metric_rows = []
    for name, (target, direction) in TARGETS.items():
        v = actual[name]
        ok = v >= target if direction == "ge" else v <= target
        metric_rows.append({"Metric": name, "Actual": round(float(v), 3), "Target": target,
                            "Status": "✅ pass" if ok else "⚠️ review"})
    show_df(pd.DataFrame(metric_rows), height=380)
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**Detection & tracking (live, vs synthetic truth)**")
            show_df(pd.DataFrame([
                {"Metric": "Detections TP / FP / FN", "Value": f"{det_tp} / {det_fp} / {det_fn}"},
                {"Metric": "Evaluated frames", "Value": frames},
                {"Metric": "ID switches (total)", "Value": sw},
                {"Metric": "Track frames matched / truth frames", "Value": f"{tf_match} / {tf_truth}"},
                {"Metric": "Classifier windows scored", "Value": sum(e['cls_n'] for e in evs.values())},
                {"Metric": "Mean / p95 frame latency (ms)", "Value": f"{np.mean(list(s.lat)) if s.lat else 0:.1f} / {lat_p95:.1f}"},
                {"Metric": "Evidence ring RAM (approx MB)", "Value": f"{sum(len(r) for r in s.rings.values())*SW*SH*3/1e6:.1f}"},
            ]))
            if s.lat:
                fig = go.Figure(go.Histogram(x=list(s.lat), nbinsx=30, marker_color="#4CC3FF"))
                fig_layout(fig, "Frame latency distribution (ms)", 230)
                show_fig(fig)
    with right:
        with st.container(border=True):
            st.markdown("**Activity classification · confusion (truth × prediction)**")
            fig = go.Figure(go.Heatmap(z=conf, x=CLASS_NAMES, y=CLASS_NAMES, colorscale=HEAT_SCALE,
                                       text=conf, texttemplate="%{text}"))
            fig_layout(fig, height=300, yaxis=dict(autorange="reversed", gridcolor="#2E2820"))
            show_fig(fig)
            pc = []
            for c in range(4):
                tp_c = conf[c, c]; p_c = tp_c / max(1, conf[:, c].sum()); r_c = tp_c / max(1, conf[c, :].sum())
                pc.append({"Class": CLASS_NAMES[c], "Precision": round(p_c, 3), "Recall": round(r_c, 3),
                           "F1": round(2 * p_c * r_c / max(1e-9, p_c + r_c), 3), "Support": int(conf[c, :].sum())})
            show_df(pd.DataFrame(pc))
            st.caption(f"Holdout (synthetic): accuracy {info['acc']:.3f} · macro F1 {info['f1']:.3f} · ECE {info['ece']:.3f} · trainer: {info['backend']}")
    with st.container(border=True):
        st.markdown("**Alert outcomes vs labeled scenarios**")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("True positives", out["tp"]); m2.metric("False positives", out["fp"]); m3.metric("Missed scenarios", out["fn"])
        m4.metric("Alert precision", f"{out['precision']:.2f}"); m5.metric("Sensitivity", f"{out['sensitivity']:.2f}")
        sc = store.q("SELECT * FROM scenarios ORDER BY started_at DESC LIMIT 30")
        sc_rows = []
        for r in sc:
            linked = out["by_sc"].get(r["id"], [])
            kinds_hit = [a["kind"] for a in linked]
            expected = r["expected"]
            result = ("TP" if any(k in json.loads(r["kinds"]) for k in kinds_hit) else ("missed" if r["ended_at"] else "running")) \
                if expected == "anomaly" else ("FP!" if linked else "correctly silent")
            sc_rows.append({"Scenario": SCENARIOS[r["kind"]]["label"], "Pen": r["pen"], "Expected": expected,
                            "Alerts": len(linked), "Outcome": result, "Started": r["started_at"][:16]})
        show_df(pd.DataFrame(sc_rows) if sc_rows else pd.DataFrame([{"Scenario": "none yet"}]), height=260)
        st.caption("'Single animal isolated' is expected to stay silent at group level — a documented sensitivity limitation of group baselines, not a bug.")
    sub = []
    for p in ("A", "B"):
        e = evs[p]
        p_ = e["det_tp"] / max(1, e["det_tp"] + e["det_fp"]); r_ = e["det_tp"] / max(1, e["det_tp"] + e["det_fn"])
        c_ = np.array(e["conf"])
        sub.append({"Pen": p, "Det F1": round(2 * p_ * r_ / max(1e-9, p_ + r_), 3),
                    "Continuity": round(e["tf_matched"] / max(1, e["tf_truth"]), 3),
                    "ID switches": e["sw"], "Activity acc": round(float(np.trace(c_) / max(1, c_.sum())), 3)})
    st.markdown("**Subgroup performance (per pen)**"); show_df(pd.DataFrame(sub))
    report = {"generated": now_iso(), "seed": s.seed, "targets": {k: v[0] for k, v in TARGETS.items()},
              "actual": {k: float(v) for k, v in actual.items()},
              "alert_outcomes": {k: out[k] for k in ("tp", "fp", "fn", "fpr", "precision", "sensitivity")},
              "classifier_holdout": info, "subgroup": sub, "note": "Synthetic ground truth only. " + VET_LINE}
    c1, c2, c3 = st.columns([1, 1, 1.4])
    with c1: st.download_button("⬇ Report JSON", jdump(report), file_name="herdsense_eval.json", mime="application/json", use_container_width=True)
    with c2: st.download_button("⬇ Scenarios CSV", pd.DataFrame(sc_rows).to_csv(index=False).encode() if sc_rows else b"",
                                file_name="herdsense_scenarios.csv", mime="text/csv", use_container_width=True)
    with c3:
        if st.button("↺ Reset runtime counters", use_container_width=True):
            for p in ("A", "B"):
                s.evs[p] = empty_eval()
                store.ex("UPDATE eval_state SET js=? WHERE pen=?", (jdump(empty_eval()), p))
            s.lat.clear(); audit(store, "eval_reset", "runtime counters cleared"); st.rerun()
    footer_note()

# ---------------------------------------------------------------------------------- page: governance
def page_governance(res: SimpleNamespace, pen: str, opts: dict):
    hero("Governance & Data", "Consent registry · retention · audit trail · license inventory · production architecture")
    vet_banner()
    store = res.store
    tabs = st.tabs(["🔐 Policy & consent", "📜 Licenses", "🏗 Architecture", "🧾 Audit & retention", "📦 Export"])
    with tabs[0]:
        with st.container(border=True):
            st.markdown("""
**Operating policy**
- **Purpose limitation** — group-level welfare *signals* only. No diagnosis of disease or pain is made or implied.
- **Veterinary gate** — every health-relevant alert routes to a licensed veterinarian; escalation is a first-class workflow state.
- **No individual identification** — track IDs are session-ephemeral; ear-tag OCR and biometric re-ID are intentionally not implemented. Alerts reference *group + zone*.
- **Consent-gated ingest** — uploads and photo plates require explicit rights/consent confirmation and are logged.
- **Human oversight** — alerts are reviewable with video evidence; dismissals require a reason; every action is audited.
- **Synthetic-first evaluation** — the procedural camera is a CC0 render with known ground truth, so false-positive rates are measurable without filming real animals.
""")
        vids = store.q("SELECT name,barn,camera,pen,kind,license,consent,uploaded_at,status FROM videos ORDER BY uploaded_at DESC")
        st.markdown("**Consent & footage registry**")
        show_df(pd.DataFrame(vids) if vids else pd.DataFrame([{"info": "empty"}]), height=220)

        st.markdown("**📷 Barn photo plate (optional, operator-provided)**")
        cur = find_photo_path()
        consent_row = store.q("SELECT v FROM meta WHERE k='photo_consent'")
        st.caption(f"Current plate: {cur or 'none — procedural camera in use'} · "
                   f"rights/consent recorded: {'yes @ ' + consent_row[0]['v'][:16] if consent_row else 'not recorded'}")
        with st.form("photo_form"):
            pf = st.file_uploader("Barn photograph (jpg / png / webp)", type=["jpg", "jpeg", "png", "webp"])
            pconsent = st.checkbox("I confirm I hold the rights and any required consent to use this photograph in this local demo, and it will not leave this machine.")
            save = st.form_submit_button("Save as camera plate", type="primary", use_container_width=True)
        if save:
            if pf is None:
                st.error("Choose a photograph first.")
            elif not pconsent:
                st.error("Rights/consent confirmation is required before a photograph can be used as a camera plate.")
            else:
                os.makedirs(DATA_DIR, exist_ok=True)
                dest = os.path.join(DATA_DIR, "barn_camera.png" if pf.name.lower().endswith(".png") else "barn_camera.jpg")
                with open(dest, "wb") as fh: fh.write(pf.getbuffer())
                store.ex("DELETE FROM meta WHERE k='photo_consent'")
                ins(store, "meta", ("photo_consent", now_iso()))
                get_photo_assets.clear()
                audit(store, "photo_plate_saved", f"{dest} consent=1")
                ss().events.append("📷 Barn photo plate saved — switch Camera view to “Real barn photo (plate)”.")
                st.rerun()
        st.caption("Alternatively drop the file as `barn_camera.jpg` next to app.py or in `data/` "
                   "(or set HERDSENSE_BARN_PHOTO). The plate is loaded from your local disk only; its frozen "
                   "reference boxes remain visible and are labeled as a frozen reference pass.")

        st.markdown("**Database** &nbsp; " + chip(store.mode, "ok" if store.mode == "postgresql" else "info") + chip(store.detail, "info"), unsafe_allow_html=True)
        st.code("set LIVESTOCK_DATABASE_URL=postgresql://user:pass@host:5432/herdsense\nstreamlit run app.py", language="bash")
    with tabs[1]:
        lic = [
            {"Asset": "Synthetic barn camera + scenarios (this demo)", "Type": "Data", "License": "CC0 · generated in-app", "Bundled": "Yes", "Note": "No real animals filmed."},
            {"Asset": "Operator barn photo plate", "Type": "Data", "License": "Operator-provided · rights confirmed in-app", "Bundled": "Local only", "Note": "Never redistributed; consent logged."},
            {"Asset": "APT-36K (animal pose)", "Type": "Dataset", "License": "Research terms — verify", "Bundled": "No", "Note": "Candidate for pose fine-tuning."},
            {"Asset": "Animal Kingdom", "Type": "Dataset", "License": "CC BY-NC 4.0", "Bundled": "No", "Note": "Non-commercial; verify attribution."},
            {"Asset": "COCO (animal categories)", "Type": "Dataset", "License": "CC BY 4.0 (annotations)", "Bundled": "No", "Note": "Images carry individual licenses."},
            {"Asset": "MOT17 (protocol reference)", "Type": "Benchmark", "License": "CC BY-NC-SA 3.0", "Bundled": "No", "Note": "Tracking metric methodology only."},
            {"Asset": "RTMPose / MMPose", "Type": "Model", "License": "Apache-2.0", "Bundled": "No", "Note": "Recommended production pose adapter."},
            {"Asset": "YOLOv8 / Ultralytics", "Type": "Model", "License": "AGPL-3.0", "Bundled": "No", "Note": "Copyleft — legal review before commercial use."},
            {"Asset": "ByteTrack", "Type": "Tracker", "License": "MIT", "Bundled": "No", "Note": "Association strategy reference."},
            {"Asset": "SLEAP", "Type": "Model", "License": "BSD-3-Clause", "Bundled": "No", "Note": "Alternative pose stack."},
            {"Asset": "Streamlit / Plotly / NumPy / pandas", "Type": "Library", "License": "Apache-2.0 / MIT / BSD", "Bundled": "Yes", "Note": "Permissive."},
            {"Asset": "OpenCV", "Type": "Library", "License": "Apache-2.0", "Bundled": "Yes", "Note": "Video decode + motion proposals."},
            {"Asset": "PyTorch", "Type": "Library", "License": "BSD-3-Clause", "Bundled": "Yes", "Note": "CPU activity classifier."},
            {"Asset": "Pillow", "Type": "Library", "License": "MIT-CMU", "Bundled": "Yes", "Note": "Camera render + GIF evidence."},
            {"Asset": "psycopg2", "Type": "Library", "License": "LGPL-3.0", "Bundled": "Optional", "Note": "PostgreSQL driver."},
        ]
        show_df(pd.DataFrame(lic), height=440)
        st.caption("Inventory is guidance, not legal advice. Verify every external license before production use; nothing external is redistributed here.")
    with tabs[2]:
        arch = [
            {"Demo module (this file)": "Consent-gated uploader + photo plate", "Production service": "FastAPI ingest API + presigned object storage + consent registry"},
            {"Demo module (this file)": "Procedural camera / photo plate / MOG2 proposals", "Production service": "OpenCV + PyTorch workers; RTMPose (Apache-2.0); licensed livestock datasets"},
            {"Demo module (this file)": "Greedy IoU tracker with lifecycle", "Production service": "ByteTrack-style MOT (MIT reference), Re-ID disabled by policy"},
            {"Demo module (this file)": "Windowed features + hour-of-day baselines", "Production service": "Streaming feature service; per-pen, per-hour robust baselines"},
            {"Demo module (this file)": "Ring buffer + alert queue + GIF evidence", "Production service": "Clip store (S3/MinIO) + review workflow + veterinary escalation"},
            {"Demo module (this file)": "SQLite fallback / optional PostgreSQL", "Production service": "PostgreSQL (portable schema) + retention jobs"},
            {"Demo module (this file)": "Streamlit reference UI", "Production service": "React dashboard consuming FastAPI; this UI is the interaction spec"},
            {"Demo module (this file)": "Built-in evaluation page", "Production service": "Benchmark harness + model registry + regression gates"},
        ]
        show_df(pd.DataFrame(arch), height=340)
    with tabs[3]:
        c1, c2 = st.columns(2)
        with c1:
            days = st.slider("Retention window (days)", 3, 90, 30, key="ret_days")
            if st.button("🧹 Purge data older than retention window", type="primary"):
                cutoff = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
                old = store.q("SELECT id FROM alerts WHERE ts<?", (cutoff,))
                for r in old: store.ex("DELETE FROM alert_frames WHERE alert_id=?", (r["id"],))
                store.ex("DELETE FROM alerts WHERE ts<?", (cutoff,))
                store.ex("DELETE FROM windows WHERE ts<?", (cutoff,))
                store.ex("DELETE FROM audit WHERE ts<?", (cutoff,))
                files = store.q("SELECT id,path FROM videos WHERE status='deleted' AND uploaded_at<?", (cutoff,))
                for r in files:
                    if r["path"] and os.path.exists(r["path"]):
                        try: os.remove(r["path"])
                        except OSError: pass
                    store.ex("DELETE FROM videos WHERE id=?", (r["id"],))
                audit(store, "retention_purge", f"cutoff {cutoff} · {len(old)} alerts · {len(files)} files")
                ss().events.append(f"🧹 Retention purge complete ({len(old)} alerts removed)")
                st.rerun()
        with c2:
            st.markdown("**Privacy controls**")
            st.markdown("- Ephemeral track IDs (reset on restart / herd reset)\n- Group + zone alert references only\n- No ear-tag / biometric re-identification\n- Consent required for every upload and photo plate\n- Full audit trail below")
        st.markdown("**Audit trail (latest 40)**")
        show_df(pd.DataFrame(store.q("SELECT ts,actor,action,detail FROM audit ORDER BY ts DESC LIMIT 40")), height=300)
    with tabs[4]:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for table in ("windows", "alerts", "scenarios", "videos", "audit"):
                z.writestr(f"{table}.csv", pd.DataFrame(store.q(f"SELECT * FROM {table}")).to_csv(index=False))
            z.writestr("eval_state.json", jdump(store.q("SELECT * FROM eval_state")))
            z.writestr("README.txt", f"HerdSense export · {now_iso()}\n{VET_LINE}\nTrack IDs are ephemeral; no individual animal identification is included.\nSynthetic demo data is CC0. Operator photo plates are NOT included in exports.")
        st.download_button("⬇ Export all data (ZIP of CSVs + JSON)", buf.getvalue(),
                           file_name="herdsense_export.zip", mime="application/zip", type="primary")
        st.caption("Exports exclude raw video, evidence frames and operator photographs; those stay on your machine under data/.")
    footer_note()

# ---------------------------------------------------------------------------------- main
def main():
    st.set_page_config(page_title="HerdSense · Livestock Behavior Observatory", page_icon="🐄",
                       layout="wide", initial_sidebar_state="expanded")
    inject_css()
    with st.spinner("Building the barn camera, calibrating baselines, training the activity model…"):
        res = get_resources()
    init_session(res)
    s = ss()
    while s.events: st.toast(s.events.popleft())
    page, pen, opts = sidebar(res)
    placeholder = None
    if page.startswith("🎥"): placeholder = page_live(res, pen, opts)
    elif page.startswith("📼"): page_library(res, pen, opts)
    elif page.startswith("🚨"): page_alerts(res, pen, opts)
    elif page.startswith("📈"): page_trends(res, pen, opts)
    elif page.startswith("🧪"): page_eval(res, pen, opts)
    else: page_governance(res, pen, opts)

    other = "B" if pen == "A" else "A"
    if s.step_req:
        advance_pen(pen, WINDOW, opts, res); advance_pen(other, WINDOW, opts, res)
        fr = render(s.sims[pen], s.trackers[pen], opts)
        s.last_frame = fr
        if placeholder is not None: placeholder.image(fr)
        s.step_req = False
    if s.running and page.startswith("🎥"):
        for _ in range(2):
            t0 = time.perf_counter()
            advance_pen(pen, int(opts["speed"]), opts, res)
            advance_pen(other, int(opts["speed"]), opts, res)
            fps = len(s.frame_times) / max(1e-6, (time.time() - s.frame_times[0])) if len(s.frame_times) > 1 else 0.0
            lat = float(np.mean(list(s.lat))) if s.lat else 0.0
            fr = render(s.sims[pen], s.trackers[pen], opts, fps=fps, lat=lat)
            s.last_frame = fr
            if placeholder is not None: placeholder.image(fr)
            s.lat.append((time.perf_counter() - t0) * 1000)
            s.frame_times.append(time.time())
            time.sleep(0.03)
        st.rerun()
    elif s.running and page.startswith("📈") and s.get("tr_live_w", False):
        advance_pen(pen, int(opts["speed"]) * 4, opts, res)
        advance_pen(other, int(opts["speed"]) * 4, opts, res)
        time.sleep(1.0); st.rerun()
    elif s.running:
        advance_pen(pen, int(opts["speed"]), opts, res)
        advance_pen(other, int(opts["speed"]), opts, res)

if __name__ == "__main__":
    main()