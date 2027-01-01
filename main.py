import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import os
from dotenv import load_dotenv

load_dotenv()
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from datetime import datetime

# ── MongoDB ───────────────────────────────────────────────────────────────────
try:
    from pymongo import MongoClient, DESCENDING

    _c = MongoClient(
        os.getenv("MONGO_URI"),
        serverSelectionTimeoutMS=2000
    )

    _c.server_info()

    _db = _c["electricity_analyzer"]

    col_state = _db["state_queries"]
    col_house = _db["household_queries"]

    col_state.create_index([("state", 1), ("ts", DESCENDING)])
    col_house.create_index([("ts", DESCENDING)])

    MONGO_ON = True

    print("MongoDB connected — database: electricity_analyzer")

except Exception as e:
    MONGO_ON = False
    col_state = col_house = None
    print(f"MongoDB offline: {e}")
# ── MongoDB helpers ───────────────────────────────────────────────────────────
def db_save_state(state, year, avg, max_, min_):
    if not MONGO_ON: return
    col_state.insert_one({
        "state": state, "year": year,
        "avg": round(avg, 2), "max": round(max_, 2), "min": round(min_, 2),
        "ts": datetime.now().isoformat()
    })

def db_save_house(inp, bill, grade):
    if not MONGO_ON: return
    doc = dict(inp)
    doc["predicted_bill"] = round(bill, 2)
    doc["grade"]          = grade
    doc["ts"]             = datetime.now().isoformat()
    col_house.insert_one(doc)

def db_get_state_history(limit=100):
    if not MONGO_ON: return []
    return list(col_state.find({}, {"_id": 0}).sort("ts", DESCENDING).limit(limit))

def db_get_house_history(limit=100):
    if not MONGO_ON: return []
    return list(col_house.find({}, {"_id": 0}).sort("ts", DESCENDING).limit(limit))

def db_get_state_avg(state):
    """Average predicted values across all saved queries for a state."""
    if not MONGO_ON: return None
    docs = list(col_state.find({"state": state}, {"avg": 1, "_id": 0}))
    if not docs: return None
    return round(sum(d["avg"] for d in docs) / len(docs), 2)

def db_delete_all():
    if not MONGO_ON: return 0, 0
    s = col_state.delete_many({}).deleted_count
    h = col_house.delete_many({}).deleted_count
    return s, h

def db_counts():
    if not MONGO_ON: return 0, 0
    return col_state.count_documents({}), col_house.count_documents({})

# ── Paths ─────────────────────────────────────────────────────────────────────
STATE_CSV = "Indias_Electricity_Consumption_Dataset.csv"
BILL_CSV = "electricity_bill_dataset.csv"

# ── Theme ─────────────────────────────────────────────────────────────────────
BG=     "#0d1b2a"; SIDEBAR="#1a2a3a"; CARD=  "#1e3348"
ACCENT= "#00d4ff"; GREEN=  "#00e5a0"; RED=   "#ff6b6b"
YELLOW= "#ffd166"; TEXT=   "#e8f4f8"; MUTED= "#8ab4c9"
ORANGE= "#f4a261"
APP_CLR = [ACCENT, GREEN, YELLOW, ORANGE, RED, "#c77dff"]

plt.rcParams.update({
    "figure.facecolor":BG,  "axes.facecolor":CARD,
    "axes.edgecolor":MUTED, "axes.labelcolor":TEXT,
    "axes.titlecolor":ACCENT,"xtick.color":MUTED,
    "ytick.color":MUTED,    "text.color":TEXT,
    "grid.color":SIDEBAR,   "axes.spines.top":False,
    "axes.spines.right":False,"legend.facecolor":CARD,
    "legend.labelcolor":TEXT,
})

BENCH = {
    "Fan":15, "Refrigerator":2, "AirConditioner":2,
    "Television":4, "Monitor":3, "MotorPump":1,
}
WATTS = {"Fan":75,"Refrigerator":150,"AirConditioner":1500,
         "Television":100,"Monitor":50,"MotorPump":750}


# ════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ════════════════════════════════════════════════════════════════════════════

def load_state_data():
    df = pd.read_csv(STATE_CSV)
    df["Dates"] = pd.to_datetime(df["Dates"], errors="coerce")
    df.dropna(subset=["Dates"], inplace=True)
    df["Year"] = df["Dates"].dt.year
    skip = {"Unnamed: 0","Dates","Year","Total Consumption",
            "DD","DNH","DVC","Essar steel","Pondy"}
    states = sorted([c for c in df.columns if c not in skip])
    years  = sorted(df["Year"].unique().astype(int).tolist())
    return df, states, years

def load_bill_data():
    return pd.read_csv(BILL_CSV)

def train_rf(bill_df):
    apps = ["Fan","Refrigerator","AirConditioner","Television","Monitor","MotorPump"]
    feat = apps + ["Month","MonthlyHours","TariffRate"]
    df   = bill_df.dropna(subset=feat+["ElectricityBill"]).copy()
    X, y = df[feat], df["ElectricityBill"]
    Xtr,Xte,ytr,yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=120, random_state=42)
    model.fit(Xtr, ytr)
    preds = model.predict(Xte)
    return model, round(r2_score(yte,preds),4), round(mean_absolute_error(yte,preds),1), feat


# ════════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ════════════════════════════════════════════════════════════════════════════
class App(tk.Tk):
    def __init__(self):
        super().__init__()

        
        self.status = tk.StringVar(value="Starting...")

        self.title("⚡ Electricity Consumption Analyzer")
        self.geometry("1400x860")
        self.configure(bg=BG)
        self.resizable(True, True)

        try:
            self.sdf, self.states, self.years = load_state_data()
        except FileNotFoundError:
            messagebox.showerror("Missing File", f"Not found:\n{STATE_CSV}")
            self.destroy(); return

        try:
            self.bdf = load_bill_data()
            self.rf_model, self.rf_r2, self.rf_mae, self.rf_feat = train_rf(self.bdf)
            self.ml_ready = True
        except FileNotFoundError:
            self.ml_ready = False

        self._build_ui()
    # ─── HEADER ───────────────────────────────────────────────────────────────
    def _build_ui(self):
        hdr = tk.Frame(self, bg=SIDEBAR, height=54)
        hdr.pack(fill="x"); hdr.pack_propagate(False)
        tk.Label(hdr, text="⚡  Electricity Consumption Analyzer — India",
                 bg=SIDEBAR, fg=ACCENT,
                 font=("Segoe UI",15,"bold")).pack(side="left", padx=20, pady=10)

        ml_txt = (f"🤖 ML Ready  R²={self.rf_r2}  MAE=₹{self.rf_mae}"
                  if self.ml_ready else "🤖 ML: bill CSV missing")
        tk.Label(hdr, text=ml_txt, bg=SIDEBAR,
                 fg=(GREEN if self.ml_ready else RED),
                 font=("Segoe UI",9)).pack(side="right", padx=8)

        mongo_lbl = "🟢 MongoDB Connected" if MONGO_ON else "🔴 MongoDB Offline"
        tk.Label(hdr, text=mongo_lbl, bg=SIDEBAR,
                 fg=(GREEN if MONGO_ON else RED),
                 font=("Segoe UI",9,"bold")).pack(side="right", padx=12)

        # Notebook
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        st = ttk.Style(); st.theme_use("clam")
        st.configure("TNotebook",       background=BG,      borderwidth=0)
        st.configure("TNotebook.Tab",   background=SIDEBAR, foreground=TEXT,
                     padding=[16,7],    font=("Segoe UI",10,"bold"))
        st.map("TNotebook.Tab",
               background=[("selected",ACCENT)],
               foreground=[("selected",BG)])
        st.configure("TCombobox", fieldbackground=CARD, background=CARD,
                     foreground=TEXT, arrowcolor=ACCENT, bordercolor=MUTED,
                     selectbackground=ACCENT)

        tab1 = tk.Frame(nb, bg=BG); nb.add(tab1, text="  🗺️  State Analysis  ")
        tab2 = tk.Frame(nb, bg=BG); nb.add(tab2, text="  🏠  Household Analyzer  ")
        tab3 = tk.Frame(nb, bg=BG); nb.add(tab3, text="  🗄️  MongoDB History  ")

        self._build_state_tab(tab1)
        self._build_house_tab(tab2)
        self._build_mongo_tab(tab3)

        
        tk.Label(self, textvariable=self.status, bg=CARD, fg=MUTED,
                 font=("Segoe UI",9), anchor="w").pack(
                 fill="x", side="bottom", ipady=4, padx=8)


    # ══════════════════════════════════════════════════════════
    #  TAB 1 — STATE ANALYSIS
    # ══════════════════════════════════════════════════════════

    def _build_state_tab(self, parent):
        ctrl = tk.Frame(parent, bg=SIDEBAR, width=230)
        ctrl.pack(side="left", fill="y"); ctrl.pack_propagate(False)

        def lbl(txt, bold=False):
            tk.Label(ctrl, text=txt, bg=SIDEBAR,
                     fg=(MUTED if not bold else TEXT),
                     font=("Segoe UI", 8 if not bold else 10,
                           "bold" if bold else "normal")).pack(
                     padx=16, anchor="w", pady=(10,2))

        lbl("SELECT STATE", True)
        self.sv_state = tk.StringVar(value=self.states[0])
        ttk.Combobox(ctrl, textvariable=self.sv_state, values=self.states,
                     state="readonly", width=23).pack(padx=16, pady=(0,6))

        lbl("SELECT YEAR", True)
        self.sv_year = tk.StringVar(value="All Years")
        ttk.Combobox(ctrl, textvariable=self.sv_year,
                     values=["All Years"]+[str(y) for y in self.years],
                     state="readonly", width=23).pack(padx=16, pady=(0,14))

        for txt, cmd, clr in [
            ("🔍  Analyze",        self._s_analyze,  ACCENT),
            ("📊  Line Graph",     self._s_line,      "#4cc9f0"),
            ("📈  Trend",          self._s_trend,     "#7b2d8b"),
            ("🗺️  Compare States", self._s_compare,  ORANGE),
        ]:
            tk.Button(ctrl, text=txt, bg=clr, fg=BG,
                      font=("Segoe UI",10,"bold"), relief="flat",
                      padx=8, pady=8, cursor="hand2", command=cmd
                      ).pack(fill="x", padx=14, pady=3)

        tk.Frame(ctrl, bg=CARD, height=1).pack(fill="x", padx=14, pady=12)
        lbl("DB LOG")
        self.s_dblog = tk.Text(ctrl, height=7, bg=CARD, fg=GREEN,
                               font=("Courier New",8), relief="flat",
                               state="disabled", wrap="word")
        self.s_dblog.pack(fill="x", padx=10, pady=4)
        self._slog("MongoDB: " + ("on ✓" if MONGO_ON else "offline"))

        right = tk.Frame(parent, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=8, pady=8)

        cards = tk.Frame(right, bg=BG)
        cards.pack(fill="x", pady=(0,8))
        self.s_stats = {}
        for i,(k,label,clr) in enumerate([
            ("avg","Avg (MU)",ACCENT),("max","Max (MU)",GREEN),
            ("min","Min (MU)",RED),   ("total","Total (MU)",YELLOW)]):
            c = tk.Frame(cards, bg=CARD,
                         highlightbackground=clr, highlightthickness=2)
            c.grid(row=0, column=i, padx=5, ipadx=12, ipady=8, sticky="ew")
            cards.columnconfigure(i, weight=1)
            tk.Label(c, text=label, bg=CARD, fg=MUTED,
                     font=("Segoe UI",9)).pack()
            v = tk.StringVar(value="—")
            self.s_stats[k] = v
            tk.Label(c, textvariable=v, bg=CARD, fg=clr,
                     font=("Segoe UI",17,"bold")).pack()

        self.s_graph = tk.Frame(right, bg=BG)
        self.s_graph.pack(fill="both", expand=True)
        tk.Label(self.s_graph,
                 text="📊\n\nSelect a state & year then click Analyze",
                 bg=BG, fg=MUTED, font=("Segoe UI",12),
                 justify="center").pack(expand=True)

    def _slog(self, m):
        self.s_dblog.config(state="normal")
        self.s_dblog.insert("end", m+"\n")
        self.s_dblog.see("end")
        self.s_dblog.config(state="disabled")

    def _s_embed(self, fig):
        for w in self.s_graph.winfo_children(): w.destroy()
        FigureCanvasTkAgg(fig, master=self.s_graph
                          ).get_tk_widget().pack(fill="both", expand=True)

    def _s_filtered(self):
        state = self.sv_state.get(); year = self.sv_year.get()
        d = self.sdf.copy()
        if year != "All Years": d = d[d["Year"]==int(year)]
        return d, state, year

    def _s_stats_update(self, s, state, year):
        self.s_stats["avg"].set(f"{s.mean():.1f}")
        self.s_stats["max"].set(f"{s.max():.1f}")
        self.s_stats["min"].set(f"{s.min():.1f}")
        self.s_stats["total"].set(f"{s.sum():.0f}")
        self.status.set(
            f"{state} | {year} | Avg:{s.mean():.1f} Max:{s.max():.1f} Min:{s.min():.1f} MU")
        db_save_state(state, year, s.mean(), s.max(), s.min())
        if MONGO_ON:
            self._slog(f"✅ Saved → {state} | {year}")
        else:
            self._slog(f"(offline) {state} | {year}")

    def _s_analyze(self):
        d, state, year = self._s_filtered()
        if state not in d.columns: return
        s = d[state].dropna()
        self._s_stats_update(s, state, year)
        fig, ax = plt.subplots(figsize=(10,4.5), facecolor=BG)
        if year == "All Years":
            yr   = d.groupby("Year")[state].mean()
            bars = ax.bar(yr.index.astype(str), yr.values,
                          color=ACCENT, edgecolor="none", width=0.6)
            ax.set_title(f"{state} — Yearly Avg Consumption (MU)")
        else:
            d["Month"] = d["Dates"].dt.month
            mo = d.groupby("Month")[state].mean()
            mn = ["Jan","Feb","Mar","Apr","May","Jun",
                  "Jul","Aug","Sep","Oct","Nov","Dec"]
            bars = ax.bar([mn[m-1] for m in mo.index], mo.values,
                          color=ACCENT, edgecolor="none", width=0.6)
            ax.set_title(f"{state} — Monthly Avg Consumption in {year} (MU)")
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.2,
                    f"{b.get_height():.0f}", ha="center", fontsize=8)
        ax.set_ylabel("MU"); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(pad=1.5); self._s_embed(fig)

    def _s_line(self):
        d, state, year = self._s_filtered()
        if state not in d.columns: return
        s = d[["Dates",state]].dropna()
        self._s_stats_update(s[state], state, year)
        fig, ax = plt.subplots(figsize=(10,4.5), facecolor=BG)
        ax.plot(s["Dates"], s[state], color=ACCENT, lw=1.2, alpha=0.9)
        ax.fill_between(s["Dates"], s[state], alpha=0.12, color=ACCENT)
        ax.axhline(s[state].mean(), color=YELLOW, ls="--", lw=1.3,
                   label=f"Avg {s[state].mean():.1f}")
        ax.axhline(s[state].max(),  color=GREEN,  ls=":",  lw=1,
                   label=f"Max {s[state].max():.1f}")
        ax.axhline(s[state].min(),  color=RED,    ls=":",  lw=1,
                   label=f"Min {s[state].min():.1f}")
        ax.set_title(f"{state} — Consumption Over Time")
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
        fig.tight_layout(pad=1.5); self._s_embed(fig)

    def _s_trend(self):
        d, state, _ = self._s_filtered()
        if state not in d.columns: return
        yr = d.groupby("Year")[state].mean()
        fig, (a1,a2) = plt.subplots(1,2, figsize=(10,4.5), facecolor=BG)
        a1.plot(yr.index, yr.values, marker="o", ms=5, color=ACCENT, lw=2)
        z = np.polyfit(yr.index, yr.values, 1); p = np.poly1d(z)
        a1.plot(yr.index, p(yr.index), "--", color=YELLOW, lw=1.5,
                label=f"Slope:{z[0]:.1f}")
        a1.set_title(f"{state} — Yearly Trend")
        a1.legend(fontsize=9); a1.grid(True, alpha=0.3)
        pct = yr.pct_change()*100
        a2.bar(pct.index, pct.values,
               color=[GREEN if v>=0 else RED for v in pct.values],
               edgecolor="none", width=0.6)
        a2.axhline(0, color=MUTED, lw=0.8)
        a2.set_title(f"{state} — YoY % Change")
        a2.grid(axis="y", alpha=0.3)
        fig.tight_layout(pad=1.5); self._s_embed(fig)

    def _s_compare(self):
        d, _, year = self._s_filtered()
        top = ["Delhi","Maharashtra","Gujarat","Tamil Nadu","UP",
               "Karnataka","Rajasthan","West Bengal","Andhra Pradesh","Punjab"]
        top  = [s for s in top if s in d.columns]
        avgs = dict(sorted({s: d[s].mean() for s in top}.items(),
                           key=lambda x: x[1], reverse=True))
        fig,(a1,a2) = plt.subplots(1,2, figsize=(10,4.5), facecolor=BG)
        bs = a1.barh(list(avgs.keys()), list(avgs.values()),
                     color=ACCENT, edgecolor="none", height=0.6)
        for b in bs:
            a1.text(b.get_width()+1, b.get_y()+b.get_height()/2,
                    f"{b.get_width():.0f}", va="center", fontsize=8)
        a1.set_title("State Comparison — Avg Daily (MU)")
        cols = [plt.cm.Set3(i/len(avgs)) for i in range(len(avgs))]
        a2.pie(list(avgs.values()), labels=list(avgs.keys()), colors=cols,
               autopct="%1.1f%%", startangle=90, textprops={"fontsize":8})
        a2.set_title("Share of Consumption")
        fig.tight_layout(pad=1.5); self._s_embed(fig)


    # ══════════════════════════════════════════════════════════
    #  TAB 2 — HOUSEHOLD ANALYZER
    # ══════════════════════════════════════════════════════════

    def _build_house_tab(self, parent):
        if not self.ml_ready:
            tk.Label(parent,
                     text="⚠️  electricity_bill_dataset.csv not found.",
                     bg=BG, fg=RED, font=("Segoe UI",13)).pack(expand=True)
            return

        ctrl = tk.Frame(parent, bg=SIDEBAR, width=270)
        ctrl.pack(side="left", fill="y"); ctrl.pack_propagate(False)

        tk.Label(ctrl, text="YOUR APPLIANCES", bg=SIDEBAR, fg=MUTED,
                 font=("Segoe UI",8,"bold")).pack(pady=(16,6), padx=16, anchor="w")

        APPS = [("Fan","🌀"),("Refrigerator","🧊"),("AirConditioner","❄️ "),
                ("Television","📺"),("Monitor","🖥️"),("MotorPump","💧")]
        self.app_vars = {}
        for app, icon in APPS:
            row = tk.Frame(ctrl, bg=SIDEBAR)
            row.pack(fill="x", padx=14, pady=3)
            tk.Label(row, text=f"{icon} {app}", bg=SIDEBAR, fg=TEXT,
                     font=("Segoe UI",9), width=18, anchor="w").pack(side="left")
            v = tk.IntVar(value=0)
            self.app_vars[app] = v
            tk.Spinbox(row, from_=0, to=20, textvariable=v, width=4,
                       bg=CARD, fg=ACCENT, relief="flat",
                       buttonbackground=CARD,
                       font=("Segoe UI",10,"bold")).pack(side="left", padx=4)
            tk.Label(row, text=f"≤{BENCH[app]}", bg=SIDEBAR, fg=MUTED,
                     font=("Segoe UI",8)).pack(side="left")

        tk.Frame(ctrl, bg=CARD, height=1).pack(fill="x", padx=14, pady=10)
        tk.Label(ctrl, text="USAGE DETAILS", bg=SIDEBAR, fg=MUTED,
                 font=("Segoe UI",8,"bold")).pack(padx=16, anchor="w", pady=(0,6))

        self.h_month  = self._slider(ctrl, "Month",        6,   1,  12, 1)
        self.h_hours  = self._slider(ctrl, "Monthly Hours",400, 50, 720, 10)
        self.h_tariff = self._slider(ctrl, "Tariff ₹/kWh", 7.5, 3,  15, 0.5)

        tk.Frame(ctrl, bg=CARD, height=1).pack(fill="x", padx=14, pady=10)
        for txt, cmd, clr in [
            ("⚡  PREDICT BILL",        self._h_predict,   ACCENT),
            ("📊  APPLIANCE BREAKDOWN", self._h_breakdown, "#4cc9f0"),
            ("🏙️  CITY COMPARISON",     self._h_city,      ORANGE),
        ]:
            tk.Button(ctrl, text=txt, bg=clr, fg=BG,
                      font=("Segoe UI",10,"bold"), relief="flat",
                      padx=10, pady=8, cursor="hand2", command=cmd
                      ).pack(fill="x", padx=14, pady=4)

        right = tk.Frame(parent, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=8, pady=8)

        top = tk.Frame(right, bg=BG)
        top.pack(fill="x", pady=(0,8))
        for i,(k,label,clr) in enumerate([
            ("bill","Predicted Bill",ACCENT),
            ("kwh","Est. kWh/mo",GREEN),
            ("save","Potential Saving",YELLOW),
            ("grade","Efficiency Grade",ORANGE),
        ]):
            c = tk.Frame(top, bg=CARD, highlightbackground=clr, highlightthickness=2)
            c.grid(row=0, column=i, padx=5, ipadx=10, ipady=8, sticky="ew")
            top.columnconfigure(i, weight=1)
            tk.Label(c, text=label, bg=CARD, fg=MUTED, font=("Segoe UI",9)).pack()
            v = tk.StringVar(value="—")
            setattr(self, f"hv_{k}", v)
            tk.Label(c, textvariable=v, bg=CARD, fg=clr,
                     font=("Segoe UI",17,"bold")).pack()

        self.h_alert_var = tk.StringVar(value="")
        tk.Label(right, textvariable=self.h_alert_var,
                 bg=BG, fg=RED, font=("Segoe UI",9),
                 justify="left", wraplength=900).pack(anchor="w", padx=4, pady=(0,4))

        self.h_graph = tk.Frame(right, bg=BG)
        self.h_graph.pack(fill="both", expand=True)
        tk.Label(self.h_graph,
                 text="🏠\n\nSet your appliance counts\nthen click ⚡ Predict Bill",
                 bg=BG, fg=MUTED, font=("Segoe UI",12),
                 justify="center").pack(expand=True)

    def _slider(self, parent, label, default, mn, mx, res):
        row = tk.Frame(parent, bg=SIDEBAR)
        row.pack(fill="x", padx=14, pady=3)
        tk.Label(row, text=label, bg=SIDEBAR, fg=TEXT,
                 font=("Segoe UI",9), width=16, anchor="w").pack(side="left")
        v = tk.DoubleVar(value=default)
        tk.Scale(row, from_=mn, to=mx, variable=v, orient="horizontal",
                 length=120, resolution=res, bg=SIDEBAR, fg=TEXT,
                 troughcolor=CARD, activebackground=ACCENT,
                 highlightthickness=0, showvalue=True,
                 font=("Segoe UI",8)).pack(side="left")
        return v

    def _h_embed(self, fig):
        for w in self.h_graph.winfo_children(): w.destroy()
        FigureCanvasTkAgg(fig, master=self.h_graph
                          ).get_tk_widget().pack(fill="both", expand=True)

    def _get_inputs(self):
        apps = ["Fan","Refrigerator","AirConditioner","Television","Monitor","MotorPump"]
        d = {a: self.app_vars[a].get() for a in apps}
        d["Month"]        = int(self.h_month.get())
        d["MonthlyHours"] = int(self.h_hours.get())
        d["TariffRate"]   = float(self.h_tariff.get())
        return d

    def _h_predict(self):
        inp  = self._get_inputs()
        apps = ["Fan","Refrigerator","AirConditioner","Television","Monitor","MotorPump"]
        X    = pd.DataFrame([inp])[self.rf_feat]
        bill = self.rf_model.predict(X)[0]
        kwh  = sum(inp[a]*WATTS[a]*inp["MonthlyHours"]/1000 for a in apps)

        alerts = []; save_kwh = 0
        for a in apps:
            if inp[a] > BENCH[a]:
                excess   = inp[a]-BENCH[a]
                sk       = excess*WATTS[a]*inp["MonthlyHours"]/1000
                save_kwh += sk
                alerts.append(
                    f"⚠️ {a}: {inp[a]} units (limit ≤{BENCH[a]}) → waste ~{sk:.0f} kWh/mo")

        save_money = save_kwh * inp["TariffRate"]
        grade = ("A 🌟" if len(alerts)==0 else
                 "B ✅" if len(alerts)<=2  else
                 "C ⚠️" if len(alerts)<=4  else "D ❌")

        self.hv_bill.set(f"₹{bill:,.0f}")
        self.hv_kwh.set(f"{kwh:.0f}")
        self.hv_save.set(f"₹{save_money:.0f}")
        self.hv_grade.set(grade)
        self.h_alert_var.set(
            "\n".join(alerts) if alerts
            else "✅ All appliance counts within recommended limits!")

        db_save_house(inp, bill, grade)

        kwh_per = {a: inp[a]*WATTS[a]*inp["MonthlyHours"]/1000
                   for a in apps if inp[a]>0}
        if not kwh_per:
            self.h_alert_var.set("Set at least one appliance count > 0"); return

        fig, (a1,a2) = plt.subplots(1,2, figsize=(10,4.5), facecolor=BG)
        cols = APP_CLR[:len(kwh_per)]
        a1.pie(list(kwh_per.values()), labels=list(kwh_per.keys()),
               colors=cols, autopct="%1.1f%%", startangle=90,
               textprops={"fontsize":9})
        a1.set_title("Your Energy Use Breakdown (kWh/mo)")

        all_apps = [a for a in apps if inp[a]>0]
        diffs    = [inp[a]-BENCH[a] for a in all_apps]
        bclrs    = [RED if d>0 else GREEN for d in diffs]
        a2.barh(all_apps, diffs, color=bclrs, edgecolor="none", height=0.6)
        a2.axvline(0, color=MUTED, lw=1)
        a2.set_xlabel("Units vs Recommended (+ = over limit)")
        a2.set_title("Usage vs Benchmark")
        fig.tight_layout(pad=1.5); self._h_embed(fig)
        self.status.set(f"Predicted bill: ₹{bill:,.0f}  |  Grade: {grade}")

    def _h_breakdown(self):
        apps = ["Fan","Refrigerator","AirConditioner","Television","Monitor","MotorPump"]
        fig, axes = plt.subplots(2,3, figsize=(10,5), facecolor=BG)
        for idx,(app,ax) in enumerate(zip(apps, axes.flatten())):
            counts = self.bdf[app].dropna()
            ax.hist(counts, bins=min(int(counts.max())+1,20),
                    color=APP_CLR[idx], edgecolor="none", alpha=0.85)
            ax.axvline(counts.mean(), color=YELLOW, ls="--", lw=1.5,
                       label=f"Avg {counts.mean():.1f}")
            ax.axvline(BENCH[app], color=RED, ls=":", lw=1.5,
                       label=f"Limit {BENCH[app]}")
            user_val = self.app_vars[app].get()
            if user_val > 0:
                ax.axvline(user_val, color=GREEN, ls="-", lw=2,
                           label=f"You: {user_val}")
            ax.set_title(f"{app}"); ax.legend(fontsize=7)
        fig.suptitle("Appliance Usage Distribution — All Households",
                     color=ACCENT, fontsize=11)
        fig.tight_layout(pad=1.5); self._h_embed(fig)

    def _h_city(self):
        monthly = (self.bdf.groupby("City")["ElectricityBill"]
                   .agg(["mean","min","max"]).reset_index()
                   .sort_values("mean", ascending=True))
        fig, ax = plt.subplots(figsize=(10,5), facecolor=BG)
        y = range(len(monthly))
        ax.barh(monthly["City"], monthly["mean"],
                color=ACCENT, edgecolor="none", height=0.5, label="Avg Bill")
        ax.errorbar(monthly["mean"], list(y),
                    xerr=[monthly["mean"]-monthly["min"],
                          monthly["max"]-monthly["mean"]],
                    fmt="none", color=MUTED, capsize=4, lw=1)
        user_bill = self.rf_model.predict(
            pd.DataFrame([self._get_inputs()])[self.rf_feat])[0]
        ax.axvline(user_bill, color=GREEN, ls="--", lw=1.8,
                   label=f"Your est. bill ₹{user_bill:,.0f}")
        ax.set_xlabel("Monthly Bill (₹)")
        ax.set_title("Your Bill vs City Averages")
        ax.legend(fontsize=9); ax.grid(axis="x", alpha=0.3)
        fig.tight_layout(pad=1.5); self._h_embed(fig)


    # ══════════════════════════════════════════════════════════
    #  TAB 3 — MONGODB HISTORY VIEWER
    # ══════════════════════════════════════════════════════════

    def _build_mongo_tab(self, parent):
        # ── Top toolbar ──────────────────────────────────────
        toolbar = tk.Frame(parent, bg=SIDEBAR, height=48)
        toolbar.pack(fill="x"); toolbar.pack_propagate(False)

        tk.Label(toolbar, text="🗄️  MongoDB History Viewer",
                 bg=SIDEBAR, fg=ACCENT,
                 font=("Segoe UI",12,"bold")).pack(side="left", padx=16, pady=10)

        self.mongo_status_var = tk.StringVar(value="")
        tk.Label(toolbar, textvariable=self.mongo_status_var,
                 bg=SIDEBAR, fg=MUTED,
                 font=("Segoe UI",9)).pack(side="left", padx=8)

        tk.Button(toolbar, text="🔄 Refresh", bg=GREEN, fg=BG,
                  font=("Segoe UI",9,"bold"), relief="flat",
                  padx=10, pady=4, cursor="hand2",
                  command=self._mongo_refresh
                  ).pack(side="right", padx=8, pady=8)

        tk.Button(toolbar, text="🗑️ Clear All", bg=RED, fg=BG,
                  font=("Segoe UI",9,"bold"), relief="flat",
                  padx=10, pady=4, cursor="hand2",
                  command=self._mongo_clear
                  ).pack(side="right", padx=4, pady=8)

        # ── Sub-tabs: State | Household ───────────────────────
        nb2 = ttk.Notebook(parent)
        nb2.pack(fill="both", expand=True, padx=8, pady=8)

        f1 = tk.Frame(nb2, bg=BG); nb2.add(f1, text="  State Queries  ")
        f2 = tk.Frame(nb2, bg=BG); nb2.add(f2, text="  Household Queries  ")

        self.state_tree  = self._build_tree(f1,
            ["#","State","Year","Avg (MU)","Max (MU)","Min (MU)","Timestamp"])
        self.house_tree  = self._build_tree(f2,
            ["#","Fan","Fridge","AC","TV","Monitor","Pump",
             "Month","Hours","₹/kWh","Bill (₹)","Grade","Timestamp"])

        if not MONGO_ON:
            for frame in (f1, f2):
                tk.Label(frame,
                         text="🔴 MongoDB is offline.\nStart mongod and restart the app.",
                         bg=BG, fg=RED, font=("Segoe UI",12)).pack(expand=True)
        else:
            self._mongo_refresh()

    def _build_tree(self, parent, columns):
        frame = tk.Frame(parent, bg=BG)
        frame.pack(fill="both", expand=True)

        style = ttk.Style()
        style.configure("Mongo.Treeview",
                        background=CARD, foreground=TEXT,
                        fieldbackground=CARD, rowheight=26,
                        font=("Segoe UI",9))
        style.configure("Mongo.Treeview.Heading",
                        background=SIDEBAR, foreground=ACCENT,
                        font=("Segoe UI",9,"bold"))
        style.map("Mongo.Treeview",
                  background=[("selected", ACCENT)],
                  foreground=[("selected", BG)])

        tree = ttk.Treeview(frame, columns=columns, show="headings",
                            style="Mongo.Treeview")
        for col in columns:
            tree.heading(col, text=col)
            w = 120 if col not in ("#","Month","Hours") else 50
            if col in ("Timestamp","State"): w = 180
            if col == "Grade": w = 80
            tree.column(col, width=w, anchor="center")

        vsb = ttk.Scrollbar(frame, orient="vertical",   command=tree.yview)
        hsb = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        vsb.pack(side="right",  fill="y")
        hsb.pack(side="bottom", fill="x")
        tree.pack(fill="both", expand=True)
        return tree

    def _mongo_refresh(self):
        if not MONGO_ON:
            self.mongo_status_var.set("MongoDB offline"); return

        # ── State history ─────────────────────────────────────
        self.state_tree.delete(*self.state_tree.get_children())
        for i, doc in enumerate(db_get_state_history(), 1):
            self.state_tree.insert("", "end", values=(
                i,
                doc.get("state","—"),
                doc.get("year","—"),
                doc.get("avg","—"),
                doc.get("max","—"),
                doc.get("min","—"),
                doc.get("ts","—")[:19].replace("T"," "),
            ))

        # ── Household history ─────────────────────────────────
        self.house_tree.delete(*self.house_tree.get_children())
        for i, doc in enumerate(db_get_house_history(), 1):
            self.house_tree.insert("", "end", values=(
                i,
                doc.get("Fan",0),
                doc.get("Refrigerator",0),
                doc.get("AirConditioner",0),
                doc.get("Television",0),
                doc.get("Monitor",0),
                doc.get("MotorPump",0),
                doc.get("Month","—"),
                doc.get("MonthlyHours","—"),
                doc.get("TariffRate","—"),
                f"₹{doc.get('predicted_bill',0):,.0f}",
                doc.get("grade","—"),
                doc.get("ts","—")[:19].replace("T"," "),
            ))

        sc, hc = db_counts()
        self.mongo_status_var.set(
            f"State records: {sc}   |   Household records: {hc}   "
            f"|   Last refresh: {datetime.now().strftime('%H:%M:%S')}")
        self.status.set("MongoDB history refreshed.")

    def _mongo_clear(self):
        if not MONGO_ON:
            messagebox.showwarning("Offline", "MongoDB is offline."); return
        ok = messagebox.askyesno(
            "Clear All Records",
            "This will permanently delete ALL saved records from MongoDB.\nAre you sure?")
        if not ok: return
        s, h = db_delete_all()
        self._mongo_refresh()
        messagebox.showinfo("Cleared",
            f"Deleted {s} state record(s) and {h} household record(s).")
        self.status.set(f"Cleared {s} state + {h} household records from MongoDB.")


# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    App().mainloop()