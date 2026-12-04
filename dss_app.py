# ============================================================
# Gradio interface: Risk-Aware Supplier Selection DSS
# ============================================================
import inspect
import os
import tempfile
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import spearmanr
import dss_core as D

APP = {"raw": None, "out": None, "mapping": None, "extra": [], "source": ""}
CRIT_CODES = list(D.CRITERIA_META)
FIELD_KEYS = list(D.STANDARD_FIELDS)
NONE = "(none)"
W_ENTROPY, W_USER = "Automatic (calculated from the data)", "My own priorities"

# Chart palette (the interface theme is lilac; charts use no purple/lilac/orange)
# Opposite meanings get opposite colours: good / lowers risk = green, bad / raises risk = red.
GOOD = "#1A9850"
BAD = "#D73027"
NEUTRAL = "#4C78A8"        # single quantities without good/bad meaning
NEUTRAL_LIGHT = "#A0CBE8"
HIGHLIGHT = "#1B4F72"      # recommended supplier
CYCLE = ["#4C78A8", "#54A24B", "#E45756", "#72B7B2", "#EECA3B",
         "#9D755D", "#79706E", "#1B4F72", "#FF9DA6", "#A0CBE8"]

# Keywords used to guess the column mapping of an unknown file
KEYWORDS = {
    "promised_date": ["promised", "scheduled", "planned", "expected", "due"],
    "delivered_date": ["deliver", "actual", "arrival", "received"],
    "order_date": ["order", "po sent", "purchase"],
    "supplier": ["supplier", "vendor", "firm", "seller"],
    "item": ["item", "product", "material", "sku"],
    "quantity": ["quantity", "qty", "units"],
    "unit_price": ["unit price", "price"],
    "line_value": ["value", "amount", "total"],
    "freight_cost": ["freight", "shipping cost", "transport cost"],
    "ship_mode": ["shipment mode", "ship mode", "mode", "carrier"],
    "destination": ["country", "region", "city", "destination"],
    "returned_qty": ["return", "defect", "spoiled", "reject"],
}


# ---------------- helpers ----------------
def read_any(path):
    p = str(path)
    if p.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(p)
    for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1254"):
        try:
            return pd.read_csv(p, encoding=enc, sep=None, engine="python")
        except Exception:
            continue
    raise ValueError("Could not read the file. Please upload a CSV or Excel file.")


def guess_mapping(columns):
    cols = list(columns)
    if all(v in cols for v in D.SCMS_MAPPING.values()):
        return dict(D.SCMS_MAPPING)
    low = {c: c.lower() for c in cols}
    used, m = set(), {}
    for field, kws in KEYWORDS.items():
        for c in cols:
            if c in used:
                continue
            if any(k in low[c] for k in kws):
                m[field] = c
                used.add(c)
                break
    return m


def new_fig(w=7, h=4):
    fig = Figure(figsize=(w, h), dpi=100)
    ax = fig.add_subplot(111)
    ax.set_prop_cycle(color=CYCLE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig, ax


def short(s, n=30):
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def mapping_updates(raw):
    import gradio as gr
    cols = [NONE] + list(raw.columns)
    g = guess_mapping(raw.columns)
    ups = [gr.update(choices=cols, value=g.get(k, NONE)) for k in FIELD_KEYS]
    extra_choices = [c for c in raw.columns if c not in g.values()
                     and raw[c].nunique() <= 50]
    default_extra = [c for c in D.SCMS_EXTRA_CATS if c in raw.columns]
    ups.append(gr.update(choices=extra_choices, value=default_extra))
    return ups


def current_cats_info():
    std = APP["out"]["std"]
    sup = sorted(std["supplier"].unique())
    modes = sorted(std["ship_mode"].unique()) if "ship_mode" in std else []
    dests = sorted(std["destination"].unique()) if "destination" in std else []
    return sup, modes, dests


def criteria_now(min_n):
    out = APP["out"]
    std = out["std"]
    if out["mode"] == "ml":
        return D.supplier_criteria(std, shipment_risk=out["shipment_risk"],
                                   min_shipments=int(min_n))
    return D.supplier_criteria(std, supplier_risk=out["supplier_risk"],
                               min_shipments=int(min_n))


def status_text():
    out = APP["out"]
    if out is None:
        return "**No data loaded.** Start in the *Data and mapping* tab."
    std = out["std"]
    mode = "AI mode (machine-learning risk model)" if out["mode"] == "ml" \
        else "Small-data mode (Bayesian risk estimate)"
    return (f"**Data:** {APP['source']} &nbsp;|&nbsp; **Shipments:** {len(std):,} "
            f"&nbsp;|&nbsp; **Suppliers evaluated:** {len(out['criteria'])} "
            f"&nbsp;|&nbsp; **Late rate:** {100 * std['late'].mean():.1f}% "
            f"&nbsp;|&nbsp; **Mode:** {mode}")


def slider_visibility():
    import gradio as gr
    present = set(APP["out"]["criteria"].columns) if APP["out"] is not None else set()
    return [gr.update(visible=(c in present)) for c in CRIT_CODES]


def base_weights(M, weight_mode, slider_vals):
    if weight_mode == W_USER:
        uw = pd.Series(dict(zip(CRIT_CODES, slider_vals)))[M.columns].astype(float)
        if uw.sum() > 0:
            return uw / uw.sum()
    return D.entropy_weights(M)


# Plain-language names and value descriptions for non-technical users
FRIENDLY = {"price_index": "Price", "freight_ratio": "Freight cost",
            "quality_rate": "Product quality", "on_time_rate": "On-time delivery",
            "experience": "Experience", "avg_delay": "Average delay",
            "delay_std": "Delay predictability", "ai_risk": "Predicted delay risk"}


def friendly_value(c, v, n=None):
    if c == "price_index":
        d = 100 * (v - 1)
        return f"{abs(d):.0f}% {'above' if d >= 0 else 'below'} the typical price"
    if c == "freight_ratio":
        return f"freight is {100 * v:.1f}% of order value"
    if c == "quality_rate":
        return f"{100 * v:.1f}% delivered without defects"
    if c == "on_time_rate":
        return f"{100 * v:.1f}% of deliveries on time"
    if c == "experience":
        return f"{int(round(np.expm1(v)))} past shipments"
    if c == "avg_delay":
        return f"{v:.1f} days late on average"
    if c == "delay_std":
        return f"delays vary by about ±{v:.1f} days"
    if c == "ai_risk":
        return f"{100 * v:.1f}% chance of a late delivery"
    return f"{v:.3f}"


def explain(pipe, X_rows, cats):
    """SHAP contributions when the shap package is installed, otherwise a
    lightweight occlusion-based explanation (used on small web servers)."""
    try:
        G = D.explain_rows(pipe, X_rows, cats)
    except Exception:
        G = None
    if G is None:
        std = APP["out"]["std"]
        if "bg" not in APP or APP.get("bg_src") is not std:
            n_feats = D.feature_columns(std)
            APP["bg"] = D.make_X(std.sample(min(300, len(std)), random_state=1), *n_feats)
            APP["bg_src"] = std
        try:
            G = D.occlusion_contrib(pipe, X_rows, APP["bg"])
        except Exception:
            G = None
    return G


def move_label(delta):
    if delta > 0:
        return f"▲ {delta}"
    if delta < 0:
        return f"▼ {-delta}"
    return "–"


def tech_details(out):
    """Technical text and model comparison table for the 'Technical details' section."""
    if out is None:
        return "", None
    if out["mode"] != "ml":
        return ("**Small-data mode:** each supplier's risk is a Bayesian-smoothed late rate "
                "(suppliers with few orders are pulled towards the overall average)."), None
    i, res = out["info"], out["results"]
    base_pr = res.loc[D.BASELINE, "PR-AUC"]
    best_pr = res.loc[out["best"], "PR-AUC"]
    tech = (f"**Validation:** models were trained on shipments up to {i['cut_date'].date()} "
            f"({i['n_train']}) and tested on later, unseen shipments ({i['n_test']}).\n\n"
            f"**Selected model:** {out['best']} (highest PR-AUC: {best_pr:.3f} vs. "
            f"{base_pr:.3f} for the historical late rate baseline).\n\n"
            "PR-AUC measures how precisely rare late deliveries are caught; "
            "precision = share of 'late' warnings that were correct; "
            "recall = share of late deliveries that were caught.")
    return tech, res.reset_index()


# ---------------- 1) data loading and analysis ----------------
def cb_load_file(file):
    path = file if isinstance(file, str) else getattr(file, "name", None)
    if not path:
        return ["Please choose a file first."] + [None] * (len(FIELD_KEYS) + 1)
    try:
        raw = read_any(path)
    except Exception as e:
        return [f"Error: {e}"] + [None] * (len(FIELD_KEYS) + 1)
    APP["raw"], APP["source"] = raw, os.path.basename(str(path))
    msg = (f"**{APP['source']}** loaded: {len(raw):,} rows, {raw.shape[1]} columns. "
           "Check the column mapping below and click **Run analysis**.")
    return [msg] + mapping_updates(raw)


def cb_load_demo():
    from make_demo_smallbiz import make_demo_smallbiz
    raw = make_demo_smallbiz()
    APP["raw"], APP["source"] = raw, "demo small-business data (synthetic)"
    msg = (f"**Demo small-business data** loaded (synthetic, {len(raw)} orders, "
           f"{raw['Firm'].nunique()} wholesalers). Click **Run analysis**.")
    return [msg] + mapping_updates(raw)


def cb_run(min_n, only_direct, extra, *mapping_vals):
    import gradio as gr
    keep = [gr.update()] * 4 + [gr.update()] * len(CRIT_CODES)
    raw = APP["raw"]
    if raw is None:
        return [status_text(), "Please load data first.", None, "", None] + keep
    mapping = {k: v for k, v in zip(FIELD_KEYS, mapping_vals) if v and v != NONE}
    row_filter = None
    if only_direct and "Fulfill Via" in raw.columns:
        row_filter = lambda d: d["Fulfill Via"] == "Direct Drop"
    try:
        out = D.run_pipeline(raw, mapping, extra or [], row_filter,
                             min_shipments=int(min_n), verbose=False)
    except Exception as e:
        return [status_text(), f"**Error:** {e}", None, "", None] + keep
    APP.update(out=out, mapping=mapping, extra=extra or [])
    std = out["std"]
    lines = ["**Analysis complete.** Continue with the **Supplier ranking** tab."]
    if out["mode"] == "ml":
        lines.append("Delay risk is predicted by an AI model that learned from past deliveries.")
    else:
        lines.append("There is not enough data for an AI model, so delay risk is estimated "
                     "from each supplier's past late deliveries.")
    if std.attrs.get("dropped_rows"):
        lines.append(f"{std.attrs['dropped_rows']} rows were skipped because their dates "
                     "could not be read.")
    tech, model_tbl = tech_details(out)
    fig = Figure(figsize=(10, 3.6), dpi=100)
    ax1, ax2 = fig.add_subplot(121), fig.add_subplot(122)
    for a in (ax1, ax2):
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    yr = std.groupby("year")["late"].mean() * 100
    ax1.bar(yr.index.astype(str), yr.values, color=NEUTRAL)
    ax1.set_title("Late delivery rate by year (%)")
    ax1.tick_params(axis="x", rotation=45)
    top = std.groupby("supplier")["late"].agg(["mean", "size"]).sort_values(
        "size", ascending=False).head(10)
    ax2.barh([short(s, 25) for s in top.index[::-1]], top["mean"][::-1] * 100, color=NEUTRAL)
    ax2.set_title("Late delivery rate of the 10 largest suppliers (%)")
    fig.tight_layout()
    sup, modes, dests = current_cats_info()
    return [status_text(), "\n\n".join(lines), fig, tech, model_tbl,
            gr.update(choices=sup, value=sup[0] if sup else None),
            gr.update(choices=sup, value=sup[0] if sup else None),
            gr.update(choices=modes, value=modes[0] if modes else None),
            gr.update(choices=dests, value=dests[0] if dests else None)] + slider_visibility()


# ---------------- 2) ranking ----------------
def ranking_table(lam, weight_mode, min_n, slider_vals):
    C = criteria_now(min_n)
    if len(C) < 3:
        return None
    M = C.drop(columns="n_shipments")
    bw = base_weights(M, weight_mode, slider_vals)
    r, w = D.rank_suppliers(C, lam, bw)
    r0, _ = D.rank_suppliers(C, 0.0, bw)
    rank0 = r0.loc[r.index, "Rank"].values
    tbl = pd.DataFrame({
        "Rank": r["Rank"].values, "Supplier": r.index,
        "Score": r["Score"].round(3).values,
        "Change vs. ignoring risk": [move_label(int(a - b)) for a, b in zip(rank0, r["Rank"].values)],
        "Shipments": r["n_shipments"].values,
        "On-time %": (100 * r["on_time_rate"]).round(1).values,
        "Risk score %": (100 * r["ai_risk"]).round(1).values if "ai_risk" in r else np.nan,
    })
    return C, bw, r, r0, w, tbl


def cb_rank(lam, weight_mode, min_n, *slider_vals):
    if APP["out"] is None:
        return None, None, None, "Load data and run the analysis first.", ""
    res = ranking_table(lam, weight_mode, min_n, slider_vals)
    if res is None:
        return (None, None, None,
                "At least 3 suppliers are needed; lower the minimum shipments.", "")
    C, bw, r, r0, w, tbl = res
    rho = spearmanr(r0.loc[r.index, "Rank"], r["Rank"])[0]
    wt = pd.DataFrame({"Criterion": [D.crit_label(c) for c in w.index],
                       "Group": [D.CRITERIA_META[c][2] for c in w.index],
                       "Direction": ["higher is better" if D.CRITERIA_META[c][1] == "benefit"
                                     else "lower is better" for c in w.index],
                       "Weight": w.round(3).values})
    n = min(15, len(r))
    fig, ax = new_fig(7, 0.32 * n + 1)
    top = r.head(n)[::-1]
    colors = [HIGHLIGHT if i == n - 1 else NEUTRAL_LIGHT for i in range(n)]
    ax.barh([short(s) for s in top.index], top["Score"], color=colors)
    ax.set_xlabel("Overall score (higher = better)")
    ax.set_title(f"Top {n} suppliers (λ = {lam:.1f})")
    ax.set_xlim(0, 1)
    fig.tight_layout()
    best = r.index[0]
    prev = int(r0.loc[best, "Rank"])
    attitude = ("risk-neutral" if lam == 0 else "risk-averse" if lam >= 0.5
                else "moderately risk-averse")
    risers = tbl[tbl["Change vs. ignoring risk"].str.startswith("▼")]
    impact = ("changes the ranking a lot" if rho < 0.7 else
              "changes the ranking somewhat" if rho < 0.9 else "barely changes the ranking")
    md = (f"### Recommended supplier: {best}\n"
          f"On-time delivery **{100 * r['on_time_rate'].iloc[0]:.1f}%**"
          + (f" · chance of a late delivery **{100 * r['ai_risk'].iloc[0]:.1f}%**"
             if "ai_risk" in r else "")
          + f"\n\nYour setting: **{attitude}** (λ = {lam:.1f}). "
          + (f"If risk were ignored, this supplier would be **#{prev}**. " if lam > 0 else "")
          + (f"Taking risk into account {impact}: {len(risers)} supplier(s) drop because "
             f"of their delay risk (▼ in the table)." if lam > 0 else
             "Move the slider to the right to see how risk changes the ranking."))
    wt_md = (f"Rank agreement between the current ranking and the risk-neutral ranking "
             f"(λ = 0): Spearman ρ = {rho:.2f}. Ranking method: entropy/user weights + TOPSIS.")
    return tbl, fig, wt, md, wt_md


def cb_download(lam, weight_mode, min_n, *slider_vals):
    if APP["out"] is None:
        return None
    res = ranking_table(lam, weight_mode, min_n, slider_vals)
    if res is None:
        return None
    path = os.path.join(tempfile.gettempdir(), f"supplier_ranking_lambda_{lam:.1f}.csv")
    res[-1].to_csv(path, index=False, encoding="utf-8-sig")
    return path


def cb_lambda_plot(weight_mode, min_n, *slider_vals):
    if APP["out"] is None:
        return None
    C = criteria_now(min_n)
    if len(C) < 3:
        return None
    bw = base_weights(C.drop(columns="n_shipments"), weight_mode, slider_vals)
    R, _ = D.lambda_analysis(C, base_w=bw)
    first = R.columns[0]
    mid = min(R.columns, key=lambda x: abs(x - 0.5))
    show = R.loc[R[first].nsmallest(5).index.union(R[mid].nsmallest(5).index)]
    fig, ax = new_fig(8, 4.5)
    for s, row in show.iterrows():
        ax.plot(R.columns, row.values, marker="o", ms=3, label=short(s, 26))
    ax.invert_yaxis()
    ax.set_xlabel("Risk attitude λ")
    ax.set_ylabel("Rank (1 = best)")
    ax.set_title("How the ranking changes with risk attitude")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    return fig


def cb_robust(lam, weight_mode, min_n, *slider_vals):
    if APP["out"] is None:
        return "Run the analysis first.", None
    C = criteria_now(min_n)
    if len(C) < 3:
        return "At least 3 suppliers are needed.", None
    bw = base_weights(C.drop(columns="n_shipments"), weight_mode, slider_vals)
    R = D.method_ranks(C, lam, bw)
    rho_v = spearmanr(R["TOPSIS"], R["VIKOR"])[0]
    rho_s = spearmanr(R["TOPSIS"], R["SAW"])[0]
    same = R.idxmin().nunique() == 1
    md = (f"Same weights, three different MCDM methods (λ = {lam:.1f}).\n\n"
          f"- Rank agreement TOPSIS–VIKOR: **ρ = {rho_v:.2f}**, TOPSIS–SAW: **ρ = {rho_s:.2f}**\n"
          f"- All three methods recommend the same supplier: **{'Yes' if same else 'No'}**"
          + (f" ({R.index[0]})" if same else ""))
    tbl = R.head(10).reset_index().rename(columns={"supplier": "Supplier"})
    return md, tbl


# ---------------- 3) supplier scorecard ----------------
def cb_card(supplier, lam, min_n):
    if APP["out"] is None or not supplier:
        return "Run the analysis first.", None, None, ""
    out = APP["out"]
    std = out["std"]
    C = D.supplier_criteria(std, shipment_risk=out.get("shipment_risk"),
                            supplier_risk=out.get("supplier_risk"), min_shipments=1)
    if supplier not in C.index:
        return "No data for this supplier.", None, None, ""
    # comparison set: suppliers above the threshold + the selected supplier
    C = C[(C["n_shipments"] >= int(min_n)) | (C.index == supplier)]
    rows, pct, strong, weak = [], {}, [], []
    for c in C.columns.drop("n_shipments"):
        v, med = C.loc[supplier, c], C[c].median()
        is_benefit = D.CRITERIA_META[c][1] == "benefit"
        better = (v >= med) if is_benefit else (v <= med)
        pct[FRIENDLY.get(c, c)] = 100 * C[c].rank(pct=True, ascending=is_benefit)[supplier]
        line = (f"**{FRIENDLY.get(c, c)}:** {friendly_value(c, v)} "
                f"(typical supplier: {friendly_value(c, med)})")
        (strong if better else weak).append(line)
        rows.append(f"| {D.crit_label(c)} | {v:.3f} | {med:.3f} | "
                    f"{'better' if better else 'worse'} |")
    n = int(C.loc[supplier, "n_shipments"])
    rank_txt = ""
    if len(C) >= 3:
        r, _ = D.rank_suppliers(C, lam)
        rank_txt = f" · currently **#{int(r.loc[supplier, 'Rank'])} of {len(r)}** suppliers"
    md = (f"### {supplier}\n{n} past shipments{rank_txt}"
          + ("\n\n*Few past shipments: interpret with care.*" if n < 10 else "")
          + "\n\n#### Strengths\n" + ("\n".join(f"- {x}" for x in strong) or "- none")
          + "\n\n#### Weaknesses\n" + ("\n".join(f"- {x}" for x in weak) or "- none"))
    raw_md = ("Criterion values used by the ranking model (median of all evaluated suppliers "
              "for comparison):\n\n| Criterion | Supplier | Median | Status |\n|---|---|---|---|\n"
              + "\n".join(rows))
    fig, ax = new_fig(7, 3.6)
    s = pd.Series(pct).sort_values()
    ax.barh(s.index, s.values, color=[GOOD if v >= 50 else BAD for v in s.values])
    ax.axvline(50, color="gray", lw=0.8, ls="--")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Better than ...% of suppliers")
    ax.set_title("Compared with other suppliers (green: above average · red: below)")
    fig.tight_layout()

    fig2 = None
    if out["mode"] == "ml":
        cats, nums = D.feature_columns(std)
        Xs = D.make_X(std[std["supplier"] == supplier], cats, nums).iloc[:40]
        G = explain(out["final_model"], Xs, cats)
        if G is not None:
            imp = G.mean().sort_values(key=np.abs, ascending=False).head(8)[::-1]
            fig2, ax2 = new_fig(7, 3.6)
            ax2.barh([D.feat_label(c) for c in imp.index], imp.values,
                     color=[BAD if v > 0 else GOOD for v in imp.values])
            ax2.axvline(0, color="gray", lw=0.8)
            ax2.set_title("What drives this supplier's delay risk\n"
                          "red: increases risk · green: decreases risk")
            fig2.tight_layout()
    if fig2 is None:
        yr = std[std["supplier"] == supplier].groupby("year")["late"].mean() * 100
        allyr = std.groupby("year")["late"].mean() * 100
        fig2, ax2 = new_fig(7, 3.6)
        ax2.plot(allyr.index, allyr.values, color="gray", ls="--", label="All suppliers")
        ax2.plot(yr.index, yr.values, marker="o", color=NEUTRAL, label=short(supplier))
        ax2.set_title("Late delivery rate by year (%)")
        ax2.legend(fontsize=8)
        fig2.tight_layout()
    return md, fig, fig2, raw_md


# ---------------- 4) new order risk prediction ----------------
def _predict(row, cats, nums):
    out = APP["out"]
    X = D.make_X(pd.DataFrame([row]), cats, nums)
    p = out["final_model"].predict_proba(X)[0, 1] * out["calib"]
    return float(np.clip(p, 0, 1)), X


def cb_whatif(supplier, ship_mode, destination, quantity, line_value, unit_price,
              lead_time, month):
    out = APP["out"]
    if out is None:
        return "Run the analysis first.", None, None
    std = out["std"]
    if out["mode"] != "ml":
        r = out["supplier_risk"].get(supplier, std["late"].mean())
        return (f"Shipment-level AI prediction is not available in small-data mode. "
                f"Bayesian delay risk for **{supplier}**: **{100 * r:.1f}%** "
                f"(overall average {100 * std['late'].mean():.1f}%).", None, None)
    cats, nums = D.feature_columns(std)
    # Unspecified fields take the values of a typical order from this supplier
    ref = std[std["supplier"] == supplier]
    ref = ref if len(ref) else std
    row = {c: (ref[c].mode().iloc[0] if ref[c].notna().any() else std[c].mode().iloc[0])
           for c in cats}
    row.update({c: (ref[c].median() if ref[c].notna().any() else std[c].median())
                for c in nums})
    given = {"supplier": supplier, "ship_mode": ship_mode, "destination": destination,
             "quantity": quantity, "line_value": line_value, "unit_price": unit_price,
             "lead_time_days": lead_time, "month": month}
    for k, v in given.items():
        if k in row and v not in (None, ""):
            row[k] = v
    p, X = _predict(row, cats, nums)
    base = std["late"].mean()
    sup_rate = std.loc[std["supplier"] == supplier, "late"].mean()
    level = "High" if p > 2 * base else ("Medium" if p > base else "Low")

    # Decision aid: same order with every shipment mode
    mode_tbl = None
    if "ship_mode" in cats:
        res = []
        for m in sorted(std["ship_mode"].unique()):
            if m == "Unknown":
                continue
            pm, _ = _predict({**row, "ship_mode": m}, cats, nums)
            res.append({"Shipment mode": m, "Predicted delay risk %": round(100 * pm, 1)})
        mode_tbl = pd.DataFrame(res).sort_values("Predicted delay risk %")
        safest = mode_tbl.iloc[0]
    md = (f"### Predicted probability of delay: {100 * p:.1f}% ({level} risk)\n"
          f"- Overall average: {100 * base:.1f}%\n"
          f"- Historical late rate of {short(supplier, 45)}: {100 * sup_rate:.1f}%\n"
          + (f"- Lowest-risk shipment mode for this order: **{safest['Shipment mode']}** "
             f"({safest['Predicted delay risk %']}%)\n" if mode_tbl is not None and len(mode_tbl) else "")
          + "\n*Differences of one or two percentage points are within model uncertainty.*")
    fig = None
    G = explain(out["final_model"], X, cats)
    if G is not None:
        s = G.iloc[0].sort_values(key=np.abs, ascending=False).head(8)[::-1]
        fig, ax = new_fig(7, 3.6)
        ax.barh([D.feat_label(c) for c in s.index], s.values,
                color=[BAD if v > 0 else GOOD for v in s.values])
        ax.axvline(0, color="gray", lw=0.8)
        ax.set_title("Why this prediction?\nred: increases risk · green: decreases risk")
        fig.tight_layout()
    return md, fig, mode_tbl


def cb_supplier_defaults(supplier):
    """Fill the order form with the typical values of the selected supplier."""
    import gradio as gr
    out = APP["out"]
    if out is None or not supplier:
        return [gr.update()] * 4
    std = out["std"]
    ref = std[std["supplier"] == supplier]
    ref = ref if len(ref) else std
    vals = []
    for c in ["quantity", "line_value", "unit_price", "lead_time_days"]:
        if c in ref and ref[c].notna().any():
            vals.append(gr.update(value=round(float(ref[c].median()), 2)))
        else:
            vals.append(gr.update())
    return vals


# ---------------- user interface ----------------
def make_theme():
    import gradio as gr
    theme = gr.themes.Soft(primary_hue="violet", secondary_hue="violet", neutral_hue="slate")
    try:
        theme = theme.set(button_primary_background_fill="*primary_200",
                          button_primary_background_fill_hover="*primary_300",
                          button_primary_text_color="*primary_900",
                          slider_color="*primary_300")
    except Exception:
        pass
    return theme


def build_ui():
    import gradio as gr
    has = APP["out"] is not None
    sup, modes, dests = current_cats_info() if has else ([], [], [])
    std = APP["out"]["std"] if has else None
    present = set(APP["out"]["criteria"].columns) if has else set(CRIT_CODES)

    def med(c, d=0):
        return float(std[c].median()) if has and c in std and std[c].notna().any() else d

    theme = make_theme()
    kwargs = {"title": "Risk-Aware Supplier Selection DSS"}
    if "theme" in inspect.signature(gr.Blocks.__init__).parameters:
        kwargs["theme"] = theme
    APP["theme"] = theme

    with gr.Blocks(**kwargs) as demo:
        gr.Markdown("# Risk-Aware AI-Supported Supplier Selection DSS\n"
                    "Learns supplier delay risk from past orders, ranks suppliers according "
                    "to how much you care about risk, and explains why.")
        banner = gr.Markdown(status_text())

        with gr.Tabs(selected="rank" if has else "data"):
            # ---------- tab 1 ----------
            with gr.Tab("1. Data and mapping", id="data"):
                gr.Markdown("**Step 1:** upload a file (or use the demo). **Step 2:** check the "
                            "column mapping. **Step 3:** click *Run analysis*.")
                with gr.Row():
                    f_in = gr.File(label="Upload CSV / Excel", file_types=[".csv", ".xlsx", ".xls"])
                    with gr.Column():
                        b_load = gr.Button("Read file")
                        b_demo = gr.Button("Load demo small-business data (synthetic)")
                load_md = gr.Markdown(f"Loaded data: **{APP['source']}**" if APP["raw"] is not None
                                      else "No file loaded yet.")
                with gr.Accordion("Column mapping (required fields are marked with *)", open=not has):
                    init_cols = [NONE] + (list(APP["raw"].columns) if APP["raw"] is not None else [])
                    map_dd = []
                    for start in range(0, len(FIELD_KEYS), 4):
                        with gr.Row():
                            for k in FIELD_KEYS[start:start + 4]:
                                lbl, req = D.STANDARD_FIELDS[k]
                                map_dd.append(gr.Dropdown(
                                    choices=init_cols,
                                    value=(APP["mapping"] or {}).get(k, NONE),
                                    label=lbl + (" *" if req else ""), allow_custom_value=True))
                    with gr.Accordion("Advanced options", open=False):
                        with gr.Row():
                            extra_dd = gr.Dropdown(
                                choices=list(APP["raw"].columns) if APP["raw"] is not None else [],
                                value=APP["extra"], multiselect=True,
                                label="Additional categorical columns for the AI model (optional)")
                            only_direct = gr.Checkbox(
                                value=True, label="SCMS data: direct deliveries only",
                                info="Ignored for other datasets.")
                min_n_run = gr.Slider(1, 50, value=10, step=1,
                                      label="Minimum number of past orders per supplier",
                                      info="Suppliers with fewer orders are not evaluated.")
                b_run = gr.Button("Run analysis", variant="primary")
                run_md = gr.Markdown()
                ov_plot = gr.Plot(label="Overview")
                with gr.Accordion("Technical details: AI model performance", open=False):
                    tech0, tbl0 = tech_details(APP["out"])
                    tech_md = gr.Markdown(tech0)
                    model_tbl = gr.Dataframe(value=tbl0,
                                             label="Model comparison on later, unseen shipments")

            # ---------- tab 2 ----------
            with gr.Tab("2. Supplier ranking", id="rank"):
                with gr.Row():
                    with gr.Column(scale=1):
                        lam = gr.Slider(0, 1, value=0.3, step=0.1,
                                        label="How much do you care about delay risk? (λ)",
                                        info="0 = ignore risk · 0.3 = moderate · 1 = only risk matters")
                        min_n = gr.Slider(1, 50, value=10, step=1,
                                          label="Minimum number of past orders",
                                          info="Suppliers with fewer orders are not ranked.")
                        with gr.Accordion("Set your own priorities", open=False):
                            wmode = gr.Radio([W_ENTROPY, W_USER], value=W_ENTROPY,
                                             label="How important is each criterion?")
                            gr.Markdown("Select **My own priorities** for the sliders below to "
                                        "take effect. Only their relative sizes matter.")
                            sliders = [gr.Slider(0, 1, value=0.5, step=0.05,
                                                 label=FRIENDLY.get(c, D.crit_label(c)),
                                                 visible=(c in present)) for c in CRIT_CODES]
                        b_rank = gr.Button("Update ranking", variant="primary")
                    with gr.Column(scale=2):
                        rank_md = gr.Markdown()
                        rank_plot = gr.Plot(show_label=False)
                rank_tbl = gr.Dataframe(label="Full ranking (▲/▼ = places gained/lost compared "
                                              "with ignoring risk)")
                with gr.Row():
                    b_csv = gr.Button("Download ranking as CSV")
                    csv_out = gr.File(label="Ranking file", interactive=False)
                with gr.Accordion("Technical details: criteria weights", open=False):
                    w_md = gr.Markdown()
                    w_tbl = gr.Dataframe()
                with gr.Accordion("Technical details: how ranks shift as λ changes", open=False):
                    b_lam = gr.Button("Draw chart")
                    lam_plot = gr.Plot(show_label=False)
                with gr.Accordion("Technical details: robustness check (TOPSIS vs VIKOR vs SAW)",
                                  open=False):
                    b_rob = gr.Button("Compare methods")
                    rob_md = gr.Markdown()
                    rob_tbl = gr.Dataframe()

            # ---------- tab 3 ----------
            with gr.Tab("3. Supplier scorecard", id="card"):
                gr.Markdown("Select a supplier to see its strengths, weaknesses and what drives "
                            "its delay risk. The rank uses the settings of the ranking tab.")
                card_sup = gr.Dropdown(choices=sup, value=sup[0] if sup else None,
                                       label="Supplier", allow_custom_value=True)
                card_md = gr.Markdown()
                with gr.Row():
                    card_plot = gr.Plot(show_label=False)
                    card_shap = gr.Plot(show_label=False)
                with gr.Accordion("Technical details: criterion values", open=False):
                    card_raw = gr.Markdown()

            # ---------- tab 4 ----------
            with gr.Tab("4. New order risk", id="whatif"):
                gr.Markdown("Estimate the delay risk of a planned order before placing it, and "
                            "compare shipment modes (AI mode only).")
                with gr.Row():
                    w_sup = gr.Dropdown(choices=sup, value=sup[0] if sup else None,
                                        label="Supplier", allow_custom_value=True)
                    w_mode = gr.Dropdown(choices=modes, value=modes[0] if modes else None,
                                         label="Shipment mode", allow_custom_value=True)
                    w_dest = gr.Dropdown(choices=dests, value=dests[0] if dests else None,
                                         label="Destination", allow_custom_value=True)
                with gr.Row():
                    w_q = gr.Number(value=med("quantity", 1000), label="Quantity")
                    w_v = gr.Number(value=med("line_value", 10000), label="Order value")
                    w_p = gr.Number(value=med("unit_price", 1), label="Unit price")
                    w_lt = gr.Number(value=med("lead_time_days", 90), label="Lead time (days)",
                                     info="Days between order and promised delivery")
                    w_m = gr.Slider(1, 12, value=6, step=1, label="Delivery month")
                b_pred = gr.Button("Predict risk", variant="primary")
                with gr.Row():
                    with gr.Column():
                        pred_md = gr.Markdown()
                        mode_tbl = gr.Dataframe(label="Same order, different shipment modes")
                    pred_plot = gr.Plot(show_label=False)

        # ---------- events ----------
        rank_inputs = [lam, wmode, min_n] + sliders
        rank_outputs = [rank_tbl, rank_plot, w_tbl, rank_md, w_md]
        card_inputs = [card_sup, lam, min_n]
        card_outputs = [card_md, card_plot, card_shap, card_raw]

        b_load.click(cb_load_file, [f_in], [load_md] + map_dd + [extra_dd])
        b_demo.click(cb_load_demo, None, [load_md] + map_dd + [extra_dd])
        b_run.click(cb_run, [min_n_run, only_direct, extra_dd] + map_dd,
                    [banner, run_md, ov_plot, tech_md, model_tbl, card_sup, w_sup, w_mode,
                     w_dest] + sliders
                    ).then(cb_rank, rank_inputs, rank_outputs
                           ).then(cb_card, card_inputs, card_outputs)
        b_rank.click(cb_rank, rank_inputs, rank_outputs)
        lam.release(cb_rank, rank_inputs, rank_outputs)
        min_n.release(cb_rank, rank_inputs, rank_outputs)
        wmode.change(cb_rank, rank_inputs, rank_outputs)
        for s in sliders:
            s.release(cb_rank, rank_inputs, rank_outputs)
        b_csv.click(cb_download, rank_inputs, [csv_out])
        b_lam.click(cb_lambda_plot, [wmode, min_n] + sliders, [lam_plot])
        b_rob.click(cb_robust, rank_inputs, [rob_md, rob_tbl])
        card_sup.change(cb_card, card_inputs, card_outputs)
        lam.release(cb_card, card_inputs, card_outputs)
        w_sup.change(cb_supplier_defaults, [w_sup], [w_q, w_v, w_p, w_lt])
        b_pred.click(cb_whatif, [w_sup, w_mode, w_dest, w_q, w_v, w_p, w_lt, w_m],
                     [pred_md, pred_plot, mode_tbl])
        if has:
            demo.load(cb_rank, rank_inputs, rank_outputs)
            demo.load(cb_card, card_inputs, card_outputs)
    return demo


def launch(demo, share=True, debug=False, **extra):
    """Launch the interface; passes the lilac theme where the Gradio version expects it.
    Extra keyword arguments (e.g. server_name, server_port) are passed on when supported."""
    params = inspect.signature(demo.launch).parameters
    kwargs = {"share": share, "debug": debug}
    if "theme" in params and "theme" in APP:
        kwargs["theme"] = APP["theme"]
    kwargs.update({k: v for k, v in extra.items() if k in params})
    return demo.launch(**kwargs)
