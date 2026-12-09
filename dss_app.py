# ============================================================
# Gradio interface: Risk-Aware Supplier Selection DSS
# Bilingual (English / Turkish): every user-facing text goes through i18n.t()
# ============================================================
import inspect
import os
import tempfile
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import spearmanr
import dss_core as D
from i18n import t, DEFAULT_LANG, other_lang

APP = {"raw": None, "out": None, "mapping": None, "extra": [], "source": "",
       "load_kind": None, "run_done": False}
CRIT_CODES = list(D.CRITERIA_META)
FIELD_KEYS = list(D.STANDARD_FIELDS)
NONE = "(none)"
W_ENTROPY, W_USER = "entropy", "user"   # internal values of the weighting choice

# Chart palette (the interface theme is lilac; charts use no purple/lilac/orange)
# Opposite meanings get opposite colours: good / lowers risk = green, bad / raises risk = red.
GOOD = "#1A9850"
BAD = "#D73027"
NEUTRAL = "#4C78A8"        # single quantities without good/bad meaning
NEUTRAL_LIGHT = "#A0CBE8"
HIGHLIGHT = "#1B4F72"      # recommended supplier
CYCLE = ["#4C78A8", "#54A24B", "#E45756", "#72B7B2", "#EECA3B",
         "#9D755D", "#79706E", "#1B4F72", "#FF9DA6", "#A0CBE8"]

# Keywords used to guess the column mapping of an unknown file (English and Turkish)
KEYWORDS = {
    "promised_date": ["promised", "scheduled", "planned", "expected", "due",
                      "planlanan", "söz verilen", "beklenen", "termin"],
    "delivered_date": ["deliver", "actual", "arrival", "received", "teslim", "gerçek", "varış"],
    "order_date": ["order", "po sent", "purchase", "sipariş"],
    "supplier": ["supplier", "vendor", "firm", "seller", "tedarikçi", "firma", "satıcı"],
    "item": ["item", "product", "material", "sku", "ürün", "malzeme"],
    "quantity": ["quantity", "qty", "units", "miktar", "adet"],
    "unit_price": ["unit price", "price", "birim fiyat", "fiyat"],
    "line_value": ["value", "amount", "total", "tutar", "toplam"],
    "freight_cost": ["freight", "shipping cost", "transport cost", "navlun", "nakliye"],
    "ship_mode": ["shipment mode", "ship mode", "mode", "carrier", "taşıma", "sevkiyat şekli"],
    "destination": ["country", "region", "city", "destination", "ülke", "bölge", "şehir"],
    "returned_qty": ["return", "defect", "spoiled", "reject", "iade", "hatalı", "bozuk"],
}

# Plain-language criterion names for non-technical users (translated with t())
FRIENDLY = {"price_index": "Price", "freight_ratio": "Freight cost",
            "quality_rate": "Product quality", "on_time_rate": "On-time delivery",
            "experience": "Experience", "avg_delay": "Average delay",
            "delay_std": "Delay predictability", "ai_risk": "Predicted delay risk"}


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
    raise ValueError("unreadable")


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


def fmt_num(v, d=1, lang=DEFAULT_LANG):
    """Number with the separators of the language (Turkish: 1.234,5)."""
    s = f"{v:,.{d}f}"
    if lang == "tr":
        s = s.replace(",", "_").replace(".", ",").replace("_", ".")
    return s


def pct(v, d=1, lang=DEFAULT_LANG):
    """A share (0-1) written as a percentage the way each language writes it: 12.5% / %12,5."""
    n = fmt_num(100 * v, d, lang)
    return f"%{n}" if lang == "tr" else f"{n}%"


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


def source_name(lang):
    kind = APP.get("load_kind")
    if kind == "demo":
        return t("demo small-business data (synthetic)", lang)
    if kind == "case":
        return t("USAID SCMS delivery history (case study)", lang)
    return APP["source"]


def status_text(lang=DEFAULT_LANG):
    out = APP["out"]
    if out is None:
        return t("**No data loaded.** Start in the *Data and mapping* tab.", lang)
    std = out["std"]
    mode = (t("AI mode (machine-learning risk model)", lang) if out["mode"] == "ml"
            else t("Small-data mode (Bayesian risk estimate)", lang))
    sep = " &nbsp;|&nbsp; "
    return sep.join([
        f"**{t('Data', lang)}:** {source_name(lang)}",
        f"**{t('Shipments', lang)}:** {fmt_num(len(std), 0, lang)}",
        f"**{t('Suppliers evaluated', lang)}:** {len(out['criteria'])}",
        f"**{t('Late rate', lang)}:** {pct(std['late'].mean(), 1, lang)}",
        f"**{t('Mode', lang)}:** {mode}"])


def load_message(lang):
    raw = APP["raw"]
    if raw is None:
        return t("No file loaded yet.", lang)
    kind = APP.get("load_kind")
    if kind == "demo":
        return t("**Demo small-business data** loaded (synthetic, {n} orders, {k} wholesalers). "
                 "Click **Run analysis**.", lang, n=len(raw), k=raw["Firm"].nunique())
    if kind == "file":
        return t("**{name}** loaded: {rows} rows, {cols} columns. Check the column mapping "
                 "below and click **Run analysis**.", lang, name=APP["source"],
                 rows=fmt_num(len(raw), 0, lang), cols=raw.shape[1])
    return t("Loaded data: **{name}**", lang, name=source_name(lang))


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


def friendly_value(c, v, lang=DEFAULT_LANG):
    if c == "price_index":
        d = v - 1
        key = "{p} above the typical price" if d >= 0 else "{p} below the typical price"
        return t(key, lang, p=pct(abs(d), 0, lang))
    if c == "freight_ratio":
        return t("freight is {p} of order value", lang, p=pct(v, 1, lang))
    if c == "quality_rate":
        return t("{p} delivered without defects", lang, p=pct(v, 1, lang))
    if c == "on_time_rate":
        return t("{p} of deliveries on time", lang, p=pct(v, 1, lang))
    if c == "experience":
        return t("{n} past shipments", lang, n=int(round(np.expm1(v))))
    if c == "avg_delay":
        return t("{d} days late on average", lang, d=fmt_num(v, 1, lang))
    if c == "delay_std":
        return t("delays vary by about ±{d} days", lang, d=fmt_num(v, 1, lang))
    if c == "ai_risk":
        return t("{p} chance of a late delivery", lang, p=pct(v, 1, lang))
    return fmt_num(v, 3, lang)


def crit_name(c, lang):
    return t(D.crit_label(c), lang)


def feat_name(c, lang):
    return t(D.feat_label(c), lang)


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


def tech_details(out, lang=DEFAULT_LANG):
    """Technical text and model comparison table for the 'Technical details' section."""
    if out is None:
        return "", None
    if out["mode"] != "ml":
        return t("**Small-data mode:** each supplier's risk is a Bayesian-smoothed late rate "
                 "(suppliers with few orders are pulled towards the overall average).", lang), None
    i, res = out["info"], out["results"]
    base_pr = res.loc[D.BASELINE, "PR-AUC"]
    best_pr = res.loc[out["best"], "PR-AUC"]
    tech = t("**Validation:** models were trained on shipments up to {cut} ({n_train}) and "
             "tested on later, unseen shipments ({n_test}).\n\n"
             "**Selected model:** {best} (highest PR-AUC: {best_pr} vs. {base_pr} for the "
             "historical late rate baseline).\n\n"
             "PR-AUC measures how precisely rare late deliveries are caught; "
             "precision = share of 'late' warnings that were correct; "
             "recall = share of late deliveries that were caught.", lang,
             cut=i["cut_date"].date(), n_train=i["n_train"], n_test=i["n_test"],
             best=t(out["best"], lang), best_pr=fmt_num(best_pr, 3, lang),
             base_pr=fmt_num(base_pr, 3, lang))
    tbl = res.reset_index()
    first = tbl.columns[0]
    tbl[first] = [t(m, lang) for m in tbl[first]]
    tbl = tbl.rename(columns={first: t("Model", lang), "Precision": t("Precision", lang),
                              "Recall": t("Recall", lang)})
    return tech, tbl


# ---------------- 1) data loading and analysis ----------------
def cb_load_file(lang, file):
    path = file if isinstance(file, str) else getattr(file, "name", None)
    if not path:
        return [t("Please choose a file first.", lang)] + [None] * (len(FIELD_KEYS) + 1)
    try:
        raw = read_any(path)
    except Exception:
        return [t("Error: could not read the file. Please upload a CSV or Excel file.", lang)] \
            + [None] * (len(FIELD_KEYS) + 1)
    APP.update(raw=raw, source=os.path.basename(str(path)), load_kind="file", run_done=False)
    return [load_message(lang)] + mapping_updates(raw)


def cb_load_demo(lang):
    from make_demo_smallbiz import make_demo_smallbiz
    raw = make_demo_smallbiz()
    APP.update(raw=raw, source="demo small-business data (synthetic)", load_kind="demo",
               run_done=False)
    return [load_message(lang)] + mapping_updates(raw)


def run_message(lang):
    out = APP["out"]
    if out is None or not APP.get("run_done"):
        return ""
    lines = [t("**Analysis complete.** Continue with the **Supplier ranking** tab.", lang)]
    if out["mode"] == "ml":
        lines.append(t("Delay risk is predicted by an AI model that learned from past "
                       "deliveries.", lang))
    else:
        lines.append(t("There is not enough data for an AI model, so delay risk is estimated "
                       "from each supplier's past late deliveries.", lang))
    dropped = out["std"].attrs.get("dropped_rows")
    if dropped:
        lines.append(t("{n} rows were skipped because their dates could not be read.", lang,
                       n=dropped))
    return "\n\n".join(lines)


def overview_fig(lang):
    out = APP["out"]
    if out is None or not APP.get("run_done"):
        return None
    std = out["std"]
    fig = Figure(figsize=(10, 3.6), dpi=100)
    ax1, ax2 = fig.add_subplot(121), fig.add_subplot(122)
    for a in (ax1, ax2):
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    yr = std.groupby("year")["late"].mean() * 100
    ax1.bar(yr.index.astype(str), yr.values, color=NEUTRAL)
    ax1.set_title(t("Late delivery rate by year (%)", lang))
    ax1.tick_params(axis="x", rotation=45)
    top = std.groupby("supplier")["late"].agg(["mean", "size"]).sort_values(
        "size", ascending=False).head(10)
    ax2.barh([short(s, 25) for s in top.index[::-1]], top["mean"][::-1] * 100, color=NEUTRAL)
    ax2.set_title(t("Late delivery rate of the 10 largest suppliers (%)", lang))
    fig.tight_layout()
    return fig


def cb_run(lang, min_n, only_direct, extra, *mapping_vals):
    import gradio as gr
    keep = [gr.update()] * 4 + [gr.update()] * len(CRIT_CODES)
    raw = APP["raw"]
    if raw is None:
        return [status_text(lang), t("Please load data first.", lang), None, "", None] + keep
    mapping = {k: v for k, v in zip(FIELD_KEYS, mapping_vals) if v and v != NONE}
    row_filter = None
    if only_direct and "Fulfill Via" in raw.columns:
        row_filter = lambda d: d["Fulfill Via"] == "Direct Drop"
    try:
        out = D.run_pipeline(raw, mapping, extra or [], row_filter,
                             min_shipments=int(min_n), verbose=False)
    except Exception as e:
        return [status_text(lang), f"**{t('Error', lang)}:** {e}", None, "", None] + keep
    APP.update(out=out, mapping=mapping, extra=extra or [], run_done=True)
    tech, model_tbl = tech_details(out, lang)
    sup, modes, dests = current_cats_info()
    return [status_text(lang), run_message(lang), overview_fig(lang), tech, model_tbl,
            gr.update(choices=sup, value=sup[0] if sup else None),
            gr.update(choices=sup, value=sup[0] if sup else None),
            gr.update(choices=modes, value=modes[0] if modes else None),
            gr.update(choices=dests, value=dests[0] if dests else None)] + slider_visibility()


# ---------------- 2) ranking ----------------
def ranking_table(lam, weight_mode, min_n, slider_vals, lang=DEFAULT_LANG):
    C = criteria_now(min_n)
    if len(C) < 3:
        return None
    M = C.drop(columns="n_shipments")
    bw = base_weights(M, weight_mode, slider_vals)
    r, w = D.rank_suppliers(C, lam, bw)
    r0, _ = D.rank_suppliers(C, 0.0, bw)
    rank0 = r0.loc[r.index, "Rank"].values
    moves = [move_label(int(a - b)) for a, b in zip(rank0, r["Rank"].values)]
    tbl = pd.DataFrame({
        t("Rank", lang): r["Rank"].values,
        t("Supplier", lang): r.index,
        t("Score", lang): r["Score"].round(3).values,
        t("Change vs. ignoring risk", lang): moves,
        t("Shipments", lang): r["n_shipments"].values,
        t("On-time %", lang): (100 * r["on_time_rate"]).round(1).values,
        t("Risk score %", lang): ((100 * r["ai_risk"]).round(1).values
                                  if "ai_risk" in r else np.nan),
    })
    return C, bw, r, r0, w, tbl, moves


def cb_rank(lang, lam, weight_mode, min_n, *slider_vals):
    if APP["out"] is None:
        return None, None, None, t("Load data and run the analysis first.", lang), ""
    res = ranking_table(lam, weight_mode, min_n, slider_vals, lang)
    if res is None:
        return (None, None, None,
                t("At least 3 suppliers are needed; lower the minimum shipments.", lang), "")
    C, bw, r, r0, w, tbl, moves = res
    rho = spearmanr(r0.loc[r.index, "Rank"], r["Rank"])[0]
    wt = pd.DataFrame({
        t("Criterion", lang): [crit_name(c, lang) for c in w.index],
        t("Group", lang): [t(D.CRITERIA_META[c][2], lang) for c in w.index],
        t("Direction", lang): [t("higher is better", lang) if D.CRITERIA_META[c][1] == "benefit"
                               else t("lower is better", lang) for c in w.index],
        t("Weight", lang): w.round(3).values})
    n = min(15, len(r))
    fig, ax = new_fig(7, 0.32 * n + 1)
    top = r.head(n)[::-1]
    colors = [HIGHLIGHT if i == n - 1 else NEUTRAL_LIGHT for i in range(n)]
    ax.barh([short(s) for s in top.index], top["Score"], color=colors)
    ax.set_xlabel(t("Overall score (higher = better)", lang))
    ax.set_title(t("Top {n} suppliers (λ = {lam})", lang, n=n, lam=fmt_num(lam, 1, lang)))
    ax.set_xlim(0, 1)
    fig.tight_layout()
    best = r.index[0]
    prev = int(r0.loc[best, "Rank"])
    attitude = (t("risk-neutral", lang) if lam == 0 else t("risk-averse", lang) if lam >= 0.5
                else t("moderately risk-averse", lang))
    n_drop = sum(m.startswith("▼") for m in moves)
    impact = (t("changes the ranking a lot", lang) if rho < 0.7 else
              t("changes the ranking somewhat", lang) if rho < 0.9
              else t("barely changes the ranking", lang))
    lam_s = fmt_num(lam, 1, lang)
    md = (t("### Recommended supplier: {best}", lang, best=best) + "\n"
          + t("On-time delivery **{p}**", lang, p=pct(r["on_time_rate"].iloc[0], 1, lang))
          + (t(" · chance of a late delivery **{p}**", lang, p=pct(r["ai_risk"].iloc[0], 1, lang))
             if "ai_risk" in r else "")
          + "\n\n" + t("Your setting: **{att}** (λ = {lam}).", lang, att=attitude, lam=lam_s) + " "
          + (t("If risk were ignored, this supplier would be **#{prev}**.", lang, prev=prev) + " "
             if lam > 0 else "")
          + (t("Taking risk into account {impact}: {k} supplier(s) drop because of their delay "
               "risk (▼ in the table).", lang, impact=impact, k=n_drop) if lam > 0 else
             t("Move the slider to the right to see how risk changes the ranking.", lang)))
    wt_md = t("Rank agreement between the current ranking and the risk-neutral ranking "
              "(λ = 0): Spearman ρ = {rho}. Ranking method: entropy/user weights + TOPSIS.",
              lang, rho=fmt_num(rho, 2, lang))
    return tbl, fig, wt, md, wt_md


def cb_download(lang, lam, weight_mode, min_n, *slider_vals):
    if APP["out"] is None:
        return None
    res = ranking_table(lam, weight_mode, min_n, slider_vals, lang)
    if res is None:
        return None
    name = "tedarikci_siralamasi" if lang == "tr" else "supplier_ranking"
    path = os.path.join(tempfile.gettempdir(), f"{name}_lambda_{lam:.1f}.csv")
    # Turkish Excel expects ";" as separator and "," as decimal mark
    res[5].to_csv(path, index=False, encoding="utf-8-sig",
                  sep=";" if lang == "tr" else ",", decimal="," if lang == "tr" else ".")
    return path


def cb_lambda_plot(lang, weight_mode, min_n, *slider_vals):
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
    ax.set_xlabel(t("Risk attitude λ", lang))
    ax.set_ylabel(t("Rank (1 = best)", lang))
    ax.set_title(t("How the ranking changes with risk attitude", lang))
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    return fig


def cb_robust(lang, lam, weight_mode, min_n, *slider_vals):
    if APP["out"] is None:
        return t("Run the analysis first.", lang), None
    C = criteria_now(min_n)
    if len(C) < 3:
        return t("At least 3 suppliers are needed.", lang), None
    bw = base_weights(C.drop(columns="n_shipments"), weight_mode, slider_vals)
    R = D.method_ranks(C, lam, bw)
    rho_v = spearmanr(R["TOPSIS"], R["VIKOR"])[0]
    rho_s = spearmanr(R["TOPSIS"], R["SAW"])[0]
    same = R.idxmin().nunique() == 1
    md = (t("Same weights, three different MCDM methods (λ = {lam}).", lang,
            lam=fmt_num(lam, 1, lang)) + "\n\n"
          + "- " + t("Rank agreement TOPSIS–VIKOR: **ρ = {v}**, TOPSIS–SAW: **ρ = {s}**", lang,
                     v=fmt_num(rho_v, 2, lang), s=fmt_num(rho_s, 2, lang)) + "\n"
          + "- " + t("All three methods recommend the same supplier: **{ans}**", lang,
                     ans=t("Yes", lang) if same else t("No", lang))
          + (f" ({R.index[0]})" if same else ""))
    tbl = R.head(10).reset_index().rename(columns={"supplier": t("Supplier", lang)})
    return md, tbl


# ---------------- 3) supplier scorecard ----------------
def cb_card(lang, supplier, lam, min_n):
    if APP["out"] is None or not supplier:
        return t("Run the analysis first.", lang), None, None, ""
    out = APP["out"]
    std = out["std"]
    C = D.supplier_criteria(std, shipment_risk=out.get("shipment_risk"),
                            supplier_risk=out.get("supplier_risk"), min_shipments=1)
    if supplier not in C.index:
        return t("No data for this supplier.", lang), None, None, ""
    # comparison set: suppliers above the threshold + the selected supplier
    C = C[(C["n_shipments"] >= int(min_n)) | (C.index == supplier)]
    rows, pcts, strong, weak = [], {}, [], []
    for c in C.columns.drop("n_shipments"):
        v, med = C.loc[supplier, c], C[c].median()
        is_benefit = D.CRITERIA_META[c][1] == "benefit"
        better = (v >= med) if is_benefit else (v <= med)
        name = t(FRIENDLY.get(c, c), lang)
        pcts[name] = 100 * C[c].rank(pct=True, ascending=is_benefit)[supplier]
        line = (f"**{name}:** {friendly_value(c, v, lang)} "
                f"({t('typical supplier', lang)}: {friendly_value(c, med, lang)})")
        (strong if better else weak).append(line)
        rows.append(f"| {crit_name(c, lang)} | {fmt_num(v, 3, lang)} | {fmt_num(med, 3, lang)} | "
                    f"{t('better', lang) if better else t('worse', lang)} |")
    n = int(C.loc[supplier, "n_shipments"])
    rank_txt = ""
    if len(C) >= 3:
        r, _ = D.rank_suppliers(C, lam)
        rank_txt = t(" · currently **#{k} of {m}** suppliers", lang,
                     k=int(r.loc[supplier, "Rank"]), m=len(r))
    none_line = "- " + t("none", lang)
    md = (f"### {supplier}\n" + t("{n} past shipments", lang, n=n) + rank_txt
          + ("\n\n*" + t("Few past shipments: interpret with care.", lang) + "*" if n < 10 else "")
          + "\n\n#### " + t("Strengths", lang) + "\n"
          + ("\n".join(f"- {x}" for x in strong) or none_line)
          + "\n\n#### " + t("Weaknesses", lang) + "\n"
          + ("\n".join(f"- {x}" for x in weak) or none_line))
    raw_md = (t("Criterion values used by the ranking model (median of all evaluated suppliers "
                "for comparison):", lang) + "\n\n"
              + f"| {t('Criterion', lang)} | {t('Supplier', lang)} | {t('Median', lang)} | "
                f"{t('Status', lang)} |\n|---|---|---|---|\n"
              + "\n".join(rows))
    fig, ax = new_fig(7, 3.6)
    s = pd.Series(pcts).sort_values()
    ax.barh(s.index, s.values, color=[GOOD if v >= 50 else BAD for v in s.values])
    ax.axvline(50, color="gray", lw=0.8, ls="--")
    ax.set_xlim(0, 100)
    ax.set_xlabel(t("Better than ...% of suppliers", lang))
    ax.set_title(t("Compared with other suppliers (green: above average · red: below)", lang))
    fig.tight_layout()

    fig2 = None
    if out["mode"] == "ml":
        cats, nums = D.feature_columns(std)
        Xs = D.make_X(std[std["supplier"] == supplier], cats, nums).iloc[:40]
        G = explain(out["final_model"], Xs, cats)
        if G is not None:
            imp = G.mean().sort_values(key=np.abs, ascending=False).head(8)[::-1]
            fig2, ax2 = new_fig(7, 3.6)
            ax2.barh([feat_name(c, lang) for c in imp.index], imp.values,
                     color=[BAD if v > 0 else GOOD for v in imp.values])
            ax2.axvline(0, color="gray", lw=0.8)
            ax2.set_title(t("What drives this supplier's delay risk\n"
                            "red: increases risk · green: decreases risk", lang))
            fig2.tight_layout()
    if fig2 is None:
        yr = std[std["supplier"] == supplier].groupby("year")["late"].mean() * 100
        allyr = std.groupby("year")["late"].mean() * 100
        fig2, ax2 = new_fig(7, 3.6)
        ax2.plot(allyr.index, allyr.values, color="gray", ls="--", label=t("All suppliers", lang))
        ax2.plot(yr.index, yr.values, marker="o", color=NEUTRAL, label=short(supplier))
        ax2.set_title(t("Late delivery rate by year (%)", lang))
        ax2.legend(fontsize=8)
        fig2.tight_layout()
    return md, fig, fig2, raw_md


# ---------------- 4) new order risk prediction ----------------
def _predict(row, cats, nums):
    out = APP["out"]
    X = D.make_X(pd.DataFrame([row]), cats, nums)
    p = out["final_model"].predict_proba(X)[0, 1] * out["calib"]
    return float(np.clip(p, 0, 1)), X


def cb_whatif(lang, supplier, ship_mode, destination, quantity, line_value, unit_price,
              lead_time, month):
    out = APP["out"]
    if out is None:
        return t("Run the analysis first.", lang), None, None
    std = out["std"]
    if out["mode"] != "ml":
        r = out["supplier_risk"].get(supplier, std["late"].mean())
        return (t("Shipment-level AI prediction is not available in small-data mode. "
                  "Bayesian delay risk for **{s}**: **{p}** (overall average {avg}).", lang,
                  s=supplier, p=pct(r, 1, lang), avg=pct(std["late"].mean(), 1, lang)),
                None, None)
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
    level = (t("High", lang) if p > 2 * base else
             (t("Medium", lang) if p > base else t("Low", lang)))

    # Decision aid: same order with every shipment mode
    mode_tbl, safest = None, None
    col_mode, col_risk = t("Shipment mode", lang), t("Predicted delay risk %", lang)
    if "ship_mode" in cats:
        res = []
        for m in sorted(std["ship_mode"].unique()):
            if m == "Unknown":
                continue
            pm, _ = _predict({**row, "ship_mode": m}, cats, nums)
            res.append({col_mode: m, col_risk: round(100 * pm, 1)})
        if res:
            mode_tbl = pd.DataFrame(res).sort_values(col_risk)
            safest = mode_tbl.iloc[0]
    md = (t("### Predicted probability of delay: {p} ({level} risk)", lang,
            p=pct(p, 1, lang), level=level) + "\n"
          + "- " + t("Overall average: {p}", lang, p=pct(base, 1, lang)) + "\n"
          + ("- " + t("Historical late rate of {s}: {p}", lang, s=short(supplier, 45),
                      p=pct(sup_rate, 1, lang)) + "\n" if pd.notna(sup_rate) else "")
          + ("- " + t("Lowest-risk shipment mode for this order: **{m}** ({p})", lang,
                      m=safest[col_mode], p=pct(safest[col_risk] / 100, 1, lang)) + "\n"
             if safest is not None else "")
          + "\n*" + t("Differences of one or two percentage points are within model "
                      "uncertainty.", lang) + "*")
    fig = None
    G = explain(out["final_model"], X, cats)
    if G is not None:
        s = G.iloc[0].sort_values(key=np.abs, ascending=False).head(8)[::-1]
        fig, ax = new_fig(7, 3.6)
        ax.barh([feat_name(c, lang) for c in s.index], s.values,
                color=[BAD if v > 0 else GOOD for v in s.values])
        ax.axvline(0, color="gray", lw=0.8)
        ax.set_title(t("Why this prediction?\nred: increases risk · green: decreases risk", lang))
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


# ---------------- language switch ----------------
def weight_choices(lang):
    return [(t("Automatic (calculated from the data)", lang), W_ENTROPY),
            (t("My own priorities", lang), W_USER)]


def lang_button_label(lang):
    # the button always offers the other language
    return "🌐 Türkçe" if lang == "en" else "🌐 English"


def static_texts(lang, ui):
    """gr.update objects for every component whose text depends on the language.
    `ui` is the ordered list of (component, kind, key) collected in build_ui()."""
    import gradio as gr
    ups = []
    for _, kind, spec in ui:
        if kind in ("md", "button"):
            ups.append(gr.update(value=t(spec, lang)))
        elif kind == "label":
            ups.append(gr.update(label=t(spec, lang)))
        elif kind == "label_info":
            ups.append(gr.update(label=t(spec[0], lang), info=t(spec[1], lang)))
        elif kind == "field":
            lbl, req = D.STANDARD_FIELDS[spec]
            ups.append(gr.update(label=t(lbl, lang) + (" *" if req else "")))
        elif kind == "radio":
            ups.append(gr.update(label=t(spec, lang), choices=weight_choices(lang)))
        elif kind == "crit_slider":
            ups.append(gr.update(label=t(FRIENDLY.get(spec, D.crit_label(spec)), lang)))
        else:
            ups.append(gr.update())
    return ups


def cb_refresh_dynamic(lang):
    """Texts and charts produced earlier, redrawn in the new language."""
    tech, tbl = tech_details(APP["out"], lang)
    return [status_text(lang), load_message(lang), run_message(lang), overview_fig(lang),
            tech, tbl]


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


CSS = """
#title-row {align-items: center;}
#lang-btn {max-width: 140px; margin-left: auto;}
"""

HEADER_MD = ("# Risk-Aware AI-Supported Supplier Selection DSS\n"
             "Learns supplier delay risk from past orders, ranks suppliers according "
             "to how much you care about risk, and explains why.")


def build_ui(lang=DEFAULT_LANG):
    import gradio as gr
    has = APP["out"] is not None
    sup, modes, dests = current_cats_info() if has else ([], [], [])
    std = APP["out"]["std"] if has else None
    present = set(APP["out"]["criteria"].columns) if has else set(CRIT_CODES)
    ui = []   # (component, kind, text key) for everything the language button translates

    def reg(comp, kind, spec):
        ui.append((comp, kind, spec))
        return comp

    def med(c, d=0):
        return float(std[c].median()) if has and c in std and std[c].notna().any() else d

    theme = make_theme()
    kwargs = {"title": "Risk-Aware Supplier Selection DSS"}
    sig = inspect.signature(gr.Blocks.__init__).parameters
    if "theme" in sig:
        kwargs["theme"] = theme
    if "css" in sig:
        kwargs["css"] = CSS
    APP["theme"], APP["css"] = theme, CSS

    with gr.Blocks(**kwargs) as demo:
        lang_state = gr.State(lang)
        with gr.Row(elem_id="title-row"):
            with gr.Column(scale=8):
                reg(gr.Markdown(t(HEADER_MD, lang)), "md", HEADER_MD)
            with gr.Column(scale=1, min_width=130):
                b_lang = gr.Button(lang_button_label(lang), elem_id="lang-btn", size="sm")
        banner = gr.Markdown(status_text(lang))

        with gr.Tabs(selected="rank" if has else "data"):
            # ---------- tab 1 ----------
            k = "1. Data and mapping"
            with reg(gr.Tab(t(k, lang), id="data"), "label", k):
                k = ("**Step 1:** upload a file (or use the demo). **Step 2:** check the "
                     "column mapping. **Step 3:** click *Run analysis*.")
                reg(gr.Markdown(t(k, lang)), "md", k)
                with gr.Row():
                    k = "Upload CSV / Excel"
                    f_in = reg(gr.File(label=t(k, lang), file_types=[".csv", ".xlsx", ".xls"]),
                               "label", k)
                    with gr.Column():
                        k = "Read file"
                        b_load = reg(gr.Button(t(k, lang)), "button", k)
                        k = "Load demo small-business data (synthetic)"
                        b_demo = reg(gr.Button(t(k, lang)), "button", k)
                load_md = gr.Markdown(load_message(lang))
                k = "Column mapping (required fields are marked with *)"
                with reg(gr.Accordion(t(k, lang), open=not has), "label", k):
                    init_cols = [NONE] + (list(APP["raw"].columns) if APP["raw"] is not None
                                          else [])
                    map_dd = []
                    for start in range(0, len(FIELD_KEYS), 4):
                        with gr.Row():
                            for f in FIELD_KEYS[start:start + 4]:
                                lbl, req = D.STANDARD_FIELDS[f]
                                map_dd.append(reg(gr.Dropdown(
                                    choices=init_cols,
                                    value=(APP["mapping"] or {}).get(f, NONE),
                                    label=t(lbl, lang) + (" *" if req else ""),
                                    allow_custom_value=True), "field", f))
                    k = "Advanced options"
                    with reg(gr.Accordion(t(k, lang), open=False), "label", k):
                        with gr.Row():
                            k = "Additional categorical columns for the AI model (optional)"
                            extra_dd = reg(gr.Dropdown(
                                choices=list(APP["raw"].columns) if APP["raw"] is not None else [],
                                value=APP["extra"], multiselect=True, label=t(k, lang)),
                                "label", k)
                            k = ("SCMS data: direct deliveries only", "Ignored for other datasets.")
                            only_direct = reg(gr.Checkbox(value=True, label=t(k[0], lang),
                                                          info=t(k[1], lang)), "label_info", k)
                k = ("Minimum number of past orders per supplier",
                     "Suppliers with fewer orders are not evaluated.")
                min_n_run = reg(gr.Slider(1, 50, value=10, step=1, label=t(k[0], lang),
                                          info=t(k[1], lang)), "label_info", k)
                k = "Run analysis"
                b_run = reg(gr.Button(t(k, lang), variant="primary"), "button", k)
                run_md = gr.Markdown(run_message(lang))
                k = "Overview"
                ov_plot = reg(gr.Plot(value=overview_fig(lang), label=t(k, lang)), "label", k)
                k = "Technical details: AI model performance"
                with reg(gr.Accordion(t(k, lang), open=False), "label", k):
                    tech0, tbl0 = tech_details(APP["out"], lang)
                    tech_md = gr.Markdown(tech0)
                    k = "Model comparison on later, unseen shipments"
                    model_tbl = reg(gr.Dataframe(value=tbl0, label=t(k, lang)), "label", k)

            # ---------- tab 2 ----------
            k = "2. Supplier ranking"
            with reg(gr.Tab(t(k, lang), id="rank"), "label", k):
                with gr.Row():
                    with gr.Column(scale=1):
                        k = ("How much do you care about delay risk? (λ)",
                             "0 = ignore risk · 0.3 = moderate · 1 = only risk matters")
                        lam = reg(gr.Slider(0, 1, value=0.3, step=0.1, label=t(k[0], lang),
                                            info=t(k[1], lang)), "label_info", k)
                        k = ("Minimum number of past orders",
                             "Suppliers with fewer orders are not ranked.")
                        min_n = reg(gr.Slider(1, 50, value=10, step=1, label=t(k[0], lang),
                                              info=t(k[1], lang)), "label_info", k)
                        k = "Set your own priorities"
                        with reg(gr.Accordion(t(k, lang), open=False), "label", k):
                            k = "How important is each criterion?"
                            wmode = reg(gr.Radio(weight_choices(lang), value=W_ENTROPY,
                                                 label=t(k, lang)), "radio", k)
                            k = ("Select **My own priorities** for the sliders below to "
                                 "take effect. Only their relative sizes matter.")
                            reg(gr.Markdown(t(k, lang)), "md", k)
                            sliders = [reg(gr.Slider(0, 1, value=0.5, step=0.05,
                                                     label=t(FRIENDLY.get(c, D.crit_label(c)),
                                                             lang),
                                                     visible=(c in present)), "crit_slider", c)
                                       for c in CRIT_CODES]
                        k = "Update ranking"
                        b_rank = reg(gr.Button(t(k, lang), variant="primary"), "button", k)
                    with gr.Column(scale=2):
                        rank_md = gr.Markdown()
                        rank_plot = gr.Plot(show_label=False)
                k = "Full ranking (▲/▼ = places gained/lost compared with ignoring risk)"
                rank_tbl = reg(gr.Dataframe(label=t(k, lang)), "label", k)
                with gr.Row():
                    k = "Download ranking as CSV"
                    b_csv = reg(gr.Button(t(k, lang)), "button", k)
                    k = "Ranking file"
                    csv_out = reg(gr.File(label=t(k, lang), interactive=False), "label", k)
                k = "Technical details: criteria weights"
                with reg(gr.Accordion(t(k, lang), open=False), "label", k):
                    w_md = gr.Markdown()
                    w_tbl = gr.Dataframe()
                k = "Technical details: how ranks shift as λ changes"
                with reg(gr.Accordion(t(k, lang), open=False), "label", k):
                    k = "Draw chart"
                    b_lam = reg(gr.Button(t(k, lang)), "button", k)
                    lam_plot = gr.Plot(show_label=False)
                k = "Technical details: robustness check (TOPSIS vs VIKOR vs SAW)"
                with reg(gr.Accordion(t(k, lang), open=False), "label", k):
                    k = "Compare methods"
                    b_rob = reg(gr.Button(t(k, lang)), "button", k)
                    rob_md = gr.Markdown()
                    rob_tbl = gr.Dataframe()

            # ---------- tab 3 ----------
            k = "3. Supplier scorecard"
            with reg(gr.Tab(t(k, lang), id="card"), "label", k):
                k = ("Select a supplier to see its strengths, weaknesses and what drives "
                     "its delay risk. The rank uses the settings of the ranking tab.")
                reg(gr.Markdown(t(k, lang)), "md", k)
                k = "Supplier"
                card_sup = reg(gr.Dropdown(choices=sup, value=sup[0] if sup else None,
                                           label=t(k, lang), allow_custom_value=True), "label", k)
                card_md = gr.Markdown()
                with gr.Row():
                    card_plot = gr.Plot(show_label=False)
                    card_shap = gr.Plot(show_label=False)
                k = "Technical details: criterion values"
                with reg(gr.Accordion(t(k, lang), open=False), "label", k):
                    card_raw = gr.Markdown()

            # ---------- tab 4 ----------
            k = "4. New order risk"
            with reg(gr.Tab(t(k, lang), id="whatif"), "label", k):
                k = ("Estimate the delay risk of a planned order before placing it, and "
                     "compare shipment modes (AI mode only).")
                reg(gr.Markdown(t(k, lang)), "md", k)
                with gr.Row():
                    k = "Supplier"
                    w_sup = reg(gr.Dropdown(choices=sup, value=sup[0] if sup else None,
                                            label=t(k, lang), allow_custom_value=True), "label", k)
                    k = "Shipment mode"
                    w_mode = reg(gr.Dropdown(choices=modes, value=modes[0] if modes else None,
                                             label=t(k, lang), allow_custom_value=True),
                                 "label", k)
                    k = "Destination"
                    w_dest = reg(gr.Dropdown(choices=dests, value=dests[0] if dests else None,
                                             label=t(k, lang), allow_custom_value=True),
                                 "label", k)
                with gr.Row():
                    k = "Quantity"
                    w_q = reg(gr.Number(value=med("quantity", 1000), label=t(k, lang)), "label", k)
                    k = "Order value"
                    w_v = reg(gr.Number(value=med("line_value", 10000), label=t(k, lang)),
                              "label", k)
                    k = "Unit price"
                    w_p = reg(gr.Number(value=med("unit_price", 1), label=t(k, lang)), "label", k)
                    k = ("Lead time (days)", "Days between order and promised delivery")
                    w_lt = reg(gr.Number(value=med("lead_time_days", 90), label=t(k[0], lang),
                                         info=t(k[1], lang)), "label_info", k)
                    k = "Delivery month"
                    w_m = reg(gr.Slider(1, 12, value=6, step=1, label=t(k, lang)), "label", k)
                k = "Predict risk"
                b_pred = reg(gr.Button(t(k, lang), variant="primary"), "button", k)
                with gr.Row():
                    with gr.Column():
                        pred_md = gr.Markdown()
                        k = "Same order, different shipment modes"
                        mode_tbl = reg(gr.Dataframe(label=t(k, lang)), "label", k)
                    pred_plot = gr.Plot(show_label=False)

        # ---------- events ----------
        rank_inputs = [lang_state, lam, wmode, min_n] + sliders
        rank_outputs = [rank_tbl, rank_plot, w_tbl, rank_md, w_md]
        card_inputs = [lang_state, card_sup, lam, min_n]
        card_outputs = [card_md, card_plot, card_shap, card_raw]
        whatif_inputs = [lang_state, w_sup, w_mode, w_dest, w_q, w_v, w_p, w_lt, w_m]
        whatif_outputs = [pred_md, pred_plot, mode_tbl]

        b_load.click(cb_load_file, [lang_state, f_in], [load_md] + map_dd + [extra_dd])
        b_demo.click(cb_load_demo, [lang_state], [load_md] + map_dd + [extra_dd])
        b_run.click(cb_run, [lang_state, min_n_run, only_direct, extra_dd] + map_dd,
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
        b_lam.click(cb_lambda_plot, [lang_state, wmode, min_n] + sliders, [lam_plot])
        b_rob.click(cb_robust, rank_inputs, [rob_md, rob_tbl])
        card_sup.change(cb_card, card_inputs, card_outputs)
        lam.release(cb_card, card_inputs, card_outputs)
        w_sup.change(cb_supplier_defaults, [w_sup], [w_q, w_v, w_p, w_lt])
        b_pred.click(cb_whatif, whatif_inputs, whatif_outputs)

        # ----- language button: switch every text, then redraw what is on screen -----
        ui_comps = [c for c, _, _ in ui]

        def cb_switch(cur):
            new = other_lang(cur)
            return [new, gr.update(value=lang_button_label(new))] + static_texts(new, ui)

        def cb_redo_lambda(lang_, plot_now, weight_mode, min_n_, *sv):
            if plot_now is None:
                return gr.update()
            return cb_lambda_plot(lang_, weight_mode, min_n_, *sv)

        def cb_redo_robust(lang_, md_now, *args):
            if not md_now:
                return gr.update(), gr.update()
            return cb_robust(lang_, *args)

        def cb_redo_whatif(lang_, md_now, *args):
            if not md_now:
                return gr.update(), gr.update(), gr.update()
            return cb_whatif(lang_, *args)

        (b_lang.click(cb_switch, [lang_state], [lang_state, b_lang] + ui_comps)
         .then(cb_refresh_dynamic, [lang_state],
               [banner, load_md, run_md, ov_plot, tech_md, model_tbl])
         .then(cb_rank, rank_inputs, rank_outputs)
         .then(cb_card, card_inputs, card_outputs)
         .then(cb_redo_lambda, [lang_state, lam_plot, wmode, min_n] + sliders, [lam_plot])
         .then(cb_redo_robust, [lang_state, rob_md] + rank_inputs[1:], [rob_md, rob_tbl])
         .then(cb_redo_whatif, [lang_state, pred_md] + whatif_inputs[1:], whatif_outputs))

        if has:
            demo.load(cb_rank, rank_inputs, rank_outputs)
            demo.load(cb_card, card_inputs, card_outputs)
    return demo


def launch(demo, share=True, debug=False, **extra):
    """Launch the interface; passes the lilac theme and CSS where the Gradio version expects
    them. Extra keyword arguments (e.g. server_name, server_port) are passed on when supported."""
    params = inspect.signature(demo.launch).parameters
    kwargs = {"share": share, "debug": debug}
    if "theme" in params and "theme" in APP:
        kwargs["theme"] = APP["theme"]
    if "css" in params and "css" in APP:
        kwargs["css"] = APP["css"]
    kwargs.update({k: v for k, v in extra.items() if k in params})
    return demo.launch(**kwargs)
