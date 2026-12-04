# ============================================================
# Risk-Aware AI-Supported Supplier Selection and Evaluation DSS
# Core module (dataset-agnostic)
# ============================================================
import os
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import clone

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

BASELINE = "Baseline: historical late rate"

# FAST mode (set the environment variable DSS_FAST=1) uses lighter models so that
# analyses of newly uploaded data finish quickly on small web servers.
FAST = os.environ.get("DSS_FAST", "0") == "1"
N_TREES = 150 if FAST else 400
N_BOOST = 150 if FAST else 300
N_FOLDS = 3 if FAST else 5

# ------------------------------------------------------------
# 1) GENERIC DATA SCHEMA
# ------------------------------------------------------------
# Every dataset is converted into these standard fields.
#   field: (display label, required?)
STANDARD_FIELDS = {
    "supplier":       ("Supplier name", True),
    "promised_date":  ("Promised / scheduled delivery date", True),
    "delivered_date": ("Actual delivery date", True),
    "order_date":     ("Order date", False),
    "item":           ("Item / product", False),
    "quantity":       ("Quantity", False),
    "unit_price":     ("Unit price", False),
    "line_value":     ("Line value (total amount)", False),
    "freight_cost":   ("Freight cost", False),
    "ship_mode":      ("Shipment mode", False),
    "destination":    ("Destination / region", False),
    "returned_qty":   ("Returned / defective quantity", False),
}

# Ready-made mapping for the USAID SCMS dataset
SCMS_MAPPING = {
    "supplier": "Vendor",
    "promised_date": "Scheduled Delivery Date",
    "delivered_date": "Delivered to Client Date",
    "order_date": "PO Sent to Vendor Date",
    "item": "Item Description",
    "quantity": "Line Item Quantity",
    "unit_price": "Unit Price",
    "line_value": "Line Item Value",
    "freight_cost": "Freight Cost (USD)",
    "ship_mode": "Shipment Mode",
    "destination": "Country",
}
SCMS_EXTRA_CATS = ["Product Group", "Sub Classification", "Vendor INCO Term",
                   "First Line Designation"]

DATE_FORMATS = ["%d-%b-%y", "%m/%d/%y", "%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y",
                "%m/%d/%Y", "%Y/%m/%d", "%d-%m-%Y"]


def parse_dates(s):
    """Try several date formats; unparseable values become NaT."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    s = s.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in DATE_FORMATS:
        miss = out.isna()
        if not miss.any():
            break
        out[miss] = pd.to_datetime(s[miss], format=fmt, errors="coerce")
    miss = out.isna() & s.notna()
    if miss.any():
        try:
            out[miss] = pd.to_datetime(s[miss], errors="coerce", format="mixed")
        except Exception:
            pass
    return out


def to_num(s):
    """Convert to numeric; text such as 'Freight Included...' becomes NaN."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    return pd.to_numeric(s.astype("string").str.replace(",", "", regex=False),
                         errors="coerce")


def standardize(raw, mapping, extra_cats=None, row_filter=None):
    """Convert raw data to the standard schema and add derived fields."""
    extra_cats = [c for c in (extra_cats or []) if c in raw.columns]
    df = raw.copy()
    if row_filter is not None:
        df = df[row_filter(df)].copy()
    missing = [f for f, (_, req) in STANDARD_FIELDS.items()
               if req and not mapping.get(f)]
    if missing:
        raise ValueError(f"Required field(s) not mapped: {missing}")

    std = pd.DataFrame(index=df.index)
    for field, col in mapping.items():
        if col and col in df.columns:
            std[field] = df[col]
    for c in extra_cats:
        std["x_" + c] = df[c].astype("string").fillna("Unknown")

    for c in ["promised_date", "delivered_date", "order_date"]:
        if c in std:
            std[c] = parse_dates(std[c])
    for c in ["quantity", "unit_price", "line_value", "freight_cost", "returned_qty"]:
        if c in std:
            std[c] = to_num(std[c])
    for c in ["supplier", "item", "ship_mode", "destination"]:
        if c in std:
            std[c] = std[c].astype("string").str.strip().fillna("Unknown")

    n0 = len(std)
    std = std.dropna(subset=["supplier", "promised_date", "delivered_date"])
    std["delay_days"] = (std["delivered_date"] - std["promised_date"]).dt.days
    std["late"] = (std["delay_days"] > 0).astype(int)
    std["pos_delay"] = std["delay_days"].clip(lower=0)
    std["month"] = std["promised_date"].dt.month
    std["year"] = std["promised_date"].dt.year
    if "order_date" in std:
        lt = (std["promised_date"] - std["order_date"]).dt.days
        std["lead_time_days"] = lt.where(lt >= 0)
    std.attrs["dropped_rows"] = n0 - len(std)
    std.attrs["extra_cats"] = ["x_" + c for c in extra_cats]
    return std.reset_index(drop=True)


def data_mode(std, min_rows=300, min_late=30):
    """Operating mode based on data size: 'ml' (AI model) or 'stat' (small data)."""
    if len(std) >= min_rows and std["late"].sum() >= min_late \
            and std["late"].nunique() == 2:
        return "ml"
    return "stat"


# ------------------------------------------------------------
# 2) AI RISK MODEL (shipment-level delay prediction)
# ------------------------------------------------------------
def feature_columns(std):
    cats = [c for c in ["supplier", "ship_mode", "destination"] if c in std]
    cats += std.attrs.get("extra_cats", [])
    nums = []
    for c in ["quantity", "line_value", "unit_price", "lead_time_days", "month"]:
        if c in std and std[c].notna().mean() > 0.3:
            nums.append(c)
    return cats, nums


def make_X(std, cats, nums):
    X = std[cats + nums].copy()
    for c in cats:
        X[c] = X[c].astype(str)
    for c in ["quantity", "line_value", "unit_price"]:
        if c in nums:
            X[c] = np.log1p(X[c].clip(lower=0))
    return X


def _preprocessor(cats, nums, scale):
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    try:
        ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                            sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer([
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant",
                                                fill_value="Unknown")),
                          ("ohe", ohe)]), cats),
        ("num", Pipeline(num_steps), nums),
    ])


def model_zoo(cats, nums, pos_weight):
    zoo = {
        "Logistic Regression": Pipeline([
            ("pre", _preprocessor(cats, nums, True)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5))]),
        "Random Forest": Pipeline([
            ("pre", _preprocessor(cats, nums, False)),
            ("clf", RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=3,
                                           class_weight="balanced_subsample",
                                           n_jobs=-1, random_state=42))]),
        "Gradient Boosting (HGB)": Pipeline([
            ("pre", _preprocessor(cats, nums, False)),
            ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=N_BOOST,
                                                   max_leaf_nodes=15,
                                                   l2_regularization=1.0,
                                                   class_weight="balanced",
                                                   random_state=42))]),
    }
    if HAS_XGB:
        zoo["XGBoost"] = Pipeline([
            ("pre", _preprocessor(cats, nums, False)),
            ("clf", XGBClassifier(n_estimators=N_TREES, learning_rate=0.05, max_depth=4,
                                  subsample=0.8, colsample_bytree=0.8,
                                  scale_pos_weight=pos_weight, eval_metric="logloss",
                                  random_state=42, n_jobs=-1))])
    return zoo


def _metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    return {"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
            "F1": f1_score(y, yhat, zero_division=0),
            "Precision": precision_score(y, yhat, zero_division=0),
            "Recall": recall_score(y, yhat, zero_division=0)}


def cv_evaluate(std, n_splits=5):
    """Additional validation: stratified k-fold cross-validation (mean ± std)."""
    cats, nums = feature_columns(std)
    X, y = make_X(std, cats, nums), std["late"].values
    pos_w = (y == 0).sum() / max((y == 1).sum(), 1)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    rows = []
    for name, base in model_zoo(cats, nums, pos_w).items():
        sc = {"ROC-AUC": [], "PR-AUC": []}
        for tr, te in skf.split(X, y):
            p = clone(base).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
            sc["ROC-AUC"].append(roc_auc_score(y[te], p))
            sc["PR-AUC"].append(average_precision_score(y[te], p))
        rows.append({"Model": name,
                     **{k: f"{np.mean(v):.3f} ± {np.std(v):.3f}" for k, v in sc.items()}})
    return pd.DataFrame(rows).set_index("Model")


def temporal_split(std, train_frac=0.6):
    cut = std["promised_date"].quantile(train_frac)
    tr = std["promised_date"] <= cut
    return tr.values, (~tr).values, cut


def train_and_evaluate(std, train_frac=0.6):
    """Temporal validation: train on the past, test on the future."""
    cats, nums = feature_columns(std)
    X, y = make_X(std, cats, nums), std["late"].values
    tr, te, cut = temporal_split(std, train_frac)
    pos_w = (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)
    zoo = model_zoo(cats, nums, pos_w)
    rows, preds = [], {}

    # Baseline: supplier's historical late rate (classical approach without AI)
    hist = std[tr].groupby("supplier")["late"].mean()
    base_p = std.loc[te, "supplier"].map(hist).fillna(y[tr].mean()).values
    rows.append({"Model": BASELINE, **_metrics(y[te], base_p, thr=y[tr].mean())})
    preds[BASELINE] = base_p

    fitted = {}
    for name, pipe in zoo.items():
        pipe.fit(X[tr], y[tr])
        p = pipe.predict_proba(X[te])[:, 1]
        rows.append({"Model": name, **_metrics(y[te], p)})
        preds[name] = p
        fitted[name] = pipe
    res = pd.DataFrame(rows).set_index("Model").round(3)
    best = res.drop(index=BASELINE)["PR-AUC"].idxmax()
    info = {"cut_date": cut, "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "late_train": float(y[tr].mean()), "late_test": float(y[te].mean()),
            "cats": cats, "nums": nums, "best": best, "y_test": y[te],
            "test_preds": preds}
    return res, fitted, info


def fit_final_model(std, model_name):
    """Model used by the interface: trained on all available data."""
    cats, nums = feature_columns(std)
    X, y = make_X(std, cats, nums), std["late"].values
    pos_w = (y == 0).sum() / max((y == 1).sum(), 1)
    pipe = model_zoo(cats, nums, pos_w)[model_name]
    pipe.fit(X, y)
    return pipe


def oof_risk(std, model_name, n_splits=None):
    """Leakage-free (out-of-fold) delay probability for every shipment."""
    cats, nums = feature_columns(std)
    X, y = make_X(std, cats, nums), std["late"].values
    pos_w = (y == 0).sum() / max((y == 1).sum(), 1)
    base = model_zoo(cats, nums, pos_w)[model_name]
    oof = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=n_splits or N_FOLDS, shuffle=True, random_state=42)
    for tr, te in skf.split(X, y):
        m = clone(base).fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    # Balanced class weights inflate probabilities; rescale mean to the observed rate
    calib = y.mean() / oof.mean()
    return np.clip(oof * calib, 0, 1), calib


def stat_risk(std, k=10):
    """Small-data mode: Bayesian-smoothed late rate.
    Suppliers with few orders are pulled towards the overall mean."""
    p0 = std["late"].mean()
    g = std.groupby("supplier")["late"].agg(["sum", "count"])
    return (g["sum"] + k * p0) / (g["count"] + k)


# ------------------------------------------------------------
# 3) SUPPLIER CRITERIA MATRIX
# ------------------------------------------------------------
CRITERIA_META = {
    #  code            label                               type       group
    "price_index":   ("Price index",                      "cost",    "performance"),
    "freight_ratio": ("Freight ratio",                    "cost",    "performance"),
    "quality_rate":  ("Defect-free delivery rate",        "benefit", "performance"),
    "on_time_rate":  ("On-time delivery rate",            "benefit", "performance"),
    "experience":    ("Experience (log no. of shipments)", "benefit", "performance"),
    "avg_delay":     ("Average delay (days)",             "cost",    "risk"),
    "delay_std":     ("Delay volatility (days)",          "cost",    "risk"),
    "ai_risk":       ("Predicted risk score",             "cost",    "risk"),
}


def crit_label(c):
    return CRITERIA_META[c][0] if c in CRITERIA_META else c


FEATURE_LABELS = {"supplier": "Supplier", "ship_mode": "Shipment mode",
                  "destination": "Destination", "quantity": "Quantity",
                  "line_value": "Line value", "unit_price": "Unit price",
                  "lead_time_days": "Lead time (days)", "month": "Month"}


def feat_label(c):
    return FEATURE_LABELS.get(c, c[2:] if c.startswith("x_") else c)


def explain_rows(pipe, X_rows, cats):
    """SHAP contributions for the given rows, summed back to original columns.
    Returns None if SHAP is not installed."""
    try:
        import shap
    except Exception:
        return None
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    Z = pre.transform(X_rows)
    names = pre.get_feature_names_out()
    sv = shap.TreeExplainer(clf).shap_values(Z)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    orig = []
    for n in names:
        n2 = n.split("__", 1)[1]
        orig.append(next((c for c in cats if n2 == c or n2.startswith(c + "_")), n2))
    return pd.DataFrame(sv, columns=orig).T.groupby(level=0).sum().T


def occlusion_contrib(pipe, X_rows, X_background, k=25, seed=0):
    """Lightweight model explanation that does not need the shap package.
    For each feature, the prediction is compared with the average prediction obtained
    when that feature is replaced by values drawn from the data (a simple
    interventional, single-feature attribution). Positive = raises the risk."""
    bg = X_background.sample(min(k, len(X_background)), random_state=seed)
    base = pipe.predict_proba(X_rows)[:, 1]
    cols = list(X_rows.columns)
    blocks = []
    for col in cols:
        rep_rows = X_rows.loc[X_rows.index.repeat(len(bg))].copy()
        rep_rows[col] = np.tile(bg[col].values, len(X_rows))
        blocks.append(rep_rows)
    p = pipe.predict_proba(pd.concat(blocks, ignore_index=True))[:, 1]
    p = p.reshape(len(cols), len(X_rows), len(bg)).mean(axis=2)
    return pd.DataFrame((base[None, :] - p).T, columns=cols)


def grouped_importance(pipe, X_ref, y_ref=None, cats=None, nums=None, use_shap=True,
                       max_rows=2000):
    """Feature importance at original-column level. Uses SHAP if available,
    otherwise permutation importance. Returns (importance Series, SHAP matrix or None)."""
    cats, nums = cats or [], nums or []
    X_ref = X_ref.iloc[:max_rows]
    if use_shap:
        try:
            grouped = explain_rows(pipe, X_ref, cats)
            if grouped is None:
                raise ImportError("shap package is not installed")
            imp = grouped.abs().mean().sort_values(ascending=False)
            return imp, grouped
        except Exception as e:
            print("SHAP unavailable, falling back to permutation importance:", e)
    from sklearn.inspection import permutation_importance
    r = permutation_importance(pipe, X_ref, y_ref, scoring="average_precision",
                               n_repeats=5, random_state=42, n_jobs=-1)
    imp = pd.Series(r.importances_mean, index=X_ref.columns).sort_values(ascending=False)
    return imp, None


def supplier_criteria(std, shipment_risk=None, supplier_risk=None, min_shipments=10):
    """Aggregate shipments into supplier-level criteria.
    shipment_risk: per-shipment probability (ML mode)
    supplier_risk: per-supplier risk (statistical mode)"""
    d = std.copy()
    g = d.groupby("supplier")
    C = pd.DataFrame({"n_shipments": g.size()})

    if {"item", "unit_price"} <= set(d.columns) and d["unit_price"].notna().any():
        v = d[d["unit_price"] > 0].copy()
        v["ratio"] = v["unit_price"] / v.groupby("item")["unit_price"].transform("median")
        C["price_index"] = v.groupby("supplier")["ratio"].mean()
    if {"freight_cost", "line_value"} <= set(d.columns) and d["freight_cost"].notna().any():
        v = d[(d["line_value"] > 0) & d["freight_cost"].notna()].copy()
        v["fr"] = v["freight_cost"] / v["line_value"]
        C["freight_ratio"] = v.groupby("supplier")["fr"].median()
    if {"returned_qty", "quantity"} <= set(d.columns) and d["returned_qty"].notna().any():
        v = d[d["quantity"] > 0]
        C["quality_rate"] = 1 - v.groupby("supplier")["returned_qty"].sum() / \
            v.groupby("supplier")["quantity"].sum()
    C["on_time_rate"] = 1 - g["late"].mean()
    C["experience"] = np.log1p(C["n_shipments"])
    C["avg_delay"] = g["pos_delay"].mean()
    C["delay_std"] = g["pos_delay"].std(ddof=0)
    if shipment_risk is not None:
        d["_r"] = shipment_risk
        C["ai_risk"] = d.groupby("supplier")["_r"].mean()
    elif supplier_risk is not None:
        C["ai_risk"] = supplier_risk

    C = C[C["n_shipments"] >= min_shipments].copy()
    for c in C.columns:
        if C[c].isna().any():
            C[c] = C[c].fillna(C[c].median())
    keep = [c for c in CRITERIA_META if c in C and C[c].std() > 1e-12]
    return C[["n_shipments"] + keep]


# ------------------------------------------------------------
# 4) ENTROPY WEIGHTS + RISK-AWARE TOPSIS
# ------------------------------------------------------------
def winsorize(M, q=0.05):
    """Prevent single outliers from dominating the weights and the ranking."""
    if q <= 0 or len(M) < 10:
        return M.copy()
    return M.clip(lower=M.quantile(q), upper=M.quantile(1 - q), axis=1)


def entropy_weights(M, winsor=0.05):
    """Entropy weighting, computed after direction-aware min-max normalization."""
    M = winsorize(M, winsor)
    types = [CRITERIA_META[c][1] for c in M.columns]
    X = M.values.astype(float)
    rng = X.max(axis=0) - X.min(axis=0)
    rng = np.where(rng == 0, 1, rng)
    N = np.where(np.array(types) == "benefit",
                 (X - X.min(axis=0)) / rng, (X.max(axis=0) - X) / rng)
    X = N + 1e-6
    P = X / np.where(X.sum(axis=0) == 0, 1, X.sum(axis=0))
    k = 1 / np.log(len(X))
    with np.errstate(divide="ignore", invalid="ignore"):
        E = -k * np.nansum(np.where(P > 0, P * np.log(P), 0), axis=0)
    D = 1 - E
    return pd.Series(D / D.sum(), index=M.columns)


def risk_aware_weights(base_w, lam):
    """lam: total weight of the risk group. lam=0 risk-neutral, lam=1 risk only."""
    grp = pd.Series({c: CRITERIA_META[c][2] for c in base_w.index})
    w = base_w.copy().astype(float)
    for g_name, share in [("performance", 1 - lam), ("risk", lam)]:
        idx = grp[grp == g_name].index
        if len(idx) and w[idx].sum() > 0:
            w[idx] = w[idx] / w[idx].sum() * share
    return w / w.sum()


def topsis(M, w, types):
    X = M.values.astype(float)
    R = X / np.sqrt((X ** 2).sum(axis=0))
    V = R * w.values
    benefit = np.array([t == "benefit" for t in types])
    best = np.where(benefit, V.max(axis=0), V.min(axis=0))
    worst = np.where(benefit, V.min(axis=0), V.max(axis=0))
    dp = np.sqrt(((V - best) ** 2).sum(axis=1))
    dn = np.sqrt(((V - worst) ** 2).sum(axis=1))
    return pd.Series(dn / (dp + dn), index=M.index)


def rank_suppliers(C, lam=0.3, base_w=None, winsor=0.05):
    M = C.drop(columns="n_shipments")
    types = [CRITERIA_META[c][1] for c in M.columns]
    base_w = entropy_weights(M, winsor) if base_w is None else base_w[M.columns]
    w = risk_aware_weights(base_w, lam)
    score = topsis(winsorize(M, winsor), w, types)
    out = C.copy()
    out["Score"] = score
    out["Rank"] = out["Score"].rank(ascending=False, method="min").astype(int)
    return out.sort_values("Rank"), w


def lambda_analysis(C, lams=(0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
                    base_w=None):
    ranks = {}
    for l in lams:
        r, _ = rank_suppliers(C, l, base_w)
        ranks[l] = r["Rank"]
    R = pd.DataFrame(ranks)
    ref = R[R.columns[0]]
    rho = {l: spearmanr(ref, R[l])[0] for l in R.columns}
    return R, pd.Series(rho, name="Spearman rho (vs. lambda=0)")


def weight_sensitivity(C, lam=0.3, delta=0.2, base_w=None):
    """How much does the ranking change when each weight is changed by ±delta?"""
    M = C.drop(columns="n_shipments")
    base_w = entropy_weights(M) if base_w is None else base_w[M.columns]
    ref, _ = rank_suppliers(C, lam, base_w)
    top_ref = ref.index[0]
    rows = []
    for c in M.columns:
        for sgn in (-1, 1):
            w = base_w.copy()
            w[c] *= (1 + sgn * delta)
            r, _ = rank_suppliers(C, lam, w / w.sum())
            rho = spearmanr(ref["Rank"], r.loc[ref.index, "Rank"])[0]
            rows.append({"Criterion": crit_label(c),
                         "Change": f"{'+' if sgn > 0 else '-'}{int(delta * 100)}%",
                         "Spearman rho": round(rho, 3),
                         "Top supplier changed": "Yes" if r.index[0] != top_ref else "No"})
    return pd.DataFrame(rows)


def monte_carlo_stability(C, lam=0.3, n=1000, conc=50, base_w=None, seed=42):
    """Ranking stability under weight uncertainty (Dirichlet sampling)."""
    rng = np.random.default_rng(seed)
    M = C.drop(columns="n_shipments")
    base_w = entropy_weights(M) if base_w is None else base_w[M.columns]
    top1 = pd.Series(0, index=C.index)
    top3 = pd.Series(0, index=C.index)
    for _ in range(n):
        w = pd.Series(rng.dirichlet(base_w.values * conc + 1e-6), index=base_w.index)
        r, _ = rank_suppliers(C, lam, w)
        top1[r.index[0]] += 1
        top3[r.index[:3]] += 1
    return pd.DataFrame({"Ranked 1st (%)": 100 * top1 / n,
                         "In top 3 (%)": 100 * top3 / n}).sort_values(
        "In top 3 (%)", ascending=False)


# ------------------------------------------------------------
# 5) ROBUSTNESS: CRITERIA CORRELATION AND ALTERNATIVE MCDM METHODS
# ------------------------------------------------------------
def _directional_minmax(M):
    """Min-max normalization where 1 is always the best value."""
    types = np.array([CRITERIA_META[c][1] for c in M.columns])
    X = M.values.astype(float)
    lo, hi = X.min(axis=0), X.max(axis=0)
    rng = np.where(hi - lo == 0, 1, hi - lo)
    N = np.where(types == "benefit", (X - lo) / rng, (hi - X) / rng)
    return pd.DataFrame(N, index=M.index, columns=M.columns)


def criteria_correlation(C, method="spearman"):
    """Correlation matrix between criteria (redundancy check)."""
    return C.drop(columns="n_shipments").corr(method=method)


def critic_weights(M, winsor=0.05):
    """CRITIC weighting: rewards contrast (std) and penalizes criteria that are
    highly correlated with others. Standard answer to redundant criteria."""
    N = _directional_minmax(winsorize(M, winsor))
    sigma = N.std(ddof=0)
    r = N.corr().fillna(0)
    info = sigma * (1 - r).sum()
    return info / info.sum()


def reduce_redundant(C, base_w, thr=0.8):
    """Keep at most one criterion from each group of highly correlated criteria
    (|Spearman rho| >= thr). Criteria with higher weight are kept first; at least
    one risk criterion is always kept so that lambda remains meaningful."""
    corr = criteria_correlation(C).abs()
    order = base_w.sort_values(ascending=False).index
    kept = []
    for c in order:
        if all(corr.loc[c, k] < thr for k in kept):
            kept.append(c)
    if not any(CRITERIA_META[c][2] == "risk" for c in kept):
        risk = [c for c in order if CRITERIA_META[c][2] == "risk"]
        if risk:
            kept.append(risk[0])
    kept = [c for c in C.columns if c in kept]
    dropped = [c for c in base_w.index if c not in kept]
    return C[["n_shipments"] + kept], dropped


def vikor(M, w, types, v=0.5):
    """VIKOR compromise index Q (lower is better)."""
    X = M.values.astype(float)
    benefit = np.array([t == "benefit" for t in types])
    f_best = np.where(benefit, X.max(axis=0), X.min(axis=0))
    f_worst = np.where(benefit, X.min(axis=0), X.max(axis=0))
    den = np.where(f_best - f_worst == 0, 1, f_best - f_worst)
    D = w.values * (f_best - X) / den
    S, R = D.sum(axis=1), D.max(axis=1)
    s_rng = S.max() - S.min() or 1
    r_rng = R.max() - R.min() or 1
    Q = v * (S - S.min()) / s_rng + (1 - v) * (R - R.min()) / r_rng
    return pd.Series(Q, index=M.index)


def saw(M, w):
    """Simple additive weighting on direction-aware min-max normalized values."""
    return (_directional_minmax(M) * w.values).sum(axis=1)


def method_ranks(C, lam=0.3, base_w=None, winsor=0.05):
    """Ranks of the same suppliers under TOPSIS, VIKOR and SAW with identical weights."""
    M = C.drop(columns="n_shipments")
    types = [CRITERIA_META[c][1] for c in M.columns]
    base_w = entropy_weights(M, winsor) if base_w is None else base_w[M.columns]
    w = risk_aware_weights(base_w, lam)
    Mw = winsorize(M, winsor)
    return pd.DataFrame({
        "TOPSIS": topsis(Mw, w, types).rank(ascending=False, method="min"),
        "VIKOR": vikor(Mw, w, types).rank(ascending=True, method="min"),
        "SAW": saw(Mw, w).rank(ascending=False, method="min"),
    }).astype(int).sort_values("TOPSIS")


def method_agreement(C, base_w=None, lams=(0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)):
    """Spearman agreement between TOPSIS and the other methods for every lambda."""
    rows = []
    for l in lams:
        R = method_ranks(C, l, base_w)
        rows.append({"lambda": l,
                     "rho TOPSIS-VIKOR": float(round(spearmanr(R["TOPSIS"], R["VIKOR"])[0], 3)),
                     "rho TOPSIS-SAW": float(round(spearmanr(R["TOPSIS"], R["SAW"])[0], 3)),
                     "Same top supplier (all 3)": "Yes" if R.idxmin().nunique() == 1 else "No",
                     "Top-3 overlap TOPSIS-VIKOR": len(set(R.nsmallest(3, "TOPSIS").index)
                                                       & set(R.nsmallest(3, "VIKOR").index))})
    return pd.DataFrame(rows).set_index("lambda")


def weighting_comparison(C, lam=0.3, winsor=0.05):
    """Ranks under entropy, CRITIC and equal weights, and their agreement."""
    M = C.drop(columns="n_shipments")
    schemes = {"Entropy": entropy_weights(M, winsor),
               "CRITIC": critic_weights(M, winsor),
               "Equal": pd.Series(1 / M.shape[1], index=M.columns)}
    ranks = {k: rank_suppliers(C, lam, w, winsor)[0]["Rank"] for k, w in schemes.items()}
    R = pd.DataFrame(ranks).sort_values("Entropy")
    W = pd.DataFrame(schemes).round(3)
    W.index = [crit_label(c) for c in W.index]
    agree = {f"rho Entropy-{k}": float(round(spearmanr(R["Entropy"], R[k])[0], 3))
             for k in ["CRITIC", "Equal"]}
    return R, W, agree


def redundancy_check(C, base_w, lam=0.3, thr=0.8):
    """Ranking with the full criteria set vs. a reduced, non-redundant set."""
    Cr, dropped = reduce_redundant(C, base_w, thr)
    full = rank_suppliers(C, lam, base_w)[0]["Rank"]
    red = rank_suppliers(Cr, lam)[0]["Rank"]
    rho = spearmanr(full, red.loc[full.index])[0]
    same_top = full.idxmin() == red.idxmin()
    return {"Dropped criteria": [crit_label(c) for c in dropped],
            "Kept criteria": [crit_label(c) for c in Cr.columns[1:]],
            "Spearman rho (full vs reduced)": float(round(rho, 3)),
            "Same top supplier": "Yes" if same_top else "No",
            "ranks": pd.DataFrame({"Full set": full, "Reduced set": red.loc[full.index]})}


# ------------------------------------------------------------
# 6) END-TO-END PIPELINE
# ------------------------------------------------------------
def run_pipeline(raw, mapping, extra_cats=None, row_filter=None, min_shipments=10,
                 lam=0.3, verbose=True):
    std = standardize(raw, mapping, extra_cats, row_filter)
    mode = data_mode(std)
    out = {"std": std, "mode": mode}
    if mode == "ml":
        res, fitted, info = train_and_evaluate(std)
        best = info["best"]
        out.update(results=res, info=info, fitted=fitted, best=best)
        shipment_r, calib = oof_risk(std, best)
        out["shipment_risk"], out["calib"] = shipment_r, calib
        out["final_model"] = fit_final_model(std, best)
        C = supplier_criteria(std, shipment_risk=shipment_r, min_shipments=min_shipments)
    else:
        sr = stat_risk(std)
        out["supplier_risk"] = sr
        C = supplier_criteria(std, supplier_risk=sr, min_shipments=min_shipments)
    out["criteria"] = C
    out["base_w"] = entropy_weights(C.drop(columns="n_shipments"))
    out["ranking"], out["weights"] = rank_suppliers(C, lam, out["base_w"])
    if verbose:
        mode_txt = "AI (machine learning)" if mode == "ml" else "Small data (statistical)"
        print(f"Mode: {mode_txt} | shipments: {len(std)} | late rate: "
              f"{std['late'].mean():.3f} | suppliers evaluated: {len(C)}")
    return out
