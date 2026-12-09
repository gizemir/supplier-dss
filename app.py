"""Web entry point of the Risk-Aware AI-Supported Supplier Selection DSS.

Start locally with:  python app.py   (then open http://localhost:7860)
On Render the PORT environment variable is set automatically.
"""
import os

os.environ.setdefault("DSS_FAST", "1")                  # lighter models for new uploads
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import joblib
import pandas as pd
import sklearn

import dss_core as D
import dss_app as A

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_NAME = "SCMS_Delivery_History_Dataset.csv"
# The data file may be in a data/ folder or next to app.py
DATA = next((p for p in (os.path.join(HERE, "data", DATA_NAME), os.path.join(HERE, DATA_NAME))
             if os.path.exists(p)), os.path.join(HERE, "data", DATA_NAME))
BUNDLE = os.path.join(HERE, "model_bundle.joblib")
SOURCE = "USAID SCMS delivery history (case study)"


def direct_only(d):
    return d["Fulfill Via"] == "Direct Drop"


def state_from_bundle(raw):
    """Rebuild the analysis state from the pre-trained bundle (fast start)."""
    b = joblib.load(BUNDLE)
    if b["sklearn_version"] != sklearn.__version__:
        raise ValueError(f"bundle built with scikit-learn {b['sklearn_version']}, "
                         f"server has {sklearn.__version__}")
    std = D.standardize(raw, D.SCMS_MAPPING, D.SCMS_EXTRA_CATS, direct_only)
    if len(std) != b["n_rows"]:
        raise ValueError("data file does not match the bundle")
    res = pd.DataFrame(b["results"]["data"], index=b["results"]["index"],
                       columns=b["results"]["columns"])
    res.index.name = "Model"
    info = dict(b["info"])
    info["cut_date"] = pd.Timestamp(info["cut_date"])
    out = {"std": std, "mode": "ml", "final_model": b["final_model"],
           "shipment_risk": b["shipment_risk"], "calib": b["calib"],
           "best": b["best"], "results": res, "info": info}
    C = D.supplier_criteria(std, shipment_risk=out["shipment_risk"], min_shipments=10)
    out["criteria"] = C
    out["base_w"] = D.entropy_weights(C.drop(columns="n_shipments"))
    out["ranking"], out["weights"] = D.rank_suppliers(C, 0.3, out["base_w"])
    return out


def load_state():
    raw = pd.read_csv(DATA, encoding="utf-8-sig")
    try:
        out = state_from_bundle(raw)
        print("Loaded pre-trained model bundle.")
    except Exception as e:
        print("Bundle not usable, training the model now:", e)
        out = D.run_pipeline(raw, D.SCMS_MAPPING, D.SCMS_EXTRA_CATS, row_filter=direct_only)
    A.APP.update(raw=raw, out=out, mapping=dict(D.SCMS_MAPPING),
                 extra=list(D.SCMS_EXTRA_CATS), source=SOURCE, load_kind="case")


if __name__ == "__main__":
    load_state()
    demo = A.build_ui()
    A.launch(demo, share=False, server_name="0.0.0.0",
             server_port=int(os.environ.get("PORT", 7860)), ssr_mode=False)
