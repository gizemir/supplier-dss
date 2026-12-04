"""Pre-trains the risk model offline so that the web server starts quickly.
Run once locally: python build_bundle.py  (creates model_bundle.joblib)"""
import os
import joblib
import pandas as pd
import sklearn
import dss_core as D

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "SCMS_Delivery_History_Dataset.csv")


def direct_only(d):
    return d["Fulfill Via"] == "Direct Drop"


if __name__ == "__main__":
    raw = pd.read_csv(DATA, encoding="utf-8-sig")
    out = D.run_pipeline(raw, D.SCMS_MAPPING, D.SCMS_EXTRA_CATS, row_filter=direct_only)
    res = out["results"]
    bundle = {
        "sklearn_version": sklearn.__version__,
        "n_rows": len(out["std"]),
        "final_model": out["final_model"],
        "shipment_risk": out["shipment_risk"],
        "calib": float(out["calib"]),
        "best": out["best"],
        "results": {"index": list(res.index), "columns": list(res.columns),
                    "data": res.values.tolist()},
        "info": {k: out["info"][k] for k in ["n_train", "n_test", "cats", "nums", "best"]}
                | {"cut_date": str(out["info"]["cut_date"].date())},
    }
    joblib.dump(bundle, os.path.join(HERE, "model_bundle.joblib"), compress=3)
    print("saved model_bundle.joblib")
