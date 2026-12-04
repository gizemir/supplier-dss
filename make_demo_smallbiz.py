# Generates a small, SYNTHETIC small-business dataset to demonstrate generalizability.
# (Not real data; it must be reported as a "synthetic example" in the paper.)
import numpy as np
import pandas as pd


def make_demo_smallbiz(seed=7, n_orders=90):
    rng = np.random.default_rng(seed)
    firms = {
        # firm: (price multiplier, probability of being late, mean delay days, return rate)
        "Harvest Wholesale":    (0.92, 0.35, 3, 0.06),
        "Green Garden Market":  (1.05, 0.08, 1, 0.02),
        "Valley Fruit Co.":     (1.00, 0.15, 2, 0.03),
        "Sunrise Farms":        (0.97, 0.22, 4, 0.05),
        "North Cold Chain":     (1.15, 0.04, 1, 0.01),
        "Budget Produce":       (0.85, 0.45, 5, 0.09),
    }
    items = {"Apple": 22, "Orange": 28, "Banana": 45, "Tomato": 18}
    rows = []
    start = pd.Timestamp("2025-01-06")
    for _ in range(n_orders):
        firm = rng.choice(list(firms))
        pm, p_late, mean_delay, ret = firms[firm]
        item = rng.choice(list(items))
        order = start + pd.Timedelta(days=int(rng.integers(0, 330)))
        promised = order + pd.Timedelta(days=int(rng.integers(1, 4)))
        delay = int(rng.poisson(mean_delay)) + 1 if rng.random() < p_late else 0
        qty = int(rng.integers(50, 400))
        price = round(items[item] * pm * rng.normal(1, 0.04), 2)
        rows.append({
            "Firm": firm, "Product": item,
            "Order Date": order.strftime("%d.%m.%Y"),
            "Promised Date": promised.strftime("%d.%m.%Y"),
            "Delivery Date": (promised + pd.Timedelta(days=delay)).strftime("%d.%m.%Y"),
            "Quantity (kg)": qty, "Unit Price": price,
            "Amount": round(qty * price, 2),
            "Spoiled/Returned (kg)": int(rng.binomial(qty, ret)),
        })
    return pd.DataFrame(rows)


SMALLBIZ_MAPPING = {
    "supplier": "Firm", "item": "Product", "order_date": "Order Date",
    "promised_date": "Promised Date", "delivered_date": "Delivery Date",
    "quantity": "Quantity (kg)", "unit_price": "Unit Price",
    "line_value": "Amount", "returned_qty": "Spoiled/Returned (kg)",
}

if __name__ == "__main__":
    df = make_demo_smallbiz()
    df.to_csv("demo_smallbiz_data.csv", index=False)
    print(df.head())
