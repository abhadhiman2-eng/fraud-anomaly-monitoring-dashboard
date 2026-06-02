import pandas as pd
import numpy as np
from pathlib import Path
import json
import logging

# ==================================================
# LOGGING SETUP
# ==================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ==================================================
# CONFIG
# ==================================================
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data"

logging.info("Starting Fraud Monitoring ETL Pipeline")

# ==================================================
# 1. LOAD DATASETS
# ==================================================
logging.info("Loading datasets")

users = pd.read_csv(RAW_DIR / "users.csv")
sessions = pd.read_csv(RAW_DIR / "sessions.csv")
orders = pd.read_csv(RAW_DIR / "orders.csv")
order_items = pd.read_csv(RAW_DIR / "order_items.csv")
payments = pd.read_csv(RAW_DIR / "payments.csv")
shipments = pd.read_csv(RAW_DIR / "shipments.csv")
refunds = pd.read_csv(RAW_DIR / "refunds.csv")
coupons = pd.read_csv(RAW_DIR / "coupons.csv")

products = pd.read_json(RAW_DIR / "products.json")

with open(RAW_DIR / "meta.json", "r") as f:
    meta = json.load(f)

logging.info(f"Orders loaded: {len(orders)}")
logging.info(f"Users loaded: {len(users)}")

# ==================================================
# 2. DATA QUALITY CHECKS
# ==================================================
assert orders["order_id"].isnull().sum() == 0
assert users["user_id"].isnull().sum() == 0
assert sessions["session_id"].isnull().sum() == 0

# ==================================================
# 3. CLEAN DATA
# ==================================================
logging.info("Cleaning datasets")

for df in [users, sessions, orders, order_items, payments, shipments, refunds, coupons]:
    df.drop_duplicates(inplace=True)

orders["payment_method"] = orders["payment_method"].str.lower().str.strip()
payments["payment_status"] = payments["payment_status"].str.upper().str.strip()

orders["coupon_id"] = orders["coupon_id"].fillna("no_coupon")
orders["discount_amount"] = orders["discount_amount"].fillna(0)
orders["shipping_amount"] = orders["shipping_amount"].fillna(0)

orders["order_ts"] = pd.to_datetime(orders["order_ts"])
payments["payment_ts"] = pd.to_datetime(payments["payment_ts"])
sessions["session_ts"] = pd.to_datetime(sessions["session_ts"])
users["signup_date"] = pd.to_datetime(users["signup_date"])
refunds["refund_ts"] = pd.to_datetime(refunds["refund_ts"])

# ==================================================
# 4. ITEM LEVEL AGGREGATION
# ==================================================
logging.info("Creating item aggregates")

order_items = order_items.merge(
    products[["product_id", "category"]],
    on="product_id",
    how="left"
)

items_agg = (
    order_items.groupby("order_id")
    .agg(
        item_count=("product_id", "count"),
        total_qty=("quantity", "sum"),
        top_category=("category", lambda x: x.mode().iloc[0] if not x.mode().empty else None)
    )
    .reset_index()
)

# ==================================================
# 5. PAYMENT FAILURE SIGNAL
# ==================================================
logging.info("Calculating payment signals")

payment_failures = payments[payments["payment_status"] == "FAILED"]

payment_fail_count = (
    payment_failures.groupby("order_id")
    .size()
    .reset_index(name="payment_fail_count_before_success")
)

# ==================================================
# 6. DEVICE REUSE
# ==================================================
device_reuse = (
    sessions.groupby("device_id")["user_id"]
    .nunique()
    .reset_index(name="device_reuse_count")
)

# ==================================================
# 7. PINCODE REUSE
# ==================================================
pincode_reuse = (
    orders.groupby("shipping_pincode")["user_id"]
    .nunique()
    .reset_index(name="pincode_reuse_count")
)

# ==================================================
# 8. BUILD FACT_ORDERS_ENRICHED
# ==================================================
logging.info("Building fact_orders_enriched")

fact_orders = orders.merge(items_agg, on="order_id", how="left")
fact_orders = fact_orders.merge(payment_fail_count, on="order_id", how="left")

# Prevent duplicate device_id and ip_hash
fact_orders = fact_orders.merge(
    sessions[["session_id", "device_id", "ip_hash"]]
    .rename(columns={
        "device_id": "session_device_id",
        "ip_hash": "session_ip_hash"
    }),
    on="session_id",
    how="left"
)

fact_orders = fact_orders.merge(device_reuse, on="device_id", how="left")
fact_orders = fact_orders.merge(pincode_reuse, on="shipping_pincode", how="left")
fact_orders = fact_orders.merge(users[["user_id", "signup_date"]], on="user_id", how="left")

fact_orders = fact_orders.merge(
    coupons[["coupon_id", "discount_value", "coupon_type"]],
    on="coupon_id",
    how="left"
)

fact_orders["shipping_city_tier"] = fact_orders["city_tier"]

# ==================================================
# 9. DERIVED FRAUD SIGNALS
# ==================================================
logging.info("Generating fraud risk signals")

fact_orders["coupon_discount_pct"] = (
    fact_orders["discount_amount"] /
    fact_orders["gross_amount"].replace(0, np.nan)
)

fact_orders["high_discount_flag"] = (fact_orders["coupon_discount_pct"] > 0.40).astype(int)
fact_orders["cod_flag"] = (fact_orders["payment_method"] == "cod").astype(int)

fact_orders["late_night_order_flag"] = fact_orders["order_ts"].dt.hour.isin([0,1,2,3,4]).astype(int)

fact_orders["new_user_flag"] = (
    (fact_orders["order_ts"] - fact_orders["signup_date"]).dt.days < 7
).astype(int)

fact_orders["payment_fail_count_before_success"] = fact_orders["payment_fail_count_before_success"].fillna(0)
fact_orders["device_reuse_count"] = fact_orders["device_reuse_count"].fillna(1)
fact_orders["pincode_reuse_count"] = fact_orders["pincode_reuse_count"].fillna(1)

# CATEGORY Z SCORE
cat_stats = fact_orders.groupby("top_category")["gross_amount"].agg(["mean", "std"]).reset_index()
fact_orders = fact_orders.merge(cat_stats, on="top_category", how="left")

fact_orders["order_value_zscore_by_category"] = (
    (fact_orders["gross_amount"] - fact_orders["mean"]) /
    fact_orders["std"].replace(0, np.nan)
)

# QUANTITY OUTLIER
fact_orders["qty_outlier_flag"] = (
    fact_orders["total_qty"] > fact_orders["total_qty"].quantile(0.99)
).astype(int)

# MULTI COUPON USER
coupon_usage = fact_orders.groupby("user_id")["coupon_id"].nunique().reset_index(name="coupon_variety")
fact_orders = fact_orders.merge(coupon_usage, on="user_id", how="left")
fact_orders["multi_coupon_user_flag"] = (fact_orders["coupon_variety"] > 3).astype(int)

# RAPID ORDERS
order_gap = (
    fact_orders.sort_values("order_ts")
    .groupby("user_id")["order_ts"]
    .diff()
    .dt.total_seconds()
)

fact_orders["rapid_order_flag"] = (order_gap.fillna(999999) < 300).astype(int)

fact_orders["high_value_order_flag"] = (
    fact_orders["gross_amount"] > fact_orders["gross_amount"].quantile(0.99)
).astype(int)

# IP REUSE
ip_reuse = sessions.groupby("ip_hash")["user_id"].nunique().reset_index(name="ip_reuse_count")

fact_orders = fact_orders.merge(ip_reuse, on="ip_hash", how="left")
fact_orders["ip_reuse_count"] = fact_orders["ip_reuse_count"].fillna(1)

fact_orders["ip_reuse_flag"] = (fact_orders["ip_reuse_count"] > 3).astype(int)

fact_orders["coupon_abuse_flag"] = (
    (fact_orders["coupon_discount_pct"] > 0.5) &
    (fact_orders["new_user_flag"] == 1)
).astype(int)

fact_orders["device_abuse_flag"] = (fact_orders["device_reuse_count"] > 3).astype(int)

# ==================================================
# 10. WEIGHTED RISK SCORE
# ==================================================
fact_orders["risk_score"] = (
      2 * fact_orders["coupon_abuse_flag"]
    + 2 * fact_orders["device_abuse_flag"]
    + 2 * fact_orders["payment_fail_count_before_success"]
    + 1 * fact_orders["high_discount_flag"]
    + 1 * fact_orders["multi_coupon_user_flag"]
    + 1 * fact_orders["qty_outlier_flag"]
    + 1 * fact_orders["new_user_flag"]
    + 1 * fact_orders["cod_flag"]
    + 1 * fact_orders["late_night_order_flag"]
    + 1 * fact_orders["rapid_order_flag"]
    + 1 * fact_orders["high_value_order_flag"]
    + 1 * fact_orders["ip_reuse_flag"]
)

def risk_band(score):
    if score >= 6:
        return "High"
    elif score >= 3:
        return "Medium"
    return "Low"

fact_orders["risk_band"] = fact_orders["risk_score"].apply(risk_band)

# ==================================================
# 11. USER WEEKLY TABLE
# ==================================================
logging.info("Creating fact_user_risk_weekly")

fact_orders["week_start"] = fact_orders["order_ts"].dt.to_period("W").apply(lambda r: r.start_time)

refunds_agg = refunds.groupby("order_id")["refund_amount"].sum().reset_index()
fact_orders = fact_orders.merge(refunds_agg, on="order_id", how="left")

fact_orders["refund_amount"] = fact_orders["refund_amount"].fillna(0)

weekly = fact_orders.groupby(["user_id", "week_start"]).agg(
    orders_count=("order_id", "count"),
    net_revenue=("net_amount", "sum"),
    refunds_count=("refund_amount", lambda x: (x > 0).sum()),
    refund_amount=("refund_amount", "sum"),
    coupon_orders_count=("coupon_id", lambda x: (x != "no_coupon").sum()),
    avg_discount_pct=("coupon_discount_pct", "mean"),
    cod_orders_count=("cod_flag", "sum"),
    payment_failures_count=("payment_fail_count_before_success", "sum"),
    risk_score_avg=("risk_score", "mean")
).reset_index()

rto_orders = shipments[shipments["shipment_status"] == "RTO"]
rto_flag = rto_orders.groupby("order_id").size().reset_index(name="rto_flag")

fact_orders = fact_orders.merge(rto_flag, on="order_id", how="left")
fact_orders["rto_flag"] = fact_orders["rto_flag"].fillna(0)

rto_weekly = fact_orders.groupby(["user_id", "week_start"])["rto_flag"].sum().reset_index(name="rto_count")

fact_user_risk_weekly = weekly.merge(rto_weekly, on=["user_id", "week_start"], how="left")

# ==================================================
# 12. INVESTIGATION QUEUE
# ==================================================
logging.info("Creating investigation queue")

def reasons(row):
    r = []
    if row.high_discount_flag: r.append("High discount")
    if row.new_user_flag: r.append("New user")
    if row.late_night_order_flag: r.append("Late night order")
    if row.cod_flag: r.append("COD payment")
    if row.device_abuse_flag: r.append("Device reused")
    if row.coupon_abuse_flag: r.append("Coupon abuse")
    return ", ".join(r[:3])

fact_orders["top_3_risk_reasons"] = fact_orders.apply(reasons, axis=1)

def action(score):
    if score >= 7:
        return "auto-cancel"
    elif score >= 5:
        return "manual review"
    elif score >= 3:
        return "call verification"
    return "hold"

fact_orders["recommended_action"] = fact_orders["risk_score"].apply(action)

fact_orders["evidence_fields"] = (
    "gross=" + fact_orders["gross_amount"].astype(str)
    + ", discount=" + fact_orders["discount_amount"].astype(str)
    + ", discount_pct=" + fact_orders["coupon_discount_pct"].round(2).astype(str)
    + ", payment_failures=" + fact_orders["payment_fail_count_before_success"].astype(str)
    + ", device=" + fact_orders["device_id"].astype(str)
)

investigation_queue = fact_orders[[
    "order_id","risk_score","risk_band",
    "top_3_risk_reasons","recommended_action","evidence_fields"
]].sort_values("risk_score", ascending=False)

investigation_queue["priority_rank"] = range(1, len(investigation_queue) + 1)

investigation_queue = investigation_queue[[
    "priority_rank","order_id","risk_score",
    "risk_band","top_3_risk_reasons",
    "recommended_action","evidence_fields"
]]

# ==================================================
# 13. SAVE OUTPUTS
# ==================================================
logging.info("Saving output tables")

fact_orders.to_csv(OUT_DIR / "fact_orders_enriched.csv", index=False)
fact_user_risk_weekly.to_csv(OUT_DIR / "fact_user_risk_weekly.csv", index=False)
investigation_queue.to_csv(OUT_DIR / "investigation_queue.csv", index=False)

logging.info("ETL Pipeline Completed Successfully")
