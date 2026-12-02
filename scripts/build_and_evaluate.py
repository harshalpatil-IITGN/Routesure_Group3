import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib

def main():
    print("=== RouteSure Operational Risk Pipeline ===")
    data_dir = Path("data")
    artifacts_dir = Path("artifacts")
    figures_dir = artifacts_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Data
    print("Loading source tables...")
    runs = pd.read_csv(data_dir / "dispatch_runs.csv")
    stops = pd.read_csv(data_dir / "dispatch_stops.csv")
    consignments = pd.read_csv(data_dir / "consignments.csv")
    outcomes = pd.read_csv(data_dir / "delivery_outcomes.csv")
    depots = pd.read_csv(data_dir / "depots.csv")
    zones = pd.read_csv(data_dir / "zones.csv")
    drivers = pd.read_csv(data_dir / "drivers.csv")
    vehicles = pd.read_csv(data_dir / "vehicles.csv")
    forecasts = pd.read_csv(data_dir / "forecast_updates.csv")
    parcels = pd.read_csv(data_dir / "parcels.csv")
    maint = pd.read_csv(data_dir / "maintenance_events.csv")
    attempts = pd.read_csv(data_dir / "delivery_attempts.csv")
    incidents = pd.read_csv(data_dir / "route_incidents.csv")
    scans = pd.read_csv(data_dir / "scan_events.csv")

    # Parse timestamps
    runs["actual_departure_at"] = pd.to_datetime(runs["actual_departure_at"])
    runs["planned_departure_at"] = pd.to_datetime(runs["planned_departure_at"])
    runs["loading_started_at"] = pd.to_datetime(runs["loading_started_at"])
    runs["plan_created_at"] = pd.to_datetime(runs["plan_created_at"])
    consignments["promise_deadline_at"] = pd.to_datetime(consignments["promise_deadline_at"])
    consignments["booking_at"] = pd.to_datetime(consignments["booking_at"])
    consignments["contact_verified_at"] = pd.to_datetime(consignments["contact_verified_at"])
    stops["planned_arrival_at"] = pd.to_datetime(stops["planned_arrival_at"])
    outcomes["delivered_at"] = pd.to_datetime(outcomes["delivered_at"])
    outcomes["case_closed_at"] = pd.to_datetime(outcomes["case_closed_at"])
    forecasts["forecast_issued_at"] = pd.to_datetime(forecasts["forecast_issued_at"])
    maint["service_completed_at"] = pd.to_datetime(maint["service_completed_at"])
    drivers["joined_on"] = pd.to_datetime(drivers["joined_on"])
    vehicles["commissioned_on"] = pd.to_datetime(vehicles["commissioned_on"])

    # 2. Target Formulation
    promise_lookup = consignments.set_index("consignment_id")["promise_deadline_at"]
    outcomes["promise_deadline_at"] = outcomes["consignment_id"].map(promise_lookup)
    outcomes["is_missed_promise"] = (
        (outcomes["final_status"] != "DELIVERED") | 
        (outcomes["delivered_at"] > outcomes["promise_deadline_at"])
    ).astype(int)

    # 3. Leakage-safe Pre-departure Forecast Extraction
    fc_valid = forecasts.merge(runs[["route_id", "actual_departure_at"]], on="route_id")
    fc_valid = fc_valid[fc_valid["forecast_issued_at"] <= fc_valid["actual_departure_at"]]
    fc_latest = fc_valid.sort_values("forecast_issued_at").groupby("route_id").last().reset_index()

    # 4. Parcel Aggregations
    p_agg = parcels.groupby("consignment_id").agg(
        parcel_count=("parcel_id", "count"),
        total_parcel_weight_kg=("weight_kg", "sum"),
        max_parcel_weight_kg=("weight_kg", "max"),
        total_parcel_volume_litres=("volume_litres", "sum"),
        has_fragile_parcel=("fragile_flag", "max"),
        total_declared_value_inr=("declared_value_inr", "sum")
    ).reset_index()

    # 5. Vehicle Maintenance History Point-in-time
    runs_sorted = runs.sort_values("actual_departure_at")
    maint_sorted = maint.sort_values("service_completed_at")
    v_maint = pd.merge_asof(
        runs_sorted[["route_id", "vehicle_id", "actual_departure_at"]],
        maint_sorted[["vehicle_id", "service_completed_at", "maintenance_type", "workshop_cost_inr"]],
        by="vehicle_id",
        left_on="actual_departure_at",
        right_on="service_completed_at",
        direction="backward"
    )
    v_maint["days_since_last_maintenance"] = (v_maint["actual_departure_at"] - v_maint["service_completed_at"]).dt.total_seconds() / 86400.0

    # 6. Assemble Comprehensive Table
    df = consignments.merge(stops, on=["consignment_id", "route_id"])
    df = df.merge(runs, on="route_id")
    df = df.merge(outcomes[["consignment_id", "is_missed_promise", "final_status", "delivered_at"]], on="consignment_id")
    df = df.merge(fc_latest[["route_id", "forecast_rain_mm", "forecast_traffic_index", "forecast_wind_kph", "forecast_visibility_km"]], on="route_id")
    df = df.merge(p_agg, on="consignment_id")
    df = df.merge(v_maint[["route_id", "days_since_last_maintenance"]], on="route_id")
    df = df.merge(drivers[["driver_id", "training_band", "contract_type", "joined_on"]], on="driver_id")
    df = df.merge(vehicles[["vehicle_id", "vehicle_type", "fuel_type", "rated_capacity_kg"]], on="vehicle_id")
    df = df.merge(zones[["zone_id", "zone_type", "typical_access_score", "avg_road_distance_km"]], left_on="recipient_zone_id", right_on="zone_id")
    df = df.merge(depots[["depot_id", "dock_capacity"]], on="depot_id")

    # Feature Engineering
    df["departure_delay_minutes"] = (df["actual_departure_at"] - df["planned_departure_at"]).dt.total_seconds() / 60.0
    df["loading_duration_minutes"] = (df["actual_departure_at"] - df["loading_started_at"]).dt.total_seconds() / 60.0
    df["planned_slack_minutes"] = (df["promise_deadline_at"] - df["planned_arrival_at"]).dt.total_seconds() / 60.0
    df["effective_slack_minutes"] = df["planned_slack_minutes"] - df["departure_delay_minutes"]
    df["is_effective_slack_negative"] = (df["effective_slack_minutes"] < 0).astype(int)
    df["stop_sequence_ratio"] = df["planned_stop_number"] / df["planned_stops"]
    df["has_verified_contact"] = df["contact_verified_at"].notna().astype(int)
    df["driver_tenure_days"] = (df["actual_departure_at"] - df["joined_on"]).dt.total_seconds() / 86400.0
    df["dispatch_hour"] = df["actual_departure_at"].dt.hour
    df["dispatch_dayofweek"] = df["actual_departure_at"].dt.dayofweek

    print(f"Modelling table assembled: {df.shape[0]} rows, {df.shape[1]} columns.")
    print(f"Baseline missed promise rate: {df['is_missed_promise'].mean():.4f}")

    # Save modelling table to artifacts
    export_cols = [
        "consignment_id", "route_id", "stop_id", "depot_id", "recipient_zone_id",
        "service_tier", "recipient_type", "building_access_type", "routing_strategy",
        "training_band", "contract_type", "vehicle_type", "fuel_type", "zone_type",
        "geo_quality_score", "planned_service_minutes", "planned_stop_number", "planned_stops",
        "stop_sequence_ratio", "planned_distance_km", "planned_duration_minutes",
        "departure_delay_minutes", "loading_duration_minutes", "planned_slack_minutes",
        "effective_slack_minutes", "is_effective_slack_negative", "forecast_traffic_index",
        "forecast_rain_mm", "forecast_wind_kph", "forecast_visibility_km", "parcel_count",
        "total_parcel_weight_kg", "max_parcel_weight_kg", "total_parcel_volume_litres",
        "has_fragile_parcel", "total_declared_value_inr", "driver_tenure_days",
        "rated_capacity_kg", "days_since_last_maintenance", "typical_access_score",
        "avg_road_distance_km", "dock_capacity", "has_verified_contact",
        "dispatch_hour", "dispatch_dayofweek", "actual_departure_at", "is_missed_promise"
    ]
    df[export_cols].to_csv(artifacts_dir / "modelling_table.csv", index=False)
    print("Exported artefacts/modelling_table.csv")

    # 7. Generate Feature Dictionary
    feature_dict_entries = [
        {"feature_name": "consignment_id", "source_table": "consignments.csv", "type": "Identifier", "availability": "Pre-dispatch", "missing_treatment": "None (Primary Key)", "description": "Unique delivery commitment ID"},
        {"feature_name": "route_id", "source_table": "dispatch_runs.csv", "type": "Identifier", "availability": "Pre-dispatch", "missing_treatment": "None", "description": "Assigned dispatch run ID"},
        {"feature_name": "stop_id", "source_table": "dispatch_stops.csv", "type": "Identifier", "availability": "Pre-dispatch", "missing_treatment": "None", "description": "Planned stop ID on manifest"},
        {"feature_name": "depot_id", "source_table": "depots.csv", "type": "Categorical", "availability": "Pre-dispatch", "missing_treatment": "None", "description": "Originating depot code (DP01-DP08)"},
        {"feature_name": "recipient_zone_id", "source_table": "zones.csv", "type": "Categorical", "availability": "Pre-dispatch", "missing_treatment": "None", "description": "Target delivery zone code"},
        {"feature_name": "service_tier", "source_table": "consignments.csv", "type": "Categorical", "availability": "Pre-dispatch", "missing_treatment": "None", "description": "Purchased SLA: Priority, Same-day, Standard"},
        {"feature_name": "recipient_type", "source_table": "consignments.csv", "type": "Categorical", "availability": "Pre-dispatch", "missing_treatment": "None", "description": "Delivery destination type: Home, Office, Shop"},
        {"feature_name": "building_access_type", "source_table": "dispatch_stops.csv", "type": "Categorical", "availability": "Pre-dispatch", "missing_treatment": "Imputed as 'Unknown'", "description": "Access barrier: Easy, Apartment security, Restricted, etc."},
        {"feature_name": "geo_quality_score", "source_table": "dispatch_stops.csv", "type": "Continuous", "availability": "Pre-dispatch", "missing_treatment": "Median imputation", "description": "Address geocode confidence score (0-100)"},
        {"feature_name": "planned_service_minutes", "source_table": "dispatch_stops.csv", "type": "Continuous", "availability": "Pre-dispatch", "missing_treatment": "Median imputation", "description": "Allocated service time at destination"},
        {"feature_name": "planned_stop_number", "source_table": "dispatch_stops.csv", "type": "Integer", "availability": "Pre-dispatch", "missing_treatment": "None", "description": "Ordinal position of stop on run manifest"},
        {"feature_name": "planned_stops", "source_table": "dispatch_runs.csv", "type": "Integer", "availability": "Pre-dispatch", "missing_treatment": "None", "description": "Total stops planned for the vehicle run"},
        {"feature_name": "stop_sequence_ratio", "source_table": "Computed (stops/runs)", "type": "Continuous", "availability": "At dispatch", "missing_treatment": "None", "description": "planned_stop_number / planned_stops"},
        {"feature_name": "planned_distance_km", "source_table": "dispatch_runs.csv", "type": "Continuous", "availability": "Pre-dispatch", "missing_treatment": "Median imputation", "description": "Planned route road distance in km"},
        {"feature_name": "planned_duration_minutes", "source_table": "dispatch_runs.csv", "type": "Continuous", "availability": "Pre-dispatch", "missing_treatment": "Median imputation", "description": "Planned elapsed run duration in minutes"},
        {"feature_name": "departure_delay_minutes", "source_table": "Computed (runs)", "type": "Continuous", "availability": "At dispatch", "missing_treatment": "None", "description": "actual_departure_at minus planned_departure_at"},
        {"feature_name": "loading_duration_minutes", "source_table": "Computed (runs)", "type": "Continuous", "availability": "At dispatch", "missing_treatment": "None", "description": "actual_departure_at minus loading_started_at"},
        {"feature_name": "planned_slack_minutes", "source_table": "Computed (consignments/stops)", "type": "Continuous", "availability": "Pre-dispatch", "missing_treatment": "None", "description": "promise_deadline_at minus planned_arrival_at"},
        {"feature_name": "effective_slack_minutes", "source_table": "Computed (consignments/runs)", "type": "Continuous", "availability": "At dispatch", "missing_treatment": "None", "description": "planned_slack_minutes minus departure_delay_minutes"},
        {"feature_name": "is_effective_slack_negative", "source_table": "Computed", "type": "Binary", "availability": "At dispatch", "missing_treatment": "None", "description": "Indicator if effective slack is strictly negative"},
        {"feature_name": "forecast_traffic_index", "source_table": "forecast_updates.csv", "type": "Continuous", "availability": "Pre-dispatch (as-of)", "missing_treatment": "Median imputation", "description": "Latest pre-departure forecast congestion (0-1)"},
        {"feature_name": "forecast_rain_mm", "source_table": "forecast_updates.csv", "type": "Continuous", "availability": "Pre-dispatch (as-of)", "missing_treatment": "Median imputation", "description": "Latest pre-departure forecast precipitation (mm)"},
        {"feature_name": "forecast_wind_kph", "source_table": "forecast_updates.csv", "type": "Continuous", "availability": "Pre-dispatch (as-of)", "missing_treatment": "Median imputation", "description": "Latest pre-departure forecast wind speed (kph)"},
        {"feature_name": "forecast_visibility_km", "source_table": "forecast_updates.csv", "type": "Continuous", "availability": "Pre-dispatch (as-of)", "missing_treatment": "Median imputation", "description": "Latest pre-departure forecast visibility (km)"},
        {"feature_name": "parcel_count", "source_table": "parcels.csv", "type": "Integer", "availability": "Pre-dispatch", "missing_treatment": "None", "description": "Total physical parcels in consignment"},
        {"feature_name": "total_parcel_weight_kg", "source_table": "parcels.csv", "type": "Continuous", "availability": "Pre-dispatch", "missing_treatment": "Median imputation", "description": "Sum of parcel weights in consignment"},
        {"feature_name": "total_parcel_volume_litres", "source_table": "parcels.csv", "type": "Continuous", "availability": "Pre-dispatch", "missing_treatment": "Median imputation", "description": "Sum of parcel volumes in consignment"},
        {"feature_name": "has_fragile_parcel", "source_table": "parcels.csv", "type": "Binary", "availability": "Pre-dispatch", "missing_treatment": "None", "description": "1 if any parcel is marked fragile, else 0"},
        {"feature_name": "total_declared_value_inr", "source_table": "parcels.csv", "type": "Continuous", "availability": "Pre-dispatch", "missing_treatment": "Median imputation", "description": "Total declared value of consignment items in INR"},
        {"feature_name": "driver_tenure_days", "source_table": "Computed (drivers/runs)", "type": "Continuous", "availability": "At dispatch", "missing_treatment": "Median imputation", "description": "Days since driver joined company"},
        {"feature_name": "training_band", "source_table": "drivers.csv", "type": "Categorical", "availability": "Pre-dispatch", "missing_treatment": "Imputed as 'Unknown'", "description": "Driver training level: Basic, Intermediate, Advanced"},
        {"feature_name": "contract_type", "source_table": "drivers.csv", "type": "Categorical", "availability": "Pre-dispatch", "missing_treatment": "Imputed as 'Unknown'", "description": "Driver contract: Partner vs Regular/Full-time"},
        {"feature_name": "vehicle_type", "source_table": "vehicles.csv", "type": "Categorical", "availability": "Pre-dispatch", "missing_treatment": "Imputed as 'Unknown'", "description": "Vehicle mode: Light truck, Mini-van, Two-wheeler"},
        {"feature_name": "fuel_type", "source_table": "vehicles.csv", "type": "Categorical", "availability": "Pre-dispatch", "missing_treatment": "Imputed as 'Unknown'", "description": "Vehicle powertrain: Diesel, Electric, Petrol, CNG"},
        {"feature_name": "rated_capacity_kg", "source_table": "vehicles.csv", "type": "Continuous", "availability": "Pre-dispatch", "missing_treatment": "Median imputation", "description": "Vehicle rated payload capacity in kg"},
        {"feature_name": "days_since_last_maintenance", "source_table": "maintenance_events.csv", "type": "Continuous", "availability": "Pre-dispatch (as-of)", "missing_treatment": "Median imputation", "description": "Days since vehicle last completed maintenance"},
        {"feature_name": "typical_access_score", "source_table": "zones.csv", "type": "Continuous", "availability": "Pre-dispatch", "missing_treatment": "Median imputation", "description": "Zone long-term accessibility score"},
        {"feature_name": "avg_road_distance_km", "source_table": "zones.csv", "type": "Continuous", "availability": "Pre-dispatch", "missing_treatment": "Median imputation", "description": "Average distance from depot to delivery zone"},
        {"feature_name": "dock_capacity", "source_table": "depots.csv", "type": "Integer", "availability": "Pre-dispatch", "missing_treatment": "Median imputation", "description": "Originating depot dock handling units"},
        {"feature_name": "has_verified_contact", "source_table": "Computed (consignments)", "type": "Binary", "availability": "Pre-dispatch", "missing_treatment": "None", "description": "1 if recipient contact verified before dispatch"},
        {"feature_name": "dispatch_hour", "source_table": "Computed (runs)", "type": "Integer", "availability": "At dispatch", "missing_treatment": "None", "description": "Hour of actual vehicle departure (0-23)"},
        {"feature_name": "dispatch_dayofweek", "source_table": "Computed (runs)", "type": "Integer", "availability": "At dispatch", "missing_treatment": "None", "description": "Day of week of departure (0=Monday, 6=Sunday)"},
        {"feature_name": "is_missed_promise", "source_table": "delivery_outcomes.csv", "type": "Target (Binary)", "availability": "POST-DISPATCH ONLY (Target)", "missing_treatment": "None", "description": "1 if missed promise deadline or undelivered, 0 if on-time"}
    ]
    pd.DataFrame(feature_dict_entries).to_csv(artifacts_dir / "feature_dictionary.csv", index=False)
    print("Exported artifacts/feature_dictionary.csv")

    # 8. Train/Test Split (Chronological)
    split_date = pd.to_datetime("2026-02-01 00:00:00")
    train_df = df[df["actual_departure_at"] < split_date].copy()
    test_df = df[df["actual_departure_at"] >= split_date].copy()
    print(f"Train split (< {split_date}): {len(train_df)} rows ({len(train_df)/len(df)*100:.1f}%), Miss rate: {train_df['is_missed_promise'].mean():.4f}")
    print(f"Test split (>= {split_date}): {len(test_df)} rows ({len(test_df)/len(df)*100:.1f}%), Miss rate: {test_df['is_missed_promise'].mean():.4f}")

    numeric_features = [
        "geo_quality_score", "planned_service_minutes", "planned_stop_number", "planned_stops",
        "stop_sequence_ratio", "planned_distance_km", "planned_duration_minutes", "departure_delay_minutes",
        "loading_duration_minutes", "planned_slack_minutes", "effective_slack_minutes", "is_effective_slack_negative",
        "forecast_traffic_index", "forecast_rain_mm", "forecast_wind_kph", "forecast_visibility_km",
        "parcel_count", "total_parcel_weight_kg", "max_parcel_weight_kg", "total_parcel_volume_litres", "has_fragile_parcel",
        "total_declared_value_inr", "driver_tenure_days", "rated_capacity_kg", "days_since_last_maintenance",
        "typical_access_score", "avg_road_distance_km", "dock_capacity", "has_verified_contact",
        "dispatch_hour", "dispatch_dayofweek"
    ]

    categorical_features = [
        "service_tier", "recipient_type", "building_access_type", "routing_strategy",
        "training_band", "contract_type", "vehicle_type", "fuel_type", "zone_type", "depot_id"
    ]

    all_input_features = numeric_features + categorical_features

    # Pipeline definition
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numeric_features),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]), categorical_features)
        ]
    )

    X_train = train_df[all_input_features]
    y_train = train_df["is_missed_promise"]
    X_test = test_df[all_input_features]
    y_test = test_df["is_missed_promise"]

    print("Fitting preprocessor and Logistic Regression baseline...")
    preprocessor.fit(X_train)
    X_train_trans = preprocessor.transform(X_train)
    X_test_trans = preprocessor.transform(X_test)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_trans, y_train)

    lr_pred_prob = lr.predict_proba(X_test_trans)[:, 1]
    lr_pred_class = (lr_pred_prob >= 0.5).astype(int)

    lr_auc = roc_auc_score(y_test, lr_pred_prob)
    lr_ap = average_precision_score(y_test, lr_pred_prob)
    lr_brier = brier_score_loss(y_test, lr_pred_prob)
    print(f"Logistic Regression: ROC-AUC={lr_auc:.4f}, PR-AUC={lr_ap:.4f}, Brier={lr_brier:.4f}")

    print("Fitting HistGradientBoostingClassifier benchmark...")
    hgb = HistGradientBoostingClassifier(random_state=42, max_iter=150, min_samples_leaf=30)
    hgb.fit(X_train_trans, y_train)

    hgb_pred_prob = hgb.predict_proba(X_test_trans)[:, 1]
    hgb_pred_class = (hgb_pred_prob >= 0.5).astype(int)
    hgb_auc = roc_auc_score(y_test, hgb_pred_prob)
    hgb_ap = average_precision_score(y_test, hgb_pred_prob)
    hgb_brier = brier_score_loss(y_test, hgb_pred_prob)
    print(f"HistGradientBoosting: ROC-AUC={hgb_auc:.4f}, PR-AUC={hgb_ap:.4f}, Brier={hgb_brier:.4f}")

    # 9. Daily Operational Simulation (Capacity = 15 interventions per day)
    test_eval_df = test_df.copy()
    test_eval_df["pred_prob_lr"] = lr_pred_prob
    test_eval_df["pred_prob_hgb"] = hgb_pred_prob
    test_eval_df["test_date"] = test_eval_df["actual_departure_at"].dt.date

    n_test_days = test_eval_df["test_date"].nunique()
    total_test_consignments = len(test_eval_df)
    total_test_missed = test_eval_df["is_missed_promise"].sum()

    # Track metrics
    strategies = {
        "Random Baseline": {"hits": 0, "total": 0},
        "Priority Tier Heuristic": {"hits": 0, "total": 0},
        "Lowest Slack Heuristic": {"hits": 0, "total": 0},
        "Logistic Regression": {"hits": 0, "total": 0},
        "Gradient Boosting": {"hits": 0, "total": 0}
    }

    daily_intervention_budget = 15

    for d, grp in test_eval_df.groupby("test_date"):
        k = min(daily_intervention_budget, len(grp))
        
        # Random baseline expectation
        strategies["Random Baseline"]["hits"] += k * grp["is_missed_promise"].mean()
        strategies["Random Baseline"]["total"] += k

        # Priority tier heuristic (sort by service tier Priority first, then Same-day, then Standard)
        tier_map = {"Priority": 0, "Same-day": 1, "Standard": 2}
        top_prio = grp.assign(tier_rank=grp["service_tier"].map(tier_map)).sort_values("tier_rank").head(k)
        strategies["Priority Tier Heuristic"]["hits"] += top_prio["is_missed_promise"].sum()
        strategies["Priority Tier Heuristic"]["total"] += k

        # Lowest effective slack heuristic
        top_slack = grp.sort_values("effective_slack_minutes", ascending=True).head(k)
        strategies["Lowest Slack Heuristic"]["hits"] += top_slack["is_missed_promise"].sum()
        strategies["Lowest Slack Heuristic"]["total"] += k

        # Logistic Regression
        top_lr = grp.sort_values("pred_prob_lr", ascending=False).head(k)
        strategies["Logistic Regression"]["hits"] += top_lr["is_missed_promise"].sum()
        strategies["Logistic Regression"]["total"] += k

        # Gradient Boosting
        top_hgb = grp.sort_values("pred_prob_hgb", ascending=False).head(k)
        strategies["Gradient Boosting"]["hits"] += top_hgb["is_missed_promise"].sum()
        strategies["Gradient Boosting"]["total"] += k

    cost_per_intervention = 120.0
    impact_per_missed = 350.0

    simulation_results = {}
    print("\n=== Operational Simulation Results (15 interventions/day over 136 test days) ===")
    for name, res in strategies.items():
        hits = float(res["hits"])
        tot = int(res["total"])
        prec = float(hits / tot)
        cost = float(tot * cost_per_intervention)
        gross_savings = float(hits * impact_per_missed)
        net_savings = float(gross_savings - cost)
        roi = float((net_savings / cost) * 100)
        simulation_results[name] = {
            "total_interventions": tot,
            "intercepted_misses": round(hits, 1),
            "precision_top_k": round(prec, 4),
            "total_cost_inr": round(cost, 2),
            "gross_savings_inr": round(gross_savings, 2),
            "net_benefit_inr": round(net_savings, 2),
            "roi_percent": round(roi, 1)
        }
        print(f"{name:25s} | Hits: {hits:6.1f}/{tot:4d} | Precision: {prec*100:5.2f}% | Net Benefit: ₹{net_savings:9.2f} | ROI: {roi:5.1f}%")

    # 10. Performance by Subgroups (Depot and Service Tier)
    test_eval_df["pred_class_lr"] = lr_pred_class
    depot_breakdown = {}
    for dep, grp in test_eval_df.groupby("depot_id"):
        depot_breakdown[str(dep)] = {
            "count": int(len(grp)),
            "miss_rate": float(round(grp["is_missed_promise"].mean(), 4)),
            "roc_auc": float(round(roc_auc_score(grp["is_missed_promise"], grp["pred_prob_lr"]), 4)),
            "pr_auc": float(round(average_precision_score(grp["is_missed_promise"], grp["pred_prob_lr"]), 4))
        }

    tier_breakdown = {}
    for tier, grp in test_eval_df.groupby("service_tier"):
        tier_breakdown[str(tier)] = {
            "count": int(len(grp)),
            "miss_rate": float(round(grp["is_missed_promise"].mean(), 4)),
            "roc_auc": float(round(roc_auc_score(grp["is_missed_promise"], grp["pred_prob_lr"]), 4)),
            "pr_auc": float(round(average_precision_score(grp["is_missed_promise"], grp["pred_prob_lr"]), 4))
        }

    # 11. Extract Model Coefficients
    cat_feature_names = preprocessor.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(categorical_features).tolist()
    all_trans_names = numeric_features + cat_feature_names
    coef_series = pd.Series(lr.coef_[0], index=all_trans_names)
    odds_ratios = np.exp(coef_series)
    top_risk_factors = {str(k): float(v) for k, v in coef_series.sort_values(ascending=False).head(10).items()}
    top_protective_factors = {str(k): float(v) for k, v in coef_series.sort_values(ascending=True).head(10).items()}

    # 12. Save Models and Metrics
    joblib.dump(lr, artifacts_dir / "baseline_logistic_regression.joblib")
    joblib.dump(hgb, artifacts_dir / "hist_gradient_boosting.joblib")
    joblib.dump(preprocessor, artifacts_dir / "preprocessor.joblib")
    print("Exported model joblib files.")

    # Convert confusion matrices to pure Python lists of ints
    lr_cm = [[int(cell) for cell in row] for row in confusion_matrix(y_test, lr_pred_class)]
    hgb_cm = [[int(cell) for cell in row] for row in confusion_matrix(y_test, hgb_pred_class)]

    metrics_payload = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "split_date": str(split_date),
        "overall_miss_rate": float(round(df["is_missed_promise"].mean(), 4)),
        "train_miss_rate": float(round(train_df["is_missed_promise"].mean(), 4)),
        "test_miss_rate": float(round(test_df["is_missed_promise"].mean(), 4)),
        "logistic_regression": {
            "roc_auc": float(round(lr_auc, 4)),
            "pr_auc": float(round(lr_ap, 4)),
            "brier_score": float(round(lr_brier, 4)),
            "confusion_matrix": lr_cm,
            "classification_report": classification_report(y_test, lr_pred_class, output_dict=True)
        },
        "hist_gradient_boosting": {
            "roc_auc": float(round(hgb_auc, 4)),
            "pr_auc": float(round(hgb_ap, 4)),
            "brier_score": float(round(hgb_brier, 4)),
            "confusion_matrix": hgb_cm,
            "classification_report": classification_report(y_test, hgb_pred_class, output_dict=True)
        },
        "top_15_operational_simulation": simulation_results,
        "depot_breakdown": depot_breakdown,
        "tier_breakdown": tier_breakdown,
        "top_risk_features": {k: float(round(v, 4)) for k, v in top_risk_factors.items()},
        "top_protective_features": {k: float(round(v, 4)) for k, v in top_protective_factors.items()}
    }

    with open(artifacts_dir / "model_metrics.json", "w") as f:
        json.dump(metrics_payload, f, indent=2)
    print("Exported artifacts/model_metrics.json")

    # 13. Plotting Four Publication Figures
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#cccccc"
    plt.rcParams["axes.linewidth"] = 0.8

    # Figure 1: Delivery Outcomes and Departure Delay Distributions
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1A: Final Status Pie / Bar
    status_counts = df["final_status"].value_counts()
    colors = ["#2b5c8f", "#d95f02", "#e7298a"]
    axes[0].bar(status_counts.index, status_counts.values, color=colors, edgecolor="black", alpha=0.85)
    axes[0].set_title("A: Consignment Final Delivery Status Distribution", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Number of Consignments")
    for i, v in enumerate(status_counts.values):
        axes[0].text(i, v + 500, f"{v:,}\n({v/len(df)*100:.1f}%)", ha="center", fontsize=10)
    axes[0].set_ylim(0, 52000)

    # 1B: Departure Delay Distribution by Depot
    delay_by_depot = df.groupby("depot_id")["departure_delay_minutes"].mean()
    axes[1].bar(delay_by_depot.index, delay_by_depot.values, color="#1b9e77", edgecolor="black", alpha=0.85)
    axes[1].axhline(df["departure_delay_minutes"].mean(), color="red", linestyle="--", linewidth=1.5, label=f"Network Mean ({df['departure_delay_minutes'].mean():.1f} min)")
    axes[1].set_title("B: Average Dispatch Departure Delay by Depot", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Mean Departure Delay (Minutes)")
    axes[1].set_xlabel("Depot Code")
    axes[1].legend(loc="upper right")
    for i, v in enumerate(delay_by_depot.values):
        axes[1].text(i, v + 0.6, f"{v:.1f}m", ha="center", fontsize=9)
    axes[1].set_ylim(0, 36)

    plt.tight_layout()
    plt.savefig(figures_dir / "fig1_delivery_outcomes_and_delays.png", dpi=300)
    plt.close()
    print("Saved fig1_delivery_outcomes_and_delays.png")

    # Figure 2: Miss Rate by Service Tier and Building Access Type
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    tier_stats = df.groupby("service_tier")["is_missed_promise"].agg(["count", "mean"])
    axes[0].bar(tier_stats.index, tier_stats["mean"] * 100, color="#386cb0", edgecolor="black", alpha=0.85)
    axes[0].set_title("A: Missed Promise Rate by Service Tier", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Missed Promise Rate (%)")
    axes[0].set_ylim(0, 48)
    for i, (idx, row) in enumerate(tier_stats.iterrows()):
        axes[0].text(i, row["mean"] * 100 + 1.2, f"{row['mean']*100:.1f}%\n(n={int(row['count']):,})", ha="center", fontsize=9)

    access_stats = df.groupby(df["building_access_type"].fillna("Unknown"))["is_missed_promise"].agg(["count", "mean"])
    axes[1].bar(access_stats.index, access_stats["mean"] * 100, color="#f0027f", edgecolor="black", alpha=0.85)
    axes[1].set_title("B: Missed Promise Rate by Building Access Type", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Missed Promise Rate (%)")
    axes[1].set_xticklabels(access_stats.index, rotation=20, ha="right")
    axes[1].set_ylim(0, 45)
    for i, (idx, row) in enumerate(access_stats.iterrows()):
        axes[1].text(i, row["mean"] * 100 + 1.2, f"{row['mean']*100:.1f}%\n(n={int(row['count']):,})", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(figures_dir / "fig2_miss_rate_by_service_tier_and_building_access.png", dpi=300)
    plt.close()
    print("Saved fig2_miss_rate_by_service_tier_and_building_access.png")

    # Figure 3: Effective Slack and Forecast Traffic Index vs Delivery Risk
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 3A: Effective Slack distribution by outcome
    bins = np.linspace(-60, 180, 50)
    axes[0].hist(df.loc[df["is_missed_promise"] == 0, "effective_slack_minutes"], bins=bins, density=True, alpha=0.6, color="#2ca02c", label="On-Time Delivery")
    axes[0].hist(df.loc[df["is_missed_promise"] == 1, "effective_slack_minutes"], bins=bins, density=True, alpha=0.6, color="#d62728", label="Missed Promise")
    axes[0].axvline(0, color="black", linestyle="--", linewidth=1.5, label="Zero Slack Threshold")
    axes[0].set_title("A: Effective Slack at Dispatch Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Effective Slack (Minutes = Planned Slack - Departure Delay)")
    axes[0].set_ylabel("Density")
    axes[0].legend(loc="upper right")

    # 3B: Traffic index vs Missed Rate binned
    df["traffic_quartile"] = pd.qcut(df["forecast_traffic_index"], q=5)
    traf_stats = df.groupby("traffic_quartile", observed=False)["is_missed_promise"].mean() * 100
    x_labels = [f"Q{i+1}\n({iv.left:.2f}-{iv.right:.2f})" for i, iv in enumerate(traf_stats.index)]
    axes[1].plot(x_labels, traf_stats.values, marker="o", linewidth=2.5, markersize=8, color="#e6550d")
    axes[1].set_title("B: Delivery Failure Rate across Forecast Congestion Quintiles", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Missed Promise Rate (%)")
    axes[1].set_xlabel("Pre-Departure Forecast Traffic Congestion Quintile")
    axes[1].set_ylim(10, 42)
    for i, v in enumerate(traf_stats.values):
        axes[1].text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(figures_dir / "fig3_effective_slack_and_traffic_distributions.png", dpi=300)
    plt.close()
    print("Saved fig3_effective_slack_and_traffic_distributions.png")

    # Figure 4: Model Discrimination (ROC & PR) and Operational Intervention Precision
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 4A: ROC Curves
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_pred_prob)
    fpr_hgb, tpr_hgb, _ = roc_curve(y_test, hgb_pred_prob)
    axes[0].plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {lr_auc:.3f})", color="#1f77b4", linewidth=2)
    axes[0].plot(fpr_hgb, tpr_hgb, label=f"HistGradientBoosting (AUC = {hgb_auc:.3f})", color="#2ca02c", linestyle="--", linewidth=2)
    axes[0].plot([0, 1], [0, 1], color="grey", linestyle=":")
    axes[0].set_title("A: Out-of-Time Test Set ROC Discrimination", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    # 4B: Daily Top-K Operational Hit Rate
    topk_names = list(simulation_results.keys())
    topk_prec = [simulation_results[k]["precision_top_k"] * 100 for k in topk_names]
    topk_net = [simulation_results[k]["net_benefit_inr"] / 1000 for k in topk_names]  # in thousands INR

    bar_colors = ["#7f7f7f", "#aec7e8", "#ffbb78", "#1f77b4", "#2ca02c"]
    bars = axes[1].barh(topk_names, topk_prec, color=bar_colors, edgecolor="black", alpha=0.85)
    axes[1].set_title("B: Top-15 Daily Intervention Hit Rate (Precision)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Intervention Precision (% Missed Commitments Caught)")
    axes[1].set_xlim(0, 65)
    for i, bar in enumerate(bars):
        axes[1].text(bar.get_width() + 1.0, bar.get_y() + bar.get_height()/2, 
                     f"{topk_prec[i]:.1f}% (Net: +₹{topk_net[i]:.1f}k)", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(figures_dir / "fig4_model_roc_pr_and_top15_intervention_curve.png", dpi=300)
    plt.close()
    print("Saved fig4_model_roc_pr_and_top15_intervention_curve.png")

    print("=== All pipeline steps completed successfully! ===")

if __name__ == "__main__":
    main()
