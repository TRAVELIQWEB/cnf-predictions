import argparse
import hashlib
import json
import logging
import os
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    LEGACY_FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    canonicalize_status_type,
    enrich_with_festival_columns,
    make_feature_row,
    normalize_quota,
)
from app.predictor import RailConfirmationPredictor


LOGGER = logging.getLogger("train_model")
RAW_FEATURE_COLUMNS = {
    "booking_group_id",
    "train_no",
    "from_station",
    "to_station",
    "travel_class",
    "quota",
    "current_status",
    "journey_date",
    "observed_at",
    "passenger_count",
    "outcome_confirmed",
}
BASE_COLUMNS = {"booking_group_id", "outcome_confirmed"}
EXPORTED_FEATURE_COLUMNS = set(FEATURE_COLUMNS)
LEGACY_EXPORTED_COLUMNS = set(LEGACY_FEATURE_COLUMNS)
JOURNEY_DATE_COLUMN = "journey_date"
MIN_BOOKING_GROUPS = 50
MIN_GROUPS_PER_CLASS = 10
HOLDOUT_FRACTION = 0.2


def load_training_data(
    csv_path: Path,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.Series]:
    raw = pd.read_csv(csv_path, dtype={"booking_group_id": "string"})
    if not BASE_COLUMNS.issubset(raw.columns):
        missing_columns = sorted(BASE_COLUMNS - set(raw.columns))
        raise ValueError(f"CSV is missing required columns: {', '.join(missing_columns)}")
    if raw[list(BASE_COLUMNS)].isnull().any().any():
        raise ValueError("Training data contains empty booking IDs or outcome labels")

    groups = raw["booking_group_id"].astype(str).to_numpy()
    if any(not value.strip() for value in groups):
        raise ValueError("booking_group_id must not be blank")

    if JOURNEY_DATE_COLUMN not in raw.columns:
        raise ValueError(
            "CSV must contain journey_date for future-date holdout validation. "
            "Re-export the bookings with the updated MongoDB export script."
        )
    journey_dates = pd.to_datetime(raw[JOURNEY_DATE_COLUMN], errors="coerce")
    if journey_dates.isnull().any():
        raise ValueError("journey_date contains empty or invalid dates")
    journey_dates = journey_dates.dt.date

    targets = pd.to_numeric(raw["outcome_confirmed"], errors="coerce")
    if targets.isnull().any() or not targets.isin([0, 1]).all():
        raise ValueError("outcome_confirmed must contain only 0 or 1")
    targets = targets.astype(int).to_numpy()

    group_frame = pd.DataFrame(
        {"group": groups, "target": targets, "journey_date": journey_dates}
    )
    grouped_targets = group_frame.groupby("group")["target"].nunique()
    if (grouped_targets > 1).any():
        raise ValueError("All snapshots for one booking_group_id must have the same outcome")
    grouped_dates = group_frame.groupby("group")["journey_date"].nunique()
    if (grouped_dates > 1).any():
        raise ValueError("All snapshots for one booking_group_id must have the same journey_date")

    group_labels = group_frame.drop_duplicates("group")
    class_groups = group_labels["target"].value_counts()
    if len(group_labels) < MIN_BOOKING_GROUPS:
        raise ValueError(
            f"At least {MIN_BOOKING_GROUPS} independent bookings are required; "
            f"found {len(group_labels)}"
        )
    if any(class_groups.get(label, 0) < MIN_GROUPS_PER_CLASS for label in (0, 1)):
        raise ValueError(
            f"At least {MIN_GROUPS_PER_CLASS} bookings per outcome class are required"
        )

    if RAW_FEATURE_COLUMNS.issubset(raw.columns):
        if raw[list(RAW_FEATURE_COLUMNS)].isnull().any().any():
            raise ValueError("Training data contains empty required values")
        feature_rows: list[dict[str, object]] = []
        for row in raw.to_dict(orient="records"):
            observed_at = pd.Timestamp(row["observed_at"]).to_pydatetime()
            if observed_at.tzinfo is None or observed_at.utcoffset() is None:
                raise ValueError("Every observed_at value must include a timezone offset")
            feature_rows.append(
                make_feature_row(
                    train_no=str(row["train_no"]),
                    from_station=str(row["from_station"]),
                    to_station=str(row["to_station"]),
                    travel_class=str(row["travel_class"]),
                    quota=str(row["quota"]),
                    current_status=str(row["current_status"]),
                    journey_date=pd.Timestamp(row["journey_date"]).date(),
                    observed_at=observed_at,
                    passenger_count=int(row["passenger_count"]),
                )
            )
        features = pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS)
    elif LEGACY_EXPORTED_COLUMNS.issubset(raw.columns):
        has_all_exported = EXPORTED_FEATURE_COLUMNS.issubset(raw.columns)
        present_cols = list(FEATURE_COLUMNS) if has_all_exported else list(LEGACY_FEATURE_COLUMNS)
        if raw[present_cols].isnull().any().any():
            raise ValueError("Training data contains empty required feature values")
        features = raw[present_cols].copy()
        if not has_all_exported:
            features = enrich_with_festival_columns(features, journey_dates)
        for column in CATEGORICAL_FEATURES:
            features[column] = features[column].astype(str).str.strip().str.upper()
            if (features[column].str.len() == 0).any():
                raise ValueError(f"Training feature {column} contains blank values")
        features["quota"] = [normalize_quota(str(v)) for v in features["quota"]]
        features["status_type"] = [
            canonicalize_status_type(str(st), str(q))
            for st, q in zip(features["status_type"], features["quota"])
        ]
        for column in NUMERIC_FEATURES:
            features[column] = pd.to_numeric(features[column], errors="coerce")
            values = features[column].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Training feature {column} must contain finite numbers")
            if not np.equal(values, np.floor(values)).all():
                raise ValueError(f"Training feature {column} must contain whole numbers")
            features[column] = features[column].astype(int)
        if (features["passenger_count"] < 1).any():
            raise ValueError("passenger_count must be at least 1")
        if (features["days_to_departure"] < 0).any():
            raise ValueError("days_to_departure must not be negative")
        if not features["departure_weekday"].between(0, 6).all():
            raise ValueError("departure_weekday must be between 0 and 6")
        if not features["departure_month"].between(1, 12).all():
            raise ValueError("departure_month must be between 1 and 12")
        if not features["festival_rush_tier"].between(0, 3).all():
            raise ValueError("festival_rush_tier must be between 0 and 3")
        if not features["is_long_weekend"].isin([0, 1]).all():
            raise ValueError("is_long_weekend must be 0 or 1")
        if not features["is_vacation_peak"].isin([0, 1]).all():
            raise ValueError("is_vacation_peak must be 0 or 1")
    else:
        raw_missing = sorted(RAW_FEATURE_COLUMNS - set(raw.columns))
        exported_missing = sorted(EXPORTED_FEATURE_COLUMNS - set(raw.columns))
        raise ValueError(
            "CSV must contain either the raw template columns or all exported "
            f"feature columns. Raw columns missing: {', '.join(raw_missing)}. "
            f"Exported feature columns missing: {', '.join(exported_missing)}"
        )

    return features, targets, groups, journey_dates


def chronological_group_split(
    targets: np.ndarray,
    groups: np.ndarray,
    journey_dates: pd.Series,
) -> tuple[np.ndarray, np.ndarray, date]:
    group_frame = pd.DataFrame(
        {
            "group": groups,
            "target": targets,
            "journey_date": journey_dates.to_numpy(),
        }
    ).drop_duplicates("group")

    date_counts = (
        group_frame.groupby(["journey_date", "target"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )
    for cls in (0, 1):
        if cls not in date_counts.columns:
            date_counts[cls] = 0

    unique_dates = list(date_counts.index)
    if len(unique_dates) < 2:
        raise ValueError("At least two different journey dates are required for time-based validation")

    neg_per_date = date_counts[0].to_numpy(dtype=int)
    pos_per_date = date_counts[1].to_numpy(dtype=int)
    total_neg = int(neg_per_date.sum())
    total_pos = int(pos_per_date.sum())
    total_groups = total_neg + total_pos

    cum_train_neg = np.cumsum(neg_per_date)[:-1]
    cum_train_pos = np.cumsum(pos_per_date)[:-1]

    candidates: list[tuple[float, date, int]] = []
    for idx, cutoff in enumerate(unique_dates[1:]):
        tr_neg = int(cum_train_neg[idx])
        tr_pos = int(cum_train_pos[idx])
        tr_total = tr_neg + tr_pos
        te_neg = total_neg - tr_neg
        te_pos = total_pos - tr_pos
        te_total = te_neg + te_pos

        if tr_total < 30:
            continue
        if tr_neg < 3 or tr_pos < 3:
            continue
        if te_neg < MIN_GROUPS_PER_CLASS or te_pos < MIN_GROUPS_PER_CLASS:
            continue

        test_fraction = te_total / total_groups
        candidates.append((abs(test_fraction - HOLDOUT_FRACTION), cutoff, te_total))

    if not candidates:
        raise ValueError(
            "Could not create a chronological holdout with both outcomes in train and test. "
            "Use more historical data covering a wider range of journey dates."
        )
    _, cutoff, _ = min(candidates, key=lambda item: (item[0], item[1]))
    row_test_mask = journey_dates.to_numpy() >= cutoff
    train_indices = np.flatnonzero(~row_test_mask)
    test_indices = np.flatnonzero(row_test_mask)
    if set(groups[train_indices]).intersection(groups[test_indices]):
        raise ValueError("A booking group would cross the chronological train/test boundary")
    return train_indices, test_indices, cutoff


def fit_calibrated_model(
    features: pd.DataFrame,
    targets: np.ndarray,
    groups: np.ndarray,
) -> RailConfirmationPredictor:
    predictor = RailConfirmationPredictor(calibration_method="isotonic")
    predictor.fit(features, targets, groups=groups)
    return predictor


def _compute_uncertain_subset_metrics(
    test_features: pd.DataFrame,
    test_targets: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    uncertain_mask = ~test_features["status_type"].isin(["CNF", "AVAILABLE"]).to_numpy()
    n_uncertain = int(uncertain_mask.sum())
    if n_uncertain == 0:
        return {"waitlist_rac_test_rows": 0}

    sub_targets = test_targets[uncertain_mask]
    sub_probs = probabilities[uncertain_mask]
    sub_preds = (sub_probs >= 0.5).astype(int)
    result: dict[str, Any] = {
        "waitlist_rac_test_rows": n_uncertain,
        "waitlist_rac_confirmed_rate": round(float(sub_targets.mean()), 6),
        "waitlist_rac_brier_score": round(float(brier_score_loss(sub_targets, sub_probs)), 6),
        "waitlist_rac_accuracy_at_0_5": round(float(accuracy_score(sub_targets, sub_preds)), 6),
    }
    if len(np.unique(sub_targets)) == 2:
        result["waitlist_rac_roc_auc"] = round(
            float(roc_auc_score(sub_targets, sub_probs)), 6
        )
        result["waitlist_rac_balanced_accuracy_at_0_5"] = round(
            float(balanced_accuracy_score(sub_targets, sub_preds)), 6
        )

    fest_mask = uncertain_mask & (test_features["festival_rush_tier"].to_numpy(dtype=int) > 0)
    n_fest = int(fest_mask.sum())
    result["festival_waitlist_test_rows"] = n_fest
    if n_fest > 0:
        fest_targets = test_targets[fest_mask]
        fest_probs = probabilities[fest_mask]
        fest_preds = (fest_probs >= 0.5).astype(int)
        result["festival_waitlist_brier_score"] = round(
            float(brier_score_loss(fest_targets, fest_probs)), 6
        )
        result["festival_waitlist_accuracy_at_0_5"] = round(
            float(accuracy_score(fest_targets, fest_preds)), 6
        )
        if len(np.unique(fest_targets)) == 2:
            result["festival_waitlist_roc_auc"] = round(
                float(roc_auc_score(fest_targets, fest_probs)), 6
            )
    return result


def train(
    csv_path: Path,
    output_path: Path,
    *,
    champion_gate: bool = False,
    max_brier_regression: float = 0.003,
) -> dict[str, Any]:
    raw_bytes = csv_path.read_bytes()
    features, targets, groups, journey_dates = load_training_data(csv_path)

    train_indices, test_indices, cutoff_date = chronological_group_split(
        targets,
        groups,
        journey_dates,
    )
    if set(targets[train_indices]) != {0, 1} or set(targets[test_indices]) != {0, 1}:
        raise ValueError(
            "The group-based train/test split must contain both outcomes; "
            "add more independent bookings and try again"
        )

    train_features = features.iloc[train_indices]
    train_targets = targets[train_indices]
    train_booking_groups = groups[train_indices]
    test_features = features.iloc[test_indices]
    test_targets = targets[test_indices]

    evaluation_model = fit_calibrated_model(
        train_features,
        train_targets,
        train_booking_groups,
    )
    probabilities = evaluation_model.predict_proba(test_features)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    matrix = confusion_matrix(test_targets, predictions, labels=[0, 1])
    train_prevalence = float(train_targets.mean())
    baseline_probabilities = np.full(len(test_indices), train_prevalence)
    baseline_prediction = int(train_prevalence >= 0.5)
    baseline_accuracy = float(np.mean(test_targets == baseline_prediction))
    baseline_brier = float(brier_score_loss(test_targets, baseline_probabilities))
    challenger_brier = float(brier_score_loss(test_targets, probabilities))

    if champion_gate and output_path.is_file():
        try:
            existing_bundle = joblib.load(output_path)
            existing_model = existing_bundle.get("model")
            if callable(getattr(existing_model, "predict_proba", None)):
                champion_probs = existing_model.predict_proba(test_features)[:, 1]
                champion_brier = float(brier_score_loss(test_targets, champion_probs))
                if challenger_brier > champion_brier + max_brier_regression:
                    raise RuntimeError(
                        f"Challenger model rejected by champion gate: holdout Brier score "
                        f"{challenger_brier:.6f} regressed vs active model {champion_brier:.6f} "
                        f"(allowed tolerance {max_brier_regression:.6f})"
                    )
        except RuntimeError:
            raise
        except Exception as error:
            LOGGER.warning("Could not evaluate previous artifact for champion gate: %s", error)

    test_groups = np.unique(groups[test_indices])
    train_groups = np.unique(groups[train_indices])
    model = fit_calibrated_model(features, targets, groups)
    if not model.queue_position_learned_:
        LOGGER.warning(
            "Training CSV lacks waitlist queue positions > 3 (legacy bookingStatusIndex export). "
            "Model trained with route/train/class/quota base probabilities and monotonic queue "
            "decay fallback. Re-export from MongoDB/JSON to train directly on exact WL positions."
        )

    metrics: dict[str, Any] = {
        "validation_strategy": "chronological_by_journey_date",
        "holdout_start_journey_date": cutoff_date.isoformat(),
        "holdout_end_journey_date": max(journey_dates.iloc[test_indices]).isoformat(),
        "roc_auc": round(float(roc_auc_score(test_targets, probabilities)), 6),
        "average_precision": round(float(average_precision_score(test_targets, probabilities)), 6),
        "brier_score": round(challenger_brier, 6),
        "brier_score_prevalence_baseline": round(baseline_brier, 6),
        "brier_skill_score": round(float(1 - challenger_brier / baseline_brier), 6)
        if baseline_brier > 0
        else 0.0,
        "accuracy_at_0_5": round(float(accuracy_score(test_targets, predictions)), 6),
        "majority_class_baseline_accuracy": round(baseline_accuracy, 6),
        "balanced_accuracy_at_0_5": round(
            float(balanced_accuracy_score(test_targets, predictions)), 6
        ),
        "precision_confirmed_at_0_5": round(
            float(precision_score(test_targets, predictions, zero_division=0)), 6
        ),
        "recall_confirmed_at_0_5": round(
            float(recall_score(test_targets, predictions, zero_division=0)), 6
        ),
        "f1_confirmed_at_0_5": round(
            float(f1_score(test_targets, predictions, zero_division=0)), 6
        ),
        "true_not_confirmed": int(matrix[0, 0]),
        "false_confirmed": int(matrix[0, 1]),
        "missed_confirmed": int(matrix[1, 0]),
        "true_confirmed": int(matrix[1, 1]),
        "test_confirmed_rate": round(float(test_targets.mean()), 6),
        "train_confirmed_rate": round(train_prevalence, 6),
        "train_rows": int(len(train_indices)),
        "train_booking_groups": int(len(train_groups)),
        "test_rows": int(len(test_indices)),
        "test_booking_groups": int(len(test_groups)),
        "queue_position_learned": bool(model.queue_position_learned_),
        **_compute_uncertain_subset_metrics(test_features, test_targets, probabilities),
    }
    bundle = {
        "model": model,
        "model_version": datetime.now(timezone.utc).strftime("hgb-%Y%m%dT%H%M%SZ"),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "feature_columns": list(FEATURE_COLUMNS),
        "positive_class": "all passengers fully confirmed by chart preparation",
        "queue_position_learned": bool(model.queue_position_learned_),
        "metrics": metrics,
        "training_data_sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        joblib.dump(bundle, temporary_path, compress=3)
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a booking-group-isolated confirmation probability model."
    )
    parser.add_argument("--data", required=True, type=Path, help="Path to the labeled CSV")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/confirmation_model.joblib"),
        help="Output model artifact path",
    )
    parser.add_argument(
        "--champion-gate",
        action="store_true",
        help="Reject replacement if holdout Brier score regresses vs existing artifact",
    )
    arguments = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    metrics = train(
        arguments.data,
        arguments.output,
        champion_gate=arguments.champion_gate,
    )
    LOGGER.info("Saved model artifact to %s", arguments.output)
    LOGGER.info("Holdout metrics: %s", json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
