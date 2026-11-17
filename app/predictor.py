from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder

from app.features import (
    FEATURE_COLUMNS,
    canonicalize_status_type,
    normalize_quota,
)


_ENGINEERED_HIGH_CARDINALITY = (
    "train_no",
    "from_station",
    "to_station",
    "route",
    "train_class",
    "train_class_status",
    "route_class_status",
    "dest_festival",
    "origin_festival",
)
_LOW_CARDINALITY = (
    "travel_class",
    "quota",
    "status_type",
    "festival_tag",
)
_NUMERIC_COLUMNS = (
    "status_number",
    "passenger_count",
    "days_to_departure",
    "departure_weekday",
    "departure_month",
    "festival_rush_tier",
    "festival_offset_days",
    "is_long_weekend",
    "is_vacation_peak",
)
_MODEL_INPUT_COLUMNS = [
    *_ENGINEERED_HIGH_CARDINALITY,
    *_LOW_CARDINALITY,
    *_NUMERIC_COLUMNS,
]

# Queue-depth characteristic scale (used only when legacy training CSV lacked status_number > 3)
_STATUS_HALF_LIFE: dict[str, float] = {
    "RAC": 42.0,
    "GNWL": 24.0,
    "WL": 22.0,
    "RLWL": 11.0,
    "PQWL": 8.5,
    "RSWL": 8.5,
    "RQWL": 8.5,
    "TQWL": 5.5,
    "CKWL": 5.5,
}
_CLASS_CAPACITY_MULTIPLIER: dict[str, float] = {
    "SL": 1.25,
    "3A": 1.05,
    "3E": 1.00,
    "2S": 1.20,
    "CC": 1.00,
    "2A": 0.65,
    "EC": 0.60,
    "FC": 0.50,
    "1A": 0.28,
    "EA": 0.35,
    "EV": 0.45,
    "VS": 0.45,
}
_RUSH_TIER_SCALE_MULTIPLIER: dict[int, float] = {
    0: 1.00,
    1: 0.90,
    2: 0.78,
    3: 0.65,
}
_STATUS_REFERENCE_POSITION: dict[str, float] = {
    "RAC": 8.0,
    "GNWL": 10.0,
    "WL": 10.0,
    "RLWL": 4.0,
    "PQWL": 3.5,
    "RSWL": 3.5,
    "RQWL": 3.5,
    "TQWL": 2.0,
    "CKWL": 2.0,
}
_LEGACY_MAX_BASE_PROB: dict[str, float] = {
    "TQWL": 0.72,
    "CKWL": 0.72,
    "PQWL": 0.76,
    "RSWL": 0.76,
    "RQWL": 0.76,
    "RLWL": 0.80,
}


def _canonicalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = df[list(FEATURE_COLUMNS)].copy()
    for col in ("train_no", "from_station", "to_station", "travel_class", "festival_tag"):
        out[col] = [str(v).strip().upper() for v in out[col]]

    out["quota"] = [normalize_quota(str(v)) for v in out["quota"]]
    out["status_type"] = [
        canonicalize_status_type(str(st), str(q))
        for st, q in zip(out["status_type"], out["quota"])
    ]
    for col in _NUMERIC_COLUMNS:
        if not pd.api.types.is_integer_dtype(out[col].dtype):
            out[col] = pd.to_numeric(out[col], errors="raise").astype(int)
    return out


def _add_interaction_columns(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    enriched["route"] = enriched["from_station"] + "_" + enriched["to_station"]
    enriched["train_class"] = enriched["train_no"] + "_" + enriched["travel_class"]
    enriched["train_class_status"] = (
        enriched["train_class"] + "_" + enriched["status_type"]
    )
    enriched["route_class_status"] = (
        enriched["route"] + "_" + enriched["travel_class"] + "_" + enriched["status_type"]
    )
    enriched["dest_festival"] = enriched["to_station"] + "_" + enriched["festival_tag"]
    enriched["origin_festival"] = (
        enriched["from_station"] + "_" + enriched["festival_tag"]
    )
    return enriched[_MODEL_INPUT_COLUMNS]


def _build_uncertain_pipeline(n_samples: int) -> Pipeline:
    te_splits = 5 if n_samples >= 200 else 3
    te_cv = KFold(n_splits=te_splits, shuffle=True, random_state=42)

    if n_samples >= 10_000:
        min_samples_leaf = 35
        max_leaf_nodes = 63
        max_iter = 300
        learning_rate = 0.06
        l2_reg = 1.5
    elif n_samples >= 1_000:
        min_samples_leaf = 15
        max_leaf_nodes = 31
        max_iter = 200
        learning_rate = 0.06
        l2_reg = 1.0
    else:
        min_samples_leaf = max(2, n_samples // 20)
        max_leaf_nodes = 15
        max_iter = 100
        learning_rate = 0.08
        l2_reg = 0.5

    n_te = len(_ENGINEERED_HIGH_CARDINALITY)
    n_ord = len(_LOW_CARDINALITY)
    cat_indices = list(range(n_te, n_te + n_ord))
    # Numeric monotonic constraints:
    # status_number (-1), passenger_count (-1), days_to_departure (0),
    # departure_weekday (0), departure_month (0),
    # festival_rush_tier (-1: heavier festival rush never boosts waitlist chance),
    # festival_offset_days (0), is_long_weekend (0), is_vacation_peak (0)
    monotonic_cst = [0] * (n_te + n_ord) + [-1, -1, 0, 0, 0, -1, 0, 0, 0]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "target_enc",
                TargetEncoder(smooth="auto", cv=te_cv),
                list(_ENGINEERED_HIGH_CARDINALITY),
            ),
            (
                "ordinal_cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                list(_LOW_CARDINALITY),
            ),
            ("numeric", "passthrough", list(_NUMERIC_COLUMNS)),
        ],
        remainder="drop",
    )

    classifier = HistGradientBoostingClassifier(
        categorical_features=cat_indices,
        monotonic_cst=monotonic_cst,
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_reg,
        random_state=42,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def _apply_legacy_queue_decay(
    base_probs: np.ndarray,
    status_types: np.ndarray,
    travel_classes: np.ndarray,
    status_numbers: np.ndarray,
    days_to_departure: np.ndarray,
    rush_tiers: np.ndarray,
    vacation_peaks: np.ndarray,
) -> np.ndarray:
    adjusted = base_probs.copy()
    for idx in range(len(adjusted)):
        pos = int(status_numbers[idx])
        if pos <= 0:
            continue
        st = str(status_types[idx])
        cls = str(travel_classes[idx])
        days = max(0, int(days_to_departure[idx]))
        rush = int(rush_tiers[idx])
        vac = int(vacation_peaks[idx])

        p0 = float(np.clip(adjusted[idx], 1e-4, 1.0 - 1e-4))
        if st in _LEGACY_MAX_BASE_PROB:
            p0 = min(p0, _LEGACY_MAX_BASE_PROB[st])

        half_life = _STATUS_HALF_LIFE.get(st, 18.0)
        class_mult = _CLASS_CAPACITY_MULTIPLIER.get(cls, 0.85)
        lead_mult = 1.0 + 0.022 * min(days, 60)
        rush_mult = _RUSH_TIER_SCALE_MULTIPLIER.get(rush, 1.0)
        if vac == 1 and rush == 0:
            rush_mult *= 0.92

        effective_scale = max(1.5, half_life * class_mult * lead_mult * rush_mult)
        ref_pos = _STATUS_REFERENCE_POSITION.get(st, 6.0) * rush_mult

        logit = np.log(p0 / (1.0 - p0))
        delta = (ref_pos - float(pos)) * (np.log(2.0) / effective_scale)
        excess = max(0.0, float(pos) - 2.0 * effective_scale) / effective_scale
        logit_adj = logit + delta - 0.35 * (excess ** 1.3)
        adjusted[idx] = float(1.0 / (1.0 + np.exp(-np.clip(logit_adj, -12.0, 12.0))))
    return adjusted


class RailConfirmationPredictor(BaseEstimator, ClassifierMixin):
    """Production confirmation probability estimator separating deterministic
    confirmed/available states from calibrated festival-aware gradient-boosted inference.
    """

    def __init__(self, calibration_method: str = "isotonic") -> None:
        self.calibration_method = calibration_method

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> "RailConfirmationPredictor":
        df = _canonicalize_dataframe(X)
        targets = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1], dtype=int)

        cnf_mask = (df["status_type"] == "CNF").to_numpy()
        if cnf_mask.sum() > 0:
            cnf_positives = float(targets[cnf_mask].sum())
            cnf_total = float(cnf_mask.sum())
            self.cnf_probability_ = float((cnf_positives + 9.99) / (cnf_total + 10.0))
        else:
            self.cnf_probability_ = 0.999

        uncertain_mask = ~cnf_mask
        if (
            uncertain_mask.sum() >= 30
            and len(np.unique(targets[uncertain_mask])) == 2
        ):
            fit_df = df.loc[uncertain_mask].reset_index(drop=True)
            fit_y = targets[uncertain_mask]
            fit_groups = groups[uncertain_mask] if groups is not None else None
        else:
            fit_df = df.reset_index(drop=True)
            fit_y = targets
            fit_groups = groups

        max_queue_pos = int(fit_df["status_number"].max()) if len(fit_df) > 0 else 0
        self.queue_position_learned_ = bool(max_queue_pos > 3)
        if not self.queue_position_learned_:
            fit_df = fit_df.copy()
            fit_df["status_number"] = 0

        enriched_fit = _add_interaction_columns(fit_df)
        cal_method = self.calibration_method if len(fit_df) >= 500 else "sigmoid"

        if fit_groups is not None and len(np.unique(fit_groups)) >= 3:
            splits = list(GroupKFold(n_splits=3).split(enriched_fit, fit_y, fit_groups))
            valid_group_splits = all(
                len(np.unique(fit_y[val_idx])) == 2 for _, val_idx in splits
            )
            cv_arg: Any = splits if valid_group_splits else StratifiedKFold(
                n_splits=3, shuffle=True, random_state=42
            )
        else:
            cv_arg = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

        base_pipeline = _build_uncertain_pipeline(len(enriched_fit))
        self.calibrated_model_ = CalibratedClassifierCV(
            estimator=base_pipeline,
            method=cal_method,
            cv=cv_arg,
        )
        self.calibrated_model_.fit(enriched_fit, fit_y)
        self._compile_fast_folds()
        return self

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state.pop("_fast_folds_", None)
        state.pop("_base_tree_cache_", None)
        return state

    def _compile_fast_folds(self) -> list[tuple[Any, Any, Any, Any, Any, float, Any]] | None:
        fast_folds = getattr(self, "_fast_folds_", None)
        if fast_folds is not None:
            return fast_folds

        calibrated_model = getattr(self, "calibrated_model_", None)
        calibrated_classifiers = getattr(
            calibrated_model, "calibrated_classifiers_", None
        )
        if not calibrated_classifiers:
            return None

        compiled: list[tuple[Any, Any, Any, Any, Any, float, Any]] = []
        try:
            for cal_clf in calibrated_classifiers:
                pipe = cal_clf.estimator
                prep = pipe.named_steps["preprocessor"]
                clf = pipe.named_steps["classifier"]
                te = prep.named_transformers_["target_enc"]
                oe = prep.named_transformers_["ordinal_cat"]
                calibrator = cal_clf.calibrators[0]

                inner_oe = clf._preprocessor.named_transformers_["encoder"]
                known_cat_bitsets, f_idx_map = (
                    clf._bin_mapper.make_known_categories_bitsets()
                )
                baseline = float(np.asarray(clf._baseline_prediction).ravel()[0])
                predictors = [p[0] for p in clf._predictors]

                te_maps = [
                    (
                        {str(k): float(v) for k, v in zip(te.categories_[i], te.encodings_[i])},
                        float(te.target_mean_),
                    )
                    for i in range(len(_ENGINEERED_HIGH_CARDINALITY))
                ]
                oe_maps = []
                for i in range(len(_LOW_CARDINALITY)):
                    inner_cats = {
                        float(v): float(idx)
                        for idx, v in enumerate(inner_oe.categories_[i])
                    }
                    oe_maps.append(
                        {
                            str(k): inner_cats[float(idx)]
                            for idx, k in enumerate(oe.categories_[i])
                            if float(idx) in inner_cats
                        }
                    )

                compiled.append(
                    (
                        te_maps,
                        oe_maps,
                        predictors,
                        known_cat_bitsets,
                        f_idx_map,
                        baseline,
                        calibrator,
                    )
                )
        except Exception:
            return None

        self._fast_folds_ = compiled
        self._base_tree_cache_ = {}
        return compiled

    def _predict_uncertain_fast(self, uncertain_df: pd.DataFrame) -> np.ndarray | None:
        compiled = self._compile_fast_folds()
        if not compiled:
            return None

        base_cache: dict[tuple[Any, ...], float] | None = getattr(
            self, "_base_tree_cache_", None
        )
        if base_cache is None:
            base_cache = {}
            self._base_tree_cache_ = base_cache

        row_tuples = list(uncertain_df.itertuples(index=False, name=None))
        n_total = len(row_tuples)
        out_probs = np.empty(n_total, dtype=np.float64)

        missing_keys: list[tuple[Any, ...]] = []
        missing_df_indices: list[int] = []
        missing_targets: dict[tuple[Any, ...], list[int]] = {}

        for idx, row_t in enumerate(row_tuples):
            cached = base_cache.get(row_t)
            if cached is not None:
                out_probs[idx] = cached
            else:
                bucket = missing_targets.get(row_t)
                if bucket is None:
                    missing_targets[row_t] = [idx]
                    missing_keys.append(row_t)
                    missing_df_indices.append(idx)
                else:
                    bucket.append(idx)

        if not missing_df_indices:
            return out_probs

        sub_df = (
            uncertain_df
            if len(missing_df_indices) == n_total
            else uncertain_df.iloc[missing_df_indices]
        )
        n = len(sub_df)
        train_no = sub_df["train_no"].tolist()
        from_stn = sub_df["from_station"].tolist()
        to_stn = sub_df["to_station"].tolist()
        travel_cls = sub_df["travel_class"].tolist()
        quota = sub_df["quota"].tolist()
        status_type = sub_df["status_type"].tolist()
        fest_tag = sub_df["festival_tag"].tolist()

        route = [f"{f}_{t}" for f, t in zip(from_stn, to_stn)]
        train_class = [f"{tr}_{c}" for tr, c in zip(train_no, travel_cls)]
        train_class_status = [f"{tc}_{st}" for tc, st in zip(train_class, status_type)]
        route_class_status = [
            f"{r}_{c}_{st}" for r, c, st in zip(route, travel_cls, status_type)
        ]
        dest_festival = [f"{t}_{ft}" for t, ft in zip(to_stn, fest_tag)]
        origin_festival = [f"{f}_{ft}" for f, ft in zip(from_stn, fest_tag)]

        high_card_cols = (
            train_no,
            from_stn,
            to_stn,
            route,
            train_class,
            train_class_status,
            route_class_status,
            dest_festival,
            origin_festival,
        )
        low_card_cols = (
            travel_cls,
            quota,
            status_type,
            fest_tag,
        )
        num_mat = sub_df[list(_NUMERIC_COLUMNS)].to_numpy(dtype=np.float64)

        n_oe = len(low_card_cols)
        n_te = len(high_card_cols)
        n_num = len(_NUMERIC_COLUMNS)
        # HGB internal column order places categorical (oe) columns first, then numeric (te + num)
        X_hgb = np.empty((n, n_oe + n_te + n_num), dtype=np.float64)
        X_hgb[:, n_oe + n_te :] = num_mat

        fold_sum = np.zeros(n, dtype=np.float64)
        for (
            te_maps,
            oe_maps,
            predictors,
            known_cat_bitsets,
            f_idx_map,
            baseline,
            calibrator,
        ) in compiled:
            for col_idx, (col_vals, lut) in enumerate(zip(low_card_cols, oe_maps)):
                X_hgb[:, col_idx] = [lut.get(v, np.nan) for v in col_vals]
            for col_idx, (col_vals, (lut, default_val)) in enumerate(
                zip(high_card_cols, te_maps)
            ):
                X_hgb[:, n_oe + col_idx] = [lut.get(v, default_val) for v in col_vals]

            raw_scores = np.full(n, baseline, dtype=np.float64)
            for tree_pred in predictors:
                raw_scores += tree_pred.predict(
                    X_hgb, known_cat_bitsets, f_idx_map, 1
                )

            if hasattr(calibrator, "X_thresholds_") and hasattr(
                calibrator, "y_thresholds_"
            ):
                clipped = np.clip(
                    raw_scores, calibrator.X_min_, calibrator.X_max_
                )
                fold_prob = np.interp(
                    clipped, calibrator.X_thresholds_, calibrator.y_thresholds_
                )
            else:
                fold_prob = np.asarray(
                    calibrator.predict(raw_scores), dtype=np.float64
                )
            fold_sum += fold_prob

        scored_probs = fold_sum / len(compiled)
        if len(base_cache) > 65536:
            base_cache.clear()
        for key_t, prob_val in zip(missing_keys, scored_probs):
            f_val = float(prob_val)
            base_cache[key_t] = f_val
            for target_idx in missing_targets[key_t]:
                out_probs[target_idx] = f_val

        return out_probs

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        df = _canonicalize_dataframe(X)
        n_rows = len(df)
        pos_probs = np.empty(n_rows, dtype=float)

        status_arr = df["status_type"].to_numpy()
        status_num_arr = df["status_number"].to_numpy(dtype=int)
        pax_arr = df["passenger_count"].to_numpy(dtype=int)

        cnf_mask = status_arr == "CNF"
        pos_probs[cnf_mask] = self.cnf_probability_

        regret_mask = status_arr == "REGRET"
        pos_probs[regret_mask] = 0.0

        avail_mask = status_arr == "AVAILABLE"
        sufficient_avail = avail_mask & ((status_num_arr == 0) | (status_num_arr >= pax_arr))
        pos_probs[sufficient_avail] = self.cnf_probability_

        partial_avail = avail_mask & ~sufficient_avail

        uncertain_mask = (~cnf_mask & ~regret_mask & ~avail_mask) | partial_avail
        if np.any(uncertain_mask):
            uncertain_df = df.loc[uncertain_mask].copy().reset_index(drop=True)
            if np.any(partial_avail):
                is_partial_sub = (uncertain_df["status_type"] == "AVAILABLE").to_numpy()
                for idx in np.flatnonzero(is_partial_sub):
                    deficit = int(uncertain_df.at[idx, "passenger_count"]) - int(
                        uncertain_df.at[idx, "status_number"]
                    )
                    quota_code = str(uncertain_df.at[idx, "quota"])
                    uncertain_df.at[idx, "status_type"] = canonicalize_status_type(
                        "WL", quota_code
                    )
                    uncertain_df.at[idx, "status_number"] = max(1, deficit)
                    uncertain_df.at[idx, "passenger_count"] = max(1, deficit)

            raw_queue_numbers = uncertain_df["status_number"].to_numpy(dtype=int).copy()
            if not self.queue_position_learned_:
                uncertain_df["status_number"] = 0

            fast_probs = self._predict_uncertain_fast(uncertain_df)
            if fast_probs is not None:
                uncertain_probs = fast_probs
            else:
                enriched_uncertain = _add_interaction_columns(uncertain_df)
                uncertain_probs = self.calibrated_model_.predict_proba(enriched_uncertain)[:, 1]

            if not self.queue_position_learned_ and np.any(raw_queue_numbers > 0):
                uncertain_probs = _apply_legacy_queue_decay(
                    uncertain_probs,
                    uncertain_df["status_type"].to_numpy(),
                    uncertain_df["travel_class"].to_numpy(),
                    raw_queue_numbers,
                    uncertain_df["days_to_departure"].to_numpy(dtype=int),
                    uncertain_df["festival_rush_tier"].to_numpy(dtype=int),
                    uncertain_df["is_vacation_peak"].to_numpy(dtype=int),
                )

            pos_probs[uncertain_mask] = np.clip(uncertain_probs, 0.0, 1.0)

        pos_probs = np.clip(pos_probs, 0.0, 1.0)
        return np.column_stack([1.0 - pos_probs, pos_probs])
