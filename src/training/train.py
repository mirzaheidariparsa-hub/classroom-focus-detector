"""Train the engagement classifier on DAiSEE features.

Pipeline:
    1. Load DAiSEE train + val splits.
    2. Extract per-clip feature descriptors (cached).
    3. Train a class-balanced gradient-boosting model.
    4. Tune per-class decision multipliers on validation to lift engaged recall.
    5. Evaluate on the test split and persist the model bundle.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.config import Config
from modules.features.extractor import FEATURE_NAMES
from training.extract_features import build_dataset
from training.prepare_daisee import load_split

logger = logging.getLogger(__name__)

# Default multipliers favor engaged / distracted over the majority neutral class.
DEFAULT_DECISION_MULTIPLIERS = {
    "distracted": 1.35,
    "engaged": 1.45,
    "neutral": 1.0,
}


def _predict_with_multipliers(
    proba: np.ndarray,
    classes: List[str],
    multipliers: Dict[str, float],
) -> np.ndarray:
    scaled = proba.copy()
    for i, cls in enumerate(classes):
        scaled[:, i] *= float(multipliers.get(str(cls), 1.0))
    idx = np.argmax(scaled, axis=1)
    return np.asarray([classes[i] for i in idx])


def _engaged_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(y_true, y_pred, labels=["engaged"], average="macro", zero_division=0))


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def tune_decision_multipliers(
    clf,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Dict[str, float]:
    """Grid-search light multipliers to improve engaged F1 without collapsing macro-F1."""
    if X_val.size == 0:
        return dict(DEFAULT_DECISION_MULTIPLIERS)

    classes = [str(c) for c in clf.classes_]
    proba = clf.predict_proba(X_val)
    best = dict(DEFAULT_DECISION_MULTIPLIERS)
    best_score = -1.0

    engaged_grid = [1.0, 1.2, 1.35, 1.5, 1.7, 1.9]
    distracted_grid = [1.0, 1.2, 1.35, 1.5, 1.7]
    baseline = _predict_with_multipliers(proba, classes, {"distracted": 1.0, "engaged": 1.0, "neutral": 1.0})
    baseline_macro = _macro_f1(y_val, baseline)

    for eng_m in engaged_grid:
        for dis_m in distracted_grid:
            mult = {"engaged": eng_m, "distracted": dis_m, "neutral": 1.0}
            preds = _predict_with_multipliers(proba, classes, mult)
            eng_f1 = _engaged_f1(y_val, preds)
            macro = _macro_f1(y_val, preds)
            # Score: prioritize engaged F1, keep macro close to baseline.
            score = eng_f1 + 0.35 * macro - 0.25 * max(0.0, baseline_macro - macro)
            if score > best_score:
                best_score = score
                best = mult

    logger.info(
        "Tuned decision multipliers: %s (val engaged-F1=%.3f macro-F1=%.3f)",
        best,
        _engaged_f1(y_val, _predict_with_multipliers(proba, classes, best)),
        _macro_f1(y_val, _predict_with_multipliers(proba, classes, best)),
    )
    return best


def train_daisee(
    daisee_root: Path,
    out: Path = Config.ENGAGEMENT_MODEL_PATH,
    max_clips: int = 0,
    max_frames: int = 30,
    target_fps: float = 1.0,
):
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.utils.class_weight import compute_sample_weight

    daisee_root = Path(daisee_root)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    train_clips = load_split(daisee_root, "train", max_clips=max_clips)
    val_clips = load_split(daisee_root, "val", max_clips=max_clips)
    test_clips = load_split(daisee_root, "test", max_clips=max_clips)

    logger.info(
        "Extracting features: train=%d val=%d test=%d (max_frames=%d, fps=%.1f)",
        len(train_clips), len(val_clips), len(test_clips), max_frames, target_fps,
    )

    kw = {"target_fps": target_fps, "max_frames": max_frames}
    X_train, y_train, _ = build_dataset(train_clips, **kw)
    X_val, y_val, _ = build_dataset(val_clips, **kw)
    X_test, y_test, _ = build_dataset(test_clips, **kw)

    if X_train.size == 0:
        raise RuntimeError("No training features extracted. Check DAiSEE layout / detector.")

    # Keep a clean val set for threshold tuning when available.
    X_fit, y_fit = X_train, y_train
    if X_val.size == 0 and X_train.size:
        # Fallback: carve a small validation slice from train.
        rng = np.random.RandomState(42)
        idx = rng.permutation(len(y_train))
        cut = max(1, int(0.15 * len(idx)))
        val_idx, fit_idx = idx[:cut], idx[cut:]
        X_val, y_val = X_train[val_idx], y_train[val_idx]
        X_fit, y_fit = X_train[fit_idx], y_train[fit_idx]

    sample_weight = compute_sample_weight(class_weight="balanced", y=y_fit)

    # Extra boost for engaged / distracted — the classes the previous model missed.
    boost = {"engaged": 1.35, "distracted": 1.5, "neutral": 1.0}
    sample_weight = np.asarray([
        float(w) * float(boost.get(str(lbl), 1.0)) for w, lbl in zip(sample_weight, y_fit)
    ], dtype=np.float64)

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("gb", HistGradientBoostingClassifier(
            max_depth=5,
            learning_rate=0.08,
            max_iter=350,
            l2_regularization=0.1,
            random_state=42,
        )),
    ])

    logger.info(
        "Training balanced HistGB on %d samples (dim=%d); class counts=%s",
        X_fit.shape[0], X_fit.shape[1],
        {c: int(np.sum(y_fit == c)) for c in sorted(set(y_fit))},
    )
    clf.fit(X_fit, y_fit, gb__sample_weight=sample_weight)

    multipliers = tune_decision_multipliers(clf, X_val, y_val) if X_val.size else dict(DEFAULT_DECISION_MULTIPLIERS)
    classes = [str(c) for c in clf.classes_]

    def _eval(name: str, X: np.ndarray, y: np.ndarray):
        if not X.size:
            return
        proba = clf.predict_proba(X)
        preds = _predict_with_multipliers(proba, classes, multipliers)
        logger.info("%s classification report:\n%s", name, classification_report(y, preds, zero_division=0))
        logger.info("%s confusion matrix:\n%s", name, confusion_matrix(y, preds, labels=classes))

    _eval("Val", X_val, y_val)
    _eval("Test", X_test, y_test)

    # Also log raw argmax for comparison.
    if X_test.size:
        raw = clf.predict(X_test)
        logger.info(
            "Test RAW argmax (no multipliers) engaged-F1=%.3f macro-F1=%.3f",
            _engaged_f1(y_test, raw),
            _macro_f1(y_test, raw),
        )
        tuned = _predict_with_multipliers(clf.predict_proba(X_test), classes, multipliers)
        logger.info(
            "Test TUNED multipliers engaged-F1=%.3f macro-F1=%.3f",
            _engaged_f1(y_test, tuned),
            _macro_f1(y_test, tuned),
        )

    bundle = {
        "model": clf,
        "feature_names": FEATURE_NAMES,
        "classes": classes,
        "aggregation": "mean+std over clip frames",
        "label_map": {"0,1": "distracted", "2": "neutral", "3": "engaged"},
        "decision_multipliers": multipliers,
        "version": "balanced_v2",
    }
    joblib.dump(bundle, out)
    logger.info("Model saved to %s", out)
    return out
