"""Train, compare, save and run the gesture classifier (supervised learning).

Three models are trained on the same data and compared on held-out recordings:
a small neural network (MLP), an RBF support vector machine and a random forest.
The best one that is also fast enough for real time (<= 3 ms per prediction) is kept.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import FEATURE_DIM, augment, pinch_gap
from .gestures import GESTURES

MIN_PER_CLASS = 10
# A left click is the OK sign, so thumb and index tips touch (typical gap 0.17). A "left_click"
# sample with them further apart than this was recorded before the sign was formed; learning it
# would teach the model that an open hand can click.
MAX_CLICK_PINCH_GAP = 0.6
MAX_LATENCY_MS = 3.0
TEST_FRACTION = 0.25
N_SPLITS = 5


@dataclass
class TrainResult:
    best_name: str
    pipeline: object                 # fitted on all data
    classes: list[str]               # display order (GESTURES order first)
    table: list[dict]                # one row per model: name, accuracy, f1_macro (means), latency_ms
    confusion: np.ndarray            # of the best model, added up over every split's held-out recordings
    report: str
    grouped_split: bool
    n_train: int                     # sizes of one split
    n_test: int
    n_splits: int = 1
    skipped: int = 0                 # left_click samples left out because the fingers did not touch


def _candidates(seed: int) -> dict[str, object]:
    return {
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, random_state=seed)),
        "SVM": make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(SVC(C=5.0, random_state=seed), method="sigmoid",
                                   cv=3, ensemble=False)),
        "RandomForest": make_pipeline(
            StandardScaler(),
            RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)),
    }


def _validate(y: np.ndarray) -> list[str]:
    names = sorted(set(y.tolist()))
    if len(names) < 2:
        raise ValueError("Training needs at least 2 different gestures; record more gestures first.")
    for n in names:
        count = int((y == n).sum())
        if count < MIN_PER_CLASS:
            raise ValueError(
                f"Gesture '{n}' has only {count} samples; record at least {MIN_PER_CLASS}.")
    return names


def _grouped_split(y, groups, rng):
    """Hold out about a quarter of each gesture's recordings; None if not possible."""
    test = np.zeros(len(y), dtype=bool)
    for name in sorted(set(y.tolist())):      # sorted: a set's order changes on every Python start
        gs = np.unique(groups[y == name])
        if len(gs) < 2:
            return None
        rng.shuffle(gs)
        n_test = min(max(1, round(TEST_FRACTION * len(gs))), len(gs) - 1)
        test |= (y == name) & np.isin(groups, gs[:n_test])
    return ~test, test


def _latency_ms(model, x_row: np.ndarray, repeats: int = 40) -> float:
    one = x_row.reshape(1, -1)
    model.predict_proba(one)                       # warm up
    start = time.perf_counter()
    for _ in range(repeats):
        model.predict_proba(one)
    return (time.perf_counter() - start) / repeats * 1000.0


def train_and_compare(X, y, groups=None, seed: int = 42, augment_copies: int = 2) -> TrainResult:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    usable = ~((y == "left_click") & (pinch_gap(X) > MAX_CLICK_PINCH_GAP))
    skipped = int((~usable).sum())
    X, y = X[usable], y[usable]
    if groups is not None:
        groups = np.asarray(groups)[usable]
    try:
        names = _validate(y)
    except ValueError as exc:
        if not skipped:
            raise
        raise ValueError(f"{exc} ({skipped} left_click samples were skipped because the thumb and "
                         "index finger did not touch: make the OK sign while recording.)") from None
    rng = np.random.default_rng(seed)

    # Which recordings are held out changes the score a lot, so compare over several splits.
    splits = []
    if groups is not None:
        for _ in range(N_SPLITS):
            split = _grouped_split(y, groups, rng)
            if split is None:
                break
            splits.append(split)
    grouped = bool(splits)
    if not grouped:
        test = np.zeros(len(y), dtype=bool)
        test[train_test_split(np.arange(len(y)), test_size=TEST_FRACTION, stratify=y, random_state=seed)[1]] = True
        splits = [(~test, test)]

    def with_augmentation(Xa, ya):
        if augment_copies <= 0:
            return Xa, ya
        extra = augment(Xa, augment_copies, rng)
        return np.vstack([Xa, extra]), np.concatenate([ya] + [ya] * augment_copies)

    display = [g for g in GESTURES if g in names] + [n for n in names if n not in GESTURES]
    models = _candidates(seed)
    scores = {name: {"accuracy": [], "f1_macro": []} for name in models}
    preds = {name: [] for name in models}
    truth = []
    for train_mask, test_mask in splits:
        Xfit, yfit = with_augmentation(X[train_mask], y[train_mask])
        truth.append(y[test_mask])
        for name, model in models.items():
            model.fit(Xfit, yfit)
            pred = model.predict(X[test_mask])
            preds[name].append(pred)
            scores[name]["accuracy"].append(accuracy_score(y[test_mask], pred))
            scores[name]["f1_macro"].append(f1_score(y[test_mask], pred, average="macro"))

    table = [{"name": name,
              "accuracy": float(np.mean(scores[name]["accuracy"])),
              "f1_macro": float(np.mean(scores[name]["f1_macro"])),
              "latency_ms": _latency_ms(model, X[0])}
             for name, model in models.items()]

    fast = [r for r in table if r["latency_ms"] <= MAX_LATENCY_MS] or table
    best = max(fast, key=lambda r: (round(r["f1_macro"], 4), r["accuracy"], -r["latency_ms"]))
    yte = np.concatenate(truth)
    best_pred = np.concatenate(preds[best["name"]])

    # Report numbers come from held-out recordings; the saved model then learns from everything.
    Xall, yall = with_augmentation(X, y)
    final = clone(_candidates(seed)[best["name"]]).fit(Xall, yall)

    return TrainResult(
        best_name=best["name"],
        pipeline=final,
        classes=display,
        table=table,
        confusion=confusion_matrix(yte, best_pred, labels=display),
        report=classification_report(yte, best_pred, labels=display, zero_division=0),
        grouped_split=grouped,
        n_train=int(splits[0][0].sum()),
        n_test=int(splits[0][1].sum()),
        skipped=skipped,
        n_splits=len(splits),
    )


def save_model(result: TrainResult, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": result.pipeline,
        "classes": [str(c) for c in result.pipeline.classes_],
        "feature_dim": FEATURE_DIM,
        "best_name": result.best_name,
        "table": result.table,
    }, path)


class GestureClassifier:
    """Loads the saved model and turns 63 features into class probabilities."""

    def __init__(self, pipeline, classes: list[str], best_name: str = ""):
        self.pipeline = pipeline
        self.classes = classes
        self.best_name = best_name

    @classmethod
    def load(cls, path: Path | str) -> "GestureClassifier":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"No trained model at {path}. Record gestures with collect_data.py, "
                "then train with train_model.py (or the Train tab in the Streamlit app).")
        # joblib uses pickle: only ever load a model file that train_model.py made on this
        # computer. Never load a model file you received from someone you do not trust.
        blob = joblib.load(path)
        if blob.get("feature_dim") != FEATURE_DIM:
            raise ValueError("This model was trained with a different feature set; train it again.")
        return cls(blob["pipeline"], blob["classes"], blob.get("best_name", ""))

    def predict_proba(self, feats: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(np.asarray(feats, dtype=np.float64).reshape(1, -1))[0]


class TemporalSmoother:
    """Average the last few frames' probabilities so one odd frame cannot trigger a click."""

    def __init__(self, classes: list[str], window: int = 3, threshold: float = 0.6):
        self.classes = list(classes)
        self.threshold = threshold
        self._recent: deque[np.ndarray] = deque(maxlen=max(1, window))

    def reset(self) -> None:
        self._recent.clear()

    def set_params(self, window: int, threshold: float) -> None:
        self.threshold = threshold
        self._recent = deque(self._recent, maxlen=max(1, window))

    def update(self, proba: np.ndarray | None) -> tuple[str | None, float]:
        """Returns (label, confidence); label is None when no hand is visible."""
        if proba is None:
            self._recent.clear()
            return None, 0.0
        self._recent.append(np.asarray(proba, dtype=np.float64))
        mean = np.mean(self._recent, axis=0)
        idx = int(np.argmax(mean))
        conf = float(mean[idx])
        return (self.classes[idx] if conf >= self.threshold else "neutral"), conf
