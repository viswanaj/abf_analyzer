from __future__ import annotations

from typing import Dict

import joblib
import pandas as pd


def score_features(model_path: str, features: Dict[str, float]) -> Dict[str, float]:
    """
    Return class probabilities for a single feature dict.
    """
    clf = joblib.load(model_path)
    X = pd.DataFrame([features])
    probs = clf.predict_proba(X)[0]
    return {label: float(p) for label, p in zip(clf.classes_, probs)}
