# test_load_models.py
import pickle, joblib, os
from pprint import pprint

def try_load(path):
    print(f"\n== Loading: {path} ==")
    if not os.path.exists(path):
        print("  -> NOT FOUND")
        return None
    size = os.path.getsize(path)
    print("  size (bytes):", size)
    if size == 0:
        print("  -> file is empty")
        return None

    # try pickle then joblib
    try:
        with open(path, "rb") as f:
            m = pickle.load(f)
        print("  -> loaded with pickle; type:", type(m))
        return m
    except Exception as e_pickle:
        print("  pickle load failed:", repr(e_pickle))
        try:
            m = joblib.load(path)
            print("  -> loaded with joblib; type:", type(m))
            return m
        except Exception as e_joblib:
            print("  joblib load failed:", repr(e_joblib))
            return None

# change filenames if different
rf = try_load("RandomForest.pkl")
lr = try_load("LogisticR.pkl")

def inspect_model(m):
    if m is None:
        return
    # sklearn-ish attributes
    attrs = {}
    for a in ("coef_", "classes_", "n_features_in_", "feature_names_in_"):
        if hasattr(m, a):
            attrs[a] = getattr(m, a)
    pprint(attrs)

inspect_model(rf)
inspect_model(lr)

# If both loaded and are classifiers, try a dummy predict (safe)
import numpy as np
for name, m in (("RandomForest", rf), ("LogisticR", lr)):
    if m is None: 
        continue
    if hasattr(m, "predict"):
        try:
            # create a dummy zero-vector of appropriate length if model exposes n_features_in_
            n = getattr(m, "n_features_in_", None)
            if n is None:
                print(f"{name}: model has no n_features_in_, skipping dummy predict.")
                continue
            X = np.zeros((1, n))
            print(f"{name}: running dummy predict with shape", X.shape)
            print("  predict ->", m.predict(X))
            if hasattr(m, "predict_proba"):
                print("  predict_proba ->", m.predict_proba(X))
        except Exception as e:
            print(f"{name}: dummy predict failed:", repr(e))
