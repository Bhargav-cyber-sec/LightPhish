# inspect_model_contribs.py
from fast_features import extract_lexical_features
import joblib, numpy as np

url = "https://www.google.com"
feats = extract_lexical_features(url)
order = joblib.load("models/url_feature_order.joblib")
vec = np.array([feats.get(f, 0) for f in order], dtype=float).reshape(1, -1)

scaler = joblib.load("models/url_scaler.joblib")
clf = joblib.load("models/url_clf.joblib")

X = scaler.transform(vec)
prob = clf.predict_proba(X)[0, 1]
print("Predicted phishing probability:", prob)

try:
    coefs = clf.coef_[0]
    intercept = float(clf.intercept_[0])
    contributions = (coefs * X[0]).tolist()
    print("Intercept:", intercept)
    print("\nFeature contributions (scaled value * coef):")
    for name, scaled_val, contrib in zip(order, X[0], contributions):
        print(f"{name:25s} scaled={scaled_val:8.4f} contrib={contrib:8.4f}")
    print("\nLogit (sum contributions + intercept) =", sum(contributions) + intercept)
except Exception as e:
    print("Could not compute contributions:", e)
