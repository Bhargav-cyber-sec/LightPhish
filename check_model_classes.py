# check_model_classes.py
import joblib, numpy as np
from fast_features import extract_lexical_features

clf = joblib.load("models/url_clf.joblib")
print("clf.classes_:", clf.classes_)

# show a sample URL and raw predict_proba array
url = "https://www.google.com"
feats = extract_lexical_features(url)
order = joblib.load("models/url_feature_order.joblib")
vec = np.array([feats.get(f, 0) for f in order], dtype=float).reshape(1, -1)
scaler = joblib.load("models/url_scaler.joblib")
X = scaler.transform(vec)
probas = clf.predict_proba(X)[0]
print("predict_proba raw:", probas)
# If clf.classes_ contains label 1, print index of label 1
if 1 in clf.classes_:
    idx = list(clf.classes_).index(1)
    print("index-of-class-1:", idx, " -> prob_for_1:", probas[idx])
else:
    print("classifier has no class '1' in classes_ (strange). classes_:", clf.classes_)
