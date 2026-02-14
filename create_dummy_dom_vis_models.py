# create_dummy_dom_vis_models.py
import joblib
import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# create models dir if missing
os.makedirs("models", exist_ok=True)

# 1) DOM: features = 9 numbers (links, forms, inputs, pwd_inputs, scripts, images, external_resources, suspicious_words, inputs_per_form)
# We'll create a small synthetic dataset where pages with forms/inputs/suspicious_words are likely phishing.
rng = np.random.RandomState(42)
N = 1000
dom_X = rng.poisson(1, size=(N,9)).astype(float)
# bump some rows to simulate phishing-like
dom_X[:200, :3] += rng.poisson(5, size=(200,3))
# suspicious words higher for phishing half
dom_X[:300,7] += 3
dom_y = np.zeros(N, dtype=int)
dom_y[:300] = 1  # label first 300 as phishing-like

dom_scaler = StandardScaler().fit(dom_X)
dom_Xs = dom_scaler.transform(dom_X)
dom_clf = LogisticRegression(max_iter=500).fit(dom_Xs, dom_y)

joblib.dump(dom_clf, "models/dom_clf.joblib")
joblib.dump(dom_scaler, "models/dom_scaler.joblib")
print("Saved models/dom_clf.joblib and dom_scaler.joblib")

# 2) VIS: single numeric descriptor from analyze_visual (we expect nonzero)
# We'll create a synthetic dataset where large descriptor indicates phishing
vis_X = rng.normal(loc=10000, scale=5000, size=(N,1))
vis_y = (vis_X.ravel() > 12000).astype(int)
vis_scaler = StandardScaler().fit(vis_X)
vis_Xs = vis_scaler.transform(vis_X)
vis_clf = LogisticRegression().fit(vis_Xs, vis_y)
joblib.dump(vis_clf, "models/vis_clf.joblib")
joblib.dump(vis_scaler, "models/vis_scaler.joblib")
print("Saved models/vis_clf.joblib and vis_scaler.joblib")

# 3) Meta: combine url_score, dom_score, vis_score -> final
# Create synthetic meta training set where final = any two of three > threshold
M = 1000
url_scores = rng.rand(M,1)
dom_scores = rng.rand(M,1)
vis_scores = rng.rand(M,1)
meta_X = np.hstack([url_scores, dom_scores, vis_scores])
meta_y = ((url_scores + dom_scores + vis_scores) > 1.5).astype(int).ravel()
meta_clf = LogisticRegression(max_iter=500).fit(meta_X, meta_y)
joblib.dump(meta_clf, "models/meta_clf.joblib")
print("Saved models/meta_clf.joblib")
