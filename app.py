# app.py
from flask import Flask, request, jsonify
import joblib, numpy as np
from fast_features import extract_lexical_features
from urllib.parse import urlparse

app = Flask("LightPhishAPI")

# load models (URL model only here)
scaler = joblib.load("models/url_scaler.joblib")
clf = joblib.load("models/url_clf.joblib")
feature_order = joblib.load("models/url_feature_order.joblib")

def predict_url_prob(url):
    feats = extract_lexical_features(url)
    x = np.array([feats.get(f,0) for f in feature_order], dtype=float).reshape(1, -1)
    x = scaler.transform(x)
    return float(clf.predict_proba(x)[0,1])

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(force=True)
    url = data.get("url")
    if not url:
        return jsonify({"error":"no url provided"}), 400
    prob = predict_url_prob(url)
    verdict = "phishing" if prob >= 0.5 else "benign"
    return jsonify({"url":url,"url_score":prob,"verdict":verdict})

if __name__ == "__main__":
    app.run(debug=True)
