# check_features_google.py
from fast_features import extract_lexical_features
import joblib, json
url = "https://www.google.com"
feats = extract_lexical_features(url)
order = joblib.load("models/url_feature_order.joblib")
vec = [feats.get(f, 0) for f in order]
print("FEATURE_ORDER (len={}):".format(len(order)))
print(order)
print("\nFEATURE VALUES:")
for k, v in zip(order, vec):
    print(f"{k:25s}: {v}")
print("\nRAW DICT:")
print(json.dumps(feats, indent=2))
