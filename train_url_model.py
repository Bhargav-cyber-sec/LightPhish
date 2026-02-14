# train_url_model.py
import pandas as pd
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import os
from fast_features import FEATURE_ORDER

def main(infile, outdir="models", model_type="logreg"):
    df = pd.read_csv(infile)
    assert 'label' in df.columns, "CSV must have a 'label' column"
    X = df[FEATURE_ORDER].fillna(0).values
    y = df['label'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X_train_s, y_train)

    y_pred = clf.predict(X_test_s)
    y_prob = clf.predict_proba(X_test_s)[:,1]
    print(classification_report(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, y_prob))

    os.makedirs(outdir, exist_ok=True)
    joblib.dump(scaler, f"{outdir}/url_scaler.joblib")
    joblib.dump(clf, f"{outdir}/url_clf.joblib")
    joblib.dump(FEATURE_ORDER, f"{outdir}/url_feature_order.joblib")
    print("Saved models to", outdir)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="infile", required=True)
    p.add_argument("--out", dest="outdir", default="models")
    args = p.parse_args()
    main(args.infile, args.outdir)
