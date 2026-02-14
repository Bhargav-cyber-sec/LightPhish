# debug_full_pipeline.py
import sys, os, json
from utils.scraper import fetch_html, render_and_get_page
from analyzers.dom_analyzer import extract_dom_features
from analyzers.visual_analyzer import analyze_visual
from fast_features import extract_lexical_features, FEATURE_ORDER
import joblib, numpy as np
from urllib.parse import urlparse

def normalize(u):
    return u.replace("[.]", ".").replace("(.)", ".").strip()

def load_models_quiet(models_dir="models"):
    m = {}
    for k,f in (("url","url_clf.joblib"),("dom","dom_clf.joblib"),("vis","vis_clf.joblib"),("meta","meta_clf.joblib")):
        path = os.path.join(models_dir, f)
        if os.path.exists(path):
            try:
                m[k] = joblib.load(path)
            except Exception as e:
                m[k] = None
        else:
            m[k] = None
    # scaler & order
    m["scaler"] = joblib.load(os.path.join(models_dir,"url_scaler.joblib")) if os.path.exists(os.path.join(models_dir,"url_scaler.joblib")) else None
    m["order"] = joblib.load(os.path.join(models_dir,"url_feature_order.joblib")) if os.path.exists(os.path.join(models_dir,"url_feature_order.joblib")) else None
    return m

def prob_for_label(clf, X, pos_label=1):
    probs = clf.predict_proba(X)[0]
    classes = list(clf.classes_)
    if pos_label in classes:
        idx = classes.index(pos_label)
    else:
        idx = 1 if len(classes)>1 else 0
    return float(probs[idx])

def make_url_vector(url, order):
    feats = extract_lexical_features(url)
    vec = np.array([feats.get(f,0) for f in order], dtype=float).reshape(1,-1)
    return feats, vec

def main(url):
    url = normalize(url)
    print("=== DEBUG: Full pipeline for URL ===")
    print("URL (normalized):", url)
    models = load_models_quiet()

    # 1) try requests
    html = fetch_html(url)
    print("fetch_html length:", len(html))

    # 2) if html empty, try selenium page + screenshot
    screenshot_path = None
    selenium_err = None
    if not html:
        sshot, page_src, err = render_and_get_page(url, out_path="debug_shot.png")
        selenium_err = err
        print("render_and_get_page -> screenshot:", sshot, "page_src_len:", len(page_src), "error:", err)
        if page_src:
            html = page_src
        if sshot:
            screenshot_path = sshot

    # 3) Save debug HTML sample
    try:
        with open("debug_page.html","w", encoding="utf-8") as f:
            f.write(html[:20000])
        print("Wrote debug_page.html (first 20k chars)")
    except Exception as e:
        print("Failed to write debug_page.html:", e)

    # 4) DOM features
    dom_feats = extract_dom_features(html)
    print("DOM features:", json.dumps(dom_feats, indent=2))

    # 5) Screenshot check
    if screenshot_path and os.path.exists(screenshot_path):
        print("Screenshot exists:", screenshot_path, "size:", os.path.getsize(screenshot_path))
    else:
        print("No screenshot saved (screenshot_path==None)")

    # 6) Visual descriptor if exist
    if screenshot_path and os.path.exists(screenshot_path):
        try:
            v = analyze_visual(screenshot_path)
            print("analyze_visual descriptor:", v)
        except Exception as e:
            print("analyze_visual exception:", e)

    # 7) URL features and URL-model score (if models present)
    if models["order"] is None:
        print("ERROR: url_feature_order.joblib not found in models/")
    else:
        feats, vec = make_url_vector(url, models["order"])
        print("URL lexical features (first 17):")
        for k in models["order"]:
            print(f"  {k:20s}: {feats.get(k)}")
        if models["scaler"] is None or models["url"] is None:
            print("URL model/scaler not found; skip URL score.")
        else:
            try:
                Xs = models["scaler"].transform(vec)
                prob = prob_for_label(models["url"], Xs, 1)
                print("URL model predict_proba (phishing prob):", prob)
            except Exception as e:
                print("URL model predict error:", e)

    # 8) DOM model score if available
    try:
        if models["dom"] is None:
            print("DOM model not present (dom_clf.joblib)")
        else:
            dv = np.array([list(dom_feats.values())], dtype=float)
            dom_prob = prob_for_label(models["dom"], dv, 1)
            print("DOM model phishing prob:", dom_prob)
    except Exception as e:
        print("DOM model error:", e)

    # 9) VIS model score if available and descriptor exists
    try:
        if models["vis"] is None:
            print("VIS model not present (vis_clf.joblib)")
        else:
            if screenshot_path and os.path.exists(screenshot_path):
                v = analyze_visual(screenshot_path)
                vp = prob_for_label(models["vis"], np.array([[v]]), 1)
                print("VIS model phishing prob:", vp)
            else:
                print("No screenshot for visual model; skip visual scoring.")
    except Exception as e:
        print("VIS model error:", e)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python debug_full_pipeline.py <url>")
        sys.exit(1)
    main(sys.argv[1])
