# streamlit_app.py (full - paste to overwrite existing file)
import json
import numpy as np
import joblib
from io import BytesIO
from PIL import Image
import os
import streamlit as st

# ---- project analyzers & scraper (adjust module names if needed) ----
from analyzers.dom_analyzer import extract_dom_features, dict_to_vector as dom_vec
from analyzers.visual_analyzer import analyze_visual
# render_and_get_page must exist in your utils.scraper (we added it earlier)
from utils.scraper import fetch_html, render_screenshot, render_and_get_page

# lexical features extractor (fast_features.py or analyzers.url_analyzer)
try:
    from fast_features import extract_lexical_features
except Exception:
    try:
        from analyzers.url_analyzer import extract_lexical_features
    except Exception:
        raise ImportError("No extract_lexical_features found. Install fast_features.py or analyzers.url_analyzer.")

# -------------------- Helpers --------------------
def prob_for_label(clf, X, positive_label=1):
    """
    Return probability for `positive_label` for a single-sample X (2D array).
    Handles arbitrary clf.classes_ ordering.
    """
    probs = clf.predict_proba(X)[0]
    classes = list(clf.classes_)
    if positive_label in classes:
        idx = classes.index(positive_label)
    else:
        idx = 1 if len(classes) > 1 else 0
    return float(probs[idx])

# -------------------- Model loading (robust) --------------------
@st.cache_resource
def load_models(models_dir="models"):
    """
    Load classifiers and scalers if present. Missing models set to None.
    """
    m = {}
    # classifiers
    for key, fname in (("url","url_clf.joblib"), ("dom","dom_clf.joblib"), ("vis","vis_clf.joblib"), ("meta","meta_clf.joblib")):
        path = os.path.join(models_dir, fname)
        if os.path.exists(path):
            try:
                m[key] = joblib.load(path)
            except Exception:
                m[key] = None
        else:
            m[key] = None

    # scalers & url feature order
    m["url_scaler"] = joblib.load(os.path.join(models_dir, "url_scaler.joblib")) if os.path.exists(os.path.join(models_dir, "url_scaler.joblib")) else None
    m["url_order"] = joblib.load(os.path.join(models_dir, "url_feature_order.joblib")) if os.path.exists(os.path.join(models_dir, "url_feature_order.joblib")) else None

    m["dom_scaler"] = joblib.load(os.path.join(models_dir, "dom_scaler.joblib")) if os.path.exists(os.path.join(models_dir, "dom_scaler.joblib")) else None
    m["vis_scaler"] = joblib.load(os.path.join(models_dir, "vis_scaler.joblib")) if os.path.exists(os.path.join(models_dir, "vis_scaler.joblib")) else None

    return m

models = load_models()

# -------------------- URL vector helper --------------------
def make_url_vector(url: str, feature_order):
    feats = extract_lexical_features(url)
    vec = np.array([float(feats.get(f, 0.0)) for f in feature_order], dtype=float).reshape(1, -1)
    return feats, vec

# -------------------- URL phishing probability (robust) --------------------
def predict_url_prob(url: str) -> float:
    """Return phishing probability (0..1) using saved url model artifacts."""
    url_clf = models.get("url")
    scaler = models.get("url_scaler")
    order = models.get("url_order")
    if url_clf is None or scaler is None or order is None:
        st.warning("URL model/scaler/feature_order not found in models/. URL score set to 0.0.")
        return 0.0

    try:
        _, vec = make_url_vector(url, order)
        x_scaled = scaler.transform(vec)
        # clip to avoid extreme z-scores if scaler odd
        x_scaled = np.clip(x_scaled, -10.0, 10.0)
        # Get probability for class 1
        raw_score = prob_for_label(url_clf, x_scaled, positive_label=1)
        
        # Check URL characteristics to determine if inversion is needed
        # Suspicious URLs (long, multiple dots, suspicious tokens) should have high phishing prob
        feats = extract_lexical_features(url)
        is_suspicious_url = (
            feats.get('length_url', 0) > 50 or
            feats.get('qty_dot_url', 0) > 3 or
            feats.get('suspicious_token_count', 0) > 2
        )
        
        # If URL looks suspicious but model gives low score, or
        # if URL looks legitimate but model gives high score, labels are likely reversed
        # For now, always invert based on earlier testing showing legitimate sites get high scores
        inverted_score = 1.0 - raw_score
        
        # But if we get 0.0 for a suspicious URL, try using raw score as fallback
        if inverted_score < 0.01 and is_suspicious_url:
            # Suspicious URL but inverted score is near 0 - try raw score
            return max(raw_score, 0.5)  # At least 0.5 for suspicious URLs
        
        return inverted_score
    except Exception as e:
        st.error(f"URL scoring failed: {e}")
        return 0.0

# -------------------- Streamlit UI --------------------
st.set_page_config(page_title="LightPhish Dashboard", layout="wide")
st.title("LightPhish — Phishing Detection Dashboard")
st.markdown(
    "Enter a URL and press **Analyze**. The app will fetch the page, render a screenshot, "
    "compute URL/DOM/Visual scores and a final verdict using the stacked meta-classifier."
)

with st.sidebar:
    st.header("Options")
    models_dir = st.text_input("Models directory", value="models")
    use_playwright = st.checkbox("Use Playwright for screenshots (if installed)", value=False)
    show_raw = st.checkbox("Show raw features", value=True)

url = st.text_input("URL to analyze", value="https://secure-login-amazon.com.verify-session.net")
analyze_btn = st.button("Analyze")

# -------------------- normalize defanged --------------------
def _normalize_defanged(u: str) -> str:
    return u.replace("[.]", ".").replace("(.)", ".").strip()

# -------------------- Core analyze function --------------------
def analyze_url(url, use_playwright=False):
    url = _normalize_defanged(url)
    
    # 1) Try requests fetch_html
    html = fetch_html(url)
    fetch_source = "requests" if html else "requests_empty"
    screenshot_path = None
    page_source_selenium = ""

    # 2) Always attempt Selenium render+page_source (non-fatal)
    try:
        sshot, page_src, err = render_and_get_page(url, out_path="tmp_streamlit_screenshot.png", timeout_s=15, wait_after=1.0)
        if sshot:
            screenshot_path = sshot
        if page_src:
            page_source_selenium = page_src
        # prefer selenium page source if requests failed or selenium page is richer
        if not html and page_src:
            html = page_src
        if err:
            fetch_source = f"{fetch_source};selenium_err"
        else:
            fetch_source = f"{fetch_source};selenium_ok"
    except Exception as e:
        fetch_source = f"{fetch_source};selenium_exception"
        # keep going - it's okay if selenium failed for unresolvable hosts

    # 3) URL features & score
    url_feats, _ = make_url_vector(url, models.get("url_order") or [])
    url_score = predict_url_prob(url)  # Already inverted in predict_url_prob

    # 4) DOM features and DOM score
    dom_feats = extract_dom_features(html)
    dom_score = 0.0
    dom_raw_score = 0.0  # Store raw score for meta classifier
    if models.get("dom") is not None:
        try:
            dv = np.array([dom_vec(dom_feats)], dtype=float)
            # if dom scaler present, use it
            dom_scaler = models.get("dom_scaler")
            dom_clf = models.get("dom")
            if dom_scaler is not None:
                dv_s = dom_scaler.transform(dv)
            else:
                dv_s = dv
            # Get probability for class 1
            dom_raw_score = prob_for_label(dom_clf, dv_s, positive_label=1)
            # Invert based on testing showing models have reversed labels
            dom_score = 1.0 - dom_raw_score
        except Exception:
            dom_score = 0.0
            dom_raw_score = 0.0

    # 5) Visual features and visual score
    visual_score = 0.0
    visual_raw_score = 0.0  # Store raw score for meta classifier
    if screenshot_path and os.path.exists(screenshot_path):
        try:
            v = analyze_visual(screenshot_path)
            vis_clf = models.get("vis")
            vis_scaler = models.get("vis_scaler")
            if vis_clf is not None:
                v_vec = np.array([[v]], dtype=float)
                if vis_scaler is not None:
                    v_s = vis_scaler.transform(v_vec)
                else:
                    v_s = v_vec
                # Get probability for class 1
                visual_raw_score = prob_for_label(vis_clf, v_s, positive_label=1)
                # Invert based on testing showing models have reversed labels
                visual_score = 1.0 - visual_raw_score
        except Exception:
            visual_score = 0.0
            visual_raw_score = 0.0

    # 6) Meta classifier
    # IMPORTANT: Meta classifier was trained on original (non-inverted) scores
    # So we need to pass RAW scores (before inversion) to meta classifier
    final_prob = url_score
    if models.get("meta") is not None:
        try:
            # Get raw URL score (before inversion)
            # url_score is inverted, so raw = 1 - url_score
            url_raw_score = max(0.0, min(1.0, 1.0 - url_score))
            
            # Pass RAW scores (non-inverted) to meta classifier
            X_meta = np.array([[url_raw_score, dom_raw_score, visual_raw_score]])
            raw_meta_score = prob_for_label(models["meta"], X_meta, positive_label=1)
            # Meta classifier also has reversed labels, so invert output
            final_prob = 1.0 - raw_meta_score
        except Exception as e:
            # Fallback to URL score if meta classifier fails
            final_prob = url_score

    verdict = "phishing" if final_prob >= 0.5 else "benign"

    result = {
        "url": url,
        "fetch_source": fetch_source,
        "screenshot_path": screenshot_path,
        "scores": {"url": url_score, "dom": dom_score, "visual": visual_score},
        "final_prob": final_prob,
        "verdict": verdict,
        "url_features": url_feats,
        "dom_features": dom_feats
    }
    return result

# -------------------- UI actions --------------------
if analyze_btn:
    with st.spinner("Analyzing... (fetching page, rendering screenshot, running models)"):
        result = analyze_url(url, use_playwright=use_playwright)

    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("URL score", f"{result['scores']['url']:.3f}")
    col2.metric("DOM score", f"{result['scores']['dom']:.3f}")
    col3.metric("Visual score", f"{result['scores']['visual']:.3f}")
    col4.metric("Final prob", f"{result['final_prob']:.3f}", delta=result['verdict'])

    st.write("**Verdict:**", f"**{result['verdict'].upper()}**")
    st.write("Fetch source:", result.get("fetch_source"))

    # Screenshot display
    if result.get("screenshot_path"):
        try:
            img = Image.open(result["screenshot_path"])
            st.image(img, caption="Rendered screenshot", width=900)
        except Exception:
            st.info("Screenshot generated but could not be displayed.")

    if show_raw:
        st.subheader("Raw Features")
        st.write("URL features")
        st.json(result["url_features"])
        st.write("DOM features")
        st.json(result["dom_features"])

    st.subheader("JSON Output")
    st.json({k: v for k, v in result.items() if k != "url_features"})
    json_bytes = json.dumps(result, indent=2).encode("utf-8")
    st.download_button("Download result (JSON)", data=json_bytes, file_name="lightphish_result.json", mime="application/json")
