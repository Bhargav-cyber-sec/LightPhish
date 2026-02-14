# debug_dom_visual_fast.py
import os, sys, json, traceback
from utils.scraper import fetch_html, render_screenshot
from analyzers.dom_analyzer import extract_dom_features
from analyzers.visual_analyzer import analyze_visual

def normalize_defanged(u):
    return u.replace("[.]", ".").replace("(.)", ".").strip()

def main(url):
    url = normalize_defanged(url)
    print("URL (normalized):", url)

    # FETCH HTML
    try:
        html = fetch_html(url)
        print("fetch_html -> length:", len(html))
    except Exception as e:
        print("fetch_html EXCEPTION:", e)
        print(traceback.format_exc())
        html = ""

    # SAVE snippet for inspection
    try:
        with open("debug_page.html", "w", encoding="utf-8") as f:
            f.write(html[:20000])
        print("Wrote debug_page.html (first 20k chars)")
    except Exception as e:
        print("Failed to write debug_page.html:", e)

    # DOM extraction
    try:
        dom_feats = extract_dom_features(html)
        print("DOM features:", json.dumps(dom_feats, indent=2))
    except Exception as e:
        print("DOM extractor EXCEPTION:", e)
        print(traceback.format_exc())

    # SCREENSHOT via Selenium
    shot_path = "debug_shot.png"
    try:
        p = render_screenshot(url, out_path=shot_path)
        size = os.path.getsize(shot_path) if os.path.exists(shot_path) else 0
        print("render_screenshot -> saved:", p, "size_bytes:", size)
    except Exception as e:
        print("render_screenshot EXCEPTION:", e)
        print(traceback.format_exc())

    # VISUAL analyze
    try:
        if os.path.exists(shot_path) and os.path.getsize(shot_path) > 0:
            v = analyze_visual(shot_path)
            print("analyze_visual -> descriptor:", v)
        else:
            print("No screenshot file to analyze (skipping visual).")
    except Exception as e:
        print("analyze_visual EXCEPTION:", e)
        print(traceback.format_exc())

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python debug_dom_visual_fast.py <url>")
        sys.exit(1)
    main(sys.argv[1])
