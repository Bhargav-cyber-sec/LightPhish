# selenium_test_local.py
from utils.scraper import render_screenshot, fetch_html
from analyzers.dom_analyzer import extract_dom_features
from analyzers.visual_analyzer import analyze_visual
import os

test_url = "https://www.google.com"  # safe test

print("Fetching HTML...")
html = fetch_html(test_url)
print("HTML length:", len(html))

print("Extracting DOM features...")
dom = extract_dom_features(html)
print("DOM features:", dom)

print("Rendering screenshot (selenium)...")
try:
    out = render_screenshot(test_url, out_path="selenium_test.png")
    print("Saved screenshot:", out, "size:", os.path.getsize(out))
    v = analyze_visual(out)
    print("Visual descriptor:", v)
except Exception as e:
    print("Screenshot error:", e)
