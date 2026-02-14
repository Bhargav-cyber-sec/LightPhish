# utils/scraper.py
import requests, time, os, traceback
from urllib.parse import urlparse
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

def _ensure_scheme(url: str) -> str:
    if not url:
        return url
    url = str(url).strip()
    if url.startswith("//"):
        return "http:" + url
    p = urlparse(url)
    if p.scheme == "":
        return "http://" + url
    return url

def fetch_html(url: str, timeout=10, max_retries=2) -> str:
    url = _ensure_scheme(url)
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9"
    }
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
            if 200 <= r.status_code < 400:
                return r.text
            else:
                # non-success HTTP
                print(f"[fetch_html] non-2xx status {r.status_code} for {url}")
                return ""
        except Exception as e:
            print(f"[fetch_html] attempt {attempt} failed for {url}: {e}")
            if attempt < max_retries:
                time.sleep(1.0)
            else:
                print("[fetch_html] giving up.")
                return ""

def _init_selenium():
    """Init a Chrome webdriver via webdriver-manager; raise informative error on failure."""
    try:
        options = Options()
        try:
            options.add_argument("--headless=new")
        except Exception:
            options.add_argument("--headless")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--disable-gpu")
        options.add_argument("--window-size=1280,800")
        options.add_argument("--ignore-certificate-errors")
        service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=options)
        return driver
    except Exception as e:
        tb = traceback.format_exc()
        raise RuntimeError(f"Selenium init failed: {e}\n{tb}")

def render_screenshot(url: str, out_path="screenshot.png", timeout_s=20, wait_after=1.0):
    """Simple screenshot only. Returns out_path or raises RuntimeError."""
    url = _ensure_scheme(url)
    driver = None
    try:
        driver = _init_selenium()
        driver.set_page_load_timeout(timeout_s)
        driver.get(url)
        time.sleep(wait_after)
        driver.save_screenshot(out_path)
        driver.quit()
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            return out_path
        raise RuntimeError("Screenshot not created or zero-size")
    except Exception as e:
        if driver:
            try:
                driver.quit()
            except Exception:
                pass
        tb = traceback.format_exc()
        raise RuntimeError(f"Selenium render failed: {e}\n{tb}")

def render_and_get_page(url: str, out_path="screenshot.png", timeout_s=20, wait_after=1.0):
    """
    Attempt to navigate page with Selenium and return (screenshot_path_or_None, page_source_or_empty, error_or_None)
    This tries to give the most information possible.
    """
    url = _ensure_scheme(url)
    driver = None
    try:
        driver = _init_selenium()
    except Exception as e:
        return None, "", f"selenium_init_error: {e}"

    page_source = ""
    shot_path = None
    try:
        driver.set_page_load_timeout(timeout_s)
        driver.get(url)
        time.sleep(wait_after)
        # capture page source & screenshot
        page_source = driver.page_source or ""
        driver.save_screenshot(out_path)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            shot_path = out_path
        driver.quit()
        return shot_path, page_source, None
    except Exception as e:
        try:
            page_source = driver.page_source or ""
        except Exception:
            page_source = ""
        try:
            driver.quit()
        except Exception:
            pass
        tb = traceback.format_exc()
        return None, page_source, f"selenium_render_error: {e}\n{tb}"
