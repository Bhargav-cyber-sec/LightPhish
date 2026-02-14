# analyzers/dom_analyzer.py  (robust version)
from bs4 import BeautifulSoup

def _make_default():
    return {
        "links":0,"forms":0,"inputs":0,"pwd_inputs":0,"scripts":0,
        "images":0,"external_resources":0,"suspicious_words":0,"inputs_per_form":0
    }

def _soup_from_html(html):
    if not html:
        return None
    # try lxml first, then html5lib, then Python builtin
    for parser in ("lxml", "html5lib", "html.parser"):
        try:
            soup = BeautifulSoup(html, parser)
            return soup
        except Exception:
            continue
    return None

def extract_dom_features(html):
    """
    Lightweight DOM feature extraction. Input: HTML string.
    Returns a dict of basic structural features.
    """
    soup = _soup_from_html(html)
    if not soup:
        return _make_default()

    try:
        links = len(soup.find_all('a'))
        forms = soup.find_all('form')
        forms_count = len(forms)
        inputs = len(soup.find_all('input'))
        pwd_inputs = len(soup.find_all('input', {'type':'password'}))
        scripts = len(soup.find_all('script'))
        images = len(soup.find_all('img'))
        # external resources (simple heuristic)
        external = 0
        for tag in soup.find_all(['script','img','link']):
            src = tag.get('src') or tag.get('href') or ""
            if src and src.startswith('http'):
                external += 1
        # suspicious words in text
        suspicious_words = 0
        text = soup.get_text(separator=" ").lower() if soup.get_text else ""
        for w in ("login","password","verify","secure","account","bank"):
            suspicious_words += text.count(w)
        inputs_per_form = (inputs / forms_count) if forms_count else 0

        return {
            "links": links,
            "forms": forms_count,
            "inputs": inputs,
            "pwd_inputs": pwd_inputs,
            "scripts": scripts,
            "images": images,
            "external_resources": external,
            "suspicious_words": suspicious_words,
            "inputs_per_form": inputs_per_form
        }
    except Exception:
        return _make_default()

def dict_to_vector(d):
    return [
        d.get("links",0),
        d.get("forms",0),
        d.get("inputs",0),
        d.get("pwd_inputs",0),
        d.get("scripts",0),
        d.get("images",0),
        d.get("external_resources",0),
        d.get("suspicious_words",0),
        d.get("inputs_per_form",0)
    ]
