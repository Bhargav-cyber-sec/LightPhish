# fast_features.py
import math
from urllib.parse import urlparse

# Define suspicious tokens (tune as necessary)
SUSPICIOUS = ["secure","login","verify","account","update","signin","auth","confirm","bank","reset","session","paypal","amazon","account-security"]

def extract_lexical_features(url: str):
    """
    Returns a dict of 17 lexical features used by the URL model.
    """
    try:
        parsed = urlparse(url if url else "")
    except Exception:
        parsed = urlparse("")

    hostname = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""
    full = url or ""

    def c(ch, s=full): return s.count(ch) if s else 0

    feats = {}
    feats['length_url'] = len(full)
    feats['qty_dot_url'] = c('.')
    feats['qty_hyphen_url'] = c('-')
    feats['qty_underscore_url'] = c('_')
    feats['qty_slash_url'] = c('/')
    feats['qty_questionmark_url'] = c('?')
    feats['qty_equal_url'] = c('=')
    feats['qty_and_url'] = c('&')
    feats['qty_percent_url'] = c('%')
    feats['qty_at_url'] = c('@')
    feats['hostname_len'] = len(hostname)
    feats['path_len'] = len(path)
    feats['query_len'] = len(query)
    feats['dots_hostname'] = hostname.count('.') if hostname else 0
    feats['hyphens_hostname'] = hostname.count('-') if hostname else 0
    feats['suspicious_token_count'] = sum(1 for t in SUSPICIOUS if t in (full or "").lower())
    # entropy on hostname only
    if hostname:
        probs = [hostname.count(ch)/len(hostname) for ch in set(hostname)]
        feats['entropy'] = -sum(p * math.log(p + 1e-9, 2) for p in probs)
    else:
        feats['entropy'] = 0.0

    return feats

# Feature order used in training & inference (must be consistent)
FEATURE_ORDER = [
    'length_url','qty_dot_url','qty_hyphen_url','qty_underscore_url','qty_slash_url',
    'qty_questionmark_url','qty_equal_url','qty_and_url','qty_percent_url','qty_at_url',
    'hostname_len','path_len','query_len','dots_hostname','hyphens_hostname',
    'suspicious_token_count','entropy'
]
