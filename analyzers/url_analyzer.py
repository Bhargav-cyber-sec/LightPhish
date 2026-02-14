# analyzers/url_analyzer.py
from fast_features import extract_lexical_features, FEATURE_ORDER

def extract_lexical_features_wrapper(url):
    """
    Wrapper to keep naming consistent with older code.
    """
    return extract_lexical_features(url)

def dict_to_vector(feats_dict):
    """
    Convert feature dict to vector in FEATURE_ORDER used in training.
    """
    return [float(feats_dict.get(f, 0.0)) for f in FEATURE_ORDER]
