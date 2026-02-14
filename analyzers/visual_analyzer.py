# analyzers/visual_analyzer.py
from PIL import Image
import imagehash

def analyze_visual(image_path):
    """
    Compute perceptual hash of screenshot and return a numeric descriptor.
    For simplicity this returns the integer hamming distance to an "empty" baseline hash.
    Ideally you'd compare against a database of known legitimate pHashes.
    """
    try:
        img = Image.open(image_path).convert("RGB")
        h = imagehash.phash(img)
        # return numeric hash value as int; most models expect a small numeric feature or distance
        return int(str(h), 16) % 100000  # reduce range for simple models
    except Exception:
        return 0
