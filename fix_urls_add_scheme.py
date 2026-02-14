# fix_urls_add_scheme.py
import pandas as pd
from urllib.parse import urlparse
import argparse

def ensure_scheme(u):
    if pd.isna(u):
        return u
    u = str(u).strip()
    if u == "":
        return u
    p = urlparse(u)
    if p.scheme == "":
        # if starts with // treat as http
        if u.startswith("//"):
            return "http:" + u
        # otherwise prepend http://
        return "http://" + u
    return u

def main(infile="phishing_site_urls.csv", outfile="phishing_site_urls_with_scheme.csv"):
    df = pd.read_csv(infile)
    # try to find url column:
    url_col = None
    for c in df.columns:
        if c.lower() in ("url","link","website","website_url"):
            url_col = c
            break
    if url_col is None:
        url_col = df.columns[0]
    df[url_col] = df[url_col].apply(ensure_scheme)
    df.to_csv(outfile, index=False)
    print(f"Wrote {len(df)} rows to {outfile}; scheme normalized column: {url_col}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="infile", default="phishing_site_urls.csv")
    p.add_argument("--out", dest="outfile", default="phishing_site_urls_with_scheme.csv")
    args = p.parse_args()
    main(args.infile, args.outfile)
