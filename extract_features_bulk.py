# extract_features_bulk.py
import pandas as pd
from fast_features import extract_lexical_features, FEATURE_ORDER
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import argparse

def worker(url):
    try:
        return extract_lexical_features(url)
    except Exception:
        return {k:0 for k in FEATURE_ORDER}

def main(infile, outfile, processes=None):
    df = pd.read_csv(infile)
    if 'url' not in df.columns:
        raise RuntimeError("Input CSV must have a 'url' column")
    urls = df['url'].astype(str).tolist()
    procs = processes or max(1, cpu_count()-1)
    with Pool(procs) as p:
        results = list(tqdm(p.imap(worker, urls), total=len(urls)))
    feat_df = pd.DataFrame(results)
    out = pd.concat([df.reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1)
    out.to_csv(outfile, index=False)
    print("Wrote", outfile)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="infile", required=True)
    p.add_argument("--out", dest="outfile", default="dataset_with_features.csv")
    p.add_argument("--procs", type=int, default=None)
    args = p.parse_args()
    main(args.infile, args.outfile, args.procs)
