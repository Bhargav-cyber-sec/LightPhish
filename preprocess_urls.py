# preprocess_urls.py
import pandas as pd
import argparse

def main(infile, outfile, sample=None):
    df = pd.read_csv(infile)
    # auto-detect columns
    url_col = None
    label_col = None
    for c in df.columns:
        if c.lower() in ('url','link','website','website_url'):
            url_col = c
        if c.lower() in ('label','class','target','prediction'):
            label_col = c
    if url_col is None:
        url_col = df.columns[0]
    if label_col is None:
        label_col = df.columns[1] if len(df.columns) > 1 else df.columns[-1]

    df = df[[url_col, label_col]].rename(columns={url_col:'url', label_col:'label'})
    df['label'] = df['label'].astype(str).str.strip().str.lower().map({
        'good':'0','bad':'1','benign':'0','phish':'1','phishing':'1','malicious':'1','0':'0','1':'1'
    })
    df = df[df['label'].isin(['0','1'])]
    df['label'] = df['label'].astype(int)
    df = df[df['url'].notnull()]
    df = df.drop_duplicates(subset=['url']).reset_index(drop=True)
    if sample:
        df = df.sample(n=sample, random_state=42).reset_index(drop=True)
    df.to_csv(outfile, index=False)
    print(f"Wrote {len(df)} rows to {outfile}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="infile", required=True)
    p.add_argument("--out", dest="outfile", default="dataset_urls_clean.csv")
    p.add_argument("--sample", type=int, default=None)
    args = p.parse_args()
    main(args.infile, args.outfile, args.sample)
