LightPhish — lightweight phishing detector

Files:
- streamlit_app.py : Streamlit dashboard / UI
- app.py            : Simple Flask API endpoint /analyze (calls same logic)
- fast_features.py  : fast URL lexical feature extractor (17 features)
- preprocess_urls.py: normalize Good/Bad -> 0/1 and dedupe
- extract_features_bulk.py: parallel feature extraction
- train_url_model.py: trains URL model and saves scaler/model/order in models/
- utils/scraper.py  : fetch_html + render_screenshot (selenium fallback)
- analyzers/*       : url/dom/visual analysis helper modules

Quick setup (Windows PowerShell):
1. python -m venv venv
2. .\venv\Scripts\activate
3. pip install -r requirements.txt
4. (optional) python -m playwright install chromium
5. Copy your dataset phishing_site_urls.csv into this folder.
6. python preprocess_urls.py --in phishing_site_urls.csv --out dataset_urls_clean.csv
7. python extract_features_bulk.py --in dataset_urls_clean.csv --out dataset_with_features.csv --procs 6
8. python train_url_model.py --in dataset_with_features.csv --out models
9. streamlit run streamlit_app.py

Note: Selenium may download a chromedriver automatically via webdriver-manager. Ensure Chrome is installed.

// Easy understanding->
# LightPhish

LightPhish is a lightweight phishing detection system using:

• URL lexical analysis  
• DOM feature analysis  
• Visual perceptual hashing  
• Stacked meta-classifier  

Built using Python, Streamlit, Selenium, and Scikit-Learn.

## Run

pip install -r requirements.txt

streamlit run streamlit_app.py
