# FuelGuard – fuel theft identification (VED, semi-synthetic theft)

| File | Purpose |
|---|---|
| `Fuel_Theft_Detection_VED.ipynb` | Full pipeline (Chapter 3): data → features → theft simulation → models → evaluation → export. Saved **with outputs**. |
| `app.py` | Streamlit prototype dashboard (Section 3.9). Reads only `artifacts/`. |
| `artifacts/` | `replay.csv.gz` (held-out vehicles), `xgb_cause_classifier.json`, `meta.json`, figures, `support_models.joblib` |

## Run the dashboard
```bash
pip install -r requirements.txt
streamlit run app.py
```
Streamlit Community Cloud: push this folder to GitHub, set main file to `app.py`. The 3 GB dataset is **not** needed.
If `artifacts/` is missing the app shows clearly-labelled synthetic demo data.

## Re-run the notebook
```bash
pip install -r requirements-notebook.txt
jupyter lab Fuel_Theft_Detection_VED.ipynb
```
The first run downloads VED (~176 MB, extracts ~3 GB) into `data/VED/`; expect ~10 min on one CPU, later runs resume from `work/`.
Set `CFG['max_weeks']=8` for a quick dry run. After re-running, copy the new `artifacts/` next to `app.py`.

## Known deviations from Chapter 3 text
* Fuel Rate is empty for all ICE vehicles -> fuel derived from MAF + fuel trims; MAF/trims excluded as predictors (target leakage).
* Autoencoder is a scikit-learn MLP bottleneck (no LSTM); SMOTE not implemented (class weights used).
* Tank level is observed at trip boundaries, so detection latency is measured to the first trip after the event.
* Results are on simulated theft: method feasibility, not field accuracy.
