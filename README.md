# Forecasting Maritime Supply Chain Disruptions from News

Our CSE 4/587 Data Intensive Computing project (UB, Fall 2026), by Raghav Jethaliya and Antonio Pascarella.

The question: can geopolitical news warn us before shipping through a chokepoint like the Red Sea gets disrupted? We combine two datasets:

- **IMF PortWatch**: daily ship transits through major chokepoints.
- **GDELT 2.0**: millions of news events from around the world.

From the transit data we build a risk index (R1, from 0 to 10) that says how disrupted a route is, then try to predict it seven days ahead using the news.

## What's in here

Each phase has its own folder with a README and report.

- **Phase 1**: cleaning the data, building the risk index, first exploratory analysis.
- **Phase 2**: forecasting models (Ridge, SVR, Random Forest, XGBoost).
- **Phase 3**: the same pipeline rebuilt on Spark and Databricks, with Bronze/Silver/Gold Delta tables and Spark MLlib models.
- **Phase 4**: a Streamlit app, the Chokepoint Risk Monitor, that shows today's risk, the 7-day forecast, and news alerts.

## Try the app

```bash
cd "Phase 4"
pip install -r requirements.txt
python train_models.py
streamlit run app.py
```

Then open http://localhost:8501.
