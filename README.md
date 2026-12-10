# ✈️ FlightSense: Flight-Delay Early Warning & Compensation-Cost Simulator

**Airlines learn a flight will arrive late only when it is already late, which is when rebooking and compensation cost the most. FlightSense flags at the gate which flights will land more than 15 minutes late and prices what each compensation policy would cost, so operations teams can act before passengers miss connections.**

Built during my **AI internship at Launched Global** (Jun–Aug 2025, remote). This repository holds the analysis notebook, a baseline model and the Streamlit tool.

![FlightSense Streamlit app](https://github.com/user-attachments/assets/ce50dd7e-b9f1-49c6-903d-25b42a481bbd)

---

## Results

| | |
|---|---|
| **Data** | US DOT 2015 flights, joined to airline and airport reference tables; 100,000-flight stratified sample for modelling |
| **Target** | Arrival delay > 15 minutes |
| **Baseline model in this repo** | Logistic regression on departure delay, distance, air time and month: **ROC-AUC 0.947** on a 30% hold-out |
| **Internship model** | Random forest, neural network and XGBoost benchmarked; XGBoost selected at **93.1% accuracy with 34% fewer missed delays** than the logistic baseline (that code is not included in this repository) |
| **Cost simulation (per 1,000 passengers)** | Refund when delay risk > 30%: **$17,700** · Rebook + voucher when risk > 50%: **$21,900** |

## What the analysis covers

1. **Delay patterns:** average arrival delay by airline and month, delay distributions, and correlation between departure delay, distance and air time.
2. **Early-warning model:** once a flight's departure delay is known, predict whether it will arrive more than 15 minutes late, with a probability a non-technical user can read.
3. **Compensation strategy:** turn predicted probabilities into the cost of three policies (no compensation, refund, rebook plus voucher), with interactive sliders for refund amount, voucher value and passenger count.
4. **Streamlit app:** single-flight prediction plus batch prediction with CSV download, for people who will never open a notebook.

## Run it

```bash
git clone https://github.com/Rohit-968/FlightSense_AI-Powered_Flight_Delay_Prediction.git
cd FlightSense_AI-Powered_Flight_Delay_Prediction
pip install -r requirements.txt
# download flights.csv (link below) into this folder
streamlit run app.py
```

`flights.csv` is too large for GitHub: [download it here](https://drive.google.com/file/d/1EECrTKunnaA4yH_piCpWlhqMbvuvcCDC/view?usp=sharing).

| File | What it is |
|---|---|
| `AI Flight Delay Predictor.ipynb` | EDA, model, cost simulation and interactive what-if sliders |
| `app.py` | Streamlit app |
| `flight_delay_model.pkl` | Trained baseline model |
| `airlines.csv`, `airports.csv` | Reference tables |

## Next steps

- Add weather and route-congestion features so the model can warn *before* departure, not only at the gate
- Publish the tree-based model comparison alongside the baseline
- Explain each prediction with SHAP values for the operations team
- Deploy the app to Streamlit Community Cloud

**Stack:** Python · pandas · scikit-learn · Streamlit · matplotlib / seaborn / Plotly
