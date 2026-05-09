# Healthcare-Cost-Estimator
ML-powered app to estimate yearly healthcare costs and discover the lifestyle factors behind your medical expenses.
- A Streamlit web app that uses Linear Regression to estimate yearly healthcare costs based on age, sex, BMI, number of dependents, and smoking status. Features include a risk category score, cost breakdown chart, what-if lifestyle simulator, and personalised tips to reduce medical expenses. Built with Scikit-learn, Plotly, and Streamlit.
- Live Demo (https://healthcare-cost-estimator-ghaff24.streamlit.app/)

## Tech Stack
- **Model:** Linear Regression (Scikit-learn)
- **Notebook:** Google Colab
- **App:** Streamlit + Plotly
- **Dataset:** [Medical Cost Personal Dataset – Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance)

## Features
- 💰 Yearly cost prediction
- ⚠️ Risk category scoring (Low → Very High)
- 🔬 Lifestyle insights (smoking, BMI, age)
- 📊 Cost breakdown dashboard
- 🔄 Profile comparison
- 🧪 What-if simulator
- 🛡️ Personalised cost-reduction tips

## How to Run
1. Run `model script.ipynb` in Google Colab and download the 3 `.pkl` files
2. Place them in the same folder as `app.py`
3. Install dependencies and launch:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Input Features
| Feature | Description |
|---|---|
| Age | 18 – 64 |
| Sex | male / female |
| BMI | Body Mass Index |
| Children | Number of dependents |
| Smoker | yes / no |
