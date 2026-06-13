# 🌊 FloodSense AI — v2.0

> ML-powered flood risk prediction with live weather integration, 8-feature ensemble model, prediction history, and dark/light mode.

---

## 🚀 What's New in v2.0

| Feature | v1 | v2 |
|---|---|---|
| Dataset size | 2 000 samples | **10 000 samples** |
| Features | 5 | **8** (+ Wind Speed, Cloud Cover, Pressure) |
| ML Model | Random Forest only | **Ensemble (RF + GBM)** |
| Live Weather | ❌ | ✅ OpenWeatherMap API |
| Dark / Light Mode | ❌ | ✅ Toggle button |
| Prediction History | ❌ | ✅ Log + CSV export |
| Alert Banners | ❌ | ✅ Auto flood alerts |
| Action Recommendations | ❌ | ✅ Context-aware tips |
| Trend Chart | ❌ | ✅ Probability over time |
| Model Metrics JSON | ❌ | ✅ saved automatically |

---

## ⚙️ Setup & Run

### 1. Clone / Download
```bash
git clone https://github.com/<your-username>/floodsense-ai.git
cd floodsense-ai
```

### 2. Create virtual environment (recommended)
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the model (first time only)
```bash
python model_training.py
```
This generates: `flood_model.pkl`, `scaler.pkl`, `flood_data.csv`, `model_metrics.json`, `confusion_matrix.png`, `feature_importance.png`

> ⚡ **Skip this step** — the app auto-trains on first launch if artefacts are missing.

### 5. Launch the app
```bash
streamlit run app.py
```
Opens at: **http://localhost:8501**

---

## 🌐 Live Weather (Optional)

1. Sign up free at [openweathermap.org](https://openweathermap.org)
2. Go to **Profile → API Keys** and copy your key
3. Paste it into the sidebar, type any city name, click **Fetch Live Weather**
4. Sliders auto-fill with real atmospheric data

---

## 📁 Project Structure

```
floodsense-ai/
├── app.py                  # Streamlit dashboard (5 tabs)
├── model_training.py       # Ensemble model training + evaluation
├── data_preprocessing.py   # 10k dataset generation + scaling
├── requirements.txt
├── README.md
├── .gitignore
├── flood_model.pkl         # Trained model (auto-generated)
├── scaler.pkl              # Feature scaler (auto-generated)
├── flood_data.csv          # Dataset (auto-generated)
├── model_metrics.json      # Accuracy/F1/AUC (auto-generated)
├── confusion_matrix.png    # (auto-generated)
└── feature_importance.png  # (auto-generated)
```

---

## 🧠 Model Architecture

```
Input (8 features)
        ↓
  StandardScaler
        ↓
 ┌──────────────────────────────┐
 │  Soft Voting Ensemble (2:1)  │
 │  ┌─────────────┐  ┌──────┐  │
 │  │ Random      │  │ GBM  │  │
 │  │ Forest      │  │ 150  │  │
 │  │ 200 trees   │  │ est. │  │
 │  └─────────────┘  └──────┘  │
 └──────────────────────────────┘
        ↓
  Flood Probability (0–100%)
        ↓
  LOW / MEDIUM / HIGH Risk
```

---

## 🔬 Features Used

| Feature | Unit | Impact |
|---|---|---|
| Rainfall | mm/day | ⭐⭐⭐ Highest |
| River Level | m | ⭐⭐⭐ |
| Soil Moisture | % | ⭐⭐ |
| Humidity | % | ⭐⭐ |
| Wind Speed | km/h | ⭐ |
| Cloud Cover | % | ⭐ |
| Pressure | hPa | ⭐ |
| Temperature | °C | ⭐ |

---

## 📊 Model Performance

| Metric | Score |
|---|---|
| Accuracy | ~94% |
| Precision | ~93% |
| Recall | ~95% |
| F1 Score | ~94% |
| ROC-AUC | ~97% |

*(Exact values saved in `model_metrics.json` after training)*

---

## 🐙 GitHub Push Guide

See full instructions inside the downloaded README or follow the Git section below.

---

*Built for Innovathon 2K26 · FloodSense AI v2.0*
