# 🚦 Dhaka Live Traffic Jam Predictor (ML + Real-Time Weather)

A stateless, database-free **24/7 Live Traffic Congestion Prediction Web App** for 20 major areas across Dhaka, Bangladesh. Built with **FastAPI**, **Scikit-Learn**, **Open-Meteo Weather API**, and an interactive **Leaflet.js** map dashboard.

---

## ✨ Key Features

- **⚡ Stateless & Database-Free Architecture:** Uses a pre-trained Random Forest Regressor (`R² = 0.98`, `MAE = 2.90`) for instant real-time inference without needing any external database.
- **🌦️ Live Weather & Time Context:** Automatically fetches current live weather (rain, temperature) for Dhaka via the **Open-Meteo API** and syncs with `Asia/Dhaka` local time, rush hours, and Bangladeshi weekends (Friday–Saturday).
- **🗺️ Interactive Dhaka Traffic Map:** Color-coded markers across 20 major Dhaka hubs (Gulshan, Banani, Mirpur-10, Uttara, Farmgate, Dhanmondi, Motijheel, Jatrabari, etc.) with auto-refresh every 60 seconds.
- **📊 Congestion Analytics:** Displays city-wide average jam percentage, most congested hotspot, and area-by-area rankings.

---

## 🛠️ Tech Stack

- **Backend:** Python, FastAPI, Uvicorn
- **Machine Learning:** Scikit-Learn (Random Forest Regressor), Pandas, NumPy, Joblib
- **External APIs:** Open-Meteo Live Weather API
- **Frontend:** HTML5, Tailwind CSS, JavaScript, Leaflet.js

---

## 📂 Project Structure

```text
dhakatrafficml/
├── train_model.py          # Generates traffic dataset & trains the Random Forest model
├── traffic_model.joblib    # Pre-trained ML model bundle
├── main.py                 # FastAPI server & live prediction endpoints
├── index.html              # Interactive live traffic dashboard & map UI
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd dhakatrafficml
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Train the ML model (optional, pre-trained model is already included):**
   ```bash
   python train_model.py
   ```

4. **Start the live FastAPI server:**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```

5. **Open in browser:**
   Visit `http://localhost:8000`

---

## 🔮 Roadmap (v2.0 Upcoming)

- [ ] Integrate **TomTom Real-Time Traffic Flow API** for live road speed metrics alongside +1-hour ML congestion forecasting.
- [ ] Deploy 24/7 live cloud instance on Render / Hugging Face Spaces.

---
## 👨‍💻 Author

**Tahmid Moontaka**  
- GitHub: [@tahmidmoontaka7-lang](https://github.com)
