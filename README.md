#### 🚦 Bangladesh Live Traffic Jam Predictor — Dhaka & Chattogram (ML + Real-Time Weather)

[](https://dhakatrafficml.onrender.com) 

A stateless, database-free **24/7 Live Traffic Congestion Prediction Web App** covering **35 major traffic hubs across Dhaka and Chattogram**, Bangladesh. Built with **FastAPI**, **Scikit-Learn**, **Open-Meteo Weather API**, and an interactive dark-themed **Leaflet.js** map dashboard. 

🔗 **Live Website:** https://dhakatrafficml.onrender.com 

#### ✨ Key Features

* **🏙️ Dual-City Support (Dhaka & Chattogram):** Seamless city switcher with live average jam badges and smooth map transitions (flyToBounds) between **20 Dhaka hubs** and **15 Chattogram hubs**.
* **⚡ Stateless & Database-Free Architecture:** Powered by a pre-trained Random Forest Regressor (MAE ≈ 2.9–3.0) trained on 80,000 synthetic records capturing city-specific dynamics—such as CEPZ factory shifts, Patenga weekend crowds, and waterlogging-prone zones (Agrabad, Bahaddarhat, Chawkbazar).
* **🌦️ City-Specific Live Weather & Time Context:** Fetches real-time weather (rain, temperature) independently for Dhaka and Chattogram via the **Open-Meteo API** and syncs with Asia/Dhaka local time and Bangladeshi weekends (Friday–Saturday).
* **📈 Current Jam % & +1 Hour ML Forecast:** Predicts both current congestion levels and the expected traffic trend for the next hour (↑ increasing, ↓ decreasing, → steady).

#### 🛠️ Tech Stack

* **Backend:** Python, FastAPI, Uvicorn
* **Machine Learning:** Scikit-Learn (Random Forest Regressor), Pandas, NumPy, Joblib
* **External APIs:** Open-Meteo Live Weather API
* **Frontend:** HTML5, Tailwind CSS, JavaScript, Leaflet.js (Dark OSM Tiles)
* **Deployment:** Render Cloud + UptimeRobot (24/7 Uptime)

#### 🚀 How to Run Locally

bash

git clone https://github.com/tahmidmoontaka7-lang/dhakatrafficml.git
cd dhakatrafficml
pip install -r requirements.txt
python train_model.py
uvicorn main:app --host 0.0.0.0 --port 8000

Use code with caution.

Copy code text to clipboard.

#### 👨‍💻 Author

**Tahmid Moontaka** 

* GitHub: [@tahmidmoontaka7-lang](https://github.com/tahmidmoontaka7-lang)
