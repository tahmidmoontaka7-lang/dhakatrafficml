#### 🚦 Dhaka Live Traffic Jam Predictor (ML + Real-Time Weather)

[](https://dhakatrafficml.onrender.com) 

A stateless, database-free **24/7 Live Traffic Congestion Prediction Web App** for 20 major areas across Dhaka, Bangladesh. Built with **FastAPI**, **Scikit-Learn**, **Open-Meteo Weather API**, and a dark-themed interactive **Leaflet.js** map dashboard. 

🔗 **Live Website:** https://dhakatrafficml.onrender.com 

#### ✨ Key Features

* **⚡ Stateless & Database-Free Architecture:** Powered by a pre-trained Random Forest Regressor (R² = 0.98, MAE = 2.90) for instant real-time inference without needing any external database.
* **🌦️ Live Weather & Time Context:** Automatically fetches current live weather (rain, temperature) for Dhaka via the **Open-Meteo API** and syncs with Asia/Dhaka local time, rush hours, and Bangladeshi weekends (Friday–Saturday).
* **📈 Current Jam % & +1 Hour ML Forecast:** Predicts both the real-time congestion level and the expected traffic trend for the next hour (↑ increasing, ↓ decreasing, → steady) across all 20 areas.
* **🗺️ Dark Interactive Dhaka Traffic Map:** Color-coded markers across 20 major Dhaka hubs (Gulshan, Banani, Mirpur-10, Uttara, Farmgate, Dhanmondi, Motijheel, Jatrabari, etc.) with auto-refresh every 60 seconds.

#### 🛠️ Tech Stack

* **Backend:** Python, FastAPI, Uvicorn
* **Machine Learning:** Scikit-Learn (Random Forest Regressor), Pandas, NumPy, Joblib
* **External APIs:** Open-Meteo Live Weather API
* **Frontend:** HTML5, Tailwind CSS, JavaScript, Leaflet.js (Dark OSM Tiles)
* **Deployment:** Render Cloud

#### 📂 Project Structure

Show Code

Hide Code

Download diagram SVG

ASCII

dhakatrafficml/
├── train_model.py          # Generates traffic dataset & trains the Random Forest model
├── traffic_model.joblib    # Pre-trained ML model bundle
├── main.py                 # FastAPI server & live prediction endpoints
├── index.html              # Interactive live traffic dashboard & dark map UI
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation

Use code with caution.

Copy code text to clipboard.

#### 🚀 How to Run Locally

1. **Clone the repository:** 

bash

git clone https://github.com/tahmidmoontaka7-lang/dhakatrafficml.git
cd dhakatrafficml

Use code with caution.

Copy code text to clipboard.
2. **Install dependencies:** 

bash

pip install -r requirements.txt

Use code with caution.

Copy code text to clipboard.
3. **Start the live FastAPI server:** 

bash

uvicorn main:app --host 0.0.0.0 --port 8000

Use code with caution.

Copy code text to clipboard.
4. **Open in browser:**
Visit http://localhost:8000

#### 👨‍💻 Author

**Tahmid Moontaka** 

* GitHub: [@tahmidmoontaka7-lang](https://github.com/tahmidmoontaka7-lang)
