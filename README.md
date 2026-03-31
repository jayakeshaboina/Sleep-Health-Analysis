# Sleep Health Analysis & Prediction System

Welcome to the Sleep Health Analysis project! This repository contains an end-to-end Machine Learning pipeline and full-stack web application designed to predict the risk of sleep disorders based on a user's demographics, daily habits, and sleep metrics.

Not only does this system predict if a user is at risk (e.g., *Healthy*, *Mild*, *Moderate*, *Severe*), but it also uses **SHAP (SHapley Additive exPlanations)** to explain *why* the user received that prediction.

---

## 🌟 Key Features

1. **Exploratory Data Analysis & Modeling**: A detailed Jupyter Notebook (`Sleep_Health_Analysis.ipynb`) exploring medical correlations, visualization, and training XGBoost & Random Forest Models.
2. **FastAPI Backend Pipeline**: A high-performance Python REST API that loads the trained machine learning pipeline and interprets predictions locally on-the-fly.
3. **React Dynamic Frontend**: A beautifully styled, modern web interface with "glassmorphism" using pure CSS, designed to collect over 28 user lifestyle datapoints intuitively via a 4-step wizard.

---

## 🛠️ Typical Project Architecture

```plaintext
root/
├── Data/                           # Synthetic sleep health datasets
├── Sleep_Health_Analysis.ipynb     # Original Exploratory Jupyter Notebook
│
├── backend/                        # 🧠 Python Backend (Model Serving)
│   ├── models/                     # Auto-generated dumped models (.joblib files)
│   ├── export_model.py             # Script to load the dataset and train/save the XGBoost model
│   ├── main.py                     # The FastAPI server & SHAP explainer endpoint
│   └── requirements.txt            # Python dependencies
│
└── frontend/                       # 🌐 React Frontend (User Interface)
    ├── src/
    │   ├── App.jsx                 # The core multi-step wizard application
    │   └── index.css               # The custom vanilla CSS design system
    ├── package.json
    └── vite.config.js
```

---

## 🚀 Getting Started

Follow these instructions to get the full-stack system running on your local machine.

### Prerequisites
- **Python 3.9+**
- **Node.js 18+** & NPM

### Step 1: Set up the Machine Learning Environment

First, we need to install the backend dependencies and train the models. By running the export script, the system will save the `StandardScaler`, `LabelEncoders`, and `XGBoost` model into local files so the API can boot instantly.

```bash
# Navigate to the project root
cd "Sleep Health Analysis"

# Install backend dependencies
pip install -r backend/requirements.txt

# Run the model export script
python backend/export_model.py
```
*You should see an "Export complete" message indicating the `models/` folder has been populated.*

### Step 2: Boot the FastAPI Backend

Leave the first terminal tab open, and start the FastAPI server:

```bash
# Ensure you are still in the backend directory
cd backend

# Start the uvicorn reloading server
uvicorn main:app --reload
```
*The backend is now live at `http://localhost:8000`. You can view the interactive API docs at `http://localhost:8000/docs`.*

### Step 3: Boot the React Web App

Open a **new terminal tab** to launch the interactive user interface:

```bash
# Navigate to the frontend directory
cd "frontend"

# Install required node modules
npm install

# Start the Vite development server
npm run dev
```

*The frontend is now live at `http://localhost:5173`.*

---

## 📊 How it works under the hood

1. **User Input:** The user fills out 28 metrics across 4 logical categories (Demographics, Metrics, Habits, Health) on the React frontend.
2. **Prediction**: The React client packages these values into a JSON payload and `POST`s it to our `http://localhost:8000/predict` API.
3. **Encoding & Scaling**: The FastAPI server takes the data, safely encodes string classifications (e.g., `'Engineer' -> 3`), and applies the fitted standard scaling.
4. **SHAP Interpretation**: Our XGBoost model determines the predicted risk class. Immediately after, we slice the `shap_values` array to identify which 3 specific features pulled the prediction closest toward the diagnosed class. 
5. **Results Rendering**: The frontend breaks down the user's result using custom styled badges and displays human-readable "Why" reasoning based directly on the SHAP outputs.

---

### Tech Stack
- **Data Science**: Pandas, Numpy, Scikit-Learn
- **Machine Learning**: XGBoost, SHAP 
- **Backend API**: Python, FastAPI, Uvicorn, Pydantic
- **Frontend App**: React, Vite JS, Vanilla CSS

This workflow ensures accurate, fast, and completely un-blackboxed predictions for users looking to understand their sleep health. Enjoy!
