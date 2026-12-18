# ❤️ Heart Disease Prediction Using Machine Learning

## 📌 Project Overview

Heart Disease Prediction is a Machine Learning-based web application that predicts the possibility of heart disease based on patient health parameters.

The project uses a **K-Nearest Neighbors (KNN)** classification algorithm to analyze input data and generate predictions. The application is developed using Python and Streamlit, providing a simple and interactive user interface.

## 🎯 Objectives

- Predict the possibility of heart disease using Machine Learning.
- Analyze patient health-related parameters.
- Provide an easy-to-use web interface.
- Demonstrate the practical application of Machine Learning in healthcare.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Machine Learning Algorithm:** K-Nearest Neighbors (KNN)
- **Framework:** Streamlit
- **Libraries:** Scikit-learn, Pandas, NumPy, Joblib
- **Development Environment:** VS Code

## 📂 Project Structure

```text
HeartDisease-Deployment/
│
├── app.py
├── train_model.py
├── heart.csv
├── KNN_heart_model.pkl
├── heart_scaler.pkl
├── Heart_columns.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/shaheenmi786/Heart-Disease-Prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd Heart-Disease-Prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🧠 Machine Learning Model

This project uses the K-Nearest Neighbors (KNN) algorithm for classification.

The model is trained using heart disease-related patient data. A scaler is used for feature preprocessing, and the trained model is saved using Joblib for deployment.

## 🚀 Features

- Interactive web application.
- Patient health parameter inputs.
- Machine Learning-based prediction.
- Data preprocessing and scaling.
- Real-time prediction interface.

## ⚠️ Disclaimer

This project is developed for educational purposes only. Predictions are not a substitute for professional medical diagnosis or advice.

## 👨‍💻 Author

**Shaheen Irani**

GitHub: https://github.com/shaheenmi786

---

⭐ If you find this project useful, consider giving the repository a star!
