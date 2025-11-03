# Titanic Survival Challenge

An interactive, multi-page Streamlit web app that predicts a passenger’s survival chances aboard the R.M.S. Titanic using a trained Random Forest machine learning model.
The app blends predictive analytics, data visualization, and explainable AI into one engaging experience.

---

## Features

The application is structured into three main pages:

### 1. Survive the Titanic? (The Predictor)

This is the main interactive page where users can input their own details to get a survival prediction.

- **Interactive Passenger Inputs:** A clean, two-column layout for entering details like name, age, gender, ticket class, and more.
- **Custom Boarding Pass:** A dynamically generated, vintage-style boarding pass that displays the user's details and the final prediction outcome: **SURVIVED** or **PERISHED**.
- **"What-If" Scenario Analysis:** An analytical feature that runs hypothetical predictions to show the user what single change (e.g., a different ticket class) would have most improved their survival odds.
- **Collapsible ML Insights Report:** A detailed, expandable section that includes:
  - A **Survival Probability Gauge** (speedometer-style).
  - **"Factors in Your Fate"**: Simple, rule-based explanations for the prediction.
  - **Global Feature Importance Chart** from the underlying model.

### 2. Global Insights (EDA Dashboard)

An exploratory data analysis (EDA) page that provides a deep dive into the entire Titanic dataset.

- **Advanced Feature Engineering:** On-the-fly creation of new features like **Passenger Title** (from names) and **Family Size** for deeper analysis.
- **Interactive Visualizations:** A rich dashboard of charts built with Plotly, including:
  - Survival rates by gender, class, passenger title, and family size.
  - Interactive histograms for age and fare distribution.
  - A world map showing passenger counts by their port of embarkation.
- **Filterable Raw Data:** The full, cleaned dataset is available for inspection in an interactive table.

### 3. Model Deep Dive (Performance Report)

A technical page dedicated to explaining the machine learning model and its performance.

- **Model Evaluation Metrics:** A professional report including:
  - A **Confusion Matrix** to visualize true vs. false predictions.
  - A full **Classification Report** showing precision, recall, and F1-score.
- **ROC Curve & AUC Score:** A standard visualization for classifier performance, showing the trade-off between true positive and false positive rates.
- **Feature Explanations:** A clear description of the features used by the model and why they are important.

---

## Machine Learning Model

The predictive power of this application comes from a **RandomForestClassifier** model, a component of the popular Scikit-learn library.

### How it Works

Think of a Random Forest as a "committee of experts." Instead of relying on a single, complex decision-making process, it builds a large number of individual **decision trees**.

1. **Diverse Training:** Each tree in the "forest" is trained on a slightly different, random subset of the passenger data and a random subset of the features.
2. **Collective Decision:** When a prediction is needed, every tree provides its own vote (e.g., "survived" or "perished").
3. **Final Verdict:** The Random Forest outputs the most common vote. This "wisdom of the crowd" approach makes the model more accurate and robust than a single decision tree would be, reducing the risk of overfitting.

### Why it Was Chosen

A Random Forest was an excellent choice for this project because it is:

- **Powerful:** It consistently achieves high accuracy on a wide range of classification problems.
- **Versatile:** It handles a mix of numerical and categorical data well.
- **Interpretable:** It provides a direct way to measure **feature importance**, which we use throughout the app to explain what factors mattered most to the model.

---

## Why This Project Matters

- Demonstrates how machine learning can be applied to real-world scenarios using an intuitive web interface.  
- Helps users explore how factors like age, class, and gender affected Titanic survival outcomes.  
- Serves as a practical example for learning data analysis, feature engineering, and model interpretability.  
- Provides a complete, interactive experience combining prediction, exploration, and model evaluation.

---

## Tech Stack

- **Language:** Python
- **Web Framework:** Streamlit
- **Data Manipulation:** Pandas
- **Machine Learning:** Scikit-learn
- **Visualizations:** Plotly
- **Model Persistence:** Joblib

---

## Setup and Installation

To run this project locally, please follow these steps:

1. **Clone the Repository**

   ```bash
   git clone https://github.com/glenganapathy/Titanic-Survival-Data-Analysis-and-Prediction.git
   cd titanic-survival-challenge
   ```

2. **Create a Virtual Environment**
   It's recommended to use a virtual environment to keep dependencies isolated.

   ```bash
   # For Windows
   python -m venv venv
   venv\Scripts\activate

   # For macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**
   All required libraries are listed in the `requirements.txt` file.

   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit App**
   The main application file is `0_Survive_the_Titanic.py`.

   ```bash
   streamlit run 0_Survive_the_Titanic.py
   ```

   The application should now be open and running in your web browser!

---

## Project Structure

The project is organized as a standard multi-page Streamlit application:

```
.
├── 0_Survive_the_Titanic.py  # Main prediction page
├── pages/                      # Sub-pages directory
│   ├── 1_Global_Insights.py    # EDA dashboard page
│   └── 2_Model_Deep_Dive.py    # ML model report page
├── model/
│   ├── titanic_model.joblib    # The pre-trained model file
│   └── model_creation.ipynb  # Notebook showing model training steps
├── requirements.txt            # Project dependencies
└── README.md                   # This file
└── .gitignore			# The gitignore file
```

---

## Screenshots

**Main Prediction Page with Boarding Pass:**

![Screenshot](screenshots/screenshot1.png)

**Global Insights Page:**

![Screenshot](screenshots/screenshot2.png)

**Model Deep Dive Page:**

![Screenshot](screenshots/screenshot3.png)

---
