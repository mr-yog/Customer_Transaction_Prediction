# Customer Transaction Prediction

## Project Overview

This project aims to predict whether a customer will make a transaction based on historical transaction data and other customer features. Machine learning models, including Logistic Regression, ANN (MLP Classifier), and XGBoost, were trained and evaluated for this purpose. The best-performing model (ANN MLP Classifier) is saved and ready for inference.

---

## Dataset

* The dataset contains **202 columns**:

  * `ID\\\_code` – Unique identifier for each customer
  * `target` – Label indicating whether a customer made a transaction (0 = No, 1 = Yes)
  * `var\\\_0` to `var\\\_199` – Feature variables describing customer behavior and transaction history

* Dataset is stored in `data/dataset.csv`.

---

## Models

* **Logistic Regression** – Baseline model
* **ANN (MLP Classifier)** – Best performing model with training accuracy 100% and testing accuracy 96.38%
* **XGBoost Classifier** – High performance with training accuracy 100% and testing accuracy 95.75%
* The trained model is saved as `models/trained\\\_model.pkl`.

---

## Installation

1. Clone the repository:

```bash
git clone https://github.com/your-username/Customer\\\_Transaction\\\_Prediction.git
cd Customer\\\_Transaction\\\_Prediction

Create a virtual environment (optional but recommended):

python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\\Scripts\\activate     # Windows


Install dependencies:

pip install -r requirements.txt

How to Use

Open the Jupyter notebook:

jupyter notebook notebooks/Customer\_Transaction\_Prediction.ipynb


Run the notebook cells to:

Explore the dataset

Train and evaluate models

Load the saved MLP/XGBoost model (trained\_model.pkl) for predictions

For prediction on new data, load the model in Python:

import pickle
import pandas as pd

# Load model
with open('models/trained\_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Load new data
new\_data = pd.read\_csv('data/new\_customers.csv')

# Predict
predictions = model.predict(new\_data)

Results

ANN MLP Classifier: Training Accuracy = 100%, Testing Accuracy = 96.38%, F1-score = 96%

XGBoost Classifier: Training Accuracy = 100%, Testing Accuracy = 95.75%, F1-score = 95.86%

Logistic Regression performed lower with F1-score ~86% even after bagging.

The ANN MLP Classifier was selected as the final model for predictions due to its superior performance.

Notes

Hyperparameter tuning was attempted but removed due to large dataset size and long training time.

Preprocessing steps (e.g., scaling, handling missing values) should be replicated if using the model on new data.


