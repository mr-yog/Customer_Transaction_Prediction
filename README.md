# Customer Transaction Prediction

## Project Overview

This project aims to predict whether a customer will make a transaction based on historical transaction data and other customer features. Machine learning models, including Logistic Regression, ANN (MLP Classifier), and XGBoost, were trained and evaluated for this purpose. The best-performing model (ANN MLP Classifier) is saved and ready for inference.


## Dataset

* The dataset contains **202 columns**:

  * `ID_code` – Unique identifier for each customer
  * `target` – Label indicating whether a customer made a transaction (0 = No, 1 = Yes)
  * `var_0` to `var_199` – Feature variables describing customer behavior and transaction history

* **Note:** The full dataset is large (>100 MB) and is not included in this repository. You can download it from the external link below and place it in the `data/` folder:  

[Download Dataset](https://www.google.com/url?sa=D&q=https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1003-CustTransPred.zip&ust=1758265680000000&usg=AOvVaw2mHQLRXeOipMbwcGyQmKY7&hl=en-GB&source=gmail)  

* After downloading, rename the file to `dataset.csv` and place it in `data/`.


## Models

* **Logistic Regression** – Baseline model
* **ANN (MLP Classifier)** – Best performing model with training accuracy 100% and testing accuracy 96.38%
* **XGBoost Classifier** – High performance with training accuracy 100% and testing accuracy 95.75%
* The trained model is saved as `models/trained_model.pkl`.


## Installation

1. Clone the repository:

```bash
git clone https://github.com/mr-yog/Customer_Transaction_Prediction.git
cd Customer_Transaction_Prediction
Create a virtual environment (optional but recommended):
```
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

```


jupyter notebook notebooks/Customer_Transaction_Prediction.ipynb
Run the notebook cells to:

Explore the dataset

Train and evaluate models

Load the saved MLP/XGBoost model (trained_model.pkl) for predictions

For prediction on new data, load the model in Python:
```bash
python
import pickle
import pandas as pd
```
# Load model
with open('models/trained_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Load new data
new_data = pd.read_csv('data/new_customers.csv')

# Predict
predictions = model.predict(new_data)
Results
ANN MLP Classifier: Training Accuracy = 100%, Testing Accuracy = 96.38%, F1-score = 96%

XGBoost Classifier: Training Accuracy = 100%, Testing Accuracy = 95.75%, F1-score = 95.86%

Logistic Regression performed lower with F1-score ~86% even after bagging.

The ANN MLP Classifier was selected as the final model for predictions due to its superior performance.

# Notes
Hyperparameter tuning was attempted but removed due to large dataset size and long training time.

Preprocessing steps (e.g., scaling, handling missing values) should be replicated if using the model on new data.

Ensure the dataset is downloaded from the external link and placed in the data/ folder before running the notebook.

