# train_model.py

import pandas as pd
from catboost import CatBoostClassifier
import os

# Step 1: Load your dataset
# Replace this with your actual CSV file path
data_path = 'Machine Learning Projects/02. Heart Attack Classification/data/heart.csv'  # Make sure this file exists in the same folder
df = pd.read_csv(data_path)

# Step 2: Split features and target
X = df.drop('output', axis=1)  # 'target' is the column to predict
y = df['output']

# Step 3: Initialize and train the model
model = CatBoostClassifier(verbose=0, random_state=42)
model.fit(X, y)

# Step 4: Save the model
# e:\HeartAttack_predictor\Machine Learning Projects\02. Heart Attack Classification\train_model.py

# ... (training code) ...

# Step 4: Save the model
model_path = r"C:/Users/Lenovo/HeartAttack_predictor/Machine Learning Projects/02. Heart Attack Classification/model.cbm"
model.save_model(model_path)

print(f"✅ Model trained and saved to {model_path}")

