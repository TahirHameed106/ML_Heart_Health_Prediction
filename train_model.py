import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 1. Load the data
# Make sure heart.csv is in the same folder!
df = pd.read_csv('heart.csv')

# 2. Data Preprocessing (Encoding Text to Numbers)
# We map the text values to numbers so the model can understand them.
# This MUST match the mappings in our App later.

# Map ChestPain
cp_mapping = {'typical': 0, 'asymptomatic': 1, 'nonanginal': 2, 'nontypical': 3}
df['ChestPain'] = df['ChestPain'].map(cp_mapping)

# Map Thal
thal_mapping = {'normal': 0, 'fixed': 1, 'reversable': 2}
df['Thal'] = df['Thal'].map(thal_mapping)

# Handle any missing values just in case (filling with 0 or mode)
df['ChestPain'] = df['ChestPain'].fillna(1) 
df['Thal'] = df['Thal'].fillna(0)

# 3. Split Data
X = df.drop('Target', axis=1)
y = df['Target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train Random Forest (The best model from your notebook)
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# 5. Save the Model
with open('heart_disease_model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("SUCCESS: 'heart_disease_model.pkl' has been saved!")