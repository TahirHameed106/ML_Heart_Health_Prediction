import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
import pickle
import numpy as np

# --- CONFIGURATION ---
MODEL_FILE = 'heart_disease_model.pkl'
METRICS_FILE = 'model_metrics.pkl'

def load_and_preprocess_data():
    """Loads heart.csv, handles mixed-type data (strings), and cleans missing values."""
    try:
        df = pd.read_csv('heart.csv')
    except FileNotFoundError:
        print("CRITICAL ERROR: heart.csv not found.")
        return None, None

    # 1. Convert Text to Numbers (One-Hot Encoding)
    # This step resolves the previous "ValueError: could not convert string to float"
    for col in df.columns:
        # Check if column contains non-numeric strings
        if not pd.to_numeric(df[col], errors='coerce').notna().all():
            print(f"Warning: Found string values in column '{col}'. One-hot encoding applied.")
            df = pd.get_dummies(df, columns=[col], drop_first=True)
            
    # Clean up the column names after encoding
    df.columns = df.columns.astype(str)
    
    # 2. Handle Missing Data (CRITICAL FIX)
    # This resolves the "TypeError: cannot unpack non-iterable NoneType object"
    df = df.dropna()
    
    if df.empty:
        print("CRITICAL ERROR: DataFrame is empty after cleaning. Check heart.csv for excessive missing values.")
        return None, None

    # 3. Separate features and target
    if 'Target' not in df.columns:
        print("CRITICAL ERROR: 'Target' column not found after preprocessing.")
        return None, None
        
    X = df.drop('Target', axis=1)
    y = df['Target']
    
    # 4. Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """Trains multiple models and returns the best one with all metrics."""
    
    # 1. Random Forest Classifier 
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    
    # 2. Logistic Regression 
    lr_model = LogisticRegression(max_iter=1000, solver='liblinear', random_state=42)
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)

    # Dictionary to store all model results
    metrics = {
        'Random Forest': {
            'model': rf_model,
            'accuracy': accuracy_score(y_test, rf_pred),
            'roc_auc': roc_auc_score(y_test, rf_model.predict_proba(X_test)[:, 1]),
            'confusion_matrix': confusion_matrix(y_test, rf_pred),
            'roc_data': roc_curve(y_test, rf_model.predict_proba(X_test)[:, 1]),
            'feature_importance': dict(zip(X_train.columns, rf_model.feature_importances_))
        },
        'Logistic Regression': {
            'model': lr_model,
            'accuracy': accuracy_score(y_test, lr_pred),
            'roc_auc': roc_auc_score(y_test, lr_model.predict_proba(X_test)[:, 1]),
            'roc_data': roc_curve(y_test, lr_model.predict_proba(X_test)[:, 1]),
        }
    }
    
    # Select the best model based on ROC AUC (a robust metric for imbalance)
    best_model_name = max(metrics, key=lambda name: metrics[name]['roc_auc'])
    best_model = metrics[best_model_name]['model']

    return best_model, metrics, X_test.columns.tolist()

def save_model(model):
    """Saves the selected model to a pickle file."""
    with open(MODEL_FILE, 'wb') as file:
        pickle.dump(model, file)
    print(f"SUCCESS: '{MODEL_FILE}' has been saved!")

def save_metrics(metrics, features):
    """Saves the evaluation metrics to a pickle file."""
    with open(METRICS_FILE, 'wb') as f:
        pickle.dump(metrics, f)
        pickle.dump(features, f) # Save feature names too
    print(f"SUCCESS: Model metrics saved to '{METRICS_FILE}'.")


# --- MAIN EXECUTION ---
if __name__ == '__main__':
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    
    # Check if data loading failed before proceeding
    if X_train is not None:
        best_model, metrics, features = train_and_evaluate_models(X_train, X_test, y_train, y_test)
        save_model(best_model)
        save_metrics(metrics, features)
    else:
        print("\nFATAL: Model training skipped due to data errors.")