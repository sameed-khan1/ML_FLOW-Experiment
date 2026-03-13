import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

def validate_payload(data, expected_features=4):
    """
    Validates the input payload for inference.
    Checks: shape match, presence of required columns, missing values, and numeric types.
    """
    required_columns = [
        "sepal length (cm)", 
        "sepal width (cm)", 
        "petal length (cm)", 
        "petal width (cm)"
    ]
    if isinstance(data, dict):
        data = pd.DataFrame([data])
    
    # 1. Check Shape (matches training data features)
    if data.shape[1] != expected_features:
        raise ValueError(f"Invalid input features: Expected {expected_features}, got {data.shape[1]}")
    
    # 2. Check for missing columns
    missing = [col for col in required_columns if col not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
        
    # 3. Check for missing values (NaNs)
    if data.isnull().values.any():
        raise ValueError("Data contains missing values (NaNs) which is not allowed.")
        
    # 4. Ensure numeric input types
    for col in required_columns:
        if not pd.api.types.is_numeric_dtype(data[col]):
            raise TypeError(f"Column '{col}' must be numeric.")
            
    return data

def train_and_log_model(X_train, X_test, y_train, y_test, clf, model_name, params, iris):
    with mlflow.start_run(run_name=model_name):
        print(f"\n--- Training {model_name} ---")
        clf.fit(X_train, y_train)

        # Log Parameters and Metrics
        y_pred = clf.predict(X_test)
        
        # Calculate metrics
        from sklearn.metrics import precision_score, recall_score
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')

        # Log exactly as asked: 3+ params and 2+ metrics
        mlflow.log_params(params)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)

        print(f"Accuracy: {acc:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")

        # Artifact Logging: Confusion Matrix
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=iris.target_names, yticklabels=iris.target_names)
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        cm_path = f"confusion_matrix_{model_name.replace(' ', '_')}.png"
        plt.savefig(cm_path)
        plt.close()

        mlflow.log_artifact(cm_path)
        
        if os.path.exists(cm_path):
            os.remove(cm_path)

        # Model Logging
        log_model_info = mlflow.sklearn.log_model(
            sk_model=clf,
            artifact_path="model"
        )
        
        # Explicitly Register the Model (Task 7 requirement)
        registered_name = f"MLflow_Iris_Classifier_{model_name.replace(' ', '')}"
        mlflow.register_model(
            model_uri=log_model_info.model_uri,
            name=registered_name
        )
        print(f"Model registered as: {registered_name}")
        
        return {"Accuracy": acc, "F1 Score": f1, "Precision": precision, "Recall": recall}

def run_mlflow_pipeline():
    # 1. Load Dataset
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 2. Set Experiment Name
    experiment_name = "Iris_Model_Comparison"
    mlflow.set_experiment(experiment_name)
    
    results = {}

    # 3. Model 1: Random Forest
    rf_params = {"n_estimators": 100, "max_depth": 5, "min_samples_split": 2, "random_state": 42}
    rf_clf = RandomForestClassifier(**rf_params)
    results["Random Forest"] = train_and_log_model(X_train, X_test, y_train, y_test, rf_clf, "Random Forest", rf_params, iris)

    # 4. Model 2: Logistic Regression
    lr_params = {"C": 1.0, "max_iter": 200, "solver": "lbfgs", "random_state": 42}
    from sklearn.linear_model import LogisticRegression
    lr_clf = LogisticRegression(**lr_params)
    results["Logistic Regression"] = train_and_log_model(X_train, X_test, y_train, y_test, lr_clf, "Logistic Regression", lr_params, iris)
    
    # 5. Create Model Performance Comparison Plot
    with mlflow.start_run(run_name="Model_Comparison_Artifacts"):
        print("\n--- Generating Comparison Artifacts ---")
        
        # Prepare Data for plotting
        metrics_df = pd.DataFrame(results).T
        
        # Plotting
        metrics_df.plot(kind='bar', figsize=(10, 6))
        plt.title('Model Performance Comparison')
        plt.ylabel('Score')
        plt.ylim(0, 1.1)
        plt.xticks(rotation=0)
        plt.legend(loc='lower left', bbox_to_anchor=(1, 0.5))
        plt.tight_layout()
        
        comp_path = "model_performance_comparison.png"
        plt.savefig(comp_path)
        plt.close()
        
        # Log the comparison plot
        mlflow.log_artifact(comp_path)
        print(f"Logged {comp_path} to MLflow.")
        
        if os.path.exists(comp_path):
            os.remove(comp_path)

    # 6. Payload Validation Demonstration for Task 6
    print("\n" + "="*40)
    print("--- TASK 6: INFERENCE PAYLOAD VALIDATION ---")
    print("="*40)
    
    # Good Payload
    valid_sample = {
        "sepal length (cm)": 5.1,
        "sepal width (cm)": 3.5,
        "petal length (cm)": 1.4,
        "petal width (cm)": 0.2
    }
    
    # Bad Payload (missing feature, string type instead of float)
    invalid_sample = {
        "sepal length (cm)": "five", 
        "sepal width (cm)": 3.5,
        # missing petal length
        "petal width (cm)": 0.2
    }

    print("\nTesting Valid Payload:")
    print(f"Input: {valid_sample}")
    try:
        validated_data = validate_payload(valid_sample)
        print("-> Validation Passed ✓")
        prediction = rf_clf.predict(validated_data) # Testing with RF model
        predicted_class = iris.target_names[prediction][0]
        print(f"-> Prediction Output: '{predicted_class}'")
    except Exception as e:
        print(f"-> Validation failed: {e}")
        
    print("\nTesting Invalid Payload:")
    print(f"Input: {invalid_sample}")
    try:
        validated_data = validate_payload(invalid_sample)
        prediction = rf_clf.predict(validated_data) 
    except Exception as e:
        print(f"-> Validation Correctly Caught Error: {e} ✓")
        
    print("="*40 + "\n")

if __name__ == "__main__":
    run_mlflow_pipeline()
