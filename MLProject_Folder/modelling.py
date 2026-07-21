import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Menggunakan autolog untuk CI Run
mlflow.autolog()

# Load dataset
df = pd.read_csv("namadataset_preprocessing/worldcup_players_processed.csv")
X = df.drop(columns=['is_starter'])
y = df['is_starter']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

with mlflow.start_run(run_name="CI_Retrain_RandomForest"):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print("[INFO] Model retraining via MLflow Project CI berhasil diselesaikan.")