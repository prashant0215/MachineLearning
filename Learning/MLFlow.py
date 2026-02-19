import mlflow
import pandas as pd

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Loan status Experiment")

with mlflow.start_run(run_name="Loan_status_prediction_run"):
    train_df = pd.read_csv('/Users/prashantkumar/PycharmProjects/AdvancePython/Dataset/MLopsDataset/data.csv')
    print(train_df.head())

    # Example: log a parameter
    mlflow.log_param("example_param", 42)
