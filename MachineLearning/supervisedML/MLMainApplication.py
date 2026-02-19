import os

import pandas as pd
import numpy as np

from MachineLearning.supervisedML.DataPreparation import DataPreparation
from MachineLearning.supervisedML.Evaluator import Evaluator
from MachineLearning.supervisedML.Model import Model
from MachineLearning.supervisedML.ModelRegistry import ModelRegistry
from MachineLearning.supervisedML.ParserArgument import ParseArgument
from MachineLearning.supervisedML.PlotGraph import PlotGraph


class MLMainApplication:
    def __init__(self, dataset_path, target_column, test_size, model, data_file_type):
        pd.set_option('display.max_rows', None)
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)
        pd.set_option('display.max_colwidth', None)
        self.dataset_path = dataset_path
        self.target_column = target_column
        self.test_size = test_size
        self.MODEL_DIR = "artifacts/models"
        self.REPORT_DIR = "artifacts/reports"
        self.model = model
        self.data_file_type = data_file_type
        os.makedirs(self.MODEL_DIR, exist_ok=True)
        os.makedirs(self.REPORT_DIR, exist_ok=True)

    def run(self):
        if self.model == 'RandomForest':
            print("Running ML Application for Random Forest")
            # parser = ParseArgument()
            df =  DataPreparation().readData(self.dataset_path)
            X_train, y_train, X_test, y_test = DataPreparation().dataPreparationforTrainingAndTesting(df, self.target_column, self.test_size)
            model = Model(self.model)
            rf = model.build_model(X_train, y_train)
            # Evaluator("BasicRandomForest").evaluate(rf.predict(X_test), y_test, self.REPORT_DIR)

            # # Tune max_depth
            # model.tune_and_plot(X_train, y_train, {"max_depth": range(2, 20, 5)},
            #                     param_name="max_depth")
            #
            # # Tuning min_sample_split
            # model.tune_and_plot(X_train, y_train, {'min_samples_split': range(200, 500, 50)},
            #                     param_name="min_samples_split")
            #
            # # Tune n_estimators
            # model.tune_and_plot( X_train, y_train,
            #                     {"n_estimators": range(100, 1500, 400), "max_depth": [4]},
            #                     param_name="n_estimators")
            #
            # # Tune max_features
            model.tune_and_plot( X_train, y_train,
                                {"max_features": [4, 8, 14, 20, 24], "max_depth": [4]},
                                param_name="max_features")

            # Tune to find optimal value of min_samples_leaf
            model.tune_and_plot( X_train, y_train, {'min_samples_leaf': range(100, 400, 50)},
                                param_name='min_samples_leaf')

            # Tune all parameters all at once using randomized cv
            all_param_grid = {
                'max_depth': [4, 8, 10],
                'min_samples_leaf': range(100, 400, 200),
                'min_samples_split': range(200, 500, 200),
                'n_estimators': [100, 200, 300],
                'max_features': [5, 10]
            }

            randomforestModel = model.build_model_Randomized_SearchCV(X_train, y_train, all_param_grid)

            model.calculateFeatureImportance( X_train, y_train)
            (metrics, confusion_matrix) = Evaluator(self.model).evaluate(randomforestModel.predict(X_test), y_test, self.REPORT_DIR)
            for (key,value) in metrics:
                print(f"{key}: {value}")

            #Create display of confusion Matrix:
            PlotGraph().displayConfusionMatrix(confusion_matrix,self.model)
            ModelRegistry.save(randomforestModel.best_params_, self.model, self.MODEL_DIR)

        if self.model == "Decision_Tree":
            print(f"Running ML Application for {self.model} model")
            #Data loading
            data_base_path = self.dataset_path
            data_preparation = DataPreparation()
            if self.data_file_type == 'pickle':
                #os.path.join(self.data_file_base_path,"X_train.pickle")
                X_train = data_preparation.readData(os.path.join(self.dataset_path,"X_train.pickle"), self.data_file_type)
                y_train = data_preparation.readData(os.path.join(self.dataset_path,"Y_train.pickle"), self.data_file_type)
                X_test = data_preparation.readData(os.path.join(self.dataset_path,"X_test.pickle"), self.data_file_type)
                y_test = data_preparation.readData(os.path.join(self.dataset_path, "Y_test.pickle"), self.data_file_type)
                print(f"shape: X_train: {X_train.shape} , y_train: {y_train.shape} , X_test: {X_test}, y_test: {y_test}")
                model = Model(self.model)
                #Data doesnot have header, need to see,how to X_train column names
                #featureImportance = model.calculateFeatureImportance(model._get_base_model(), X_train, y_train)
                #print(featureImportance)
                #model_instance = model._get_base_model()
                model_params= {
                    "max_depth": [3,5,7,10,15],
                    "max_leaf_nodes": [20, 40, 60]
                }
                model_tuned = model.tune_and_plot(X_train, y_train,model_params )
                print(model_tuned.cv_results_)
                (metrics, confusion_matrix) = Evaluator(self.model).evaluate(model_tuned.predict(X_test), y_test,
                                                                             self.REPORT_DIR)
                for (key, value) in metrics.items():
                    print(f"{key}: {np.round(value,2)}")

                # Create display of confusion Matrix:
                PlotGraph().displayConfusionMatrix(confusion_matrix, self.model)
                ModelRegistry.save(model_tuned.best_params_, self.model, self.MODEL_DIR)

        if self.model == 'GBDT':
            print(f"Running ML Application for {self.model} model")
            data_preparation = DataPreparation()
            if self.data_file_type == 'pickle':
                X_train = data_preparation.readData(os.path.join(self.dataset_path, "X_train.pickle"),
                                                    self.data_file_type)
                y_train = data_preparation.readData(os.path.join(self.dataset_path, "Y_train.pickle"),
                                                    self.data_file_type)
                X_test = data_preparation.readData(os.path.join(self.dataset_path, "X_test.pickle"),
                                                   self.data_file_type)
                y_test = data_preparation.readData(os.path.join(self.dataset_path, "Y_test.pickle"),
                                                   self.data_file_type)
                print(
                    f"shape: X_train: {X_train.shape} , y_train: {y_train.shape} , X_test: {X_test}, y_test: {y_test}")
                model = Model(self.model)




if __name__ == '__main__':
    args = ParseArgument.parse_args()
    pipeline = MLMainApplication(
        dataset_path=args.data_path,
        target_column=args.target_column, test_size=args.test_size, model=args.model, data_file_type=args.data_file_type)
    pipeline.run()
