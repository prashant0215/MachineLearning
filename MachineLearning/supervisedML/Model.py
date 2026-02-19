import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from MachineLearning.supervisedML.PlotGraph import PlotGraph
from MachineLearning.supervisedML.utils import mlops_timer
import matplotlib.pyplot as plt


class Model(object):
    def __init__(self, model):
        """Intialize all the parameters and build the model
        :params: this holds all the paramters values"""
        self.model_name = model
        #params['Model']

    def _get_base_model(self):
        """Factory method to return base estimators"""
        if self.model_name== "RandomForest":
            return RandomForestClassifier(random_state=42, n_jobs=-1)
        if self.model_name == "Decision_Tree":
            return DecisionTreeClassifier()
        if self.model_name == "GBDT":
            return GradientBoostingClassifier()
        raise ValueError(f"Unsupported model: {self.model_name}")

    @mlops_timer
    def build_model(self, x_train, y_train):
        """Train model without hyperparameter tuning"""
        model = self._get_base_model()
        model.fit(x_train, y_train)
        return model

    @mlops_timer
    def build_model_With_hyper_tuning(self, x_train, y_train, model_instance, parameters: dict, n_folds = 5, scoring:str = "accuracy"):
        """
        Train Model using GridSearchCv
        :param x_train: input training data
        :param y_train: output training data
        :param parameters: paramater tuning  values for gridsearch cv
        :param n_folds: splitting the same data in testing and trining then use the mean score
        :param n_jobs=-1 uses all cpu cores, huge speedup in grid search
        :return:
        """
        if self.model_name in ["RandomForest", "Decision_Tree"]:
            rf = GridSearchCV(model_instance, parameters, cv = n_folds, scoring=scoring, return_train_score=True, n_jobs = -1, verbose = 1)
            rf.fit(x_train, y_train)
            return rf

        raise ValueError(f"Unsupported model: {self.model_name}")

    def build_model_Randomized_SearchCV(self, x_train, y_train, param_grid):
        """
        Using randomized search cv for hyper tuning
        :return: Model
        """
        model = self._get_base_model()
        random_search = RandomizedSearchCV(estimator=model, param_distributions=param_grid,cv=3, n_jobs=-1, verbose=1)
        random_search.fit(x_train, y_train)
        print('We can get accuracy of', random_search.best_score_, 'using', random_search.best_params_)
        return random_search




    @mlops_timer
    def tune_and_plot(self, x_train, y_train, param_grid, y_label= "Accuracy"):
        """

        :param model: Instance of model
        :param x_train: Input training data
        :param y_train: output trainig data
        :param param_grid: grid search parameters
        :param param_name: tuning parameter name
        :param x_label: plotting x_label
        :param y_label: plotting y_label
        :return: trained and tuned model
        """
        modelInstance = self._get_base_model()
        model_tuned = self.build_model_With_hyper_tuning(x_train, y_train, modelInstance, param_grid, n_folds=3)
        results = pd.DataFrame(model_tuned.cv_results_)
        tunedParams = param_grid.keys()




        print(f"\n Tuning results for {tunedParams}")
        tunedParamsField = [f"param_{param_name}"for param_name in tunedParams]

        print(results[tunedParamsField + ["mean_train_score","mean_test_score"]])

        print(
            f"Best param: {model_tuned.best_params_}",
            f"Best score: {model_tuned.best_score_}"
        )

        for param_name in tunedParamsField:
            plot = PlotGraph()
            plot.createLabels(f"{param_name}", "Accuracy")
            plot.plot(results[param_name],results['mean_train_score'], "training accuracy" )
            plot.plot(results[param_name],results['mean_test_score'], "test_accuracy")
            plot.show()

        return model_tuned

    def calculateFeatureImportance(self, model, X_train, y_train):
        """

        :param model: Basic model trained instance
        :return: Feature importance columns
        """
        model_rfc = model.fit(X_train, y_train)
        importances = model_rfc.feature_importances_
        indices = np.argsort(importances)[::-1]  #sort feature importances in decending order
        names = [X_train.columns[i] for i in indices]
        plt.figure(figsize=(15, 7))
        plt.title("Feature Importance")  # Create plot title
        plt.bar(range(X_train.shape[1]), importances[indices])  # Add bars
        plt.xticks(range(X_train.shape[1]), names, rotation=90)  # Add feature names as x-axis labels
        plt.show()  # Show plot
        return indices











