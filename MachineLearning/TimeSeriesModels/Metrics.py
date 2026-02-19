import numpy as np
from sklearn.metrics import mean_squared_error as mse, mean_absolute_error as mae , mean_absolute_percentage_error as mape



class Metrics:
    def __init__(self):
        pass

    def performance(self, actual, predicted):
        mean_absolute_error = np.round(mae(actual,predicted),3)
        mean_square_error = np.round(mse(actual, predicted)**0.5,3)
        mape_percentage = np.round(mape(actual, predicted), 2)

        print(f"Mae: {mean_absolute_error}")
        print(f"mse: {mean_square_error})")
        print(f"mape: {mape_percentage}")
        return None

    def compareModel(self, actual1, predicted1, actual2, predicted2):
        """
        This is mostly helpful for comparing multiple models
        :param actual1:
        :param predicted1:
        :param actual2:
        :param predicted2:
        :return:
        """
        mean_absolute_error1 = np.round(mae(actual1,predicted1),3)
        mean_absolute_error2 = np.round(mae(actual2, predicted2), 3)
        print(f"mean_absolute_error1 :{mean_absolute_error1} and mean_absolute_error2: {mean_absolute_error2}")
