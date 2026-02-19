# Importing the required libraries
import os
import pickle

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pandas import DataFrame
from sklearn.model_selection import train_test_split
from typing import Optional

# To ignore warnings
import warnings
warnings.filterwarnings("ignore")

class DataPreparation:
    def readData(self, data_file_base_path, data_type):
        """
        :param dataFilePath: path of the file
        :param dataType: Type of data file
        :return: dataframe
        """
        if data_type == 'csv':
            return pd.read_csv(data_file_base_path)
        elif data_type == 'pickle':
            with open(data_file_base_path, 'rb') as handle:
                return pickle.load(handle)
        else:
            raise ValueError("File path is wrong")



    def dataPreparationforTrainingAndTesting(self, df: DataFrame, targetColumn: Optional[str], test_size: float):
        '''/Users/prashantkumar/PycharmProjects/AdvancePython/Dataset/credit-card-default.csv'''
        """
        Reads CSV and splits features/target for training/testing
        
        Args:
        dataFilePath: Path to csv file
        targetColumn: Column name to predict
        test_size: Fraction of fata
        
        Returns:
        X_train, X_test,y_train, y_test  
        """
        print(df.info())
        print(len(df))
        X = df.drop(targetColumn, axis=1)
        y = df[targetColumn]
        X_train, X_test, y_train, y_test = train_test_split(X,y, test_size = test_size,random_state=42)
        return X_train, y_train, X_test, y_test

    def pickleFiledataLoading(self, dataFilePath):
        with open(dataFilePath, 'rb') as handle:
            return pickle.load(handle)