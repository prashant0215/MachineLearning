import pickle
import pandas as pd
import numpy as np

print(pd.__version__)


with open('/Users/prashantkumar/PycharmProjects/AdvancePython/Dataset/preprocessed_X_sm.pickle', 'rb') as handle:
    X_training = pickle.load(handle)

with open('Dataset/X_test.pickle','rb') as handle:
    X_test = pickle.load(handle)

with open('Dataset/y_sm.pickle', 'rb') as handle:
    y_training = pickle.load(handle)

with open('Dataset/y_test.pickle', 'rb') as handle:
    y_test = pickle.load(handle)


print(X_training.shape,X_test.shape,y_training.shape, y_test.shape)
