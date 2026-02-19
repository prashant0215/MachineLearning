import matplotlib.pyplot as plt
from sklearn.metrics import *
class PlotGraph:
    def __init__(self):
        pass

    def createLabels(self, xlabel, ylabel, figsize = (18,6)):
        self.fig, self.ax = plt.subplots(figsize= figsize)
        self.ax.set_xlabel(xlabel)
        self.ax.set_ylabel(ylabel)

    def plot(self, x, y, label):
        self.ax.plot(x,y,label=label)

    def show(self):
        self.ax.legend()
        plt.show()

    def displayConfusionMatrix(self, confusionmatrix, model):
        disp = ConfusionMatrixDisplay(confusion_matrix = confusionmatrix)
        disp.plot(cmap=plt.cm.get_cmap('Blues'))
        plt.title(f"Confusion Matrix for {model}")
        plt.show()


