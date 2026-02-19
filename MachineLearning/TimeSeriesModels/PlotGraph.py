import matplotlib.pyplot as plt

class PlotGraph:
    @staticmethod
    def plot(df, col):
        plt.figure(figsize=(20, 6))
        plt.plot(df[col], marker='o')
        plt.xlabel("Index")
        plt.ylabel(col)
        plt.title(f"{col} Trend")
        plt.show()

    def plotTimeSeries(self):
