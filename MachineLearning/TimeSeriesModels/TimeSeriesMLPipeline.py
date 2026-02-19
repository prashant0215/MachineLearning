import numpy as np

from MachineLearning.TimeSeriesModels import Metrics
from MachineLearning.TimeSeriesModels.DataRead import DataRead
from MachineLearning.TimeSeriesModels.Metrics import Metrics
from MachineLearning.TimeSeriesModels.ParseArgument import ParseArgument
from MachineLearning.TimeSeriesModels.PlotGraph import PlotGraph
from MachineLearning.TimeSeriesModels.Training import Training
from MachineLearning.TimeSeriesModels.Preprocessing import Preprocessing
from  MachineLearning.TimeSeriesModels.Model import Model



class TimeSeriesMLPipeline:
    def __init__(self, data_path, model, file_type, train_size, test_size):
        self.data_path = data_path
        self.model = model
        self.file_type = file_type
        self.train_size = train_size
        self.test_size =test_size

    def run_pipeline(self):
        df = DataRead.readFile(self.data_path,self.file_type)
        #Preprocessing
        preprocessedDf = Preprocessing(df)
        print(f"indexed dataset")
        resultDf = preprocessedDf.set_index('DATE').interpolate('Sales', 'linear').clip_quantiles("Sales",0.02, 0.98).df
        print("check preprocessed  null values")
        print(resultDf.isna().sum())
        print(resultDf)
        PlotGraph.plot(resultDf, "Sales")
        train_data, test_data = Training(resultDf).get_time_based_train_test_split(12)
        naiveModel = Model("Season_Naive_forecast")
        df_test = naiveModel.seasonal_naive_forecast(train_data, test_data)
        metrics = Metrics()
        print(df_test)
        mean = train_data['Sales'].mean()
        metrics.performance(df_test['Sales'], df_test['pred'])
        #df_test.plot(style='-o')
        data =  df.copy()
        predDF = naiveModel.movingAverageForecast(data,13,'MS',3)
        model = Model('ses')
        predictedValue = model.simple_exponential_modeling(data,'Sales')


        print(predDF)

        #df.loc[df['Sales'].notna, 'pred'] = np.nan
        #df.tail(100).plot(style='-o')
        #ALL sales  which non null values should be nan
        #df.loc[df['Sales'].notna(), 'Pred'] = np.nan



        print("hello")

        #linear interpolation




if __name__ == '__main__':
    args = ParseArgument.get_args()
    pipeline = TimeSeriesMLPipeline(data_path=args.data_path, model=args.model, file_type=args.file_type, train_size = args.train_size, test_size = args.test_size)
    pipeline.run_pipeline()

