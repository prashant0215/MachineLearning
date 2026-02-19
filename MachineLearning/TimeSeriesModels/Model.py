import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm


class Model:
    def __init__(self, model):
        self.model = model

    def seasonal_naive_forecast(self, df_train, df_test):
        print("checking null values")
        print(df_train.isna().sum())
        df_test['pred'] = df_train['Sales'].reindex(df_test.index - pd.DateOffset(years=1)).values
        return df_test

    def movingAverageForecast(self, df, period, frequency, mva):
        """
        df        : pandas DataFrame with DateTimeIndex and 'Sales' column
        period    : number of future points to predict
        frequency : pandas frequency string (e.g. 'M', 'D')
        mva       : moving average window size
        """

        future_index = pd.date_range(
            start=df.index[-1],
            periods=period + 1,
            freq=frequency
        )[1:]

        history = list(df['Sales'].dropna().values)

        preds = []

        for _ in range(period):
            next_pred = np.mean(history[-mva:])
            preds.append(next_pred)
            history.append(next_pred)

        forecast_df = pd.DataFrame(
            data={'Pred': preds},
            index=future_index
        )

        return forecast_df

    def simple_exponential_modeling(self, df, forecastingColumn):
        if self.model == "simple_exponential_smoothing" or self.model == "ses":
            print("starting the forecast")
            predictedValues = sm.tsa.ExponentialSmoothing(df[forecastingColumn]).fit(smoothing_level=0.8).fittedvalues
            return predictedValues
        else:
            raise ValueError(f"{self.model} not supported")
