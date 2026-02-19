class Preprocessing:
    def __init__(self, df):
        self.df = df

    def set_index(self, column):
        self.df.set_index(column, inplace=True)
        return self

    def interpolate(self, column, method='linear', order=None):
        if method in ('polynomial', 'spline') and order is not None:
            self.df[column] = self.df[column].interpolate(method=method, order=order)
        else:
            self.df[column] = self.df[column].interpolate(method=method)
        return self

    def clip_quantiles(self, column, lowerbound, upperbound):
        lower = self.df[column].quantile(lowerbound)
        upper = self.df[column].quantile(upperbound)
        self.df[column] = self.df[column].clip(lower=lower, upper=upper)
        return self
