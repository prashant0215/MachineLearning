class Training:
    def __init__(self, df):
        self.df = df.sort_index()

    def get_time_based_train_test_split(self, test_size):
        if test_size <= 0 or test_size >= len(self.df):
            raise ValueError("Invalid test size")

        self.df = self.df.sort_index()
        split_point = self.df.index[-test_size]

        train = self.df.loc[:split_point].iloc[:-1]
        test = self.df.loc[split_point:]
        return train, test


