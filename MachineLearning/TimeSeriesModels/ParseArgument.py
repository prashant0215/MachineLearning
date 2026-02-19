import argparse

class ParseArgument:
    @staticmethod
    def get_args():
        parser = argparse.ArgumentParser(
            description="Time series model pipeline",
            epilog=(
                "This module is made for predicting time series data.\n"
                "Run the command below to get the trained model.",
                "python - m MachineLearning.TimeSeriesModels.TimeSeriesMLPipeline --data_path / Users / prashantkumar / PycharmProjects / AdvancePython / Dataset / timeseriesDataset / myntrasales.xlsx --model TimeSeries --file_type xlsx --train_size 10 --test_size 2"
            ),
            formatter_class=argparse.RawDescriptionHelpFormatter
        )

        parser.add_argument(
            "--model", "-m",
            default="TimeSeries",
            help="Model name"
        )

        parser.add_argument(
            "--data_path", "-d",
            required=True,
            help="Provide dataset path"
        )

        parser.add_argument(
            "--file_type", "-f",
            help="File type (csv, parquet, etc.)"
        )

        parser.add_argument(
            "--train_size",
            default=10,
            type=int,
            help="Train size"
        )

        parser.add_argument(
            "--test_size",
            default=5,
            type=int,
            help="Test size"
        )

        return parser.parse_args()


