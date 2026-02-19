


import argparse


class ParseArgument:

    @staticmethod
    def parse_args(
        description: str = "Parser for Model",
        epi: str = (
            "Creating Random Forest model.\n\n"
            "Example:\n"
            "python -m MachineLearning.supervisedML.MLMainApplication "
            "--data_path /Users/prashantkumar/PycharmProjects/AdvancePython/Dataset/credit-card-default.csv "
            "--target_column defaulted "
            "--model supervisedML "
            "--test_size 0.2",
            "--data_file_type csv"
        ),
        formatter=argparse.RawDescriptionHelpFormatter
    ):
        parser = argparse.ArgumentParser(
            description=description,
            epilog=epi,
            formatter_class=formatter
        )

        parser.add_argument(
            "--data_path",
            required=True,
            help="Input data path"
        )

        parser.add_argument(
            "--target_column",
            required=True,
            help="Target column for prediction"
        )

        parser.add_argument(
            "--model",
            choices=["RandomForest", "LogisticRegression", "NeuralNetwork", "Boosting", "Decision_Tree"],
            required=True
        )

        parser.add_argument(
            "--test_size",
            type=float,
            default=0.2
        )

        parser.add_argument(
            "--data_file_type",
            type=str,
            default='csv'
        )

        return parser.parse_args()
