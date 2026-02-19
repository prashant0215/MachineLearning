import argparse


class MLopsFileHandler:
    pass


def get_mlops_logger(param):
    pass


class MLopscli:
    def __init__(self):
        self.logger = get_mlops_logger("cli")
        self.file_handler = MLopsFileHandler()

    def create_parser(self):
        parser = argparse.ArgumentParser(description="Mlops parse to read argument from cli",
                                         formatter_class=argparse.RawDescriptionHelpFormatter,epilog='''
                                         use this parser ton read model input''')
        #global arguments
        parser.add_argument('--verbose', '-v', action='store_true')
        parser.add_argument('--quiet','-q', action='store_true')

        #subparser
        subparser = parser.add(dest='command')

        train_parser = subparser.add_parser('training', help='training the data')
        train_parser.add_argument('--input_path', '--i',
                                  type=str, required=True)
        train_parser.add_argument('--learning_rate', '--lr',
                                  type=float, required=True, default=True)
        train_parser.add_argument('--model_type', type=str, choices=["LinearRegression", 'XGBOOST', 'DT'],
                                  default='LinearRegression')

        return parser




