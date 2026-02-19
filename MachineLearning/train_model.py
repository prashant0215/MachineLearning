import argparse

#create a argparse object
parser = argparse.ArgumentParser(description='Train a machine learning model')

#Add arguments
parser.add_argument('--learning_rate', type = float, required=True)
parser.add_argument('--epochs', type = int, required=True)

args = parser.parse_args()

print(f"training with : {args.learning_rate} and epochs: {args.epochs}")