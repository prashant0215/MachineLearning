import argparse

parser = argparse.ArgumentParser(
    description="training a machine learning model",
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog='''
    Examples:
    python MachineLearning/train_model.py --learning_rate 0.01 --epochs 1000
    python train.py --lr 0.001 --epochs 200 --model rf
    python  train.py --help
    '''
)

parser.add_argument(
    '--learning_rate', '--lr',
    type=float,
    required=True,
    help = "Learning rate to be optimised for 0.01"
)

parser.add_argument(
    '--epoches', '--e',
    type=int,
    required=True,
    help = "Number of train epoches(e.g 100)"
)
#optional argument --default argument
parser.add_argument(
    '--batchsize','--b',
    type = int,
    default=32,
    help = 'batch size for training: default=32'
)
parser.add_argument(
    '--model_type',
    type=str,
    choices=['RandomForest', 'LogisticRegression', 'NeuralNetwork'],  # Only these allowed!
    default='supervisedML',
    help='Type of model to train (default: supervisedML)'
)

parser.add_argument(
    '--verbose', '-v',
action='store_true',
help = 'Enable verbose output')

args = parser.parse_args()
print('Training Configuration')
print(f"epoches: {args.epoches}")
print(f"batch-size: {args.batchsize}")
print(f"model-type: {args.model_type}")
print(f"verbose:{args.verbose}")

if args.verbose:
    print("\n🔍 Verbose mode enabled - showing detailed logs...")

print("\n🚀 Starting training...")
import time
time.sleep(1)
