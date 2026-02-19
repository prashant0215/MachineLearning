import argparse

parser  = argparse.ArgumentParser(description = 'Training, predicting, evaluating')

subparser = parser.add_subparsers(dest='command', help='creating subparser for each action')

train_parser = subparser.add_parser('training',help='training the data')
train_parser.add_argument('--input_path', '--i',
                          type = str,required=True)
train_parser.add_argument('--learning_rate', '--lr',
                          type=float, required=True,default=True)
train_parser.add_argument('--model_type',type=str,choices=["LinearRegression",'XGBOOST', 'DT'],
                          default='LinearRegression')

Predict_parser = subparser.add_parser('prediction', help='predicting parameters of data')
Predict_parser.add_argument("--model_path", "--m", type=str,required=True)
Predict_parser.add_argument("--input_path", "--i", type=str,required=True)
Predict_parser.add_argument("--output_path", "--o", type=str,required=True)

test_parser = subparser.add_parser('testing', help='testing model efficiency')
test_parser.add_argument("--testdata", "--td",type=str,required=True)
test_parser.add_argument("--metrics","--m",nargs='+', default=['Accuracy'])

args = parser.parse_args()

if args.command == 'training':
    print(f"training the data")
elif args.command == 'prediction':
    print('prediction')
elif args.command == 'testing':
    print('testing')
else:
    print("python MachineLearning/RealMlops.py --help")