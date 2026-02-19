import argparse
import json
from pathlib import Path

def loadConfig(configPath):
    if Path(configPath).exists():
        with open(configPath) as f:
            return json.load(f)
    return {}

parser =  argparse.ArgumentParser()

parser.add_argument("--config", default="MachineLearning/config/config.json", required=True,
                    help= "path to configuration file")

#Individual Overrides
parser.add_argument("--lr", type = float, help = 'override learning rate')
parser.add_argument('--epoches', type=int, help = 'override epoches')
parser.add_argument('--model', type=str, help = 'override model type')

args = parser.parse_args()
config = loadConfig(args.config)
if args.lr is not None:
    config['learning_rate'] = args.lr
if args.epoches is not None:
    config['epochs'] = args.epoches
if args.model is not None:
    config['model_type'] = args.model

print("Final Configuration:")
json_str = json.dumps(config, indent=2)

print("Final Configuration:")
print(json_str)

with open("final_config.json", "w") as f:
    f.write(json_str)

