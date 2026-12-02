"""Train accepted family-disjoint review snapshots, never online self-training."""
import argparse,json
from pathlib import Path
from researchclaw.experiments.review_training import train
def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--mode',choices=['sft','dpo'],required=True)
    p.add_argument('--max-steps',type=int,default=20);p.add_argument('--allow-silver',action='store_true');a=p.parse_args()
    print(json.dumps(train(a.snapshot,a.model,a.output,mode=a.mode,max_steps=a.max_steps,allow_silver=a.allow_silver)))
if __name__=='__main__':main()
