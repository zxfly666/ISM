#!/usr/bin/env python3
"""Independent fixed Q0 entry point; never delegates to Stage 3 --phase all."""
from pathlib import Path
import argparse
import sys

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'src'))
sys.path.insert(0,str(REPO/'q0_w96_l1_medium_early20/src'))

def main():
    from q0.runner import dispatch
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','preflight','train','evaluate','summarize','run'])
    parser.add_argument('--config',type=Path,default=REPO/'q0_w96_l1_medium_early20/configs/q0.json')
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--resume',action='store_true',help='Explicitly resume the same immutable run; never reset its 10h clock')
    args=parser.parse_args()
    return dispatch(args.phase,args.run_dir,args.config,resume=args.resume)

if __name__=='__main__': raise SystemExit(main())
