#!/usr/bin/env python3
"""Fit prepared source pools or predict with the final KFRank evidence model."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from kfrank import KFRank

def arrays(path):
    with np.load(path, allow_pickle=False) as z: return {k:z[k] for k in z.files}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    fit=sub.add_parser("fit",help="Fit prepared source pools with outer-target exclusion")
    fit.add_argument("--file-training",type=Path,required=True)
    fit.add_argument("--line-training",type=Path,required=True)
    fit.add_argument("--outer-target",required=True)
    fit.add_argument("--model",type=Path,required=True)
    predict=sub.add_parser("predict",help="Predict from label-free descriptors")
    predict.add_argument("--model",type=Path,required=True,help="Trusted local joblib bundle only")
    predict.add_argument("--gate", choices=("initial", "refined"), default="initial",
                         help="Select files by initial probability or refined class probability")
    predict.add_argument("--inputs",type=Path,required=True)
    predict.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="fit":
        if args.model.exists():raise FileExistsError(args.model)
        model=KFRank().fit(arrays(args.file_training),arrays(args.line_training),args.outer_target)
        args.model.parent.mkdir(parents=True,exist_ok=True)
        joblib.dump(model,args.model)
        args.model.with_suffix(".audit.json").write_text(json.dumps(model.fit_audit,indent=2))
        print(json.dumps(model.fit_audit,indent=2))
    else:
        if args.output.exists():raise FileExistsError(args.output)
        model=joblib.load(args.model)
        if not isinstance(model,KFRank):raise TypeError("Expected an evidence-anchor KFRank model")
        output=model.predict(arrays(args.inputs), gate=args.gate)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open("wb") as f:np.savez_compressed(f,**output)
        print(str(args.output))

if __name__=="__main__":main()
