"""Project entry point. Current execution scope: Phase3 preprocessing only."""
import argparse
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(prog='ecg-research');sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('phase3',help='Resume frozen-protocol development-only preprocessing')
    p.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--resume',action='store_true')
    p.add_argument('--verify-only',action='store_true',help='Verify completed cached outputs and regenerate aggregate reconciliation,without processing new records')
    q=sub.add_parser('first-development',help='Frozen D/DI logistic comparison on fold9; stop after six-condition table')
    q.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[2])
    q=sub.add_parser('secondary-development',help='Frozen secondary logistic contrasts; folds1–9 only')
    q.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[2])
    q=sub.add_parser('neural-house-tree',help='Amendment-scoped160fit neural cross-fitting and frozen HouseTree')
    q.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[2])
    q=sub.add_parser('phase10',help='Phase9 synthetic-only confirmation contract;clinical access remains locked')
    q.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[2])
    q.add_argument('--manifest',type=Path,required=True)
    q.add_argument('--synthetic-only',action='store_true')
    args=parser.parse_args()
    if args.command=='phase10':
        from ecg_research.confirmation.entry import run
        import json
        print(json.dumps(run(args.project,args.manifest,args.synthetic_only),indent=2))
        return 0
    if args.command=='neural-house-tree':
        from ecg_research.neural.runner import run
        return run(args.project)
    if args.command=='secondary-development':
        from ecg_research.development.secondary_runner import run
        return run(args.project)
    if args.command=='first-development':
        from ecg_research.development.runner import run
        return run(args.project)
    if args.command=='phase3':
        if args.verify_only:
            from ecg_research.preprocessing.verification import verify
            return verify(args.project)
        from ecg_research.preprocessing.runner import run
        return run(args.project,args.resume,False)
