"""Command-line interface for SmartTriage.

    python -m src.cli triage --subject "VPN down" --body "Nobody can connect"
    python -m src.cli demo
    python -m src.cli evaluate
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def cmd_triage(args: argparse.Namespace) -> int:
    from src.triage_service import TriageService

    service = TriageService(quick=args.quick, abstain_threshold=args.threshold)
    result = service.triage(args.subject, args.body or "")
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from src.triage_service import TriageService

    service = TriageService(quick=True)
    samples = [
        ("Printer on floor 2 is offline", "The printer shows a red light and will not print anything."),
        ("VPN down for the whole office", "Nobody in the sales team can reach the VPN since 9am, urgent."),
        ("Wasserverbrauch", "Seit heute Morgen kann niemand im Finanzteam das Intranet erreichen."),
        ("Rechnung 88213 doppelt belastet", "Ich wurde zweimal berechnet und brauche eine Rueckerstattung."),
    ]
    for subject, body in samples:
        result = service.triage(subject, body, suggest_answer=False)
        decision = "HUMAN" if result.needs_human else "AUTO"
        print("=" * 70)
        print(f"Subject : {subject}")
        print(f"Lang    : {result.language}")
        if result.priority:
            print(f"Priority: {result.priority.label} ({result.priority.confidence:.0%})")
        if result.queue:
            print(f"Queue   : {result.queue.label} ({result.queue.confidence:.0%})")
        if result.category:
            print(f"Topic   : {result.category.label} ({result.category.confidence:.0%})")
        print(f"Decision: {decision}")
        print(f"Reason  : {result.reason}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from src.run_experiments import main as run_experiments

    sys.argv = ["run_experiments"] + (["--quick"] if args.quick else [])
    run_experiments()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smarttriage", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    triage = sub.add_parser("triage", help="triage a single ticket")
    triage.add_argument("--subject", required=True)
    triage.add_argument("--body", default="")
    triage.add_argument("--threshold", type=float, default=0.55)
    triage.add_argument("--quick", action="store_true")
    triage.set_defaults(func=cmd_triage)

    demo = sub.add_parser("demo", help="run the built-in demo tickets")
    demo.set_defaults(func=cmd_demo)

    evaluate = sub.add_parser("evaluate", help="re-run the evaluation suite")
    evaluate.add_argument("--quick", action="store_true")
    evaluate.set_defaults(func=cmd_evaluate)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
