import argparse
import csv
import sys

from .conformal import ConformalClassifier
from .evaluate import run_demo
from .model import NaiveBayes


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return [(r["text"], r["label"]) for r in csv.DictReader(fh)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="abstain_triage",
                                description="Ticket triage that abstains when it cannot be sure.")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="run on built-in synthetic tickets and print coverage")
    d.add_argument("--alpha", type=float, default=0.1, help="allowed miss rate (0.1 = 90%% coverage)")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--overlap", type=float, default=0.3, help="share of tickets that mix in a second topic")

    r = sub.add_parser("run", help="train and calibrate on your CSVs, then triage new text")
    r.add_argument("--train", required=True, help="CSV with columns text,label")
    r.add_argument("--calibrate", required=True, help="separate CSV with columns text,label")
    r.add_argument("--alpha", type=float, default=0.1)
    r.add_argument("text", nargs="+", help="one or more ticket texts to triage")

    args = p.parse_args(argv)

    if args.cmd == "demo":
        rep = run_demo(args.alpha, args.seed, overlap=args.overlap)
        print(f"alpha={rep.alpha}  (promise: the true label is in the set at least {1 - rep.alpha:.0%} of the time)")
        print(f"test tickets          {rep.n_test}")
        print(f"empirical coverage    {rep.coverage:.1%}")
        print(f"handled automatically {rep.auto_rate:.1%}")
        print(f"accuracy on those     {rep.auto_accuracy:.1%}")
        print(f"plain Naive Bayes     {rep.baseline_accuracy:.1%} accuracy on everything")
        print(f"average set size      {rep.avg_set_size:.2f}")
        return 0

    model = NaiveBayes().fit(_read_csv(args.train))
    clf = ConformalClassifier(model.predict_proba, args.alpha).calibrate(_read_csv(args.calibrate))
    for text in args.text:
        verdict, labels = clf.decide(text)
        print(f"{verdict:<6} {', '.join(labels):<30} {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
