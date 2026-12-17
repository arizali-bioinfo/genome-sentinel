#!/usr/bin/env python3
"""Start the Genome Sentinel dashboard.

    python run.py                 # http://127.0.0.1:5000
    python run.py --port 8080 --data data/my_sequences.csv
"""
import argparse

from genome_sentinel.api import create_app


def main() -> None:
    ap = argparse.ArgumentParser(description="Genome Sentinel dashboard")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--data", default=None, help="path to a labelled CSV/TSV/FASTA")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--no-train", action="store_true",
                    help="start without training (the dashboard trains on demand)")
    args = ap.parse_args()

    print("Genome Sentinel — starting up")
    print("  loading data and training the model, this takes a few seconds…")
    app = create_app(args.data, train_on_start=not args.no_train)
    print(f"  ready at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
