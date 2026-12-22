"""Train the models once and freeze them to models/warm/state.joblib.

Run this before deploying. The server then loads the frozen registry in well
under a second instead of training on every cold start, which matters on a
free hosting tier where CPU is scarce.

    python scripts/build_warm_cache.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genome_sentinel.api import STATE, WARM_CACHE  # noqa: E402


def main() -> None:
    t0 = time.time()
    STATE.load()
    STATE.train()
    path = STATE.save_warm()
    size = path.stat().st_size / 1e6
    print("trained %s in %.1f s" % (STATE.model.name, time.time() - t0))
    print("wrote %s (%.1f MB)" % (path, size))

    t1 = time.time()
    STATE.model = None
    ok = STATE.load_warm(WARM_CACHE)
    print("reload ok=%s in %.2f s" % (ok, time.time() - t1))


if __name__ == "__main__":
    main()
