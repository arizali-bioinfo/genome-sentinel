"""Pin the libraries that the warm-start cache depends on.

The cache in models/warm/state.joblib is a pickle of fitted scikit-learn
objects. It can only be reloaded by compatible library versions, so the
deployed service has to install the same ones this machine used. Run this
after building the cache and commit the result.

    python scripts/pin_requirements.py
"""
from importlib import metadata
from pathlib import Path

PINNED = ["scikit-learn", "numpy", "scipy", "joblib"]
REQ = Path(__file__).resolve().parents[1] / "requirements.txt"


def main() -> None:
    versions = {}
    for name in PINNED:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            print("! %s is not installed here; leaving it unpinned" % name)

    lines = REQ.read_text(encoding="utf-8").splitlines()
    out, seen = [], set()
    for line in lines:
        stripped = line.strip()
        matched = None
        for name in versions:
            if stripped.lower().startswith(name.lower()) and not stripped.startswith("#"):
                matched = name
                break
        if matched:
            out.append("%s==%s" % (matched, versions[matched]))
            seen.add(matched)
        else:
            out.append(line)

    for name, v in versions.items():
        if name not in seen:
            out.append("%s==%s" % (name, v))

    REQ.write_text("\n".join(out) + "\n", encoding="utf-8")
    for name in versions:
        print("pinned %s==%s" % (name, versions[name]))
    print("wrote %s" % REQ)


if __name__ == "__main__":
    main()
