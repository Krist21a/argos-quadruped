"""Read-only regression checks for the public ARGOS 2.5 evidence subset."""
from pathlib import Path
import csv
import hashlib
import itertools
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def rows(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def primary(split):
    labels = {(r["key"], r["probe"], r["action"]): int(r["ok"])
              for r in rows(split + "_cases.csv")}
    methods = {"F": {}, "mask": {}}
    for r in rows(split + "_episodes.csv"):
        if r["method"] in methods:
            assert r["probe"] == "1"
            value = labels[r["key"], r["probe"], r["action"]]
            assert value == int(r["ok"])
            methods[r["method"]][r["key"]] = value
    cases = read("data/" + split + ".json")
    outcomes = np.array([[col[c["key"]] for c in cases] for col in methods.values()])
    delta = outcomes[0] - outcomes[1]
    blocks = np.array([c["block"] for c in cases])
    means = [delta[blocks == b].mean() for b in sorted(set(blocks))]
    p = np.mean([abs(np.dot(signs, means)) >= abs(sum(means)) - 1e-10
                 for signs in itertools.product([-1, 1], repeat=len(means))])
    ref = read("audit/primary25.json")[split]
    assert outcomes.sum(1).tolist() == [ref["full"], ref["mask"]]
    assert len(cases) == ref["n"] and p == ref["p"]
    print(split, outcomes.sum(1).tolist(), "n", len(cases), "p", p)


def witness():
    ref = read("audit/witness.json")
    recording = DATA / "extra/seek79.npz"
    assert hashlib.sha256(recording.read_bytes()).hexdigest() == ref["file_sha256"]
    with np.load(recording, allow_pickle=False) as z:
        assert z["x0"].shape == (17, 98) and z["x0"].tobytes() == z["x1"].tobytes()
        v = json.loads(str(z["config"]))["v"]
        for owner, expected in enumerate(["1000", "0001"]):
            bits = []
            for action in range(4):
                r = z[f"r{owner}{action}"]
                ok = (len(r) == 650 and not r[:, 4].any()
                      and r[-100:, 3].max() <= 25 and abs(r[-1, 1]) <= 1
                      and r[-1, 0] - r[0, 0] >= 3 * v
                      and r[-1, 0] - r[-100, 0] >= .2 * v)
                bits.append(str(int(ok)))
            assert "".join(bits) == expected
    with np.load(ROOT / "audit/witness_mechanics.npz", allow_pickle=False) as z:
        diff = np.any(z["mechanical0"] != z["mechanical1"], axis=1)
        assert ref["start_ms"] + np.flatnonzero(diff)[0] + 1 == ref["first_different_ms"]
    print("Witness 79 passed, first difference at", ref["first_different_ms"], "ms")


def followup():
    raw = rows("transfer_raw.csv")
    for lag in ("0", "5", "10"):
        samples = [r for r in raw if r["lag"] == lag and r["mode"] == "touch"]
        assert len({(r["id"], r["owner"]) for r in samples}) == len(samples) == 48
        pred = [int(float(r["score"]) >= .5) for r in samples]
        counts = [sum(p == int(r["owner"]) for p, r in zip(pred, samples)),
                  sum(int(r["truth"][3*p]) for p, r in zip(pred, samples)),
                  sum(int(r["truth"][2]) for r in samples)]
        ref = next(r for r in rows("transfer.csv") if r["mode"] == "touch"
                   and r["lag"] == lag and r["pairs"] == "all")
        assert counts == [int(ref[k]) for k in ("correct", "rule", "comp")]
        print("Delay (ms)", int(lag) * 10, "diagnosis, rule, fixed", counts)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so checks are enabled.")
    for name, sha in read("lock.json")["sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name
    for study in ("M2", "M3"):
        primary(study)
    repeat = read("data/retrain/repeat.json")
    assert len(repeat) == 8
    for name, run in repeat.items():
        history = read("data/ppo/" + name + "/curve.json")
        assert len(history) == run["batches"] == 8 and run["curve_equal"]
        assert sum(row["steps"] for row in history) == run["steps"] == 8192
        assert run["original"] == run["repeated"] and run["maxdiff"] == 0
    witness()
    followup()
    print("PASS: archived evidence checks")
