"""Run bounded feedback search on anonymous road scenes. No video input is required."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

# Each worker handles one complete pose. Avoid nested BLAS worker pools.
for setting in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np

from geometry import Body
from scoring import RASTERS, Trial, allowed, changes, coverage, feasible, neighbours, obj, vector, visibility


def load_scenes(path, selected):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    if data["schemaVersion"] != 1:
        raise ValueError("Expected scene format version 1.")
    codes = list(data["sites"]) if selected is None else list(dict.fromkeys(selected))
    unknown = set(codes) - set(data["sites"])
    if unknown:
        raise ValueError("Unknown clip(s): " + ", ".join(sorted(unknown)))
    sites, snapshots = {}, {}
    for code in codes:
        site = data["sites"][code]
        camera, domain = site["start"], site["domain"]
        sites[code] = dict(
            start=Trial(tuple(camera["position"]), camera["yawRightDeg"], camera["pitchDownDeg"]),
            guards=site["guards"], landmarks=np.array(site["landmarks"], dtype=float),
            domain=(np.array(domain["minimum"]), np.array(domain["maximum"]),
                    SimpleNamespace(equations=np.array(domain["halfplanesXY"])), domain["rearAnchorY"]))
        snapshots[code] = {
            split: [(index, [Body(str(i), *body) for i, body in enumerate(frame)])
                    for index, frame in enumerate(rows)]
            for split, rows in site["frames"].items()
        }
    return np.array(data["initialSteps"], dtype=float), sites, snapshots


def initialize(snapshots):
    global WORKER_SCENES
    WORKER_SCENES = snapshots


def evaluate(args):
    code, trial, split = args
    rows = WORKER_SCENES[code]["primary" if split == "double" else split]
    return code, trial, split, visibility(rows, trial.camera(), *RASTERS[split])


def solve(sites, snapshots, steps, rounds, workers):
    selected = {c: s["start"] for c, s in sites.items()}
    scales = {c: 1. for c in sites}
    last_move = dict.fromkeys(sites)
    history = {c: [] for c in sites}
    cache = {}

    def run_evaluations(pool, jobs):
        pending = [job for job in dict.fromkeys(jobs) if job not in cache]
        for code, trial, split, metrics in pool.map(evaluate, pending, chunksize=1):
            cache[code, trial, split] = metrics

    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(snapshots,)) as pool:
        run_evaluations(pool, ((c, p, "primary") for c,p in selected.items()))
        for code, start in selected.items():
            site = sites[code]
            if (not allowed(start, site["domain"]) or not feasible(cache[code, start, "primary"], site["guards"])
                    or coverage(start, site["landmarks"]) != len(site["landmarks"])):
                raise ValueError(f"Starting camera of {code} does not satisfy its own constraints.")

        for idx in range(rounds):
            all_candidates = {}
            for code, site in sites.items():
                scales[code] = min(scales[code], .5 ** (idx // 2))
                candidates = neighbours(selected[code], last_move[code], steps*scales[code], site["domain"])
                all_candidates[code] = [p for p in candidates if allowed(p, site["domain"])
                                        and coverage(p, site["landmarks"]) == len(site["landmarks"])]
            run_evaluations(pool, ((c,p,"primary") for c in sites for p in all_candidates[c]))
            for code, site in sites.items():
                previous = selected[code]
                valid = [p for p in all_candidates[code] if feasible(cache[code,p,"primary"],site["guards"])]
                best = min([previous, *valid], key=lambda p: obj(cache[code,p,"primary"]))
                moved = best != previous
                history[code].append(dict(iteration=idx+1, origin=previous.record(), selected=best.record(),
                                          steps=(steps*scales[code]).tolist(), accepted=moved,
                                          allLandmarks=len(all_candidates[code]), feasibleNeighbours=len(valid),
                                          primary=cache[code,best,"primary"]))
                selected[code] = best
                last_move[code] = vector(best)-vector(previous) if moved else None
                if not moved:
                    scales[code] *= .5
            print(f"Completed primary poll {idx+1}/{rounds}.",flush=True)

        # No holdout geometry is scored until every clip's camera has been frozen.
        run_evaluations(pool, ((code, pose, split) for code, site in sites.items()
                               for pose in (site["start"],selected[code]) for split in ("holdout","double")))

    result = {}
    for code, site in sites.items():
        record = dict(iterations=history[code],
                      uniquePrimaryEvaluations=sum(c == code and split == "primary" for c,_,split in cache))
        for name, pose in (("previous",site["start"]),("candidate",selected[code])):
            record[name] = dict(**pose.record(),covered=coverage(pose,site["landmarks"]),
                                metrics={split:cache[code,pose,split] for split in RASTERS})
        record["changeFromPreviousPp"] = changes(record["previous"]["metrics"], record["candidate"]["metrics"])
        result[code] = record
    return dict(schemaVersion=1,rounds=rounds,rasterPx=RASTERS,sites=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", action="append", help="Limit to a scene code, e.g. 011. Repeat for multiple scenes.")
    parser.add_argument("--rounds", type=int, default=5, help="Number of primary search polls (default 5).")
    parser.add_argument("--workers", type=int, default=min(8,os.cpu_count() or 1))
    parser.add_argument("--scenes", type=Path, default=Path(__file__).with_name("scenes.json.gz"))
    parser.add_argument("--out", type=Path, default=Path("solver-result.json"))
    opts = parser.parse_args()
    if opts.rounds <= 0 or opts.workers <= 0:
        parser.error("Both --rounds and --workers must be positive.")
    steps, sites, snapshots = load_scenes(opts.scenes, opts.clip)
    result = solve(sites, snapshots, steps, opts.rounds, opts.workers)
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=opts.out.parent) as staging:
        tmp = Path(staging)/"result.json"
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        tmp.replace(opts.out)
    for code, rec in result["sites"].items():
        delta = rec["changeFromPreviousPp"]["holdout"]
        print(f"{code}  holdout occlusion reduction: {delta['occlusionReductionPp']:+.3f} pp;"
              f" visible-area change: {delta['visibilityGainPp']:+.3f} pp")
    print(opts.out.resolve())


if __name__ == "__main__":
    main()
