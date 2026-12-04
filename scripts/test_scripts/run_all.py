#!/usr/bin/env python3
#Runs every test on every bag in a folder and saves the numbers, pictures and printed tables. make_report.py turns them into a PDF.
#Run in the container, after pip install rosbags reportlab (up to an hour for 8 one-minute bags on a PC):
#  python3 scripts/test_scripts/run_all.py bags_to_test_on
#  python3 scripts/test_scripts/make_report.py
#Stopped halfway? Run it again: tests with a .json in the results folder are skipped (--redo runs everything again).
#Bags are named <kind>_<place>_<n>, e.g. moving_3_1 = place 3. The classical methods are tuned on all bags from the other places.
import argparse
import concurrent.futures
import contextlib
import glob
import multiprocessing
import os
import subprocess
import sys
import types

import compare_methods
import measure_occupancy
import measure_sync
from measure_occupancy import REPO

HERE = os.path.dirname(os.path.abspath(__file__))


def place(bag):
    return os.path.basename(bag).split("_")[-2]


def load(bag, model_dir):
    return compare_methods.load(bag, model_dir, 2)


DATA = {}  #bag -> compare_methods.load(), shared with the worker processes


def compare_place(where, out):
    #Tune on all other places, then score this place's bags
    others = [b for b in DATA if place(b) != where]
    chosen = compare_methods.tune([DATA[b] for b in others]) if others else {}
    for bag in (b for b in DATA if place(b) == where):
        with open(os.path.join(out, f"{os.path.basename(bag)}_methods.txt"), "w") as f, contextlib.redirect_stdout(f):
            compare_methods.report(types.SimpleNamespace(bag=bag, tune=others, out=out), chosen, DATA[bag])
    return where


def main():
    parser = argparse.ArgumentParser(description="All tests on all bags in a folder.")
    parser.add_argument("folder")
    parser.add_argument("--model-dir", default=os.path.join(REPO, "models", "echo_unet"))
    parser.add_argument("--out", default=os.path.join(HERE, "results"))
    parser.add_argument("--redo", action="store_true", help="also run tests that already have results")
    args = parser.parse_args()
    bags = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.folder, "*", "metadata.yaml")))
    if not bags:
        raise SystemExit(f"No bags in {args.folder}")
    os.makedirs(args.out, exist_ok=True)

    def log(bag, test):
        print(f"{test}: {os.path.basename(bag)}", flush=True)
        return open(os.path.join(args.out, f"{os.path.basename(bag)}_{test}.txt"), "w")

    def done(bag, test):
        return not args.redo and os.path.exists(os.path.join(args.out, f"{os.path.basename(bag)}_{test}.json"))

    for bag in (b for b in bags if not done(b, "inference")):  #first and alone: nothing else may use the CPU. Own process: the RAM is counted from its start
        with log(bag, "inference") as f:
            subprocess.run([sys.executable, os.path.join(HERE, "measure_inference.py"), "--bag", bag, "--model-dir", args.model_dir,
                            "--out", os.path.join(args.out, f"{os.path.basename(bag)}_inference.json")], stdout=f, check=True)
    for bag in bags:
        for test, module in (("occupancy", measure_occupancy), ("sync", measure_sync)):
            if done(bag, test):
                continue
            with log(bag, test) as f, contextlib.redirect_stdout(f):
                sys.argv = [test, bag, "--model-dir", args.model_dir, "--out", args.out]
                module.main()
    if not all(done(b, "methods") for b in bags):
        print("methods: replaying all bags", flush=True)
        with concurrent.futures.ProcessPoolExecutor(4, multiprocessing.get_context("spawn")) as pool:
            DATA.update(zip(bags, pool.map(load, bags, [args.model_dir] * len(bags))))
        places = sorted({place(b) for b in bags})
        with concurrent.futures.ProcessPoolExecutor(4, multiprocessing.get_context("fork")) as pool:  #fork: workers see DATA
            for where in pool.map(compare_place, places, [args.out] * len(places)):
                print(f"methods: place {where} done", flush=True)
    print(f"Done, results in {args.out}")


if __name__ == "__main__":
    main()
