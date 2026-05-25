import pytest 

import os 
import csv 

import numpy as np

path = "outputs/data/simulation"
files = [os.path.join(path, f) for f in os.listdir(path)]
most_recent_run = max(files, key=os.path.getmtime)

rows = []
with open(most_recent_run, newline="") as f:
    # skip metadata
    for _ in range(10):
        next(f)
    reader = csv.DictReader(f)
    for row in reader:
        rows.append(row)


Q0 = [float(x["Q0"]) for x in rows]
a = [float(x["a"]) for x in rows]

bounds = [[1000*.5, 1000*1.5],[0.5, 1.5]]


def test_plummer_a_values(): 
    a_bounds = bounds[0]
    check = all(a_bounds[0] <= x <= a_bounds[1] for x in a)
    assert check, 'Values for Plummer scale radius beyond defined bounds'


def test_plummer_Q0_values(): 
    Q0_bounds = bounds[1]
    check = all(Q0_bounds[0] <= x <= Q0_bounds[1] for x in Q0)
    assert check, 'Values for Plummer scale radius beyond defined bounds'


def test_latin_hypercube_distribution(): 
    samples = np.asarray(list(zip(a, Q0)))
    n = len(samples)

    testing_parameter = ["a", "Q0"]

    for i, (l_bound, u_bound) in enumerate(bounds):
        normalized = (samples[:, i] - l_bound) / (u_bound - l_bound) # normalize for latin hypercube 
        bins = np.clip((normalized * n).astype(int), 0, n - 1)
        assert len(np.unique(bins)) == n, f"Latin Hypercube Distribution for {testing_parameter[i]} is unexpected"


