import pytest 

import os 
import csv 

import numpy as np


path = "outputs/data/mcmc"
files = [os.path.join(path, f) for f in os.listdir(path)]
mcmc_file = max(files, key=os.path.getmtime)

data = []
with open(mcmc_file, newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        data.append(row)


def test_expected_mcmc_outputs(): 
    params = [x['param'] for x in data]
    check = len(list(set(['Q0', 'a']) & set(params)))
    assert check==2, f"Expected a and Q0 as MCMC ouput parameters, got: {params}"


def test_mcmc_convergence(): 
    r_hat = np.array([float(x['r_hat']) for x in data])
    assert all(r_hat < 1.01), "MCMC NUTS chains did not converge"


def test_mcmc_effective_sample_size(): 
    ess = np.array([float(x['n_eff']) for x in data]) 
    assert all(ess > 500), "MCMC NUTS effective sample size too small"