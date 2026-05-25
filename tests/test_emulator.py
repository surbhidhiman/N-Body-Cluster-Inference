import pytest 

import os 
import csv 

import numpy as np


path = "outputs/data/predictions"
files = [os.path.join(path, f) for f in os.listdir(path)]
pred_file = max(files, key=os.path.getmtime)

data = []
with open(pred_file, newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        data.append(row)

y_test = np.array([[x['f_bound_phys'], x['sigma_v_phys'], x['r_h_phys']] for x in data]).astype(float)
y_test_pred = np.array([[x['f_bound_pred'], x['sigma_v_pred'], x['r_h_pred']] for x in data]).astype(float)


def test_decreasing_loss(): 
    loss_values = np.load("outputs/data/losses/loss_values.npy") 
    assert all(np.diff(loss_values) <= 0), "Emulator loss not decreasing with optimization"


def test_test_data_lengths_match(): 
    assert len(y_test) == len(y_test_pred), "Mismatch between length of test simulated and predicted values"


def test_rmse(): 
    rmse = np.sqrt(np.mean((y_test - y_test_pred)**2, axis=0))
    scale_rmse = np.sqrt(np.mean(y_test ** 2, axis=0))
    assert all((rmse / scale_rmse) < 0.5), "RMSE values outside 50% of physical or simulated values"

