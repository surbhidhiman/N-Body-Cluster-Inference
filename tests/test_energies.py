import pytest 

import os 
import csv 

import numpy as np


path = "outputs/data/sim_details"
files = [os.path.join(path, f) for f in os.listdir(path)]
sim_file = max(files, key=os.path.getmtime)

with np.load(sim_file) as data:
    total_energy = data['total_energy']
    kinetic_energy = data['kinetic_energy']
    potential_energy = data['potential_energy']
    virial_ratio = data['virial_ratio'] 


def test_conserved_energy(): 
    E0 = total_energy[0]
    energy_drift = np.abs(total_energy - E0) / max(abs(E0), 1e-12)
    assert energy_drift[-1] < 1e-2, "Simulation cluster energy not conserved" # conserved within 1% 



def test_positive_kinetic_energy(): 
    assert all(kinetic_energy > 0), "Simulation kinetic energy less than 0"


def test_negative_potential_energy(): 
    assert all(potential_energy < 0), "Simulation potential energy greater than 0"


def test_final_virial_ratio(): 
    final_virial_ratio = virial_ratio[-1]
    assert 0.9 <= final_virial_ratio and final_virial_ratio <= 1.1, "Final virial ratio outside of range"