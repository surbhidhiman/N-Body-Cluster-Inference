import os 
import csv

import numpy as np

import jax
import jax.numpy as jnp

import equinox as eqx
import optax

jax.config.update("jax_enable_x64", True)


class NeuralNetwork(eqx.Module):
    """ Modeled from example in documentation:  
            https://docs.kidger.site/equinox/all-of-equinox/ 
    """
    layers: tuple

    def __init__(self, seed=42):
        key = jax.random.PRNGKey(seed)
        key1, key2, key3 = jax.random.split(key, 3)
        self.layers = (eqx.nn.Linear(2, 64, key=key1),
                       eqx.nn.Linear(64, 64, key=key2),
                       eqx.nn.Linear(64, 3, key=key3))
                
    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = jax.nn.relu(layer(x))
        return self.layers[-1](x) 
    

@eqx.filter_jit
@eqx.filter_value_and_grad
def loss(model, x, y):
    """ Calculate the predicted outputs and loss of the model 

    Args:
        model (eqx.Module): Neural Network model 
        x (jnp.array): a and Q0 input parameters 
        y (jnp.array): f_bound, sigma_v, and r_h physical parameters

    Returns:
        float: _description_
    """
    pred_y = jax.vmap(model)(x)
    return jnp.mean((y - pred_y) ** 2) #mse
        

@eqx.filter_jit
def train_step(optimizer, model, opt_state, x, y):
    """ Step to train the model and reduce the loss 

    Args:
        optimizer (optax.adam): Adam optimizer for training NN
        model (eqx.Module): Neural Network model 
        opt_state (optimizer.init): Adam optimizer state
        x (jnp.array): a and Q0 input parameters 
        y (jnp.array): f_bound, sigma_v, and r_h physical parameters

    Returns:
        tuple: updated model, optimizer state, and loss value 
    """
    loss_value, grads = loss(model, x, y)

    updates, opt_state = optimizer.update(grads, opt_state, model)
    model = eqx.apply_updates(model, updates)

    return model, opt_state, loss_value


def train_model(data, num_epochs, step_size=1e-4): 
    """ Run full training for the NN emulator 

    Args:
        data (array): normalized input data
        num_epochs (int): number of epochs to run 
        step_size (float, optional): training step size. Defaults to 1e-4.

    Returns:
        tuple: final trained model and loss values at each epoch 
    """

    # Get training inputs 
    normalized_Q0 = jnp.array([float(x['Q0_norm']) for x in data])
    normalized_a  = jnp.array([float(x['a_norm']) for x in data])
    x = jnp.stack([normalized_Q0, normalized_a], axis=1)

    # Get training outputs 
    normalized_f_bound = jnp.array([float(row["f_bound_norm"]) for row in data])
    normalized_sigma_v = jnp.array([float(row["sigma_v_norm"]) for row in data])
    normalized_r_h = jnp.array([float(row["r_h_norm"]) for row in data])
    y = jnp.stack([normalized_f_bound, normalized_sigma_v, normalized_r_h], axis=1)

    model = NeuralNetwork()
    optimizer = optax.adam(step_size)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    loss_values = []
    for _ in range(num_epochs):
        model, opt_state, loss_value = train_step(
            optimizer, 
            model,
            opt_state,
            x,
            y
        )
        loss_values.append(loss_value)

    eqx.tree_serialise_leaves("outputs/model/model.eqx", model)
    np.save("outputs/data/losses/loss_values.npy", loss_values)

    return model, loss_values


def load_model():
    """ Load the saved trained model from the train_model function

    Returns:
        eqx.Module: trained Neural Network model 
    """
    model = NeuralNetwork()
    return eqx.tree_deserialise_leaves("outputs/model/model.eqx", model)


def get_normalized_data():
    """ Pull thesaved normalized input values 

    Returns:
        tuple: normalized model input values for a and Q0, and the normalizing statistics
    """
    path = "outputs/data/normalized"
    files = [os.path.join(path, f) for f in os.listdir(path)]
    most_recent_run = max(files, key=os.path.getmtime)

    data = []
    stats = {} 
    with open(most_recent_run, newline="") as f:
        # pull stats metadata
        for line in f:
            if not line.startswith("#"):
                break  
            line = line[1:].strip() 
            key, value = line.split(":", 1)
            stats[key.strip()] = float(value.strip())

        # pull normalized training data
        reader = csv.DictReader(f)
        for row in reader:
            data.append(row)

    return data, stats 