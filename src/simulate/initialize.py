import jax.numpy as jnp
from jax import random

from src.simulate.constants import G


def sample_plummer(key, N, a, Q0, G=G): 
    """ Generate initial conditions and paramters to initialize simulation with 

    Args:
        key (jaxlib._jax.ArrayImpl): JAX random key 
        N (int): Number of stars in the cluster
        a (float): Plummer scale radius
        Q0 (float): Initial virial ratio
        G (float, optional): Gravitational constant. Defaults to G.

    Returns:
        tuple(jnp.array, jnp.array, jnp.array): masses, velocities, positions 
    """
    # get masses 
    masses = jnp.ones(N)
    M_tot = jnp.sum(masses)

    key_u, key_w, key_v, key_vx, key_vy, key_vz = random.split(key, 6)

    # Sample radial values 
    u = random.uniform(key_u, shape=(N,), minval=1e-12, maxval=1.0-1e-12)

    # Scale radius 
    radius = a * (u ** (-2.0 / 3.0) - 1.0) ** (-0.5)

    # sample angular values
    w = random.uniform(key_w, shape=(N,))
    theta = jnp.arccos(1.0 - 2.0 * w)

    v = random.uniform(key_v, shape=(N,))
    phi = 2.0 * jnp.pi * v

    # convert to Cartesian coordinates
    x = radius * jnp.sin(theta) * jnp.cos(phi)
    y = radius * jnp.sin(theta) * jnp.sin(phi)
    z = radius * jnp.cos(theta)

    positions = jnp.stack((x, y, z), axis=1)

    # recenter positions
    r_cm = jnp.sum(masses[:, None] * positions, axis=0) / M_tot
    positions = positions - r_cm

    # calculate virial equilibrium for velocities 
    r_norm = jnp.linalg.norm(positions, axis=1)
    v_scale = jnp.sqrt(Q0 / 0.5)
    sigma = jnp.sqrt(((G * M_tot) / (6.0 * a)) * (1.0 + r_norm**2 / a**2) ** (-0.5)) * v_scale


    v_x = random.normal(key_vx, shape=(N,)) * sigma
    v_y = random.normal(key_vy, shape=(N,)) * sigma
    v_z = random.normal(key_vz, shape=(N,)) * sigma
    velocities = jnp.stack((v_x, v_y, v_z), axis=1)

    # recenter velocities
    v_cm = jnp.sum(masses[:, None] * velocities, axis=0) / M_tot
    velocities = velocities - v_cm

    return masses, positions, velocities