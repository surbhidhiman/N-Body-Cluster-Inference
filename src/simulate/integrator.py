import jax.numpy as jnp
from src.simulate.constants import G


def compute_forces_vectorized(m, r, G, epsilon): 
    """ Vectorized compute gravitational accelerations for all particles.

    Args:
        m (jnp.array): array of size N for masses of the stars in cluster
        r (jnp.array): array of shape N,3 for 3 dimensional positions
        G (float): gravitational constant in units AU^3 * M_solar^-1 * yr^-2  
        epsilon (float): softening parameter

    Returns:
        jnp.array: computed accelerations for the cluster to feed into leapfrog step 
    """
    delta_r = r[None, :, :] - r[:, None, :]        # shape (N, N, 3)
    numerator = m[None, :, None] * delta_r         # shape (N, N, 3)

    r2 = jnp.sum(delta_r * delta_r, axis=2)        # shape (N, N)
    denominator = (r2 + epsilon**2) ** (-1.5)      # shape (N, N)

    # no self force 
    N = m.shape[0]
    self_mask = jnp.eye(N, dtype=bool)
    denominator = jnp.where(self_mask, 0.0, denominator)
    denominator = denominator[:, :, None]
    
    accelerations = G * jnp.sum(numerator * denominator, axis=1)
    return accelerations 


def leapfrog_step(state, dt, G, epsilon):
    """ One leapfrog timestep.

    Args:
        state (tuple(jnp.array, jnp.array, jnp.array)): previous masses, positions, and velocities of the simulation 
        dt (float): discrete time step 
        G (float): gravitational constant in units AU^3 * M_solar^-1 * yr^-2  
        epsilon (float): softening parameter

    Returns:
        tuple(jnp.array, jnp.array, jnp.array): 
            next leapfrog state for masses, positions, and velocities of the simulation 
    """
    masses, positions, velocities = state

    accelerations = compute_forces_vectorized(masses, positions, G, epsilon)
    velocities = velocities + 0.5 * dt * accelerations

    positions = positions + dt * velocities

    accelerations = compute_forces_vectorized(masses, positions, G, epsilon)
    velocities = velocities + 0.5 * dt * accelerations

    return masses, positions, velocities 