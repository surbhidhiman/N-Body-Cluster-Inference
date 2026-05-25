from functools import partial

import jax 
import jax.numpy as jnp
from jax import lax

from src.simulate.energy import kinetic_energy, potential_energy, total_energy, energy_error, virial_ratio, virial_residual
from src.simulate.integrator import leapfrog_step 

jax.config.update("jax_enable_x64", True)


def get_diagnostics(masses, positions, velocities, G, E0):
    """ Calculate the diagnostics for the leapfrog simulation 

    Args:
        masses (jnp.array): array of size N for masses of the stars in cluster
        positions (jnp.array): array of shape N,3 for 3 dimensional positions
        velocities (jnp.array): array of shape N,3 for 3 dimensional velocities
        G (float): gravitational constant in units AU^3 * M_solar^-1 * yr^-2  
        E_0 (jnp float64): Initial energy in the cluster 

    Returns:
        dict: summary of energy diagnostics 
    """
    K = kinetic_energy(masses, velocities)
    V = potential_energy(G, masses, positions)
    E = total_energy(K, V)

    Q = virial_ratio(K, V)

    return {
        "positions": positions,
        "velocities": velocities,
        "kinetic_energy": K,
        "potential_energy": V,
        "total_energy": E,
        "energy_error": energy_error(E, E0),
        "virial_ratio": Q,
        "virial_residual": virial_residual(Q),
    }



@partial(jax.jit, static_argnames=("n_steps",))
def simulate(masses, positions, velocities, G, dt, n_steps, epsilon):
    """ Run a simulation of a single N body cluster for dt*n_steps amount of years

    Args:
        masses (jnp.array): array of size N for initial masses of the stars in cluster
        positions (jnp.array): array of shape N,3 for 3 dimensional initial positions
        velocities (jnp.array): array of shape N,3 for 3 dimensional initial velocities
        G (float): gravitational constant in units AU^3 * M_solar^-1 * yr^-2  
        dt (float): discrete time step 
        n_steps (int): number of timesteps 
        epsilon (float): softening parameter

    Returns:
        tuple(tuple, dict): final state and energy diagnostics of the simulation 
    """
    K0 = kinetic_energy(masses, velocities)
    V0 = potential_energy(G, masses, positions)
    E0 = total_energy(K0, V0)

    initial_state = (masses, positions, velocities)

    def scan_body(state, t):
        new_state = leapfrog_step(state, dt, G, epsilon)
        new_masses, new_positions, new_velocities = new_state

        diagnostics = get_diagnostics(
            new_masses,
            new_positions,
            new_velocities,
            G,
            E0,
        )

        return new_state, diagnostics

    final_state, diagnostics = lax.scan(
        scan_body,
        initial_state,
        xs=jnp.arange(n_steps)
    )

    return final_state, diagnostics
