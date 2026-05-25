import jax.numpy as jnp

from src.simulate.constants import G
from src.simulate.energy import kinetic_energy_per_particle, potential_energy_per_particle, total_energy


def get_bounded_stars(final_state): 
    """ Calculate the number of stars that remain gravitationally bound in the cluster 

    Args:
        final_state (tuple(jnp.array, jnp.array, jnp.array)): final masses, velocities, positions 

    Returns:
        jnp.array: boolean mask of stars that are gravitationally bound 
    """

    masses, positions, velocities = final_state

    K_E = kinetic_energy_per_particle(masses, velocities)
    V_E = potential_energy_per_particle(G, masses, positions) 

    E_tot = total_energy(K_E, V_E)

    return jnp.array([idx for idx,E in enumerate(E_tot) if E<0], dtype=jnp.int32)



def calc_f_bound(final_state, bounded_stars): # bound mass fraction 
    """ Calculate the fraction of stars that are bounded 

    Args:
        final_state (tuple(jnp.array, jnp.array, jnp.array)): final masses, velocities, positions 
        bounded_stars (jnp.array): boolean mask of stars that are gravitationally bound 

    Returns:
        float: fraction of stars in the cluster that are gravitationally bound summary stat
    """

    masses, _, _ = final_state

    M_tot = float(jnp.sum(masses))
    M_bounded = float(jnp.sum(masses[bounded_stars])) 

    return M_bounded/M_tot



def calc_sigma_v(final_state, bounded_stars): # velocity dispersion 
    """ Calculate the velocity dispersion in the cluster 

    Args:
        final_state (tuple(jnp.array, jnp.array, jnp.array)): final masses, velocities, positions 
        bounded_stars (jnp.array): boolean mask of stars that are gravitationally bound 

    Returns:
        float: velocity dispersion of bounded stars in the cluster summary stat
    """

    _, _, velocities = final_state

    bounded_v = velocities[bounded_stars]

    # internal velocity
    v_com = jnp.mean(bounded_v, axis=0) 
    v_rel = bounded_v - v_com 

    sigma2 = jnp.mean(jnp.sum(v_rel**2, axis=1))
    return float(jnp.sqrt(sigma2)) 


def calc_r_h(final_state, bounded_stars): # half mass radius 
    """ Half mass radius of stars that are bounded in the cluster 

    Args:
        final_state (tuple(jnp.array, jnp.array, jnp.array)): final masses, velocities, positions 
        bounded_stars (jnp.array): boolean mask of stars that are gravitationally bound 

    Returns:
        float: half mass radius summary stat
    """

    _, positions, _ = final_state

    bounded_r = positions[bounded_stars]
    com = jnp.mean(bounded_r, axis=0)  
    rel_pos = bounded_r - com   

    distance_from_com = jnp.sqrt(jnp.sum(rel_pos**2, axis=1))
    return float(jnp.median(distance_from_com)) 