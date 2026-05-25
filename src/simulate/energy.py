import jax.numpy as jnp
from jax import vmap


def kinetic_energy(m, v): 
    """ Calculate the total kinetic energy of cluster of N particles 

    Args:
        m (jnp.array): array of size N for masses of the stars in cluster
        v (jnp.array): array of shape N,3 for 3 dimensional velocities

    Returns:
        jnp float64: total kinetic enery of the cluster 
    """
    vel_square = jnp.sum(v * v, axis=1)
    return jnp.sum(0.5 * m * vel_square)


def kinetic_energy_per_particle(m, v):
    """ Calculate the kinetic energy of cluster of N particles 

    Args:
        m (jnp.array): array of size N for masses of the stars in cluster
        v (jnp.array): array of shape N,3 for 3 dimensional velocities

    Returns:
        jnp.array: kinetic energy per particle 
    """
    vel_square = jnp.sum(v * v, axis=1)
    return 0.5 * m * vel_square


def potential_energy(G, m, r): 
    """ Calculate the total potential energy of cluster of N particles 

    Args:
        G (float): gravitational constant in units AU^3 * M_solar^-1 * yr^-2  
        m (jnp.array): array of size N for masses of the stars in cluster
        r (jnp.array): array of shape N,3 for 3 dimensional positions

    Returns:
        jnp float64: total potential enery of the cluster 
    """
    def pair_energy(i, j):
        delta_r = r[i] - r[j]
        distance = jnp.sqrt(jnp.dot(delta_r, delta_r))
        return -G * m[i] * m[j] / distance

    N = m.shape[0]
    i_idx, j_idx = jnp.triu_indices(N, k=1)
    V = vmap(pair_energy)(i_idx, j_idx)
    return jnp.sum(V)


def potential_energy_per_particle(G, m, r, epsilon=0.0):
    """ Calculate the  potential energy of cluster of N particles 

    Args:
        G (float): gravitational constant in units AU^3 * M_solar^-1 * yr^-2  
        m (jnp.array): array of size N for masses of the stars in cluster
        r (jnp.array): array of shape N,3 for 3 dimensional positions

    Returns:
        jnp.array: potential enery of the cluster 
    """
    delta_r = r[:, None, :] - r[None, :, :] 

    dist2 = jnp.sum(delta_r * delta_r, axis=-1) 
    dist = jnp.sqrt(dist2 + epsilon**2) 

    pairwise_V = -G * m[:, None] * m[None, :] / dist

    N = m.shape[0]
    mask = ~jnp.eye(N, dtype=bool)

    pairwise_V = jnp.where(mask, pairwise_V, 0.0)
    return 0.5 * jnp.sum(pairwise_V, axis=1)


def total_energy(K_E, V_E):
    """ Calculate the total energy of the cluster 

    Args:
        K_E (jnp float64): Kinetic energy within the cluster 
        V_E (jnp float64): Potential energy within the cluster 

    Returns:
        jnp float64: total energy in the cluster 
    """
    return K_E + V_E


def energy_error(E_tot, E_0): 
    """ Calculate the relative energy error 

    Args:
        E_tot (jnp.array): Total energy in the cluster 
        E_0 (jnp float64): Initial energy in the cluster 

    Returns:
        jnp float64: relative energy error 
    """
    return (E_tot - E_0) / jnp.abs(E_0)


def virial_ratio(K_E, V_E):
    """ Calculate the virial energy ratio in the cluster 

    Args:
        K_E (jnp float64): Kinetic energy within the cluster 
        V_E (jnp float64): Potential energy within the cluster 

    Returns:
        jnp float64: virial ratio 
    """
    return 2 * K_E / jnp.abs(V_E)


def virial_residual(Q): 
    """ Calculate the virial residual of the cluster energies

    Args:
        Q (jnp float64): Virial ratio 

    Returns:
        jnp float64: virial residual
    """
    return jnp.abs(Q - 1)