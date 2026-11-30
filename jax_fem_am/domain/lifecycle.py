"""Pure update rules for mechanical birth, remelt and relaxation state."""

from __future__ import annotations

import jax.numpy as jnp


def anneal_eqp(eqp, T_quad, active_quad, annealing_temperature):
    """COMSOL Annealing: reset the hardening variable while T >= Ta.

    Applies to every active point (part and fixture, as COMSOL's Annealing
    subnode applies to the whole Plasticity domain). Only the equivalent
    plastic strain is reset; the plastic strain tensor, the stress-free
    reference and therefore the stress are left as they are, so a point whose
    stress exceeds the softened yield surface returns to it at the next
    mechanics solve.
    """
    eqp = jnp.asarray(eqp)
    hot = (jnp.asarray(active_quad) > 0.5) & (
        jnp.asarray(T_quad) >= float(annealing_temperature)
    )
    return jnp.where(hot, jnp.zeros_like(eqp), eqp)


def anneal_backstress(backstress, T_quad, active_quad, annealing_temperature):
    """Reset kinematic backstress tensor while T >= Ta (COMSOL Annealing parity)."""
    backstress = jnp.asarray(backstress)
    hot = (jnp.asarray(active_quad) > 0.5) & (
        jnp.asarray(T_quad) >= float(annealing_temperature)
    )
    if hot.ndim == backstress.ndim - 1 and hot.shape[-1] == 1:
        hot = hot[..., 0]
    while hot.ndim < backstress.ndim:
        hot = hot[..., None]
    return jnp.where(hot, jnp.zeros_like(backstress), backstress)


def effective_thermal_increment(dT, relaxation_managed):
    """Clip positive increments above a stress-relaxation reference.

    For managed material, ``T_ref`` is the relaxation temperature. Temperatures
    above it produce zero, not positive, elastic thermal strain; cooling below
    it retains the negative increment that drives shrinkage. Fixture material
    is left unchanged by setting ``relaxation_managed=False``.
    """
    dT = jnp.asarray(dT)
    managed = jnp.asarray(relaxation_managed, dtype=bool)
    return jnp.where(managed, jnp.minimum(dT, 0.0), dT)


def update_stress_free_reference(
    old_reference,
    total_strain,
    thermal_strain,
    plastic_strain,
    event_mask,
):
    """Capture the current configuration as stress free at lifecycle events.

    The decomposition is ``eps_e = eps - eps_ref - eps_th - eps_p``. Therefore
    ``eps_ref = eps - eps_th - eps_p`` makes the event configuration exactly
    stress free, including a delayed or below-relaxation-temperature event.
    """
    old_reference = jnp.asarray(old_reference)
    total_strain = jnp.asarray(total_strain)
    thermal_strain = jnp.asarray(thermal_strain)
    plastic_strain = jnp.asarray(plastic_strain)
    symmetric_total = 0.5 * (
        total_strain + jnp.swapaxes(total_strain, -1, -2)
    )
    symmetric_plastic = 0.5 * (
        plastic_strain + jnp.swapaxes(plastic_strain, -1, -2)
    )
    symmetric_thermal = 0.5 * (
        thermal_strain + jnp.swapaxes(thermal_strain, -1, -2)
    )
    target = symmetric_total - symmetric_thermal - symmetric_plastic
    mask = jnp.asarray(event_mask, dtype=bool)
    if mask.ndim == old_reference.ndim - 1 and mask.shape[-1] == 1:
        mask = mask[..., 0]
    while mask.ndim < old_reference.ndim:
        mask = mask[..., None]
    return jnp.where(mask, target, old_reference)
