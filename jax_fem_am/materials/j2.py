"""Small-strain associative J2 plasticity with capped isotropic hardening.

The six-component storage used by v05 is intentionally not exposed here.
The constitutive kernel uses symmetric 3x3 tensors, which avoids engineering-
shear conversion ambiguity at the solver boundary.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp


class PlasticState(NamedTuple):
    """Path-dependent state at one material point."""

    eqp: jnp.ndarray
    eps_p: jnp.ndarray
    backstress: jnp.ndarray | None = None


class J2Update(NamedTuple):
    """Stress and committed state returned by one radial-return operation."""

    stress: jnp.ndarray
    state: PlasticState
    delta_eqp: jnp.ndarray


class FlowCurve(NamedTuple):
    """Immutable rectangular flow-stress data used by JAX return maps."""

    temperatures: jnp.ndarray
    plastic_strains: jnp.ndarray
    stresses: jnp.ndarray


def _interpolate_clamped(x, knots, values):
    """Linearly interpolate one sorted axis with endpoint clamping."""
    x = jnp.clip(jnp.asarray(x), knots[0], knots[-1])
    upper = jnp.clip(
        jnp.searchsorted(
            knots,
            x,
            side="right",
            method="compare_all",
        ),
        1,
        knots.size - 1,
    )
    lower = upper - 1
    x0 = knots[lower]
    x1 = knots[upper]
    weight = (x - x0) / (x1 - x0)
    return values[lower] + weight * (values[upper] - values[lower])


def flow_stress_from_curve(
    temperature,
    equivalent_plastic_strain,
    temperatures,
    plastic_strains,
    flow_stresses,
):
    """Evaluate a rectangular temperature/plastic-strain flow-stress grid.

    Temperature interpolation and endpoint clamping match the Kaess/Abaqus
    material description. Plastic-strain endpoint clamping is an explicit
    solver assumption for values outside the frozen input curve.
    """
    temperatures = jnp.asarray(temperatures)
    plastic_strains = jnp.asarray(plastic_strains)
    flow_stresses = jnp.asarray(flow_stresses)
    stress_at_temperature = _interpolate_clamped(
        temperature,
        temperatures,
        flow_stresses,
    )
    return _interpolate_clamped(
        equivalent_plastic_strain,
        plastic_strains,
        stress_at_temperature,
    )


def equivalent_stress(stress):
    """Return von Mises equivalent stress for a symmetric 3x3 tensor.

    The sqrt is guarded at exactly zero deviatoric stress: d(sqrt)/dx is
    infinite at x=0, and both AD modes turn that into NaN (0*inf) for every
    quadrature point whose trial stress is exactly zero - e.g. freshly
    activated powder with zero thermal strain. The guard picks the physically
    correct elastic-branch subgradient (0) instead.
    """
    stress = jnp.asarray(stress)
    dev = stress - jnp.trace(stress, axis1=-2, axis2=-1)[..., None, None] * (
        jnp.eye(3) / 3.0
    )
    sq = 1.5 * jnp.sum(dev * dev, axis=(-2, -1))
    positive = sq > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, sq, 1.0)), 0.0)


def elastic_strain_from_stress(stress, young, poisson):
    """Invert isotropic Hooke elasticity for scalar or batched SI inputs."""
    stress = 0.5 * (
        jnp.asarray(stress) + jnp.swapaxes(jnp.asarray(stress), -1, -2)
    )
    young = jnp.asarray(young)
    poisson = jnp.asarray(poisson)
    while young.ndim < stress.ndim:
        young = young[..., None]
    while poisson.ndim < stress.ndim:
        poisson = poisson[..., None]
    trace = jnp.trace(stress, axis1=-2, axis2=-1)[..., None, None]
    return (
        (1.0 + poisson) * stress / young
        - poisson * trace * jnp.eye(3) / young
    )


def _plastic_increment(q_trial, eqp_old, shear, yield0, hardening, saturation):
    """Solve the piecewise-linear consistency equation exactly."""
    three_mu = 3.0 * shear
    linear_yield_old = yield0 + hardening * eqp_old
    finite_cap = jnp.isfinite(saturation)
    current_yield = jnp.where(
        finite_cap, jnp.minimum(linear_yield_old, saturation), linear_yield_old
    )

    linear_delta = jnp.maximum(
        (q_trial - linear_yield_old) / (three_mu + hardening), 0.0
    )
    safe_hardening = jnp.where(hardening > 0.0, hardening, 1.0)
    cap_eqp = (saturation - yield0) / safe_hardening
    saturation_delta = jnp.maximum((q_trial - saturation) / three_mu, 0.0)

    has_linear_cap = finite_cap & (hardening > 0.0) & (saturation > yield0)
    crosses_cap = eqp_old + linear_delta > cap_eqp
    capped_delta = jnp.where(crosses_cap, saturation_delta, linear_delta)

    constant_yield = jnp.where(finite_cap, jnp.minimum(yield0, saturation), yield0)
    constant_delta = jnp.maximum((q_trial - constant_yield) / three_mu, 0.0)
    no_linear_hardening = finite_cap & ~has_linear_cap
    delta = jnp.where(
        has_linear_cap,
        capped_delta,
        jnp.where(no_linear_hardening, constant_delta, linear_delta),
    )
    return jnp.where(q_trial > current_yield, delta, 0.0)


def _plastic_increment_from_curve(
    q_trial,
    eqp_old,
    shear,
    temperature,
    flow_curve,
    saturation,
):
    """Solve a monotone piecewise-linear consistency equation exactly."""
    three_mu = 3.0 * shear
    stresses = _interpolate_clamped(
        temperature,
        flow_curve.temperatures,
        flow_curve.stresses,
    )
    strains = flow_curve.plastic_strains
    consistency_knots = three_mu * strains + stresses
    target = q_trial + three_mu * eqp_old

    upper = jnp.clip(
        jnp.searchsorted(
            consistency_knots,
            target,
            side="left",
            method="compare_all",
        ),
        1,
        strains.size - 1,
    )
    lower = upper - 1
    segment_fraction = (
        (target - consistency_knots[lower])
        / (consistency_knots[upper] - consistency_knots[lower])
    )
    segment_root = strains[lower] + segment_fraction * (
        strains[upper] - strains[lower]
    )
    below_root = (target - stresses[0]) / three_mu
    beyond_root = (target - stresses[-1]) / three_mu
    raw_root = jnp.where(
        target < consistency_knots[0],
        below_root,
        jnp.where(
            target > consistency_knots[-1],
            beyond_root,
            segment_root,
        ),
    )
    raw_root = jnp.maximum(raw_root, eqp_old)

    current_curve_yield = flow_stress_from_curve(
        temperature,
        eqp_old,
        flow_curve.temperatures,
        flow_curve.plastic_strains,
        flow_curve.stresses,
    )
    finite_cap = jnp.isfinite(saturation)
    safe_cap = jnp.where(finite_cap, saturation, 0.0)
    current_yield = jnp.where(
        finite_cap,
        jnp.minimum(current_curve_yield, safe_cap),
        current_curve_yield,
    )
    cap_root = (target - safe_cap) / three_mu
    cap_root_yield = flow_stress_from_curve(
        temperature,
        cap_root,
        flow_curve.temperatures,
        flow_curve.plastic_strains,
        flow_curve.stresses,
    )
    use_cap = (
        finite_cap
        & (cap_root >= eqp_old)
        & (cap_root_yield >= safe_cap)
    )
    effective_root = jnp.where(use_cap, cap_root, raw_root)
    delta = jnp.maximum(effective_root - eqp_old, 0.0)
    return jnp.where(q_trial > current_yield, delta, 0.0)


def _plastic_increment_mixed_linear(
    q_trial, eqp_old, shear, yield0, h_iso, c_kin, saturation
):
    """Exact closed-form increment for linear mixed isotropic + Prager kinematic hardening.

    Yield condition: q(s - alpha) = sigma_y_iso(eqp) where
      sigma_y_iso(eqp) = min(yield0 + h_iso * eqp, saturation)
      alpha_{n+1} = alpha_n + (2/3) * c_kin * delta_eps_p
    Reduces identically to _plastic_increment when c_kin == 0.
    """
    three_mu_plus_c = 3.0 * shear + c_kin
    linear_yield_old = yield0 + h_iso * eqp_old
    finite_cap = jnp.isfinite(saturation)
    current_yield = jnp.where(
        finite_cap, jnp.minimum(linear_yield_old, saturation), linear_yield_old
    )

    linear_delta = jnp.maximum(
        (q_trial - linear_yield_old) / (three_mu_plus_c + h_iso), 0.0
    )
    safe_h_iso = jnp.where(h_iso > 0.0, h_iso, 1.0)
    cap_eqp = (saturation - yield0) / safe_h_iso
    saturation_delta = jnp.maximum(
        (q_trial - saturation) / three_mu_plus_c, 0.0
    )

    has_linear_cap = finite_cap & (h_iso > 0.0) & (saturation > yield0)
    crosses_cap = eqp_old + linear_delta > cap_eqp
    capped_delta = jnp.where(crosses_cap, saturation_delta, linear_delta)

    constant_yield = jnp.where(finite_cap, jnp.minimum(yield0, saturation), yield0)
    constant_delta = jnp.maximum(
        (q_trial - constant_yield) / three_mu_plus_c, 0.0
    )
    no_linear_hardening = finite_cap & ~has_linear_cap
    delta = jnp.where(
        has_linear_cap,
        capped_delta,
        jnp.where(no_linear_hardening, constant_delta, linear_delta),
    )
    return jnp.where(q_trial > current_yield, delta, 0.0)


def _plastic_increment_af(
    dev_trial,
    alpha_old,
    eqp_old,
    shear,
    yield0,
    h_iso,
    c_kin,
    gamma_kin,
    saturation,
):
    """Exact backward-Euler increment for mixed isotropic + Armstrong-Frederick kinematic hardening.

    Solves the scalar consistency equation:
      g(dp) = q(dev_trial - theta(dp) * alpha_old)
              - sigma_y_iso(eqp_old + dp)
              - (3*mu + theta(dp) * c_kin) * dp = 0
    where theta(dp) = 1 / (1 + gamma_kin * dp).
    Uses 10 fixed safeguarded Newton steps (AD-safe for jax.jacfwd, zero NaN on elastic points).
    """
    three_mu = 3.0 * shear
    xi0 = dev_trial - alpha_old
    q0 = equivalent_stress(xi0)
    linear_yield_old = yield0 + h_iso * eqp_old
    finite_cap = jnp.isfinite(saturation)
    current_yield = jnp.where(
        finite_cap, jnp.minimum(linear_yield_old, saturation), linear_yield_old
    )
    is_plastic = q0 > current_yield

    # Closed-form gamma=0 solution is an accurate, strictly nonnegative initial guess
    dp_init = _plastic_increment_mixed_linear(
        q0, eqp_old, shear, yield0, h_iso, c_kin, saturation
    )

    def newton_step(dp):
        theta = 1.0 / (1.0 + gamma_kin * dp)
        xi = dev_trial - theta * alpha_old
        sq = 1.5 * jnp.sum(xi * xi)
        pos = sq > 0.0
        q_xi = jnp.where(pos, jnp.sqrt(jnp.where(pos, sq, 1.0)), 0.0)
        q_safe = jnp.where(pos, q_xi, 1.0)
        dq_ddp = jnp.where(
            pos,
            1.5 * gamma_kin * theta * theta * jnp.sum(xi * alpha_old) / q_safe,
            0.0,
        )
        lin_y = yield0 + h_iso * (eqp_old + dp)
        capped = finite_cap & (lin_y >= saturation)
        sig_y = jnp.where(capped, saturation, lin_y)
        dsig_y = jnp.where(capped, 0.0, h_iso)
        g = q_xi - sig_y - (three_mu + theta * c_kin) * dp
        dg = dq_ddp - dsig_y - three_mu - c_kin * theta * theta
        # Guard slope strictly negative to guarantee well-posed Newton step
        dg_safe = jnp.minimum(dg, -0.1 * three_mu)
        dp_next = jnp.maximum(dp - g / dg_safe, 0.0)
        return jnp.where(is_plastic, dp_next, 0.0)

    dp = dp_init
    for _ in range(10):
        dp = newton_step(dp)
    return jnp.where(is_plastic, dp, 0.0)


def radial_return(
    *,
    strain,
    thermal_strain,
    state: PlasticState,
    young,
    poisson,
    yield_stress,
    hardening,
    saturation=jnp.inf,
    temperature=None,
    flow_curve=None,
    flow_curve_active=True,
    kinematic_fraction=0.0,
    kinematic_gamma=0.0,
):
    """Return stress and committed state for one total-strain increment.

    Parameters are SI scalars and require young > 0, hardening >= 0 and
    -1 < poisson < 0.5. An infinite saturation value disables the cap. When
    ``flow_curve`` is provided, its piecewise-linear consistency equation
    replaces the scalar yield/hardening pair and ``temperature`` is required.
    When ``kinematic_fraction`` > 0 (beta in (0, 1]), total hardening is split
    into isotropic ``(1 - beta) * hardening`` and kinematic ``beta * hardening``
    (Prager linear when ``kinematic_gamma == 0``, Armstrong-Frederick nonlinear
    when ``kinematic_gamma > 0``).
    """
    strain = 0.5 * (jnp.asarray(strain) + jnp.asarray(strain).T)
    thermal_strain = 0.5 * (
        jnp.asarray(thermal_strain) + jnp.asarray(thermal_strain).T
    )
    eps_e_trial = strain - thermal_strain - state.eps_p
    shear = young / (2.0 * (1.0 + poisson))
    lame = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    trial = lame * jnp.trace(eps_e_trial) * jnp.eye(3) + 2.0 * shear * eps_e_trial
    hydro = jnp.trace(trial) * jnp.eye(3) / 3.0
    dev_trial = trial - hydro

    use_kinematic = bool(kinematic_fraction > 0.0)
    if not use_kinematic:
        q_trial = equivalent_stress(trial)
        scalar_delta_eqp = _plastic_increment(
            q_trial,
            state.eqp,
            shear,
            yield_stress,
            hardening,
            saturation,
        )
        if flow_curve is None:
            delta_eqp = scalar_delta_eqp
        else:
            if temperature is None:
                raise ValueError(
                    "temperature is required when flow_curve is provided"
                )
            curve_delta_eqp = _plastic_increment_from_curve(
                q_trial,
                state.eqp,
                shear,
                temperature,
                flow_curve,
                saturation,
            )
            delta_eqp = jnp.where(
                flow_curve_active,
                curve_delta_eqp,
                scalar_delta_eqp,
            )
        # Guard the plastic correction with where() on BOTH the primal and the
        # denominator: q_trial can be exactly zero (fresh stress-free material),
        # and a subnormal floor like finfo.tiny underflows to zero when the AD
        # chain squares it (d(1/q)/du ~ q_dot/q^2), turning the whole jacobian
        # row into NaN. In the plastic branch q_trial >= yield >> 0, so using
        # q_trial itself as the divisor is safe there.
        is_plastic_step = delta_eqp > 0.0
        q_div = jnp.where(is_plastic_step, q_trial, 1.0)
        scale = jnp.where(
            is_plastic_step,
            jnp.clip(1.0 - 3.0 * shear * delta_eqp / q_div, 0.0, 1.0),
            1.0,
        )
        delta_eps_p = jnp.where(
            is_plastic_step, 1.5 * delta_eqp / q_div, 0.0
        ) * dev_trial
        new_state = PlasticState(
            eqp=state.eqp + delta_eqp,
            eps_p=state.eps_p + delta_eps_p,
            backstress=state.backstress,
        )
        return J2Update(
            stress=hydro + scale * dev_trial,
            state=new_state,
            delta_eqp=delta_eqp,
        )

    # Mixed isotropic + kinematic (Prager or Armstrong-Frederick) return map
    beta = float(kinematic_fraction)
    gamma = float(kinematic_gamma)
    h_iso = (1.0 - beta) * hardening
    c_kin = beta * hardening
    alpha_old = (
        jnp.zeros((3, 3), dtype=dev_trial.dtype)
        if state.backstress is None
        else state.backstress
    )
    if gamma > 0.0:
        delta_eqp = _plastic_increment_af(
            dev_trial,
            alpha_old,
            state.eqp,
            shear,
            yield_stress,
            h_iso,
            c_kin,
            gamma,
            saturation,
        )
        theta = 1.0 / (1.0 + gamma * delta_eqp)
    else:
        xi_trial = dev_trial - alpha_old
        q_xi_trial = equivalent_stress(xi_trial)
        delta_eqp = _plastic_increment_mixed_linear(
            q_xi_trial,
            state.eqp,
            shear,
            yield_stress,
            h_iso,
            c_kin,
            saturation,
        )
        theta = 1.0

    is_plastic_step = delta_eqp > 0.0
    xi_eff = dev_trial - theta * alpha_old
    q_xi = equivalent_stress(xi_eff)
    q_div = jnp.where(is_plastic_step, q_xi, 1.0)
    flow_factor = jnp.where(is_plastic_step, delta_eqp / q_div, 0.0)
    delta_eps_p = 1.5 * flow_factor * xi_eff
    dev_new = dev_trial - 3.0 * shear * flow_factor * xi_eff
    alpha_new = jnp.where(
        is_plastic_step,
        theta * (alpha_old + c_kin * flow_factor * xi_eff),
        alpha_old,
    )
    new_state = PlasticState(
        eqp=state.eqp + delta_eqp,
        eps_p=state.eps_p + delta_eps_p,
        backstress=alpha_new,
    )
    return J2Update(
        stress=hydro + dev_new,
        state=new_state,
        delta_eqp=delta_eqp,
    )


def reset_on_remelt(state: PlasticState, remelted):
    """Reset hardening, plastic strain, and backstress at remelted quadrature points."""
    remelted = jnp.asarray(remelted, dtype=bool)
    backstress = (
        None
        if state.backstress is None
        else jnp.where(remelted[..., None, None], 0.0, state.backstress)
    )
    return PlasticState(
        eqp=jnp.where(remelted, 0.0, state.eqp),
        eps_p=jnp.where(remelted[..., None, None], 0.0, state.eps_p),
        backstress=backstress,
    )
