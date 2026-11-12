"""alpha_table_mode: the default leaves the expansion coefficient untouched; total_mean (ABAQUS semantics) gives
coefficient * (T - T_ref) == eps(T) - eps(T_ref) with eps(theta) = alpha_mean(theta) * (theta - theta0)."""
import types

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as onp  # noqa: E402
import pytest  # noqa: E402

from jax_fem_am.materials.phases import thermal_expansion_alpha  # noqa: E402
from jax_fem_am.materials.tables import PropertyTable  # noqa: E402

THETA0 = 293.15
A, B = 11.8e-6, 4.4e-9          # eps = A (t - t0) + B (t - t0)^2  ->  alpha_mean = A + B (t - t0), linear in t


def eps(t):
    return A * (t - THETA0) + B * (t - THETA0) ** 2


@pytest.fixture()
def table(tmp_path):
    p = tmp_path / "alpha_mean.csv"
    T = onp.linspace(250.0, 1600.0, 28)
    with open(p, "w") as f:
        f.write("T,value,source\n")
        for t in T:
            f.write("%.6f,%.17g,test\n" % (t, A + B * (t - THETA0)))
    return {"alpha": PropertyTable(str(p))}


def args(mode="total_mean", theta0=THETA0):
    return types.SimpleNamespace(alpha_table_mode=mode, alpha_reference_temperature=theta0, alpha=1.2e-5)


def test_default_mode_returns_the_input_unchanged(table):
    a = jnp.asarray(onp.random.default_rng(0).uniform(1e-5, 2e-5, (7, 8)))
    T = jnp.full((7, 8), 900.0)
    out = thermal_expansion_alpha(a, T, T - 100.0, args("instantaneous"), table)
    assert out is a
    no_mode = types.SimpleNamespace(alpha=1.2e-5)
    assert thermal_expansion_alpha(a, T, T - 100.0, no_mode, table) is a


def test_total_mean_reproduces_the_free_strain_difference_for_any_reference(table):
    rng = onp.random.default_rng(1)
    T = jnp.asarray(rng.uniform(300.0, 1500.0, (50, 8)))
    Tref = jnp.asarray(rng.choice([347.05, 1273.15, 600.0], size=(50, 8)))
    a = jnp.ones((50, 8))
    got = thermal_expansion_alpha(a, T, Tref, args(), table) * (T - Tref)
    onp.testing.assert_allclose(onp.asarray(got), eps(onp.asarray(T)) - eps(onp.asarray(Tref)), rtol=1e-11, atol=1e-16)


def test_total_mean_uses_the_tangent_at_the_reference_when_t_equals_t_ref(table):
    Tref = jnp.asarray([[347.05, 1273.15]])
    out = thermal_expansion_alpha(jnp.ones((1, 2)), Tref, Tref, args(), table)
    tangent = A + 2.0 * B * (onp.asarray(Tref) - THETA0)
    onp.testing.assert_allclose(onp.asarray(out), tangent, rtol=1e-10)


def test_phase_zeros_are_kept(table):
    a = jnp.asarray([[0.0, 1.0, 0.0, 2.0]])
    T = jnp.full((1, 4), 800.0)
    out = onp.asarray(thermal_expansion_alpha(a, T, jnp.full((1, 4), 1273.15), args(), table))
    assert out[0, 0] == 0.0 and out[0, 2] == 0.0
    assert out[0, 1] > 0.0 and out[0, 1] == out[0, 3]


def test_total_mean_requires_the_reference_temperature(table):
    with pytest.raises(ValueError, match="alpha_reference_temperature"):
        thermal_expansion_alpha(jnp.ones((1, 1)), jnp.ones((1, 1)), jnp.ones((1, 1)), args(theta0=None), table)
    with pytest.raises(ValueError, match="unknown alpha_table_mode"):
        thermal_expansion_alpha(jnp.ones((1, 1)), jnp.ones((1, 1)), jnp.ones((1, 1)), args(mode="tangent"), table)
