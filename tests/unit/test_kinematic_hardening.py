"""Unit tests for mixed isotropic + kinematic (Prager / Armstrong-Frederick) J2 hardening."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from jax_fem_am.domain.lifecycle import anneal_backstress
from jax_fem_am.materials.j2 import (
    PlasticState,
    equivalent_stress,
    radial_return,
    reset_on_remelt,
)

jax.config.update("jax_enable_x64", True)


def _uniaxial_step(eps_xx, state, young, nu, sy, H, beta, gamma=0.0, sat=jnp.inf):
    """Solve 1D uniaxial stress (sigma_yy = sigma_zz = 0) via Newton on transverse strain."""
    eps_t = -nu * eps_xx
    for _ in range(12):
        def s_yy(et):
            eps = jnp.diag(jnp.array([eps_xx, et, et]))
            upd = radial_return(
                strain=eps,
                thermal_strain=jnp.zeros((3, 3)),
                state=state,
                young=young,
                poisson=nu,
                yield_stress=sy,
                hardening=H,
                saturation=sat,
                kinematic_fraction=beta,
                kinematic_gamma=gamma,
            )
            return upd.stress[1, 1]

        val = float(s_yy(eps_t))
        if abs(val) < 1e-6:
            break
        deriv = float(jax.grad(s_yy)(eps_t))
        eps_t -= val / deriv
    eps = jnp.diag(jnp.array([eps_xx, eps_t, eps_t]))
    return radial_return(
        strain=eps,
        thermal_strain=jnp.zeros((3, 3)),
        state=state,
        young=young,
        poisson=nu,
        yield_stress=sy,
        hardening=H,
        saturation=sat,
        kinematic_fraction=beta,
        kinematic_gamma=gamma,
    )


class KinematicHardeningUnitTest(unittest.TestCase):
    def setUp(self):
        self.E = 200.0e9
        self.nu = 0.3
        self.sy = 600.0e6
        self.H = 20.0e9  # strong hardening to make Bauschinger shift unmistakable
        self.zero_state = PlasticState(
            eqp=jnp.asarray(0.0),
            eps_p=jnp.zeros((3, 3)),
            backstress=jnp.zeros((3, 3)),
        )

    def test_isotropic_bitwise_parity(self):
        eps = jnp.array([[0.012, 0.003, 0.0], [0.003, -0.004, 0.0], [0.0, 0.0, -0.003]])
        s_legacy = PlasticState(eqp=jnp.asarray(0.0), eps_p=jnp.zeros((3, 3)))
        u_iso = radial_return(
            strain=eps, thermal_strain=jnp.zeros((3, 3)), state=s_legacy,
            young=self.E, poisson=self.nu, yield_stress=self.sy, hardening=self.H,
            kinematic_fraction=0.0, kinematic_gamma=0.0,
        )
        u_zero = radial_return(
            strain=eps, thermal_strain=jnp.zeros((3, 3)), state=self.zero_state,
            young=self.E, poisson=self.nu, yield_stress=self.sy, hardening=self.H,
            kinematic_fraction=0.0, kinematic_gamma=0.0,
        )
        np.testing.assert_array_equal(np.asarray(u_iso.stress), np.asarray(u_zero.stress))
        np.testing.assert_array_equal(np.asarray(u_iso.delta_eqp), np.asarray(u_zero.delta_eqp))

    def test_monotonic_equivalence_and_exact_bauschinger_reversal(self):
        # Forward uniaxial tension to eps_xx = 0.02
        u_iso = _uniaxial_step(0.02, self.zero_state, self.E, self.nu, self.sy, self.H, beta=0.0)
        u_mix = _uniaxial_step(0.02, self.zero_state, self.E, self.nu, self.sy, self.H, beta=0.5)
        u_kin = _uniaxial_step(0.02, self.zero_state, self.E, self.nu, self.sy, self.H, beta=1.0)

        # Monotonic tension must match identically across beta in [0, 0.5, 1.0]
        s_iso = float(u_iso.stress[0, 0])
        s_mix = float(u_mix.stress[0, 0])
        s_kin = float(u_kin.stress[0, 0])
        p1 = float(u_iso.state.eqp)
        expected_sig = self.sy + self.H * p1
        self.assertAlmostEqual(s_iso, expected_sig, delta=1.0)
        self.assertAlmostEqual(s_mix, s_iso, delta=1.0)
        self.assertAlmostEqual(s_kin, s_iso, delta=1.0)

        # Check uniaxial backstress alpha_u = (3/2) * alpha_xx = beta * H * p1
        alpha_u_kin = 1.5 * float(u_kin.state.backstress[0, 0])
        self.assertAlmostEqual(alpha_u_kin, self.H * p1, delta=10.0)

        # Reverse load to eps_xx = 0.0 (elastic unloading + compressive reverse yielding)
        r_iso = _uniaxial_step(0.0, u_iso.state, self.E, self.nu, self.sy, self.H, beta=0.0)
        r_mix = _uniaxial_step(0.0, u_mix.state, self.E, self.nu, self.sy, self.H, beta=0.5)
        r_kin = _uniaxial_step(0.0, u_kin.state, self.E, self.nu, self.sy, self.H, beta=1.0)

        # Bauschinger effect: kinematic yields MUCH earlier in compression -> lower |sigma_xx|
        self.assertGreater(abs(float(r_iso.stress[0, 0])), abs(float(r_mix.stress[0, 0])) + 50e6)
        self.assertGreater(abs(float(r_mix.stress[0, 0])), abs(float(r_kin.stress[0, 0])) + 50e6)
        # Verify exact yield surface consistency on reversal for all three
        for beta, r in ((0.0, r_iso), (0.5, r_mix), (1.0, r_kin)):
            dev = r.stress - jnp.trace(r.stress) * jnp.eye(3) / 3.0
            alpha = r.state.backstress
            q_rel = float(equivalent_stress(dev - alpha))
            sy_iso = self.sy + (1.0 - beta) * self.H * float(r.state.eqp)
            self.assertAlmostEqual(q_rel, sy_iso, delta=100.0)

    def test_armstrong_frederick_nonproportional_consistency_and_tangent(self):
        beta, gamma = 0.8, 30.0
        # Step 1: shear + tension to build non-zero backstress
        eps1 = jnp.array([[0.010, 0.004, 0.0], [0.004, -0.003, 0.0], [0.0, 0.0, -0.002]])
        u1 = radial_return(
            strain=eps1, thermal_strain=jnp.zeros((3, 3)), state=self.zero_state,
            young=self.E, poisson=self.nu, yield_stress=self.sy, hardening=self.H,
            kinematic_fraction=beta, kinematic_gamma=gamma,
        )
        # Step 2: non-proportional rotation of strain tensor
        eps2 = jnp.array([[-0.006, -0.005, 0.004], [-0.005, 0.011, -0.002], [0.004, -0.002, -0.001]])
        u2 = radial_return(
            strain=eps2, thermal_strain=jnp.zeros((3, 3)), state=u1.state,
            young=self.E, poisson=self.nu, yield_stress=self.sy, hardening=self.H,
            kinematic_fraction=beta, kinematic_gamma=gamma,
        )
        # Exact yield consistency q(s - alpha) == sy_iso(eqp)
        dev2 = u2.stress - jnp.trace(u2.stress) * jnp.eye(3) / 3.0
        q_rel2 = float(equivalent_stress(dev2 - u2.state.backstress))
        sy_iso2 = self.sy + (1.0 - beta) * self.H * float(u2.state.eqp)
        self.assertAlmostEqual(q_rel2, sy_iso2, delta=1.0)
        # Backstress stays traceless and symmetric
        self.assertAlmostEqual(float(jnp.trace(u2.state.backstress)), 0.0, delta=1e-6)
        np.testing.assert_allclose(u2.state.backstress, u2.state.backstress.T, atol=1e-6)

        # Backstress norm bounded by C_kin / gamma (saturation)
        c_kin = beta * self.H
        alpha_sat = c_kin / gamma
        self.assertLess(float(equivalent_stress(u2.state.backstress)), alpha_sat * 1.0001)

        # Exact jacfwd tangent vs central finite difference + zero-strain NaN guard
        def stress_of_eps(e):
            return radial_return(
                strain=e, thermal_strain=jnp.zeros((3, 3)), state=u1.state,
                young=self.E, poisson=self.nu, yield_stress=self.sy, hardening=self.H,
                kinematic_fraction=beta, kinematic_gamma=gamma,
            ).stress

        jac_ad = np.asarray(jax.jacfwd(stress_of_eps)(eps2))
        self.assertTrue(np.all(np.isfinite(jac_ad)))
        h_fd = 1e-7
        d = jnp.array([[0.3, -0.2, 0.1], [-0.2, -0.1, 0.4], [0.1, 0.4, -0.2]])
        fd = np.asarray((stress_of_eps(eps2 + h_fd * d) - stress_of_eps(eps2 - h_fd * d)) / (2.0 * h_fd))
        ad_dir = np.tensordot(jac_ad, np.asarray(d), axes=([2, 3], [0, 1]))
        np.testing.assert_allclose(ad_dir, fd, rtol=1e-5, atol=1.0)

        # Zero strain (fresh stress-free powder) must produce finite AD tangent
        jac_zero = np.asarray(jax.jacfwd(
            lambda e: radial_return(
                strain=e, thermal_strain=jnp.zeros((3, 3)), state=self.zero_state,
                young=self.E, poisson=self.nu, yield_stress=self.sy, hardening=self.H,
                kinematic_fraction=beta, kinematic_gamma=gamma,
            ).stress
        )(jnp.zeros((3, 3))))
        self.assertTrue(np.all(np.isfinite(jac_zero)))

    def test_anneal_and_remelt_reset_backstress(self):
        bs = jnp.ones((2, 4, 3, 3)) * 120e6
        T = jnp.array([[[1300.0], [900.0], [1273.15], [500.0]], [[1000.0], [1400.0], [600.0], [1280.0]]])
        act = jnp.ones((2, 4, 1))
        out = anneal_backstress(bs, T, act, 1273.15)
        expected_zero = (T[..., 0] >= 1273.15)
        for c in range(2):
            for q in range(4):
                if expected_zero[c, q]:
                    np.testing.assert_array_equal(np.asarray(out[c, q]), 0.0)
                else:
                    np.testing.assert_array_equal(np.asarray(out[c, q]), 120e6)

        st = PlasticState(eqp=jnp.array([0.05, 0.02]), eps_p=jnp.ones((2, 3, 3)), backstress=jnp.ones((2, 3, 3)) * 50e6)
        st2 = reset_on_remelt(st, jnp.array([True, False]))
        np.testing.assert_array_equal(np.asarray(st2.backstress[0]), 0.0)
        np.testing.assert_array_equal(np.asarray(st2.backstress[1]), 50e6)


if __name__ == "__main__":
    unittest.main()
