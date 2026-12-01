"""Unit tests for hybrid M-A2 + M-B overhang layer detection and schedule generation."""

import unittest
import numpy as np

from jax_fem_am.process.hybrid import (
    build_hybrid_layer_schedule,
    detect_overhang_layers,
    estimate_overmelt_flash_power,
    parse_flash_layers,
)


class HybridOverhangTest(unittest.TestCase):
    def test_parse_flash_layers(self):
        self.assertEqual(parse_flash_layers(None, 10), set())
        self.assertEqual(parse_flash_layers("none", 10), set())
        self.assertEqual(parse_flash_layers("2-4,8,10-12", 10), {2, 3, 4, 8, 10})
        with self.assertRaises(ValueError):
            parse_flash_layers("5-3", 10)

    def test_detect_overhang_on_L_bridge_mesh(self):
        # 4x1x4 HEX8 grid:
        #   iz=0 (z in [0,1]): SUBSTRATE across ix=0..3
        #   iz=1 (z in [1,2], layer 1): solid leg at ix=0..1, permanent POWDER at ix=2..3 -> 0% overhang!
        #   iz=2 (z in [2,3], layer 2): solid bridge across ix=0..3 (ix=2..3 sit over POWDER!) -> 50% overhang!
        #   iz=3 (z in [3,4], layer 3): solid bulk across ix=0..3 (all sit over layer 2 solid!) -> 0% overhang!
        nx, ny, nz = 4, 1, 4
        pts = np.array([(i, j, k) for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1)], dtype=float)

        def nid(i, j, k):
            return k * (nx + 1) * (ny + 1) + j * (nx + 1) + i

        cells, sub, powd, lay_id = [], [], [], []
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    cells.append([
                        nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                        nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1),
                    ])
                    is_sub = (k == 0)
                    is_pow = (k == 1 and i >= 2)
                    sub.append(is_sub)
                    powd.append(is_pow)
                    lay_id.append(0 if (is_sub or is_pow) else k)

        cells = np.asarray(cells, dtype=np.int64)
        cents = pts[cells].mean(axis=1)
        flash_layers, diag = detect_overhang_layers(
            cells,
            cents,
            np.asarray(lay_id),
            np.asarray(sub),
            np.zeros(len(cells), dtype=bool),
            np.asarray(powd),
            num_layers=3,
            overhang_threshold=0.05,
            buffer_layers=1,
        )
        # Layer 1: 0% overhang (on substrate); Layer 2: 50% overhang (downskin!); Layer 3: buffer above L2
        self.assertEqual([d["detected_downskin"] for d in diag], [False, True, False])
        self.assertAlmostEqual(diag[1]["overhang_frac"], 0.5, places=6)
        self.assertEqual(flash_layers, {2, 3})

        # Buffer=0 -> only Layer 2
        flash0, _ = detect_overhang_layers(
            cells, cents, np.asarray(lay_id), np.asarray(sub),
            np.zeros(len(cells), dtype=bool), np.asarray(powd),
            num_layers=3, overhang_threshold=0.05, buffer_layers=0,
        )
        self.assertEqual(flash0, {2})

        # Without explicit substrate cells, Layer 1 sits on the build-plate BC and is not flagged as overhang
        no_sub_mask = ~np.asarray(sub)
        flash_nosub, diag_nosub = detect_overhang_layers(
            cells[no_sub_mask],
            cents[no_sub_mask],
            np.asarray(lay_id)[no_sub_mask],
            np.zeros(int(no_sub_mask.sum()), dtype=bool),
            np.zeros(int(no_sub_mask.sum()), dtype=bool),
            np.asarray(powd)[no_sub_mask],
            num_layers=3,
            overhang_threshold=0.05,
            buffer_layers=0,
        )
        self.assertEqual([d["detected_downskin"] for d in diag_nosub], [False, True, False])
        self.assertEqual(flash_nosub, {2})

    def test_build_hybrid_schedule(self):
        rows = build_hybrid_layer_schedule(
            [1e-4, 2e-4, 3e-4],
            flash_layers={2},
            center_xy=(0.0, 0.0),
            flash_power_w=1.0e9,
            n_flash_steps=4,
            n_cool_ma2=3,
            n_cool_flash=5,
            n_cool_final=4,
        )
        l1 = [r for r in rows if r[6] == 1]
        l2 = [r for r in rows if r[6] == 2]
        l3 = [r for r in rows if r[6] == 3]
        self.assertEqual(len(l1), 1 + 3)
        self.assertEqual(len(l2), 4 + 5)
        self.assertEqual(len(l3), 1 + 4)
        self.assertAlmostEqual(l1[0][5], 1e-6)
        self.assertAlmostEqual(l2[0][5], 1e9)
        self.assertAlmostEqual(l3[0][5], 1e-6)

    def test_estimate_overmelt_flash_power_physics_scaling(self):
        # IN625 m1 baseline (100 um slab, t_flash=2 ms, A=0.62, T0=347.05 K) -> should land near 1.15 GW
        in625 = estimate_overmelt_flash_power(
            rho_powder=4395.6,
            rho_solid=8453.0,
            t_initial=347.05,
            t_solidus=1552.0,
            t_liquidus=1630.0,
            latent_heat=259000.0,
            absorptivity=0.62,
            beam_radius=1.0,
            source_depth=1.0e-4,
            layer_thickness=1.0e-4,
            flash_time_s=2.0e-3,
            cp_solid=540.0,
            cp_liquid=663.0,
            k_solid=20.0,
        )
        self.assertGreater(in625["power_w"], 1.05e9)
        self.assertLess(in625["power_w"], 1.25e9)
        self.assertGreater(in625["overmelt_margin"], 1.15)

        # Exact inverse scaling with absorptivity
        half_A = estimate_overmelt_flash_power(
            rho_powder=4395.6,
            rho_solid=8453.0,
            t_initial=347.05,
            t_solidus=1552.0,
            t_liquidus=1630.0,
            latent_heat=259000.0,
            absorptivity=0.31,
            beam_radius=1.0,
            source_depth=1.0e-4,
            layer_thickness=1.0e-4,
            flash_time_s=2.0e-3,
            cp_solid=540.0,
            cp_liquid=663.0,
            k_solid=20.0,
        )
        self.assertAlmostEqual(half_A["power_w"] / in625["power_w"], 2.0, places=6)

        # Higher preheat requires strictly less flash power
        hot_plate = estimate_overmelt_flash_power(
            rho_powder=4395.6,
            rho_solid=8453.0,
            t_initial=523.15,
            t_solidus=1552.0,
            t_liquidus=1630.0,
            latent_heat=259000.0,
            absorptivity=0.62,
            beam_radius=1.0,
            source_depth=1.0e-4,
            layer_thickness=1.0e-4,
            flash_time_s=2.0e-3,
            cp_solid=540.0,
            cp_liquid=663.0,
            k_solid=20.0,
        )
        self.assertLess(hot_plate["power_w"], in625["power_w"])

        # Thicker 200 um slab requires strictly more flash power than 100 um slab
        thick_200 = estimate_overmelt_flash_power(
            rho_powder=4395.6,
            rho_solid=8453.0,
            t_initial=347.05,
            t_solidus=1552.0,
            t_liquidus=1630.0,
            latent_heat=259000.0,
            absorptivity=0.62,
            beam_radius=1.0,
            source_depth=2.0e-4,
            layer_thickness=2.0e-4,
            flash_time_s=2.0e-3,
            cp_solid=540.0,
            cp_liquid=663.0,
            k_solid=20.0,
        )
        self.assertGreater(thick_200["power_w"], 1.5 * in625["power_w"])
        self.assertLess(thick_200["power_w"], 2.0 * in625["power_w"])


if __name__ == "__main__":
    unittest.main()
