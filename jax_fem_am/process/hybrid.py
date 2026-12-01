"""Hybrid M-A2 (born-hot bulk) + M-B (local-impedance volumetric flash) layer scheduler.

Automatically detects downskin / overhang layers directly from mesh geometry
(part cells whose lower faces sit on permanent powder or exterior void rather
than solid substrate/support or the preceding part layer) and marks them for
local-impedance volumetric flash (M-B), while keeping solid-supported bulk
layers on fast born-hot activation (M-A2).
"""

from __future__ import annotations

import math
import numpy as onp

from jax_fem_am.process.activation import shared_node_cell_pairs


def _unpack_table(table):
    if table is None:
        return None
    if hasattr(table, "T") and hasattr(table, "values"):
        return onp.asarray(table.T, dtype=onp.float64), onp.asarray(table.values, dtype=onp.float64)
    xs, ys = table
    return onp.asarray(xs, dtype=onp.float64), onp.asarray(ys, dtype=onp.float64)


def _table_mean(table, t_lo: float, t_hi: float, fallback: float) -> float:
    """Trapezoidal average of a (T, val) table or PropertyTable over [t_lo, t_hi]."""
    unpacked = _unpack_table(table)
    if unpacked is None:
        return float(fallback)
    xs, ys = unpacked
    if xs.size == 0 or t_hi <= t_lo:
        return float(fallback)
    grid = onp.linspace(float(t_lo), float(t_hi), 65)
    vals = onp.interp(grid, xs, ys)
    return float(onp.trapezoid(vals, grid) / (t_hi - t_lo))


def estimate_overmelt_flash_power(
    *,
    rho_powder: float,
    rho_solid: float,
    t_initial: float,
    t_solidus: float,
    t_liquidus: float,
    latent_heat: float,
    absorptivity: float,
    beam_radius: float,
    source_depth: float,
    layer_thickness: float,
    flash_time_s: float,
    cp_solid: float = 500.0,
    cp_liquid: float = 650.0,
    k_solid: float = 20.0,
    cp_solid_table=None,
    k_solid_table=None,
    superheat_factor: float = 1.15,
    conduction_coeff: float = 0.25,
) -> dict:
    """First-principles overmelt volumetric flash power for M-B overhang layers.

    Inverts the legacy uniform-beam exponential-depth volume heat source:
        q_vol(z) = (2 * A * P) / (pi * r_b^2 * d_s) * exp(-(z_top - z) / d_s)
    so that the average volumetric energy deposited over a macro-layer of
    thickness ``layer_thickness`` during ``flash_time_s`` exceeds the exact
    powder melting enthalpy ``h_melt`` (integrated cp(T) from T_0 to T_l plus
    latent heat L), augmented by a 1D conductive-loss margin so the downskin
    slab reliably crosses T_liquidus and T_anneal (avoiding sub-melting
    first_cooling stress overshoot).
    """
    if absorptivity <= 0.0:
        raise ValueError("absorptivity must be positive")
    if beam_radius <= 0.0 or source_depth <= 0.0 or layer_thickness <= 0.0 or flash_time_s <= 0.0:
        raise ValueError("beam_radius, source_depth, layer_thickness, and flash_time_s must be positive")
    if t_liquidus <= t_initial:
        raise ValueError("t_liquidus must exceed t_initial for M-B melt flash power estimation")

    t_s = float(t_solidus) if t_solidus > t_initial else float(t_liquidus)
    t_l = float(t_liquidus)
    cp_s_mean = _table_mean(cp_solid_table, t_initial, t_s, cp_solid)
    cp_unpacked = _unpack_table(cp_solid_table)
    cp_at_ts = (
        float(onp.interp(t_s, cp_unpacked[0], cp_unpacked[1]))
        if cp_unpacked is not None
        else float(cp_solid)
    )
    k_s_mean = _table_mean(k_solid_table, t_initial, t_s, k_solid)

    sensible_solid = cp_s_mean * max(t_s - t_initial, 0.0)
    sensible_mushy = 0.5 * (cp_at_ts + float(cp_liquid)) * max(t_l - t_s, 0.0)
    h_melt_vol = float(rho_powder) * (sensible_solid + sensible_mushy + max(float(latent_heat), 0.0))

    # Layer-averaged vertical deposition factor (1/h) * int_0^h exp(-u/d_s) du
    ratio = float(layer_thickness) / float(source_depth)
    dep_frac = (1.0 - math.exp(-ratio)) / ratio if ratio > 1e-9 else 1.0

    p_adiabatic = (
        math.pi * (float(beam_radius) ** 2) * float(source_depth) * h_melt_vol
        / (2.0 * float(absorptivity) * dep_frac * float(flash_time_s))
    )

    # Dimensionless 1D thermal diffusion length relative to macro-layer thickness
    alpha_s = max(k_s_mean, 1e-6) / max(float(rho_solid) * max(cp_s_mean, 1.0), 1.0)
    diff_ratio = min(math.sqrt(alpha_s * float(flash_time_s)) / float(layer_thickness), 1.5)
    margin = float(superheat_factor) + float(conduction_coeff) * diff_ratio
    p_flash = p_adiabatic * margin

    return {
        "power_w": float(p_flash),
        "p_adiabatic_w": float(p_adiabatic),
        "h_melt_J_m3": float(h_melt_vol),
        "cp_solid_mean": float(cp_s_mean),
        "k_solid_mean": float(k_s_mean),
        "dep_frac": float(dep_frac),
        "diff_ratio": float(diff_ratio),
        "overmelt_margin": float(margin),
    }


def parse_flash_layers(spec, num_layers: int) -> set[int]:
    """Parse 1-based layer indices/ranges like '2-4,8,10-12' into a set of ints."""
    if spec is None:
        return set()
    text = str(spec).strip()
    if not text or text.lower() == "none":
        return set()
    out: set[int] = set()
    for token in text.split(","):
        tok = token.strip()
        if not tok:
            continue
        if "-" in tok:
            parts = tok.split("-")
            if len(parts) != 2:
                raise ValueError(f"invalid layer range {tok!r} in --hybrid-flash-layers")
            lo, hi = int(parts[0]), int(parts[1])
            if lo > hi:
                raise ValueError(f"inverted layer range {tok!r} in --hybrid-flash-layers")
            for k in range(lo, hi + 1):
                if 1 <= k <= num_layers:
                    out.add(k)
        else:
            k = int(tok)
            if 1 <= k <= num_layers:
                out.add(k)
    return out


def detect_overhang_layers(
    cells,
    cell_centroids,
    physical_layer_id_cell,
    substrate_cell,
    support_cell,
    permanent_powder_cell,
    *,
    build_axis_id: int = 2,
    build_sign: float = 1.0,
    num_layers: int | None = None,
    overhang_threshold: float = 0.05,
    buffer_layers: int = 1,
) -> tuple[set[int], list[dict]]:
    """Detect 1-based macro layers containing downskin overhang cells.

    A part cell in layer L >= 1 is classified as solid-supported if it shares a
    full face (>= 4 nodes for HEX8, >= 3 nodes for TET4) with a fixture cell
    (substrate/support) or with a lower-layer part cell (layer < L, centroid
    strictly below along the build direction). Cells lacking such downward solid
    face contact sit over permanent powder or exterior void (downskin overhangs).

    Returns ``(flash_layers, diagnostics)`` where ``flash_layers`` includes
    every layer with overhang cell fraction >= ``overhang_threshold`` plus
    ``buffer_layers`` subsequent layers immediately above each overhang layer.
    """
    cells = onp.asarray(cells)
    centroids = onp.asarray(cell_centroids, dtype=onp.float64)
    layer_id = onp.asarray(physical_layer_id_cell, dtype=onp.int64)
    fixture = onp.asarray(substrate_cell, dtype=bool) | onp.asarray(support_cell, dtype=bool)
    powder = onp.asarray(permanent_powder_cell, dtype=bool)
    part = (~fixture) & (~powder) & (layer_id >= 1)

    if num_layers is None:
        num_layers = int(layer_id[part].max()) if part.any() else 0
    if num_layers <= 0 or not part.any():
        return set(), []

    min_face_nodes = 4 if cells.shape[1] >= 8 else 3
    pair_i, pair_j = shared_node_cell_pairs(cells, min_shared_nodes=min_face_nodes)
    z = build_sign * centroids[:, int(build_axis_id)]

    # Mark each part cell that has a face-adjacent solid support strictly below it
    supported = onp.zeros(len(cells), dtype=bool)

    def _check_dir(a, b):
        # Cell a is part; cell b is solid fixture OR lower-layer part with z[b] < z[a]
        is_part_a = part[a]
        is_below = z[b] < z[a] - 1e-12
        is_solid_support_b = fixture[b] | (part[b] & (layer_id[b] < layer_id[a]))
        hit = is_part_a & is_below & is_solid_support_b
        if hit.any():
            supported[a[hit]] = True

    _check_dir(pair_i, pair_j)
    _check_dir(pair_j, pair_i)

    diagnostics: list[dict] = []
    seed_layers: set[int] = set()
    has_fixture = bool(fixture.any())
    for lay in range(1, num_layers + 1):
        in_lay = part & (layer_id == lay)
        n_total = int(in_lay.sum())
        if n_total == 0:
            continue
        if lay == 1 and not has_fixture:
            # No explicit substrate/support cells in mesh: layer 1 sits on build-plate BC.
            n_ovh = 0
        else:
            n_ovh = int((in_lay & (~supported)).sum())
        frac = n_ovh / float(n_total)
        is_ovh = frac >= float(overhang_threshold)
        if is_ovh:
            seed_layers.add(lay)
        diagnostics.append({
            "layer": lay,
            "part_cells": n_total,
            "overhang_cells": n_ovh,
            "overhang_frac": round(frac, 4),
            "detected_downskin": is_ovh,
        })

    flash_layers: set[int] = set()
    buf = max(int(buffer_layers), 0)
    for lay in seed_layers:
        for k in range(lay, min(num_layers, lay + buf) + 1):
            flash_layers.add(k)
    return flash_layers, diagnostics


def _geom_dts(dt0: float, span: float, n: int) -> list[float]:
    if n <= 1:
        return [float(span)]
    if dt0 * n >= span:
        return [float(span) / float(n)] * n
    lo, hi = 1.0001, 3.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if dt0 * (mid**n - 1.0) / (mid - 1.0) < span:
            lo = mid
        else:
            hi = mid
    r = 0.5 * (lo + hi)
    dts = [dt0 * (r**k) for k in range(n)]
    dts[-1] += span - sum(dts)
    return dts


def build_hybrid_layer_schedule(
    layer_z_tops,
    flash_layers: set[int],
    *,
    center_xy: tuple[float, float],
    flash_power_w: float,
    flash_time_s: float = 2.0e-3,
    n_flash_steps: int = 6,
    ma2_dt_act_s: float = 1.0e-5,
    inter_layer_time_s: float = 0.050,
    final_cool_time_s: float = 0.300,
    n_cool_ma2: int = 6,
    n_cool_flash: int = 12,
    n_cool_final: int = 20,
) -> list[tuple]:
    """Build a unified path.csv row list mixing M-A2 bulk layers and M-B overhang flash layers.

    Returns rows of ``(time, x, y, z, laser_on, power, layer, hatch, mode)``.
    """
    cx, cy = float(center_xy[0]), float(center_xy[1])
    n_layers = len(layer_z_tops)
    rows = []
    t = 0.0
    for idx, z_top in enumerate(layer_z_tops, 1):
        z_val = float(z_top)
        is_last = idx == n_layers
        if idx in flash_layers:
            dt_f = float(flash_time_s) / float(n_flash_steps)
            for _ in range(int(n_flash_steps)):
                t += dt_f
                rows.append((t, cx, cy, z_val, 1, float(flash_power_w), idx, 1, "scan"))
            cool_span = final_cool_time_s if is_last else inter_layer_time_s
            n_cool = n_cool_final if is_last else n_cool_flash
            mode = "cooling" if is_last else "recoat"
            for dc in _geom_dts(dt_f, cool_span, n_cool):
                t += dc
                rows.append((t, cx, cy, z_val, 0, 0.0, idx, 1, mode))
        else:
            t += float(ma2_dt_act_s)
            rows.append((t, cx, cy, z_val, 1, 1.0e-6, idx, 1, "scan"))
            cool_span = final_cool_time_s if is_last else inter_layer_time_s
            n_cool = n_cool_final if is_last else n_cool_ma2
            mode = "cooling" if is_last else "recoat"
            for dc in _geom_dts(max(ma2_dt_act_s, 1.0e-4), cool_span, n_cool):
                t += dc
                rows.append((t, cx, cy, z_val, 0, 0.0, idx, 1, mode))
    return rows
