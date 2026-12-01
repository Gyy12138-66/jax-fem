"""CLI argument schema (argparse parser) for the AM thermal-stress driver.

Extracted verbatim from legacy/v03/am_thermal_stress_macro_intersection_mech100.py.
"""

import argparse

from jax_fem_am.config.loaders import cfg, parse_scalar, read_config


def build_parser(config=None):
    config = config or {}
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--inp", default=cfg(config, "inp", "/home/user/work/159/schema/0119_c3d4_only.inp"))
    parser.add_argument("--max-cells", type=int, default=cfg(config, "max_cells", 0))
    parser.add_argument("--mesh-length-scale", type=float, default=cfg(config, "mesh_length_scale", 1.0))
    parser.add_argument("--path-length-scale", type=float, default=cfg(config, "path_length_scale", None), help="Scale applied to x/y/z coordinates in --path-file. Defaults to --mesh-length-scale.")

    parser.add_argument("--layers", type=int, default=cfg(config, "layers", 50))
    parser.add_argument("--steps", type=int, default=cfg(config, "steps", None), help="Backward-compatible alias for --layers.")
    parser.add_argument("--layer-thickness", type=float, default=cfg(config, "layer_thickness", None), help="Physical layer thickness in scaled mesh units. If provided, it overrides --layers.")
    parser.add_argument("--max-print-layers", type=int, default=cfg(config, "max_print_layers", None), help="Limit printed layers after physical layer-thickness expansion. Useful for debugging full-size builds with realistic layer thickness.")
    parser.add_argument("--active-window-below-layers", type=int, default=cfg(config, "active_window_below_layers", 0), help="Moving thermal active window below current layer. 0 keeps cumulative activation. If 10, current layer L uses layers max(1,L-10)..L as the thermal window.")
    parser.add_argument("--old-layer-thermal-factor", type=float, default=cfg(config, "old_layer_thermal_factor", 1e-6), help="Conductivity multiplier for printed layers that fall below the moving thermal window.")
    parser.add_argument("--old-layer-cooling-h", type=float, default=cfg(config, "old_layer_cooling_h", 0.0), help="Optional volumetric cooling coefficient W/(m^3*K) for printed layers below the moving thermal window. 0 disables this sink.")
    parser.add_argument("--scan-steps-per-layer", type=int, default=cfg(config, "scan_steps_per_layer", 20))
    parser.add_argument("--hatch-lines-per-layer", type=int, default=cfg(config, "hatch_lines_per_layer", 1))
    parser.add_argument("--hatch-spacing", type=float, default=cfg(config, "hatch_spacing", None), help="Physical hatch spacing in the build plane. If provided, it overrides --hatch-lines-per-layer.")
    parser.add_argument("--dt", type=float, default=cfg(config, "dt", 1e-4))

    parser.add_argument("--ambient", type=float, default=cfg(config, "ambient", 300.0))
    parser.add_argument("--preheat-temperature", type=float, default=cfg(config, "preheat_temperature", None))
    parser.add_argument("--bottom-temperature", type=float, default=cfg(config, "bottom_temperature", None), help="Fixed bottom temperature. Defaults to preheat temperature when provided, otherwise ambient.")
    parser.add_argument("--rho", type=float, default=cfg(config, "rho", 7800.0))
    parser.add_argument("--cp", type=float, default=cfg(config, "cp", 500.0))
    parser.add_argument("--conductivity", type=float, default=cfg(config, "conductivity", 20.0))
    parser.add_argument("--rho-solid", type=float, default=cfg(config, "rho_solid", None))
    parser.add_argument("--cp-solid", type=float, default=cfg(config, "cp_solid", None))
    parser.add_argument("--conductivity-solid", type=float, default=cfg(config, "conductivity_solid", None))
    parser.add_argument("--rho-powder", type=float, default=cfg(config, "rho_powder", 3900.0))
    parser.add_argument("--cp-powder", type=float, default=cfg(config, "cp_powder", 500.0))
    parser.add_argument("--conductivity-powder", type=float, default=cfg(config, "conductivity_powder", 1.0))
    parser.add_argument("--rho-liquid", type=float, default=cfg(config, "rho_liquid", None), help="Liquid density. Defaults to solid density when omitted.")
    parser.add_argument("--cp-liquid", type=float, default=cfg(config, "cp_liquid", None), help="Liquid heat capacity. Defaults to solid heat capacity when omitted.")
    parser.add_argument("--conductivity-liquid", type=float, default=cfg(config, "conductivity_liquid", None), help="Liquid thermal conductivity. Defaults to solid conductivity when omitted.")
    parser.add_argument("--powder-mode", choices=("powder", "void"), default=cfg(config, "powder_mode", "powder"))
    parser.add_argument("--layer-activation-mode", choices=("front", "layer_on_scan", "along_path"), default=cfg(config, "layer_activation_mode", "layer_on_scan"), help="Layer activation model. 'front' keeps the old front-coordinate activation; 'layer_on_scan' activates the whole current layer when laser scanning starts, mimicking recoating/powder spreading; 'along_path' is the welding element-birth mode: cells of the --bead-elsets ELSETs are born segment by segment as the path deposits into them, every other cell is base material present from step 0.")
    parser.add_argument("--bead-elsets", default=cfg(config, "bead_elsets", None),
                        help="Comma-separated ELSET names holding the weld bead cells for --layer-activation-mode along_path.")
    parser.add_argument("--born-phase", choices=("powder", "solid"), default=cfg(config, "born_phase", "powder"),
                        help="Phase assigned to newly activated non-fixture cells. powder is the LPBF default (solid only after melting); solid is the welding element-birth semantics (plate/bead metal carries full stiffness from birth, remelt still rewrites the stress-free reference).")
    parser.add_argument("--mechanics-island-deferral", choices=("off", "node", "face"), default=cfg(config, "mechanics_island_deferral", "off"),
                        help="Mechanical birth of floating islands. Load-carrying cells not connected (through load-carrying cells) to the substrate/support fixture stay out of the mechanics solve -- thermal, phase and melting history continue -- and are born stress-free in their current configuration when they first connect. 'node' counts any shared node as a connection; 'face' needs >= 3 shared nodes (a full face), so a cluster hanging on the part by a single vertex or edge, which still rotates freely, is also deferred (use 'face' for voxel meshes). Requires strict void future layers and a fixture band. 'off' keeps every printed cell in the mechanics solve.")
    parser.add_argument("--future-layer-mode", choices=("void", "powder"), default=cfg(config, "future_layer_mode", "void"), help="Material treatment for future, not-yet-spread layers when --layer-activation-mode layer_on_scan is used. Use 'void' to make future layers inactive before spreading.")
    parser.add_argument("--layer-activation-geometry", choices=("centroid", "intersection"), default=cfg(config, "layer_activation_geometry", "intersection"), help="How cells are assigned to printed layers. 'centroid' uses cell centroid layer id; 'intersection' activates a cell if its vertex interval intersects the layer band. Use intersection for coarse tetra meshes and macro-layer runs.")
    parser.add_argument("--inactive-thermal-factor", type=float, default=cfg(config, "inactive_thermal_factor", 1e-6))
    parser.add_argument("--inactive-mass-factor", type=float, default=cfg(config, "inactive_mass_factor", None),
                        help="Density scaling for inactive/void cells. Legacy behavior (None) reuses "
                             "--inactive-thermal-factor, which scales k and rho by the SAME factor and therefore leaves "
                             "the void diffusivity k/(rho*cp) at solid-like values: temperature 'ghost-diffuses' 5-10 mm "
                             "into un-spread layers above the laser. Set 1.0 to keep full thermal mass in void (only k "
                             "is reduced), cutting void diffusivity by the k factor and anchoring the otherwise "
                             "near-singular void equations.")
    parser.add_argument("--inactive-mechanics-factor", type=float, default=cfg(config, "inactive_mechanics_factor", 1e-9))

    parser.add_argument("--k-table-solid", default=cfg(config, "k_table_solid", None))
    parser.add_argument("--cp-table-solid", default=cfg(config, "cp_table_solid", None))
    parser.add_argument("--k-table-powder", default=cfg(config, "k_table_powder", None))
    parser.add_argument("--cp-table-powder", default=cfg(config, "cp_table_powder", None))
    parser.add_argument("--k-table-liquid", default=cfg(config, "k_table_liquid", None))
    parser.add_argument("--cp-table-liquid", default=cfg(config, "cp_table_liquid", None))
    parser.add_argument("--solidus-temperature", type=float, default=cfg(config, "solidus_temperature", 0.0))
    parser.add_argument("--liquidus-temperature", type=float, default=cfg(config, "liquidus_temperature", 0.0))
    parser.add_argument("--latent-heat", type=float, default=cfg(config, "latent_heat", 0.0))

    parser.add_argument("--convection-h", type=float, default=cfg(config, "convection_h", 10.0))
    parser.add_argument("--emissivity", type=float, default=cfg(config, "emissivity", 0.0))
    parser.add_argument("--stefan-boltzmann", type=float, default=cfg(config, "stefan_boltzmann", 5.670374419e-8))
    parser.add_argument("--bottom-thermal-bc", choices=("fixed", "convection"), default=cfg(config, "bottom_thermal_bc", "fixed"))
    parser.add_argument("--surface-selection", choices=("box", "exterior"), default=cfg(config, "surface_selection", "box"),
                        help="How convection/radiation faces are selected. 'box' keeps the legacy bounding-box plane selectors "
                             "(only faces exactly on the box planes; zero faces for curved parts). 'exterior' applies the "
                             "surface losses to every mesh-exterior face above the base plane, matching a real part surrounded "
                             "by gas/powder.")
    parser.add_argument("--boundary-tol", type=float, default=cfg(config, "boundary_tol", None),
                        help="Absolute tolerance (mesh length units) for base/exposed/wall plane node selection. Defaults to "
                             "the legacy 1e-8 * bounding-box span, which can miss nodes on real CAD meshes whose base face "
                             "has sub-mm jitter.")
    parser.add_argument("--surface-active-mask", dest="surface_active_mask", action="store_true",
                        default=cfg(config, "surface_active_mask", None),
                        help="Restrict convection/radiation to faces owned by printed material. Void cells are not physical "
                             "surfaces and their near-singular equations produce unphysical temperatures under surface flux. "
                             "Defaults to on for --surface-selection exterior, off for legacy box mode.")
    parser.add_argument("--no-surface-active-mask", dest="surface_active_mask", action="store_false")
    parser.add_argument(
        "--phase-history-model",
        choices=("legacy_reset", "paper_irreversible", "comsol_activation"),
        default=cfg(config, "phase_history_model", "legacy_reset"),
        help=(
            "History contract. legacy_reset preserves the historical "
            "stress-relaxation/remelt controls; paper_irreversible freezes "
            "the Kaess powder-to-solid switch, first reference, eqp and "
            "tensor plastic history. comsol_activation (F4 D1): the same "
            "irreversible history (stress-free activation at first "
            "solidification, locked through remelts, no T_cut), with the "
            "not-yet-solidified material scaled by --activation-scale-factor "
            "as COMSOL's Activation does; pair with --annealing-temperature."
        ),
    )
    parser.add_argument("--activation-scale-factor", type=float,
                        default=cfg(config, "activation_scale_factor", 1.0e-5),
                        help="comsol_activation only: stiffness factor of printed material that has not yet "
                             "solidified (COMSOL Activation scale factor, default 1e-5).")
    parser.add_argument("--activation-fallback", choices=("none", "first_cooling"),
                        default=cfg(config, "activation_fallback", "none"),
                        help="comsol_activation only. first_cooling: a printed point that has not melted is "
                             "activated stress free at the first step its temperature falls after it was heated "
                             "(its local peak). For slab-lumped flash builds, where the slab bottom next to the "
                             "plate may never reach the solidus (F4 2026-11-20, registered deviation). Default none.")
    parser.add_argument("--activation-remelt", choices=("none", "solidus", "solidus_keep_ref"),
                        default=cfg(config, "activation_remelt", "none"),
                        help="comsol_activation only. none (default): once solidified, a point stays active "
                             "through later remelts (COMSOL wasactive lock). solidus: remelt at T >= Ts "
                             "deactivates to mushy/liquid, wipes eqp/eps_p and re-anchors eps_ref (F4 R1). "
                             "solidus_keep_ref: keeps eps_ref locked at first solidification (nominal height, "
                             "no multi-flash vertical collapse) while T >= Ts sets alpha=0 and clears eqp/eps_p "
                             "(COMSOL Activation with wasactive + Set Variables; F4 R1-A, 2026-11-24).")
    parser.add_argument("--hybrid-flash-layers", default=cfg(config, "hybrid_flash_layers", None),
                        help="Unified hybrid M-A2 + M-B mode (Direction B). Specify 1-based layer indices/ranges "
                             "such as '2-4,8' to run those overhang/downskin layers with local-impedance volumetric "
                             "flash (M-B, starting as powder at initial temperature and melting above solidus), while "
                             "all other layers run fast born-hot M-A2 (activated directly as solid at "
                             "--activation-reset-temperature). Pass 'auto' to detect downskin overhang layers "
                             "automatically from mesh geometry. Default None preserves legacy single-mode behavior.")
    parser.add_argument("--hybrid-overhang-threshold", type=float,
                        default=cfg(config, "hybrid_overhang_threshold", 0.05),
                        help="Minimum downskin overhang cell fraction in a layer for --hybrid-flash-layers auto "
                             "(default 0.05 = 5%%).")
    parser.add_argument("--hybrid-overhang-buffer", type=int,
                        default=cfg(config, "hybrid_overhang_buffer", 1),
                        help="Number of layers above each auto-detected downskin layer to keep in M-B flash mode "
                             "(default 1).")
    parser.add_argument("--hybrid-flash-power", default=cfg(config, "hybrid_flash_power", None),
                        help="Override laser power on M-B flash layers in hybrid mode. Pass 'auto' to compute the "
                             "physics-based overmelt volumetric flash power automatically from the active material "
                             "card (rho_powder, cp(T), T_l, L, absorptivity, preheat), macro-layer thickness, "
                             "source depth, and flash duration; or pass a positive number in Watts. Default None "
                             "uses the power column from --path-file unchanged.")
    parser.add_argument("--hybrid-flash-overmelt", type=float,
                        default=cfg(config, "hybrid_flash_overmelt", 1.15),
                        help="Dimensionless superheat margin above liquidus enthalpy for --hybrid-flash-power auto "
                             "(default 1.15; augmented by a 1D conductive-loss term so downskin slabs cross T_l).")
    parser.add_argument("--annealing-temperature", type=float,
                        default=cfg(config, "annealing_temperature", None),
                        help="COMSOL Annealing (F4 D7): while an active point is at or above this "
                             "temperature (K) its equivalent plastic strain (hardening variable) is reset; "
                             "plastic strain tensor and stress are kept. Default off.")
    parser.add_argument("--reset-plastic-on-solidify", dest="reset_plastic_on_solidify", action="store_true",
                        default=cfg(config, "reset_plastic_on_solidify", False),
                        help="Legacy-reset-only welding semantics: zero the equivalent plastic strain when material "
                             "solidifies, so plasticity accumulated in the liquid/mushy state (near-zero yield under "
                             "large thermal strain) cannot harden the solid. Off by default (LPBF contracts unchanged).")
    parser.add_argument("--no-reset-plastic-on-solidify", dest="reset_plastic_on_solidify", action="store_false")
    parser.add_argument("--elastic-melt", dest="elastic_melt", action="store_true",
                        default=cfg(config, "elastic_melt", False),
                        help="Treat liquid and mushy quadrature points as elastic (very high yield) so no plastic "
                             "strain accumulates in the melt; their stiffness is still scaled by the liquid/mushy "
                             "factors. Off by default (LPBF contracts unchanged).")
    parser.add_argument("--no-elastic-melt", dest="elastic_melt", action="store_false")
    parser.add_argument("--stress-relaxation-temperature", type=float,
                        default=cfg(config, "stress_relaxation_temperature", None),
                        help="Legacy-reset-only stress-free reference temperature written when material solidifies (macro calibration knob; "
                             "Ti64 typically 1073-1173 K). Without it, T_ref is the local temperature at solidification, "
                             "which in consolidation-on-activation mode equals the powder entry temperature and inverts the "
                             "residual stress sign.")
    parser.add_argument("--quadrature-order", type=int, default=cfg(config, "quadrature_order", None),
                        help="Quadrature order for both thermal and mechanical problems (they must match: phase/material "
                             "state arrays are shared per quadrature point). TET4 defaults to the legacy single-point rule, "
                             "whose rank-1 mass matrix produces large spurious temperature oscillations (observed +-1900K) "
                             "in low-conductivity powder at small Fourier numbers. Use 2 (4-point rule) for a full-rank "
                             "transient term.")
    parser.add_argument("--front-surface-loss-h", type=float, default=cfg(config, "front_surface_loss_h", 0.0), help="Optional volumetric approximation of convection on the moving build front. 0 disables it.")
    parser.add_argument("--front-surface-loss-thickness", type=float, default=cfg(config, "front_surface_loss_thickness", 0.0), help="Thickness for moving-front loss approximation. Defaults to source_depth when front loss is enabled.")
    parser.add_argument("--front-surface-loss-radiation", dest="front_surface_loss_radiation", action="store_true", default=cfg(config, "front_surface_loss_radiation", False))
    parser.add_argument("--no-front-surface-loss-radiation", dest="front_surface_loss_radiation", action="store_false")

    parser.add_argument("--young", type=float, default=cfg(config, "young", 2.0e11))
    parser.add_argument("--poisson", type=float, default=cfg(config, "poisson", 0.3))
    parser.add_argument("--alpha", type=float, default=cfg(config, "alpha", 1.2e-5))
    parser.add_argument("--E-table", dest="E_table", default=cfg(config, "E_table", None))
    parser.add_argument("--alpha-table", default=cfg(config, "alpha_table", None))
    parser.add_argument("--alpha-table-mode", choices=("instantaneous", "total_mean"),
                        default=cfg(config, "alpha_table_mode", "instantaneous"),
                        help="How the alpha table enters the thermal strain alpha * (T - T_ref). instantaneous "
                             "(default, unchanged behaviour): alpha evaluated at T. total_mean (ABAQUS semantics): the "
                             "table holds the total mean expansion coefficient referenced to "
                             "--alpha-reference-temperature theta0, the free strain is eps(theta) = alpha(theta) * "
                             "(theta - theta0), and the thermal strain is eps(T) - eps(T_ref) for every T_ref.")
    parser.add_argument("--alpha-reference-temperature", type=float,
                        default=cfg(config, "alpha_reference_temperature", None),
                        help="theta0 (K) of a total_mean alpha table: the temperature its mean coefficients start from.")
    parser.add_argument("--poisson-table", default=cfg(config, "poisson_table", None))
    parser.add_argument("--yield-table", default=cfg(config, "yield_table", None))
    parser.add_argument("--hardening-table", default=cfg(config, "hardening_table", None))
    parser.add_argument(
        "--flow-curve-table",
        default=cfg(config, "flow_curve_table", None),
        help=(
            "Long-form temperature/plastic-strain/flow-stress CSV. "
            "When provided it replaces --yield-table and "
            "--hardening-table for J2 plasticity."
        ),
    )
    parser.add_argument("--mechanics-model", choices=("linear_elastic", "j2_plastic"), default=cfg(config, "mechanics_model", "linear_elastic"))
    parser.add_argument(
        "--hardening-mode",
        choices=("isotropic", "kinematic", "mixed"),
        default=cfg(config, "hardening_mode", "isotropic"),
        help="J2 plastic hardening model. 'isotropic' (default) preserves pure isotropic hardening; "
             "'kinematic' puts 100%% of H(T) into kinematic backstress (beta=1); "
             "'mixed' splits H(T) into (1-beta)*H isotropic + beta*H kinematic.",
    )
    parser.add_argument(
        "--kinematic-fraction",
        type=float,
        default=cfg(config, "kinematic_fraction", None),
        help="Kinematic hardening fraction beta in [0, 1] (H_iso=(1-beta)*H, C_kin=beta*H). "
             "Defaults to 0.0 for isotropic, 1.0 for kinematic, and 0.5 for mixed.",
    )
    parser.add_argument(
        "--kinematic-gamma",
        type=float,
        default=cfg(config, "kinematic_gamma", 0.0),
        help="Armstrong-Frederick nonlinear dynamic recovery parameter gamma >= 0 (dimensionless; "
             "0.0 = exact linear Prager kinematic hardening; >0 saturates uniaxial backstress at C_kin/gamma).",
    )
    parser.add_argument("--yield-saturation-stress", type=float, default=cfg(config, "yield_saturation_stress", None),
                        help="Cap on the hardened yield stress (Pa), ~UTS (Ti64: ~1.15e9). Linear isotropic hardening "
                             "extrapolated past its ~10%% strain validity produced ~2 GPa fictitious von Mises at the "
                             "bottom-clamp region; the cap saturates hardening there. None keeps unbounded legacy hardening.")
    parser.add_argument("--bottom-mechanics-bc", choices=("fixed", "elastic", "elastic_symmetry", "paper_minimal", "edge_minimal", "free_anchor", "symmetry_plane", "fixed_symmetry"),
                        default=cfg(config, "bottom_mechanics_bc", "fixed"),
                        help="'fixed' rigidly clamps the base nodes (legacy; models an infinitely stiff build plate and "
                             "concentrates fictitious stress at the clamp edge). 'elastic' replaces the clamp with a "
                             "Winkler elastic foundation on the base faces. 'elastic_symmetry' is the half-model form "
                             "of 'elastic': Winkler foundation on the base faces AND normal displacement fixed on the "
                             "symmetry plane. 'paper_minimal' restrains every bottom node "
                             "only in the build direction and adds three deterministic in-plane scalar restraints to "
                             "remove rigid motion while permitting thermal contraction (Kaess 2023 Section 2.3). "
                             "free_anchor applies only a 3-2-1 rigid-body anchor (three nodes, six DOF) so the whole "
                             "part is free to bend and contract: a plate lying unclamped (no contact/gravity). "
                             "symmetry_plane is the half-model form of free_anchor: the normal displacement is "
                             "fixed on the face named by --symmetry-plane-axis/--symmetry-plane-side and a "
                             "minimal in-plane anchor removes the remaining three rigid modes. "
                             "fixed_symmetry is the half-model form of 'fixed': base nodes clamped AND the normal "
                             "displacement fixed on the symmetry face (build phase of a half model on a plate).")
    parser.add_argument("--symmetry-plane-axis", choices=("x", "y", "z"),
                        default=cfg(config, "symmetry_plane_axis", "x"),
                        help="Axis normal to the symmetry plane for --bottom-mechanics-bc symmetry_plane / "
                             "fixed_symmetry, --release-anchor-mode symmetry_plane and --thermal-symmetry-plane.")
    parser.add_argument("--symmetry-plane-side", choices=("min", "max"),
                        default=cfg(config, "symmetry_plane_side", "min"),
                        help="Which extreme face along --symmetry-plane-axis carries the symmetry condition.")
    parser.add_argument("--thermal-symmetry-plane", dest="thermal_symmetry_plane", action="store_true",
                        default=cfg(config, "thermal_symmetry_plane", False),
                        help="Treat the --symmetry-plane-axis/--symmetry-plane-side face as adiabatic: exterior faces "
                             "whose centroid lies on that plane are excluded from convection/radiation "
                             "(half model; requires --surface-selection exterior). Default off.")
    parser.add_argument("--no-thermal-symmetry-plane", dest="thermal_symmetry_plane", action="store_false")
    parser.add_argument("--edge-minimal-axis", choices=("auto", "x", "y", "z"),
                        default=cfg(config, "edge_minimal_axis", "auto"),
                        help="For --bottom-mechanics-bc edge_minimal (welding plates, Lu 2020 Fig. 2): the in-plane axis "
                             "across which the two bottom edges are taken. The edge at that axis' minimum is fully fixed "
                             "(all three DOF); the edge at its maximum is fixed only in the build direction. 'auto' uses "
                             "the first in-plane axis.")
    parser.add_argument("--paper-minimal-anchor-corner",
                        choices=("min_min", "max_min", "max_max", "min_max"),
                        default=cfg(config, "paper_minimal_anchor_corner", "min_min"),
                        help="Bottom-plane corner used by --bottom-mechanics-bc paper_minimal. The paper does not "
                             "publish exact in-plane anchor nodes; the four deterministic variants support the "
                             "required anchor-sensitivity study.")
    parser.add_argument("--bottom-foundation-stiffness", type=float, default=cfg(config, "bottom_foundation_stiffness", 1.0e12),
                        help="Foundation modulus k_s (Pa/m) for --bottom-mechanics-bc elastic. Calibration knob for the "
                             "build-plate compliance; 1e12 approximates a ~25 mm steel plate, larger values approach the "
                             "rigid clamp.")
    parser.add_argument("--powder-mechanics-bc", choices=("none", "elastic"), default=cfg(config, "powder_mechanics_bc", "none"),
                        help="'none' keeps free lateral surfaces (legacy: the surrounding powder bed constrains nothing). "
                             "'elastic' adds horizontal-only Winkler springs on the exterior side faces of printed "
                             "material, modeling lateral support from the unmelted powder bed; springs follow the "
                             "printed state per step and are absent from the release solve (de-powdering). "
                             "Requires --surface-selection exterior.")
    parser.add_argument("--powder-foundation-stiffness", type=float, default=cfg(config, "powder_foundation_stiffness", 1.0e9),
                        help="Foundation modulus k_p (Pa/m) for --powder-mechanics-bc elastic. Calibration knob: "
                             "k_p ~ E_powder / L_embed with loose Ti64 powder E ~ 1-100 MPa and mm-scale embedment "
                             "gives ~1e8-1e11; default 1e9 is a soft support ~3 orders below the build plate.")
    parser.add_argument("--mushy-mechanics-factor", type=float, default=cfg(config, "mushy_mechanics_factor", 1e-2), help="Stress/stiffness scaling for mushy-zone material.")
    parser.add_argument("--liquid-mechanics-factor", type=float, default=cfg(config, "liquid_mechanics_factor", 1e-4), help="Stress/stiffness scaling for liquid material.")
    parser.add_argument(
        "--reset-plastic-on-melt",
        dest="reset_plastic_on_melt",
        action="store_true",
        default=cfg(config, "reset_plastic_on_melt", True),
        help=(
            "Legacy-reset-only compatibility switch. paper_irreversible "
            "always preserves plastic state on later melt events."
        ),
    )
    parser.add_argument("--no-reset-plastic-on-melt", dest="reset_plastic_on_melt", action="store_false")

    parser.add_argument("--laser-power", type=float, default=cfg(config, "laser_power", 1.0))
    parser.add_argument("--absorptivity", type=float, default=cfg(config, "absorptivity", 0.35))
    parser.add_argument(
        "--source-model",
        choices=("legacy", "paper_hemispherical"),
        default=cfg(config, "source_model", "legacy"),
        help=(
            "Volumetric laser source: legacy uses an in-plane Gaussian with "
            "exponential depth decay; paper_hemispherical uses Kaess (2023) "
            "Equation (1)."
        ),
    )
    parser.add_argument("--beam-radius", type=float, default=cfg(config, "beam_radius", 1.0e-4))
    parser.add_argument("--source-depth", type=float, default=cfg(config, "source_depth", 6.0e-5))
    parser.add_argument(
        "--source-depth-cutoff",
        type=float,
        default=cfg(config, "source_depth_cutoff", 0.0),
        help=(
            "Optional cutoff depth in metres for the legacy exponential "
            "volumetric source: no energy is deposited deeper than this "
            "below the current laser surface, so the exponential tail "
            "cannot reach substrate/support under a thin powder layer. "
            "0 keeps the historical half-space behaviour. Only valid "
            "with --source-model legacy."
        ),
    )
    parser.add_argument(
        "--source-cutoff-renormalize",
        dest="source_cutoff_renormalize",
        action="store_true",
        default=cfg(config, "source_cutoff_renormalize", False),
        help=(
            "With --source-depth-cutoff, renormalize the truncated depth "
            "profile so the band still receives the full absorbed power "
            "(reading where absorption is confined to the powder layer). "
            "Off leaves the truncated tail energy unabsorbed."
        ),
    )
    parser.add_argument("--no-source-cutoff-renormalize", dest="source_cutoff_renormalize", action="store_false")
    parser.add_argument(
        "--fixture-thermal-phase",
        choices=("frozen-solid", "follow-temperature"),
        default=cfg(config, "fixture_thermal_phase", "frozen-solid"),
        help=(
            "Thermal property treatment for substrate/support quadrature "
            "points. frozen-solid keeps the historical behaviour (always "
            "solid-branch rho/cp/k regardless of temperature); "
            "follow-temperature lets their rho/cp/k enter the "
            "mushy/liquid branches once the local temperature crosses "
            "solidus/liquidus, while the mechanical fixture identity is "
            "unchanged."
        ),
    )

    parser.add_argument("--build-axis", choices=("x", "y", "z"), default=cfg(config, "build_axis", "x"))
    parser.add_argument("--base-side", choices=("min", "max"), default=cfg(config, "base_side", "min"))
    parser.add_argument("--scan-axis", choices=("auto", "x", "y", "z"), default=cfg(config, "scan_axis", "auto"))
    parser.add_argument("--scan-pattern", choices=("raster",), default=cfg(config, "scan_pattern", "raster"))
    parser.add_argument("--scan-rotation-per-layer", type=float, default=cfg(config, "scan_rotation_per_layer", 0.0), help="Rotation angle in degrees applied inside the build plane for each new layer.")
    parser.add_argument("--scan-start", type=float, default=cfg(config, "scan_start", None))
    parser.add_argument("--scan-end", type=float, default=cfg(config, "scan_end", None))
    parser.add_argument("--scan-start-frac", type=float, default=cfg(config, "scan_start_frac", 0.05))
    parser.add_argument("--scan-end-frac", type=float, default=cfg(config, "scan_end_frac", 0.95))
    parser.add_argument("--hatch-start", type=float, default=cfg(config, "hatch_start", None))
    parser.add_argument("--hatch-end", type=float, default=cfg(config, "hatch_end", None))
    parser.add_argument("--hatch-start-frac", type=float, default=cfg(config, "hatch_start_frac", 0.05))
    parser.add_argument("--hatch-end-frac", type=float, default=cfg(config, "hatch_end_frac", 0.95))
    parser.add_argument("--hatch-fixed", type=float, default=cfg(config, "hatch_fixed", None))
    parser.add_argument("--serpentine", dest="serpentine", action="store_true", default=cfg(config, "serpentine", True))
    parser.add_argument("--no-serpentine", dest="serpentine", action="store_false")
    parser.add_argument("--scan-speed", type=float, default=cfg(config, "scan_speed", 0.0))
    parser.add_argument("--auto-scan-steps-from-speed", dest="auto_scan_steps_from_speed", action="store_true", default=cfg(config, "auto_scan_steps_from_speed", False))
    parser.add_argument("--no-auto-scan-steps-from-speed", dest="auto_scan_steps_from_speed", action="store_false")
    parser.add_argument("--dwell-steps-between-layers", type=int, default=cfg(config, "dwell_steps_between_layers", 0))
    parser.add_argument("--dwell-steps-between-hatches", type=int, default=cfg(config, "dwell_steps_between_hatches", 0))
    parser.add_argument("--jump-speed", type=float, default=cfg(config, "jump_speed", 0.0), help="Laser-off travel speed between hatch lines. 0 disables generated jump states.")
    parser.add_argument("--recoat-time", type=float, default=cfg(config, "recoat_time", 0.0))
    parser.add_argument("--recoat-steps", type=int, default=cfg(config, "recoat_steps", 10),
                        help="Number of implicit time steps used to span each recoat interval (dt = recoat_time / recoat_steps). "
                             "Applies to both the raster generator and layer transitions in --path-file runs.")
    parser.add_argument("--path-file", default=cfg(config, "path_file", None))
    parser.add_argument("--path-output", default=cfg(config, "path_output", "path_used.csv"), help="CSV file name/path for the actual sampled path. Set empty string to disable.")

    parser.add_argument("--substrate-thickness", type=float, default=cfg(config, "substrate_thickness", 0.0))
    parser.add_argument("--support-thickness", type=float, default=cfg(config, "support_thickness", 0.0))
    parser.add_argument("--cooling-steps", type=int, default=cfg(config, "cooling_steps", 0))
    parser.add_argument("--cooling-dt", type=float, default=cfg(config, "cooling_dt", None),
                        help="Time step for the trailing cooling states. Defaults to --dt; a larger value lets the part "
                             "actually cool to ambient before release instead of only spanning cooling_steps * dt seconds.")
    parser.add_argument("--reset-activation-temperature", dest="reset_activation_temperature", action="store_true",
                        default=cfg(config, "reset_activation_temperature", False),
                        help="Reset nodal temperatures of newly activated cells (nodes not shared with previously active "
                             "material) to the preheat/ambient temperature, modeling freshly spread powder.")
    parser.add_argument("--no-reset-activation-temperature", dest="reset_activation_temperature", action="store_false")
    parser.add_argument("--activation-reset-temperature", type=float,
                        default=cfg(config, "activation_reset_temperature", None),
                        help="Temperature assigned to newly activated nodes when --reset-activation-temperature is on. "
                             "Defaults to the preheat/ambient temperature. In consolidation-on-activation (route B) runs, "
                             "set it to the stress relaxation temperature: the fresh layer enters hot and stress-free and "
                             "builds stress gradually while cooling, instead of receiving an instantaneous GPa-level "
                             "thermal load step that stalls the mechanics Newton solve.")
    parser.add_argument("--release-after-cooling", dest="release_after_cooling", action="store_true", default=cfg(config, "release_after_cooling", False))
    parser.add_argument("--no-release-after-cooling", dest="release_after_cooling", action="store_false")
    parser.add_argument("--release-anchor-mode",
                        choices=("rigid_body", "box", "paper_minimal_root", "symmetry_plane"),
                        default=cfg(config, "release_anchor_mode", "rigid_body"),
                        help="rigid_body (default): free-free release with 3-point rigid-body anchors (full removal "
                             "from the plate). box: clamp all nodes inside --release-anchor-box (u=0), modeling a "
                             "partial EDM/saw cut that leaves a root attachment. paper_minimal_root: restrain the "
                             "retained release-root bottom only in the build direction plus three in-plane rigid "
                             "DOFs (formal Kaess 2023 cantilever semantics; requires --release-cell-set). "
                             "symmetry_plane: half-model free-free release: u_n=0 on the --symmetry-plane-axis/-side "
                             "face plus two in-plane anchors on retained printed plane nodes (rank 6 checked).")
    parser.add_argument("--release-anchor-points", type=float, nargs=9, metavar="XYZ",
                        default=cfg(config, "release_anchor_points", None),
                        help="rigid_body mode only: three points (x1 y1 z1 x2 y2 z2 x3 y3 z3, mesh coordinates); "
                             "the retained node nearest to each becomes anchor 0/1/2 of the 3-2-1 scheme "
                             "(anchor0 fixes x,y,z, anchor1 y,z, anchor2 z). Default: automatic selection.")
    parser.add_argument("--release-anchor-box", type=float, nargs=6, metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
                        default=cfg(config, "release_anchor_box", None),
                        help="Axis-aligned box (mesh coordinates) whose nodes stay clamped during a box-mode release.")
    parser.add_argument("--release-cut-box", type=float, nargs=6, metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
                        default=cfg(config, "release_cut_box", None),
                        help="Cells whose centroid lies inside this box (mesh coordinates) are deactivated in the "
                             "release solve (stiffness AND locked-in stress scaled by the inactive factor) - the "
                             "equivalent of deleting sawed-off support elements (Kaess 2023 Fig 7 semantics).")
    parser.add_argument("--release-cell-set",
                        default=cfg(config, "release_cell_set", None),
                        help="Content-addressed JSON artifact containing the exact zero-based solver cells "
                             "removed for release. Mutually exclusive with --release-cut-box; formal "
                             "paper runs must use this option instead of an unverified geometric box.")
    parser.add_argument("--source-exclude-powder", dest="source_exclude_powder", action="store_true",
                        default=cfg(config, "source_exclude_powder", False),
                        help="The laser source deposits nothing in the --powder-elset cells (they still conduct and "
                             "store heat). Needed for a wide flash beam on a mesh with lateral powder: without it the "
                             "flash heats the whole layer, powder included. Also drops the latent-heat support and "
                             "front-loss band on powder. Default off (unchanged).")
    parser.add_argument("--mechanics-cells", choices=("all", "solid"),
                        default=cfg(config, "mechanics_cells", "all"),
                        help="solid: build the mechanics problem on the non-powder cells only (thermal-only powder "
                             "carries no mechanics; requires --powder-elset, no --powder-solid-E, the strict "
                             "layer_on_scan/void domain and the v06 runner). Same node numbering and outputs; the "
                             "per-cell mechanics memory scales with the solid cells. Default all (unchanged).")
    parser.add_argument("--release-stages",
                        default=cfg(config, "release_stages", None),
                        help="Several release solves in order, like successive cuts on the real part: a JSON list, "
                             "inline or a file path, of {\"tag\", \"anchor_mode\" (rigid_body|box|symmetry_plane), "
                             "\"cut_box\"?, \"anchor_box\"?} (boxes in mesh coordinates, absolute, each containing the "
                             "previous stage's cut); each stage starts from the plastic state the previous one "
                             "committed and writes release_<tag>.vtu. Requires --release-after-cooling; exclusive "
                             "with --release-cell-set and --release-cut-box. Default: one release from the legacy "
                             "options (release.vtu).")
    parser.add_argument("--final-cooldown-temperature", type=float,
                        default=cfg(config, "final_cooldown_temperature", None),
                        help="Ramp the fixed bottom temperature and convection/radiation ambient linearly to this "
                             "value (K) across the final cooling steps, modeling a build-plate and chamber cooldown "
                             "to room temperature before release "
                             "(Kaess 2023 style). Requires --bottom-thermal-bc fixed; default keeps the bottom "
                             "and ambient temperatures constant.")

    parser.add_argument("--mechanics-every", type=int, default=cfg(config, "mechanics_every", 1))
    parser.add_argument("--mechanics-tol", type=float, default=cfg(config, "mechanics_tol", None),
                        help="Absolute Newton residual tolerance for mechanics solves (default keeps legacy 1e-9).")
    parser.add_argument("--mechanics-rel-tol", type=float, default=cfg(config, "mechanics_rel_tol", None),
                        help="Relative Newton residual tolerance for mechanics solves (default keeps legacy 1e-11; "
                             "1e-6 is plenty for engineering stress accuracy and dramatically faster for j2 states).")
    parser.add_argument("--mechanics-max-iter", type=int, default=cfg(config, "mechanics_max_iter", None),
                        help="Newton iteration cap for mechanics solves (solver default 100).")
    parser.add_argument("--mechanics-line-search", dest="mechanics_line_search", action="store_true",
                        default=cfg(config, "mechanics_line_search", False),
                        help="Enable Newton line search for mechanics solves; stabilizes j2 yield-surface states.")
    parser.add_argument("--no-mechanics-line-search", dest="mechanics_line_search", action="store_false")
    parser.add_argument("--mechanics-residual-only-check",
                        dest="mechanics_residual_only_check", action="store_true",
                        default=cfg(config, "mechanics_residual_only_check", False),
                        help="After each mechanics Newton correction, check the residual before rebuilding "
                             "the tangent. If the acceptance criteria pass, the final unused jacfwd tangent "
                             "assembly is skipped. Opt-in to preserve legacy mechanics behavior by default.")
    parser.add_argument("--no-mechanics-residual-only-check",
                        dest="mechanics_residual_only_check", action="store_false")
    parser.add_argument("--mechanics-jacobian-reuse", type=int,
                        default=cfg(config, "mechanics_jacobian_reuse", 0),
                        metavar="N",
                        help="Experimental modified-Newton policy for mechanics. Reuse one "
                             "factorized tangent for at most N additional corrections while "
                             "recomputing the true residual every correction. N=0 (default) "
                             "keeps full Newton unchanged.")
    parser.add_argument("--mechanics-jacobian-refresh-ratio", type=float,
                        default=cfg(config, "mechanics_jacobian_refresh_ratio", 0.9),
                        metavar="R",
                        help="With --mechanics-jacobian-reuse N>0, rebuild the tangent when "
                             "new_residual/old_residual >= R. Must satisfy 0 < R <= 1; "
                             "default 0.9.")
    parser.add_argument("--mechanics-acceptance", choices=("legacy", "abaqus"),
                        default=cfg(config, "mechanics_acceptance", "legacy"),
                        help="Newton acceptance criteria for mechanics solves. 'legacy' = "
                             "relative/absolute residual test (bitwise-preserving default). 'abaqus' = "
                             "hybrid strict-residual OR Abaqus/Standard-style dual criteria: "
                             "configured tol/rel_tol remain a conservative acceptance exit; "
                             "otherwise use max-norm force residual vs the "
                             "increment's out-of-balance force scale, displacement-correction check, "
                             "and a linear-convergence fallback - accepts the j2 stall-floor and "
                             "near-perfectly-plastic powder states that the reference solver treats "
                             "as converged (see experiments/solver/ABAQUS_SOLVER_NOTES.md).")
    parser.add_argument("--mechanics-acceptance-force-frac", type=float,
                        default=cfg(config, "mechanics_acceptance_force_frac", 0.005))
    parser.add_argument("--mechanics-acceptance-disp-frac", type=float,
                        default=cfg(config, "mechanics_acceptance_disp_frac", 0.01))
    parser.add_argument("--mechanics-acceptance-fallback-frac", type=float,
                        default=cfg(config, "mechanics_acceptance_fallback_frac", 0.02))
    parser.add_argument("--mechanics-acceptance-fallback-after", type=int,
                        default=cfg(config, "mechanics_acceptance_fallback_after", 9))
    parser.add_argument("--mechanics-temperature-floor", type=float,
                        default=cfg(config, "mechanics_temperature_floor", None),
                        help="Clamp the temperature seen by the mechanics chain (thermal strain and "
                             "material tables) to at least this value in K. Guard against activation "
                             "undershoot artifacts (G1) feeding sub-physical temperatures into full-stiffness "
                             "solid; a mitigation knob, not a fix — the thermal field itself stays unclamped.")
    parser.add_argument("--solidification-reference", choices=("temperature", "solidus"),
                        default=cfg(config, "solidification_reference", "temperature"),
                        help="Stress-free reference temperature assigned to newly solidified points: "
                             "'temperature' (default, legacy) = the point's temperature at the step where it is "
                             "first detected solid; 'solidus' = the solidus temperature. With coarse steps or "
                             "an externally prescribed temperature history a point can be detected solid far "
                             "below the solidus, which would drop the thermal contraction between the solidus "
                             "and that temperature; 'solidus' keeps it. Ignored when "
                             "--stress-relaxation-temperature is set or no phase-change interval is given.")
    parser.add_argument("--vtu-quad-arrays", choices=("on", "off"),
                        default=cfg(config, "vtu_quad_arrays", "on"),
                        help="'on' (default) writes every per-quadrature-point array to the VTU (stress_quad*, vm_quad*, "
                             "elastic_strain_quad*, ...). 'off' keeps only the cell-mean fields (sigma_xx..xz, von_mises, "
                             "eq_plastic_strain, ...), about 10x smaller files.")
    parser.add_argument("--output-times-file", default=cfg(config, "output_times_file", None),
                        help="Text file with one simulation time [s] per line: a VTU is written at the first step whose "
                             "end time reaches each listed time (plus the last step). Overrides the "
                             "--thermal-output-every / --mechanics-output-every cadence when given.")
    parser.add_argument("--prescribed-temperature-file",
                        default=cfg(config, "prescribed_temperature_file", None),
                        help="npz with 'time' (n_frames,) [s], 'T' (n_frames, n_nodes) [K] and optional "
                             "'points' (n_nodes, 3) [m]: nodal temperature history from an external solver "
                             "(e.g. CFD). The thermal solve is skipped; every step takes the field linearly "
                             "interpolated at the step end time (held outside the frame range). Phase "
                             "bookkeeping and mechanics run unchanged.")
    parser.add_argument("--powder-elset", default=cfg(config, "powder_elset", None),
                        help="Name of an inp ELSET whose cells are PERMANENT powder: excluded from "
                             "substrate/support classification and from printing, thermally active "
                             "as powder from step 0. Combine with --powder-solid-E to make them "
                             "mechanically load-bearing (weak-solid powder, Kaess 2023 convention).")
    parser.add_argument("--powder-solid-E", type=float,
                        default=cfg(config, "powder_solid_E", None),
                        help="Weak-solid powder Young's modulus in Pa (Kaess 2023: 10e9). When set "
                             "(requires --powder-elset), permanent-powder cells join the mechanics "
                             "active set with this constant E, --powder-solid-yield, zero hardening "
                             "and the solid alpha(T) curve; they are deactivated (depowdered) for the "
                             "release solve. None keeps legacy behavior (powder carries no load).")
    parser.add_argument("--powder-solid-yield", type=float,
                        default=cfg(config, "powder_solid_yield", 1.0e6),
                        help="Weak-solid powder yield stress in Pa (Kaess 2023: 1e6).")
    parser.add_argument("--powder-solid-hardening", type=float,
                        default=cfg(config, "powder_solid_hardening", 1.0e7),
                        help="Weak-solid powder hardening modulus in Pa. The reference model is "
                             "ideally plastic (H=0), but H=0 over ~30k permanently-yielded powder "
                             "cells makes the consistent tangent semi-definite and Newton stalls at "
                             "~1e-3 relative regardless of increment cutback (observed). The default "
                             "0.1%% of E adds <1 MPa at 10%% strain - a documented regularization "
                             "deviation, not physics.")
    parser.add_argument("--thermal-mass-lumping", action="store_true",
                        default=cfg(config, "thermal_mass_lumping", False),
                        help="Evaluate the thermal transient/source (mass-map) terms with the TET4 "
                             "vertex quadrature rule instead of the interior Gauss points. For linear "
                             "tets this is exactly row-sum capacitance lumping (Abaqus first-order "
                             "heat-transfer element behavior): the capacitance matrix becomes diagonal, "
                             "restoring the discrete maximum principle that suppresses activation "
                             "undershoot; conduction is unaffected (constant gradients). Requires "
                             "--quadrature-order 2 (4 equal-weight points).")
    parser.add_argument("--mechanics-bbar", choices=("auto", "on", "off"),
                        default=cfg(config, "mechanics_bbar", "auto"),
                        help="B-bar (element-average volumetric strain) for the mechanics element. "
                             "auto = on for HEX8, off for TET4. On HEX8 this is the Abaqus C3D8 "
                             "selective-reduced-integration behavior and prevents volumetric locking "
                             "under J2 flow (checkerboard hydrostatic pressure). On TET4 the strain "
                             "is element-constant, so B-bar is an exact no-op - TET4 locking needs a "
                             "hex mesh (or nodal averaging, not implemented).")
    parser.add_argument("--mechanics-bbar-thermal", choices=("consistent", "legacy"),
                        default=cfg(config, "mechanics_bbar_thermal", "consistent"),
                        help="Eigenstrains under B-bar. consistent (default, F4 N2 2026-11-20): the element "
                             "average acts on the volumetric part of eps - eps_ref - eps_th, matching the "
                             "strain discretizations as COMSOL does. legacy: only tr(grad u) is averaged "
                             "(runs before 2026-11-20); it suppresses bending driven by an in-element "
                             "temperature gradient (D-layer M2: -100%% at one element per section).")
    parser.add_argument("--mechanics-direct-solver", action="store_true",
                        default=cfg(config, "mechanics_direct_solver", False),
                        help="Hybrid solver mode: route every mechanics solve (build steps and "
                             "release) to the direct PARDISO path even when --xla-linear-solver "
                             "is iterative; thermal solves keep the configured solver. The v159 "
                             "group-A diagnostics measured Jacobi-scaled kappa ~1e6 for the "
                             "mechanics tangent versus ~30 for the thermal system.")
    parser.add_argument("--mechanics-max-cuts", type=int,
                        default=cfg(config, "mechanics_max_cuts", 0),
                        help="Abaqus-style automatic increment cutback for mechanics solves: on Newton "
                             "failure retry the thermal-load increment in 2,4,...,2**N equal substeps "
                             "(temperature interpolated from the last accepted mechanics state). Substeps "
                             "are pure Newton continuation - the final substep solves the exact original "
                             "problem and no plastic state is committed in between. 0 disables (legacy).")
    parser.add_argument("--thermal-output-every", type=int, default=cfg(config, "thermal_output_every", 0))
    parser.add_argument("--mechanics-output-every", type=int, default=cfg(config, "mechanics_output_every", 1))
    parser.add_argument("--summary-every", type=int, default=cfg(config, "summary_every", 1))
    # ---- online in-circle pyrometer observables (D-V2-25, IET-20) ----
    # DEFAULT OFF. With --online-observables absent, recorder_from_args() returns
    # None and no observation code runs at all: the solve path is untouched.
    # These exist because VTU-cadence output cannot resolve a 3.077 ms beam
    # dwell without writing whole-mesh files; the recorder writes a few scalars
    # per solver step instead, at dt = 76.9 us.
    parser.add_argument("--online-observables", dest="online_observables",
                        action="store_true",
                        default=cfg(config, "online_observables", False),
                        help="Accumulate in-circle pyrometer observables every "
                             "solver step into online_observables.jsonl. Writes "
                             "no VTU and stores no field. Off by default.")
    parser.add_argument("--no-online-observables", dest="online_observables",
                        action="store_false")
    parser.add_argument("--online-observables-run-id",
                        default=cfg(config, "online_observables_run_id", None),
                        help="Opaque manifest digest binding JSONL/meta to this run.")
    parser.add_argument("--online-observables-window",
                        default=cfg(config, "online_observables_window", "0.45,0.90"),
                        help="t_lo,t_hi [s] recording window (default 0.45,0.90).")
    parser.add_argument("--online-observables-every", type=int,
                        default=cfg(config, "online_observables_every", 1),
                        help="Record every N-th solver step inside the window "
                             "(1 = every step, the default).")
    parser.add_argument("--online-observables-spot-center",
                        default=cfg(config, "online_observables_spot_center", ""),
                        help="x,y [m] pyrometer spot centre; empty = mesh xy "
                             "bounding-box centre, matching analyze_pyrometer.py.")
    parser.add_argument("--online-observables-spot-diameter", type=float,
                        default=cfg(config, "online_observables_spot_diameter", 2.0e-3))
    parser.add_argument("--online-observables-threshold-c", type=float,
                        default=cfg(config, "online_observables_threshold_c", 1000.0),
                        help="Pyrometer lower limit [degC] for the adopted "
                             "conditional average.")
    parser.add_argument("--online-observables-range-max-c", type=float,
                        default=cfg(config, "online_observables_range_max_c", 3000.0),
                        help="Pyrometer upper limit [degC]; used for over-range "
                             "counting only, never to clamp a reading.")
    parser.add_argument("--online-observables-wavelengths-um",
                        default=cfg(config, "online_observables_wavelengths_um", "0.95,1.05"),
                        help="Two-colour channel wavelengths [um], shorter first.")
    parser.add_argument("--online-observables-probes",
                        default=cfg(config, "online_observables_probes", ""),
                        help="Fixed probe points as 'x,y,z;x,y,z;...' [m] for the "
                             "Fig 15/16 target (D-V2-27). Empty = no probes.")
    parser.add_argument("--online-observables-all-depths",
                        dest="online_observables_all_depths", action="store_true",
                        default=cfg(config, "online_observables_all_depths", False),
                        help="Include sub-surface cells; default is top layer only, "
                             "because a pyrometer is an optical surface instrument.")
    parser.add_argument("--calibration-dir", default=cfg(config, "calibration_dir", None))
    parser.add_argument("--output-dir", default=cfg(config, "output_dir", "/home/user/work/159/output/inp_thermal_stress_oneway_layers"))
    return parser


def parse_args():
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=None)
    config_args, _ = config_parser.parse_known_args()
    config = read_config(config_args.config)
    parser = build_parser(config)
    args = parser.parse_args()
    args.config = config_args.config
    return args
