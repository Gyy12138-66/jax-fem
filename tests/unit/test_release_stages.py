"""--release-stages: resolution and validation (the staged solve itself is checked end to end by the C2 smoke:
a staged stage with the legacy options must reproduce the legacy release.vtu)."""
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[2]


def stepper():
    name = "stepper_for_release_stage_test"
    if name not in sys.modules:
        sys.path.insert(0, str(ROOT / "legacy"))
        sys.path.insert(0, str(ROOT / "legacy" / "v01"))
        spec = importlib.util.spec_from_file_location(name, ROOT / "jax_fem_am" / "simulation" / "stepper.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def args(**kw):
    base = dict(release_after_cooling=True, release_anchor_mode="rigid_body", release_cut_box=None,
                release_anchor_box=None, release_cell_set=None, release_stages=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_default_is_one_legacy_stage():
    s = stepper().resolve_release_stages(args(release_anchor_mode="symmetry_plane",
                                              release_cut_box=[0, 1, 0, 1, 0, 1]))
    assert s == [{"tag": None, "anchor_mode": "symmetry_plane", "cut_box": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                  "anchor_box": None, "vtk_name": "release.vtu"}]


def test_inline_and_file_lists(tmp_path):
    spec = [{"tag": "A_section", "anchor_mode": "symmetry_plane"},
            {"tag": "B_legs", "anchor_mode": "symmetry_plane", "cut_box": [-1, 0.056, 0, 1, 0, 2e-4]}]
    inline = stepper().resolve_release_stages(args(release_stages=json.dumps(spec)))
    p = tmp_path / "stages.json"
    p.write_text(json.dumps(spec))
    from_file = stepper().resolve_release_stages(args(release_stages=str(p)))
    assert inline == from_file
    assert [s["vtk_name"] for s in inline] == ["release_A_section.vtu", "release_B_legs.vtu"]
    assert inline[0]["cut_box"] is None and inline[1]["cut_box"][1] == 0.056


@pytest.mark.parametrize("bad, msg", [
    ([], "non-empty"),
    ([{"anchor_mode": "symmetry_plane"}], "tag required"),
    ([{"tag": "a"}, {"tag": "a"}], "unique"),
    ([{"tag": "a b"}], "unique"),
    ([{"tag": "a", "anchor_mode": "paper_minimal_root"}], "anchor_mode"),
    ([{"tag": "a", "cut_box": [1, 0, 0, 1, 0, 1]}], "cut_box"),
    ([{"tag": "a", "anchor_mode": "box"}], "anchor_box"),
    ([{"tag": "a", "extra": 1}], "keys"),
])
def test_invalid_specs(bad, msg):
    with pytest.raises(ValueError, match=msg):
        stepper().resolve_release_stages(args(release_stages=json.dumps(bad)))


def test_exclusive_with_legacy_cut_and_requires_release():
    st = json.dumps([{"tag": "a"}])
    with pytest.raises(ValueError, match="exclusive"):
        stepper().resolve_release_stages(args(release_stages=st, release_cut_box=[0, 1, 0, 1, 0, 1]))
    with pytest.raises(ValueError, match="requires --release-after-cooling"):
        stepper().resolve_release_stages(args(release_stages=st, release_after_cooling=False))
