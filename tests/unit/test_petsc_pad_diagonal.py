"""PETSc tangent cache: rows with no diagonal in the COO pattern (nodes of no cell, e.g. powder-only nodes of a
mechanics problem on a cell subset) get a zero diagonal so Dirichlet zeroRows works; full patterns are unchanged."""
import os
import types

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as onp  # noqa: E402
import pytest  # noqa: E402

petsc = pytest.importorskip("petsc4py")
from jax_fem.solver import _PetscTangentCache  # noqa: E402


def problem(I, J, V, n, dirichlet_rows):
    fe = types.SimpleNamespace(vec=1, node_inds_list=[onp.asarray(dirichlet_rows)], vec_inds_list=[0],
                               _dirichlet_bc_version=0)
    return types.SimpleNamespace(num_total_dofs_all_vars=n, I=onp.asarray(I), J=onp.asarray(J), V=onp.asarray(V, float),
                                 fes=[fe], offset=[0])


def dense(mat):
    ia, ja, a = mat.getValuesCSR()
    n = len(ia) - 1
    out = onp.zeros((n, n))
    for r in range(n):
        out[r, ja[ia[r]:ia[r + 1]]] = a[ia[r]:ia[r + 1]]
    return out


def test_orphan_row_gets_unit_dirichlet_diagonal():
    # 2x2 block on dofs 0, 1; dof 2 belongs to no cell and is Dirichlet
    p = problem([0, 0, 1, 1], [0, 1, 0, 1], [4.0, -1.0, -1.0, 3.0], 3, [2])
    cache = _PetscTangentCache(p)
    assert list(cache.pad_diag) == [2]
    A = dense(cache.update(p))
    onp.testing.assert_array_equal(A, [[4.0, -1.0, 0.0], [-1.0, 3.0, 0.0], [0.0, 0.0, 1.0]])


def test_full_pattern_is_not_padded():
    p = problem([0, 0, 1, 1], [0, 1, 0, 1], [4.0, -1.0, -1.0, 3.0], 2, [1])
    cache = _PetscTangentCache(p)
    assert len(cache.pad_diag) == 0
    A = dense(cache.update(p))
    onp.testing.assert_array_equal(A, [[4.0, -1.0], [0.0, 1.0]])
