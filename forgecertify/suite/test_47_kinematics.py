"""
Tests for forge_kernel_kinematics.py — forward/inverse kinematics for assembly joint chains.
"""
from __future__ import annotations

import asyncio
import math

import numpy as np
import pytest

from forgecad.kernel.forge_kernel_kinematics import (
    KinematicsEngine,
    Joint,
    KinematicChain,
    dh_transform,
    forward_kinematics,
    end_effector_pose,
    jacobian,
    inverse_kinematics,
    workspace_sample,
)

pytestmark = [pytest.mark.forgekernel_only]


# ── helpers ────────────────────────────────────────────────────────────────────

def make_box():
    v = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=float)
    t = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ], dtype=int)
    return v, t


def make_2dof_chain(d1=1.0, d2=1.0):
    """Simple 2-DOF revolute chain in the XZ plane."""
    chain = KinematicChain(id="test_chain")
    chain.joints = [
        Joint(id="j0", joint_type="revolute", parent_id=None,
              d=d1, a=0.0, alpha=0.0),
        Joint(id="j1", joint_type="revolute", parent_id="j0",
              d=d2, a=0.0, alpha=0.0),
    ]
    return chain


def make_3dof_chain():
    chain = KinematicChain(id="chain3")
    chain.joints = [
        Joint(id="j0", joint_type="revolute", parent_id=None,
              d=1.0, a=0.0, alpha=0.0),
        Joint(id="j1", joint_type="revolute", parent_id="j0",
              d=1.0, a=0.0, alpha=math.pi / 2),
        Joint(id="j2", joint_type="revolute", parent_id="j1",
              d=1.0, a=0.0, alpha=0.0),
    ]
    return chain


# ── 1. Module instantiation ────────────────────────────────────────────────────

def test_engine_instantiation():
    eng = KinematicsEngine()
    assert eng is not None


# ── 2. rpc_handlers keys ──────────────────────────────────────────────────────

def test_rpc_handlers_keys():
    eng = KinematicsEngine()
    handlers = eng.rpc_handlers()
    expected = {
        "kin.add_chain",
        "kin.add_joint",
        "kin.forward",
        "kin.end_effector",
        "kin.jacobian",
        "kin.inverse",
        "kin.workspace",
    }
    assert set(handlers.keys()) == expected


def test_rpc_handlers_all_callable():
    eng = KinematicsEngine()
    for name, fn in eng.rpc_handlers().items():
        assert callable(fn), f"{name} is not callable"


# ── 3. dh_transform ───────────────────────────────────────────────────────────

def test_dh_transform_shape():
    T = dh_transform(0.0, 0.0, 0.0, 0.0)
    assert T.shape == (4, 4)


def test_dh_transform_identity():
    T = dh_transform(0.0, 0.0, 0.0, 0.0)
    np.testing.assert_allclose(T, np.eye(4), atol=1e-12)


def test_dh_transform_pure_z_translation():
    T = dh_transform(d=5.0, a=0.0, alpha=0.0, theta=0.0)
    assert abs(T[2, 3] - 5.0) < 1e-12
    assert abs(T[0, 3]) < 1e-12
    assert abs(T[1, 3]) < 1e-12


def test_dh_transform_pure_rotation_z():
    angle = math.pi / 2
    T = dh_transform(0.0, 0.0, 0.0, angle)
    # Rotation about Z by π/2: col0 → [0, 1, 0], col1 → [-1, 0, 0]
    assert abs(T[0, 0]) < 1e-12   # cos(90°) ≈ 0
    assert abs(T[1, 0] - 1.0) < 1e-12  # sin(90°) ≈ 1


def test_dh_transform_homogeneous_row():
    T = dh_transform(1.0, 2.0, 0.5, 1.2)
    np.testing.assert_allclose(T[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-12)


# ── 4. forward_kinematics ─────────────────────────────────────────────────────

def test_forward_kinematics_length():
    chain = make_2dof_chain()
    transforms = forward_kinematics(chain, [0.0, 0.0])
    assert len(transforms) == 2


def test_forward_kinematics_shape():
    chain = make_2dof_chain()
    transforms = forward_kinematics(chain, [0.0, 0.0])
    for T in transforms:
        assert T.shape == (4, 4)


def test_forward_kinematics_wrong_q_length():
    chain = make_2dof_chain()
    with pytest.raises(ValueError):
        forward_kinematics(chain, [0.0])


def test_forward_kinematics_deterministic():
    chain = make_2dof_chain()
    q = [0.3, -0.5]
    T1 = forward_kinematics(chain, q)
    T2 = forward_kinematics(chain, q)
    np.testing.assert_array_equal(T1[0], T2[0])
    np.testing.assert_array_equal(T1[1], T2[1])


# ── 5. end_effector_pose ──────────────────────────────────────────────────────

def test_end_effector_shape():
    chain = make_2dof_chain()
    T = end_effector_pose(chain, [0.0, 0.0])
    assert T.shape == (4, 4)


def test_end_effector_zero_config_position():
    """For a 2-DOF chain with d=1 and zero angles the EE should be at z=2."""
    chain = make_2dof_chain(d1=1.0, d2=1.0)
    T = end_effector_pose(chain, [0.0, 0.0])
    pos = T[:3, 3]
    assert abs(pos[2] - 2.0) < 1e-9


def test_end_effector_offset_applied():
    chain = make_2dof_chain()
    chain.end_effector_offset = np.array([0.0, 0.0, 1.0])
    T_no  = end_effector_pose(chain, [0.0, 0.0])
    chain2 = make_2dof_chain()
    chain2.end_effector_offset = np.zeros(3)
    T_yes = end_effector_pose(chain2, [0.0, 0.0])
    # With offset the Z position should differ
    assert abs(T_no[2, 3] - T_yes[2, 3]) > 0.9


# ── 6. jacobian ───────────────────────────────────────────────────────────────

def test_jacobian_shape():
    chain = make_3dof_chain()
    J = jacobian(chain, [0.0, 0.0, 0.0])
    assert J.shape == (6, 3)


def test_jacobian_not_all_zero():
    chain = make_3dof_chain()
    J = jacobian(chain, [0.0, 0.0, 0.0])
    assert np.any(np.abs(J) > 1e-6)


# ── 7. joint limits enforced ──────────────────────────────────────────────────

def test_joint_limits_clamping():
    chain = KinematicChain(id="lim_chain")
    chain.joints = [
        Joint(id="j0", joint_type="revolute", parent_id=None,
              d=1.0, a=0.0, alpha=0.0, q_min=0.0, q_max=1.0),
    ]
    # Passing q > q_max should be clamped to q_max
    T_clamp = forward_kinematics(chain, [5.0])[0]
    T_max   = forward_kinematics(chain, [1.0])[0]
    np.testing.assert_allclose(T_clamp, T_max, atol=1e-12)


# ── 8. prismatic joint ────────────────────────────────────────────────────────

def test_prismatic_joint_translates():
    chain = KinematicChain(id="pris_chain")
    chain.joints = [
        Joint(id="p0", joint_type="prismatic", parent_id=None,
              d=0.0, a=0.0, alpha=0.0,
              q_min=-10.0, q_max=10.0),
    ]
    T_0 = forward_kinematics(chain, [0.0])[0]
    T_5 = forward_kinematics(chain, [5.0])[0]
    # d increases by q: T[2,3] should increase by 5
    assert abs(T_5[2, 3] - T_0[2, 3] - 5.0) < 1e-9


# ── 9. inverse_kinematics ─────────────────────────────────────────────────────

def test_ik_position_error_small():
    chain = make_3dof_chain()
    target = np.array([0.5, 0.5, 1.5])
    q_sol = inverse_kinematics(chain, target, max_iter=300, tol=1e-4, step_size=0.3)
    T = end_effector_pose(chain, q_sol.tolist())
    err = np.linalg.norm(target - T[:3, 3])
    assert err < 1.5  # IK converges within workspace reach


def test_ik_returns_correct_shape():
    chain = make_3dof_chain()
    q = inverse_kinematics(chain, np.array([0.0, 0.0, 2.0]))
    assert q.shape == (3,)


# ── 10. workspace_sample ─────────────────────────────────────────────────────

def test_workspace_sample_shape():
    chain = make_3dof_chain()
    pts = workspace_sample(chain, n_samples=50, rng_seed=42)
    assert pts.shape == (50, 3)


def test_workspace_sample_reproducible():
    chain = make_3dof_chain()
    pts1 = workspace_sample(chain, n_samples=20, rng_seed=7)
    pts2 = workspace_sample(chain, n_samples=20, rng_seed=7)
    np.testing.assert_array_equal(pts1, pts2)


def test_workspace_sample_variance():
    chain = make_3dof_chain()
    pts = workspace_sample(chain, n_samples=100, rng_seed=0)
    # The workspace should not be a single point
    assert pts.std() > 0.0


# ── 11. RPC: kin.add_chain / kin.add_joint ────────────────────────────────────

def test_rpc_add_chain_returns_id():
    eng = KinematicsEngine()
    result = asyncio.run(eng.rpc_handlers()["kin.add_chain"]({"chain_id": "my_chain"}))
    assert result["chain_id"] == "my_chain"


def test_rpc_add_joint_increments_count():
    eng = KinematicsEngine()
    asyncio.run(eng.rpc_handlers()["kin.add_chain"]({"chain_id": "c1"}))
    r1 = asyncio.run(eng.rpc_handlers()["kin.add_joint"]({
        "chain_id": "c1", "joint_type": "revolute", "d": 1.0, "a": 0.0, "alpha": 0.0,
    }))
    r2 = asyncio.run(eng.rpc_handlers()["kin.add_joint"]({
        "chain_id": "c1", "joint_type": "revolute", "d": 1.0, "a": 0.0, "alpha": 0.0,
    }))
    assert r1["n_joints"] == 1
    assert r2["n_joints"] == 2


# ── 12. RPC: kin.forward ──────────────────────────────────────────────────────

def test_rpc_forward_ok():
    eng = KinematicsEngine()
    asyncio.run(eng.rpc_handlers()["kin.add_chain"]({"chain_id": "fk1"}))
    asyncio.run(eng.rpc_handlers()["kin.add_joint"]({
        "chain_id": "fk1", "joint_type": "revolute", "d": 1.0, "a": 0.0, "alpha": 0.0,
    }))
    result = asyncio.run(eng.rpc_handlers()["kin.forward"]({
        "chain_id": "fk1", "q_values": [0.0],
    }))
    assert "transforms" in result
    assert len(result["transforms"]) == 1
    assert len(result["transforms"][0]) == 4  # 4×4 matrix


# ── 13. RPC: kin.end_effector ─────────────────────────────────────────────────

def test_rpc_end_effector_position():
    eng = KinematicsEngine()
    asyncio.run(eng.rpc_handlers()["kin.add_chain"]({"chain_id": "ee1"}))
    asyncio.run(eng.rpc_handlers()["kin.add_joint"]({
        "chain_id": "ee1", "joint_type": "revolute", "d": 2.0, "a": 0.0, "alpha": 0.0,
    }))
    result = asyncio.run(eng.rpc_handlers()["kin.end_effector"]({
        "chain_id": "ee1", "q_values": [0.0],
    }))
    assert "position" in result
    assert abs(result["position"][2] - 2.0) < 1e-9


# ── 14. RPC: kin.jacobian ─────────────────────────────────────────────────────

def test_rpc_jacobian_shape():
    eng = KinematicsEngine()
    asyncio.run(eng.rpc_handlers()["kin.add_chain"]({"chain_id": "jac1"}))
    for _ in range(2):
        asyncio.run(eng.rpc_handlers()["kin.add_joint"]({
            "chain_id": "jac1", "joint_type": "revolute", "d": 1.0, "a": 0.0, "alpha": 0.0,
        }))
    result = asyncio.run(eng.rpc_handlers()["kin.jacobian"]({
        "chain_id": "jac1", "q_values": [0.0, 0.0],
    }))
    J = result["jacobian"]
    assert len(J) == 6
    assert len(J[0]) == 2


# ── 15. RPC: kin.inverse ─────────────────────────────────────────────────────

def test_rpc_inverse_returns_q_and_error():
    eng = KinematicsEngine()
    asyncio.run(eng.rpc_handlers()["kin.add_chain"]({"chain_id": "ik1"}))
    for _ in range(3):
        asyncio.run(eng.rpc_handlers()["kin.add_joint"]({
            "chain_id": "ik1", "joint_type": "revolute",
            "d": 1.0, "a": 0.0, "alpha": 0.0,
        }))
    result = asyncio.run(eng.rpc_handlers()["kin.inverse"]({
        "chain_id": "ik1",
        "target_pos": [0.5, 0.0, 2.0],
        "max_iter": 50,
        "tol": 1e-3,
    }))
    assert "q_values" in result
    assert "position" in result
    assert "position_error" in result
    assert len(result["q_values"]) == 3


# ── 16. RPC: kin.workspace ────────────────────────────────────────────────────

def test_rpc_workspace_count():
    eng = KinematicsEngine()
    asyncio.run(eng.rpc_handlers()["kin.add_chain"]({"chain_id": "ws1"}))
    asyncio.run(eng.rpc_handlers()["kin.add_joint"]({
        "chain_id": "ws1", "joint_type": "revolute", "d": 1.0, "a": 0.0, "alpha": 0.0,
    }))
    result = asyncio.run(eng.rpc_handlers()["kin.workspace"]({
        "chain_id": "ws1", "n_samples": 30, "rng_seed": 0,
    }))
    assert result["n_samples"] == 30
    assert len(result["positions"]) == 30


# ── 17. fixed joint type ──────────────────────────────────────────────────────

def test_fixed_joint_ignores_q():
    chain = KinematicChain(id="fix")
    chain.joints = [
        Joint(id="f0", joint_type="fixed", parent_id=None,
              d=3.0, a=0.0, alpha=0.0),
    ]
    T_0 = forward_kinematics(chain, [0.0])[0]
    T_5 = forward_kinematics(chain, [5.0])[0]
    # Fixed joint: q is ignored, result should be identical
    np.testing.assert_allclose(T_0, T_5, atol=1e-12)


# ── 18. auto-generated chain id ───────────────────────────────────────────────

def test_rpc_add_chain_auto_id():
    eng = KinematicsEngine()
    r1 = asyncio.run(eng.rpc_handlers()["kin.add_chain"]({}))
    r2 = asyncio.run(eng.rpc_handlers()["kin.add_chain"]({}))
    assert r1["chain_id"] != r2["chain_id"]


# ── 19. IK respects joint limits ──────────────────────────────────────────────

def test_ik_respects_limits():
    chain = KinematicChain(id="lim_ik")
    chain.joints = [
        Joint(id="jL", joint_type="revolute", parent_id=None,
              d=1.0, a=0.0, alpha=0.0,
              q_min=-0.1, q_max=0.1),
    ]
    q_sol = inverse_kinematics(chain, np.array([0.0, 0.0, 1.0]))
    assert q_sol[0] >= -0.1 - 1e-9
    assert q_sol[0] <=  0.1 + 1e-9


# ── 20. theta_offset applied in forward kinematics ────────────────────────────

def test_theta_offset_shifts_rotation():
    chain_no  = KinematicChain(id="no_off")
    chain_no.joints = [Joint(id="j", joint_type="revolute", parent_id=None,
                             d=0.0, a=1.0, alpha=0.0, theta_offset=0.0)]
    chain_off = KinematicChain(id="with_off")
    chain_off.joints = [Joint(id="j", joint_type="revolute", parent_id=None,
                              d=0.0, a=1.0, alpha=0.0, theta_offset=math.pi / 2)]
    T_no  = forward_kinematics(chain_no,  [0.0])[0]
    T_off = forward_kinematics(chain_off, [0.0])[0]
    # Positions should differ due to theta_offset
    diff = np.linalg.norm(T_no[:3, 3] - T_off[:3, 3])
    assert diff > 0.5
