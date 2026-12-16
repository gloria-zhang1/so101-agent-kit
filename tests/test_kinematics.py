import numpy as np
import pytest

from motion.kinematics import forward, inverse


@pytest.mark.parametrize(("pose", "xyz"), [
    ((0, 0, 0, 0, 0), (0.391361470, -0.000009212, 0.226469710)),
    ((30, -20, -45, 20, 5), (0.20188184, -0.09494326, 0.46343139)),
])
def test_fk_matches_independent_raw_urdf_matrix_chain(pose, xyz):
    np.testing.assert_allclose(forward(pose), xyz, atol=1e-8)


def test_bounded_inverse_hits_goal_and_preserves_seed_roll():
    target = (0.25, 0.05, 0.18)
    result = inverse(target, seed_deg=(0, 0, 0, 0, 18))
    assert result.joints_deg[-1] == pytest.approx(18)
    attained = forward(result.joints_deg)
    np.testing.assert_allclose(attained, result.xyz_m, atol=1e-12)
    assert np.linalg.norm(target - attained) == pytest.approx(result.error_m)
    assert result.error_m <= 0.0005


def test_unreachable_invalid_and_out_of_range_inputs():
    with pytest.raises(ValueError, match="maximum reach"):
        inverse([1, 1, 1])
    with pytest.raises(ValueError, match="No bounded solution"):
        inverse([-0.4, 0, 0.15])
    with pytest.raises(ValueError, match="finite"):
        inverse([np.nan, 0, 0])
    with pytest.raises(ValueError, match="limit"):
        forward([0, 110, 0, 0, 0])
