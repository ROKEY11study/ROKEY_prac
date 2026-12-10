from types import SimpleNamespace

import numpy as np
import pytest

from suction_sim.candidates import model_candidates
from suction_sim.geometry import (
    Camera, depth_meters, image_array, outward_axis, point_and_normal, rotation, suction_pose,
)


def image(data, encoding, *, big_endian=False):
    height, width = data.shape[:2]
    return SimpleNamespace(data=data.tobytes(), height=height, width=width, encoding=encoding,
                           is_bigendian=big_endian, step=data.strides[0])


def test_rgb_depth_formats_and_units():
    bgr = np.array([[[11, 22, 33], [2, 4, 8]]], dtype=np.uint8)
    np.testing.assert_array_equal(image_array(image(bgr, "bgr8")), bgr[..., ::-1])
    np.testing.assert_array_equal(image_array(image(bgr, "rgb8")), bgr)
    depth = np.array([[1250, 500]], dtype=">u2")
    np.testing.assert_array_equal(depth_meters(image(depth, "16UC1", big_endian=True)), [[1.25, .5]])
    depth = np.array([[1.25, .5]], dtype="<f4")
    np.testing.assert_array_equal(depth_meters(image(depth, "32FC1")), depth)
    with pytest.raises(ValueError, match="Expected metric"):
        depth_meters(image(bgr, "rgb8"))


def test_backprojection_and_approach_quaternion():
    camera = Camera(fx=300., fy=320., cx=32., cy=24.)
    pixel = (34., 21.)
    point = camera.pixel_to_point(*pixel, .75)
    np.testing.assert_allclose(camera.point_to_pixel(point), pixel)
    depth = np.full((48, 64), .75)
    center, normal = point_and_normal(depth, camera, *pixel)
    np.testing.assert_allclose(center, point)
    np.testing.assert_allclose(normal, [0., 0., -1.])
    approach = outward_axis([0., 0., -1.], normal)
    np.testing.assert_allclose(approach, [0., 0., 1.])
    np.testing.assert_allclose(rotation(suction_pose(approach, 0.))[:, 0], approach, atol=1e-14)
    depth[21, 34] = np.nan
    with pytest.raises(ValueError, match="invalid center depth"):
        point_and_normal(depth, camera, *pixel)


def test_learned_candidate_requires_product_detection():
    camera = Camera(fx=300., fy=320., cx=32., cy=24.)
    depth = np.full((48, 64), .75)
    rotation_to_base = np.diag([1., -1., -1.])
    translation = [.47, -.16, .9]
    product = {
        "product_categories": [], "candidates": [{"uv": [32, 24]}, {"uv": [34, 24]}],
        "learned_axis": {"axis_camera": [0., 0., -1.]},
    }
    assert model_candidates(product, depth, camera, rotation_to_base, translation) == []
    product["product_categories"] = [{"bbox": [20, 20, 40, 28]}]
    candidates = model_candidates(product, depth, camera, rotation_to_base, translation)
    assert [item["source"] for item in candidates] == ["frozen_axis", "frozen_point_surface_normal"]
    np.testing.assert_allclose(candidates[0]["axis"], [0., 0., -1.])
