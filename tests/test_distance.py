import cv2
import numpy as np
import pytest
from array_type import NumericArray

from image_hash import HashMethod, ImageHasher

from ._helpers import build_hasher

HAMMING_METHODS = [
    HashMethod.P,
    HashMethod.AVERAGE,
    HashMethod.BLOCK_MEAN,
    HashMethod.MARR_HILDRETH,
]
OPENCV_METHODS = [method for method in HashMethod if method is not HashMethod.WAVELET]


def create_opencv_hash(method: HashMethod) -> cv2.img_hash.ImgHashBase:
    match method:
        case HashMethod.P:
            return cv2.img_hash.PHash.create()
        case HashMethod.AVERAGE:
            return cv2.img_hash.AverageHash.create()
        case HashMethod.BLOCK_MEAN:
            return cv2.img_hash.BlockMeanHash.create()
        case HashMethod.COLOR_MOMENT:
            return cv2.img_hash.ColorMomentHash.create()
        case HashMethod.MARR_HILDRETH:
            return cv2.img_hash.MarrHildrethHash.create()
        case HashMethod.RADIAL_VARIANCE:
            return cv2.img_hash.RadialVarianceHash.create()
        case HashMethod.WAVELET:
            raise ValueError("OpenCV has no wavelet hash")


@pytest.mark.parametrize("method", OPENCV_METHODS)
def test_hash_is_the_one_of_the_named_opencv_algorithm(
    method: HashMethod, dummy_images: dict[str, NumericArray]
) -> None:
    image = dummy_images["source"]
    expected = create_opencv_hash(method).compute(image)
    np.testing.assert_array_equal(
        build_hasher(method).compute(image), expected.flatten()
    )
    assert hasattr(cv2.img_hash, method.opencv_name)
    assert method.opencv_name.upper().startswith(method.value.replace("_", ""))


@pytest.mark.parametrize("method", list(HashMethod))
def test_text_form_is_the_method_name(method: HashMethod) -> None:
    assert str(method) == method.name
    assert repr(method) == method.name


@pytest.mark.parametrize("method", HAMMING_METHODS)
def test_hamming_distance_matches_opencv(
    method: HashMethod, dummy_images: dict[str, NumericArray]
) -> None:
    algorithm = create_opencv_hash(method)
    hasher = build_hasher(method)
    one, two = dummy_images["source"], dummy_images["negative"]
    distance = hasher.measure_cross_distance(
        hasher.to_binary(hasher.compute(one)), hasher.to_binary(hasher.compute(two))
    )
    assert distance.shape == (1, 1)
    assert distance[0, 0] == algorithm.compare(
        algorithm.compute(one), algorithm.compute(two)
    )


def test_color_moment_distance_is_opencv_distance_over_10000(
    dummy_images: dict[str, NumericArray],
) -> None:
    algorithm = create_opencv_hash(HashMethod.COLOR_MOMENT)
    hasher = build_hasher(HashMethod.COLOR_MOMENT)
    one, two = dummy_images["source"], dummy_images["negative"]
    distance = hasher.measure_cross_distance(hasher.compute(one), hasher.compute(two))
    expected = algorithm.compare(algorithm.compute(one), algorithm.compute(two))
    assert distance[0, 0] == pytest.approx(expected / 10000)


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        (HashMethod.P, [[0, 2, 1], [2, 0, 3], [1, 3, 0]]),
        (
            HashMethod.COLOR_MOMENT,
            [[0, 2**0.5, 1], [2**0.5, 0, 3**0.5], [1, 3**0.5, 0]],
        ),
    ],
)
def test_pairwise_distances_of_known_hashes(
    method: HashMethod, expected: list[list[float]]
) -> None:
    hashes = np.array([[0, 0, 0], [1, 1, 0], [0, 0, 1]], dtype=np.uint8)
    first_hash = hashes.reshape(-1)[:3]
    hasher: ImageHasher = build_hasher(method)
    np.testing.assert_allclose(hasher.measure_pairwise_distance(hashes), expected)
    np.testing.assert_allclose(
        hasher.measure_cross_distance(first_hash, hashes), expected[:1]
    )
    np.testing.assert_allclose(
        hasher.measure_cross_distance(hashes[1:], hashes), expected[1:]
    )
