import numpy as np
import pytest
from array_type import NumericArray, UInt8Array

from image_hash import WaveletHasher
from image_hash.wavelet import WaveletMode


def make_noise_image(height: int, width: int) -> UInt8Array:
    return np.random.default_rng(3).integers(0, 256, (height, width), dtype=np.uint8)


def to_bits(hash_value: NumericArray) -> UInt8Array:
    return np.unpackbits(hash_value.astype(np.uint8))


@pytest.mark.parametrize("remove_max_haar_ll", [True, False])
@pytest.mark.parametrize("hash_size", [4, 8])
def test_bits_mark_the_cells_brighter_than_the_median(
    hash_size: int, remove_max_haar_ll: bool
) -> None:
    """The Haar low band holds the cell means, so the bits follow from the cells alone."""
    cell_count = hash_size * hash_size
    levels = np.random.default_rng(0).permutation(cell_count).astype(np.uint8) * 3
    cells = levels.reshape(hash_size, hash_size)
    image = cells.repeat(8, axis=0).repeat(8, axis=1)
    hasher = WaveletHasher(hash_size=hash_size, remove_max_haar_ll=remove_max_haar_ll)
    np.testing.assert_array_equal(
        to_bits(hasher.compute(image)), levels > np.median(levels)
    )


def test_a_flat_image_sets_no_bit() -> None:
    image = np.full((64, 64), 120, dtype=np.uint8)
    assert not WaveletHasher().compute(image).any()


@pytest.mark.parametrize(
    ("height", "width", "expected_scale"),
    [(100, 70, 64), (64, 200, 64), (63, 63, 32), (5, 300, 8)],
)
def test_default_scale_is_the_largest_power_of_two_in_the_shorter_side(
    height: int, width: int, expected_scale: int
) -> None:
    image = make_noise_image(height, width)
    # Haar cell means hardly depend on the scale, while a longer filter shows it.
    mode = WaveletMode.Daubechies
    default_hash = WaveletHasher(mode=mode).compute(image)
    for image_scale in (8, 16, 32, 64, 128):
        is_same = np.array_equal(
            default_hash,
            WaveletHasher(image_scale=image_scale, mode=mode).compute(image),
        )
        assert is_same == (image_scale == expected_scale)


def test_gray_and_bgr_images_of_the_same_content_match() -> None:
    gray = make_noise_image(64, 64)
    bgr = np.stack([gray, gray, gray], axis=-1)
    hasher = WaveletHasher()
    np.testing.assert_array_equal(hasher.compute(gray), hasher.compute(bgr))


@pytest.mark.parametrize("shape", [(64,), (1, 64, 64, 3)])
def test_rejects_other_numbers_of_dimensions(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="2D or 3D"):
        _ = WaveletHasher().compute(np.zeros(shape, dtype=np.uint8))


@pytest.mark.parametrize("mode", list(WaveletMode))
def test_every_mode_hashes_by_low_frequency_content(mode: WaveletMode) -> None:
    """A bright right half sets the right half of the bits, whatever the wavelet."""
    image = np.zeros((64, 64), dtype=np.uint8)
    image[:, 32:] = np.linspace(100, 200, 32, dtype=np.uint8)
    hash_value = WaveletHasher(mode=mode).compute(image)
    bits = to_bits(hash_value).reshape(8, 8)
    assert bits[:, 5:].all()
    assert not bits[:, :3].any()


def test_rejects_a_mode_whose_filter_is_too_long_for_the_scale() -> None:
    """The 8-tap filter halves 64 pixels three times at most, and a 4x4 hash needs four."""
    image = make_noise_image(64, 64)
    at_the_limit = WaveletHasher(hash_size=8, mode=WaveletMode.Daubechies)
    assert at_the_limit.compute(image).shape == (8,)
    with pytest.raises(ValueError, match="larger image_scale"):
        _ = WaveletHasher(hash_size=4, mode=WaveletMode.Daubechies).compute(image)


def test_compare_counts_the_differing_bits() -> None:
    one = np.array([0b11110000, 0b00000001], dtype=np.uint8)
    two = np.array([0b11000000, 0b00000000], dtype=np.uint8)
    assert WaveletHasher().compare(one, two) == 3.0
