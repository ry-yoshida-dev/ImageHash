from __future__ import annotations

from enum import Enum
from typing import override

import cv2

from .wavelet import WaveletHasher


class HashMethod(Enum):
    """
    Hash methods.

    Attributes
    ----------
    P: P
    AVERAGE: AVERAGE
    BLOCK_MEAN: BLOCK_MEAN
    COLOR_MOMENT: COLOR_MOMENT
    MARR_HILDRETH: MARR_HILDRETH
    RADIAL_VARIANCE: RADIAL_VARIANCE
    WAVELET: WAVELET
    """

    P = "P"
    AVERAGE = "AVERAGE"
    BLOCK_MEAN = "BLOCK_MEAN"
    COLOR_MOMENT = "COLOR_MOMENT"
    MARR_HILDRETH = "MARR_HILDRETH"
    RADIAL_VARIANCE = "RADIAL_VARIANCE"
    WAVELET = "WAVELET"
    # DifferenceHash = "DifferenceHash"

    @property
    def object(self) -> cv2.img_hash.ImgHashBase | WaveletHasher:
        """
        Get the object of the hash method.

        Returns
        -------
        cv2.img_hash.ImgHashBase | WaveletHasher: The object of the hash method.
        """
        match self:
            case self.P:
                return cv2.img_hash.PHash.create()
            case self.AVERAGE:
                return cv2.img_hash.AverageHash.create()
            case self.BLOCK_MEAN:
                return cv2.img_hash.BlockMeanHash.create()
            case self.COLOR_MOMENT:
                return cv2.img_hash.ColorMomentHash.create()
            case self.MARR_HILDRETH:
                return cv2.img_hash.MarrHildrethHash.create()
            case self.RADIAL_VARIANCE:
                return cv2.img_hash.RadialVarianceHash.create()
            case self.WAVELET:
                return WaveletHasher()

    @property
    def opencv_name(self) -> str:
        """
        Name of the hash algorithm, as used by OpenCV's `cv2.img_hash` classes.

        Returns
        -------
        str
            The algorithm name (e.g. "PHash").
        """
        match self:
            case self.P:
                return "PHash"
            case self.AVERAGE:
                return "AverageHash"
            case self.BLOCK_MEAN:
                return "BlockMeanHash"
            case self.COLOR_MOMENT:
                return "ColorMomentHash"
            case self.MARR_HILDRETH:
                return "MarrHildrethHash"
            case self.RADIAL_VARIANCE:
                return "RadialVarianceHash"
            case self.WAVELET:
                return "WaveletHash"

    @property
    def hash_size(self) -> int:
        """
        Hash size.

        Returns
        -------
        int: The size of the hash.
        """
        match self:
            case self.P | self.AVERAGE:
                return 8
            case self.BLOCK_MEAN:
                return 32
            case self.COLOR_MOMENT:
                return 42
            case self.MARR_HILDRETH:
                return 72
            case self.RADIAL_VARIANCE:
                return 40
            case self.WAVELET:
                raise ValueError(
                    "HashMethod.WAVELET does not have a fixed hash_size. Use WaveletHasher.hash_size from your WaveletHasher instance instead."
                )

    @property
    def is_bit_convertible(self) -> bool:
        """
        Whether the hash is binary.

        Returns
        -------
        bool: Whether the hash is binary.
        """
        match self:
            case self.COLOR_MOMENT:
                return False
            case _:
                return True

    @override
    def __str__(self) -> str:
        return self.value

    @override
    def __repr__(self) -> str:
        return self.value
