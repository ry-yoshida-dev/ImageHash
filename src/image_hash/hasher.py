from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import cv2
import numpy as np
from array_type import FloatArray, IntegerArray, NumericArray, UInt8Array

from .method import HashMethod
from .wavelet import WaveletHasher


@dataclass
class ImageHasher(ABC):
    """
    Base class for hash distance computation.

    Use build(method) to get BitwiseHasher or VectorHasher depending on the method.
    """

    # Concrete hashers register themselves here, so build() needs no import of its subclasses.
    _implementations: ClassVar[dict[bool, type[ImageHasher]]] = {}

    method: HashMethod
    hash_obj: cv2.img_hash.ImgHashBase | WaveletHasher

    def __init_subclass__(cls, *, is_bit_convertible: bool) -> None:
        """
        Register a concrete hasher for bit-convertible or vector methods.

        Parameters
        ----------
        is_bit_convertible : bool
            Whether the subclass handles methods whose hashes convert to bits.
        """
        super().__init_subclass__()
        ImageHasher._implementations[is_bit_convertible] = cls

    @abstractmethod
    def __post_init__(self) -> None:
        """
        Validate the fields after dataclass initialization.

        Concrete hashers check here that the method suits them.
        """

    def compute(self, image: NumericArray) -> NumericArray:
        """
        Compute hash value from an image using the underlying hash object (_obj).

        NOTE
        - Standard cv2.img_hash.ImgHashBase.compare() does not work because flatten() is conducted.

        Parameters
        ----------
        image : np.ndarray
            BGR or grayscale image (OpenCV-style).

        Returns
        -------
        np.ndarray
            Hash array (e.g. shape (8,) for 64-bit methods). dtype and shape depend on the method.
        """
        return self.hash_obj.compute(image).flatten()

    @staticmethod
    def to_binary(arr: NumericArray) -> IntegerArray:
        """
        Convert hash array(s) (e.g. uint8 bytes) to binary array(s) (0/1).

        Use this before measure_* when the hash is raw bytes.
        Supports both a single hash and a stack of hashes in one call.

        Parameters
        ----------
        arr : np.ndarray
            - 1D: single hash, e.g. shape (8,) uint8 for 8-byte hash.
            - 2D: stacked hashes, shape (N, num_bytes) e.g. (N, 8).

        Returns
        -------
        np.ndarray
            - 1D input -> 1D binary, shape (num_bits,) dtype uint8, values 0 or 1.
            - 2D input -> 2D binary, shape (N, num_bits) for use with measure_pairwise_distance.
        """
        arr_u8: UInt8Array = np.asarray(arr).astype(np.uint8)
        if arr_u8.ndim == 1:
            return np.unpackbits(arr_u8)
        if arr_u8.ndim == 2:
            return np.unpackbits(arr_u8, axis=1)
        raise ValueError("arr must be 1D (single hash) or 2D (stack of hashes).")

    @abstractmethod
    def measure_cross_distance(
        self,
        hash_one: NumericArray,
        hash_two: NumericArray,
    ) -> FloatArray:
        """
        Measure cross distance(s) between hash_one and hash_two.

        For bit methods, inputs must be already binarized (use to_binary() if needed).

        Parameters
        ----------
        hash_one : np.ndarray
            First hash or stack of hashes (1D or 2D).
        hash_two : np.ndarray
            Second hash or stack of hashes (1D or 2D).

        Returns
        -------
        np.ndarray
            - Two 1D hashes -> shape (1, 1).
            - 1D vs 2D or 2D vs 2D -> shape (n1, n2) distance matrix.
        """

    @abstractmethod
    def measure_pairwise_distance(self, hash_values: NumericArray) -> FloatArray:
        """
        Measure pairwise distance matrix between multiple hashes (all pairs).

        Parameters
        ----------
        hash_values : np.ndarray
            Array of hashes (already binarized; use to_binary() beforehand if needed).

        Returns
        -------
        np.ndarray
            Pairwise distance matrix (N, N).
        """

    @classmethod
    def build(
        cls, method: HashMethod, wavelet_obj: WaveletHasher | None = None
    ) -> ImageHasher:
        """
        Create BitwiseHasher or VectorHasher according to the method.

        Parameters
        ----------
        method : HashMethod
            The hash method to use.
        wavelet_obj: WaveletHasher | None
            The wavelet object to use.

        Returns
        -------
        ImageHasher
            BitwiseHasher for bit-convertible methods (Hamming distance),
            VectorHasher otherwise (Euclidean distance).
        """
        implementation = ImageHasher._implementations[method.is_bit_convertible]
        if method == HashMethod.WAVELET:
            if wavelet_obj is None:
                wavelet_obj = WaveletHasher()
                warnings.warn(
                    "Wavelet object is not provided, using default values.",
                    stacklevel=2,
                )
            return implementation(method=method, hash_obj=wavelet_obj)
        if wavelet_obj is not None:
            warnings.warn(
                "Wavelet object is not used for non-WAVELET methods.", stacklevel=2
            )
        return implementation(method=method, hash_obj=method.object)
