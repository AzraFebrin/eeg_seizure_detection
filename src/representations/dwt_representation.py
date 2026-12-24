"""DWT representation for EEG classification."""

import numpy as np
import pywt
from PIL import Image

N_CHANNELS = 18
N_SAMPLES = 2048
FS = 256.0
DWT_WAVELET = 'db4'
DWT_LEVEL = 5
DWT_MODE = 'symmetric'
DWT_TIME_BINS = 256
DWT_BAND_NAMES = ['A5', 'D5', 'D4', 'D3', 'D2', 'D1']
GRID_ROWS = 3
GRID_COLS = 6
DWT_VMIN = 0.0
DWT_VMAX = 4.645373344421387
INTENSITY_EPSILON = 1e-12
FINAL_GAMMA = 0.25


def generate_dwt_coefficients(eeg_signal):

    eeg_signal = np.asarray(
        eeg_signal,
        dtype=np.float32
    )

    assert eeg_signal.shape == (
        N_CHANNELS,
        N_SAMPLES
    )

    coefficients = pywt.wavedec(

        eeg_signal,

        wavelet=DWT_WAVELET,

        mode=DWT_MODE,

        level=DWT_LEVEL,

        axis=-1

    )

    assert len(coefficients) == DWT_LEVEL + 1

    for coefficient in coefficients:

        assert np.isfinite(coefficient).all()

    return coefficients


def generate_dwt_representation(eeg_signal):

    coefficients = generate_dwt_coefficients(
        eeg_signal
    )

    representation = np.zeros(

        (
            N_CHANNELS,
            DWT_LEVEL + 1,
            DWT_TIME_BINS
        ),

        dtype=np.float32

    )

    target_positions = np.linspace(
        0.0,
        1.0,
        DWT_TIME_BINS
    )

    for band_idx, coefficient in enumerate(
        coefficients
    ):

        log_power = np.log1p(
            np.abs(coefficient) ** 2
        )

        source_positions = np.linspace(

            0.0,

            1.0,

            coefficient.shape[-1]

        )

        for channel_idx in range(N_CHANNELS):

            representation[
                channel_idx,
                band_idx
            ] = np.interp(

                target_positions,

                source_positions,

                log_power[channel_idx]

            )

    assert np.isfinite(representation).all()

    assert np.all(representation >= 0)

    return representation


def dwt_to_image(
    representation,
    image_size=224,
    gamma=1.0
):

    assert representation.shape == (
        N_CHANNELS,
        DWT_LEVEL + 1,
        DWT_TIME_BINS
    )

    assert np.isfinite(representation).all()
    assert gamma > 0

    scaled = np.clip(

        (representation - DWT_VMIN)

        / max(
            DWT_VMAX - DWT_VMIN,
            INTENSITY_EPSILON
        ),

        0.0,
        1.0

    )

    corrected = np.power(
        scaled,
        gamma
    ).astype(np.float32)

    canvas = np.zeros(

        (image_size, image_size),

        dtype=np.uint8

    )

    row_edges = np.linspace(

        0,

        image_size,

        GRID_ROWS + 1,

        dtype=int

    )

    col_edges = np.linspace(

        0,

        image_size,

        GRID_COLS + 1,

        dtype=int

    )

    for channel_idx in range(N_CHANNELS):

        row = channel_idx // GRID_COLS
        col = channel_idx % GRID_COLS

        top = row_edges[row]
        bottom = row_edges[row + 1]

        left = col_edges[col]
        right = col_edges[col + 1]

        tile_height = bottom - top
        tile_width = right - left

        channel_array = np.flipud(

            corrected[channel_idx]

        ).astype(np.float32)

        channel_image = Image.fromarray(
            channel_array
        )

        # Horizontal temporal resizing
        channel_image = channel_image.resize(

            (tile_width, DWT_LEVEL + 1),

            resample=Image.Resampling.BILINEAR

        )

        # Vertical coefficient-band resizing
        channel_image = channel_image.resize(

            (tile_width, tile_height),

            resample=Image.Resampling.NEAREST

        )

        resized_array = np.asarray(

            channel_image,

            dtype=np.float32

        )

        resized_array = np.rint(

            np.clip(
                resized_array,
                0.0,
                1.0
            ) * 255

        ).astype(np.uint8)

        canvas[
            top:bottom,
            left:right
        ] = resized_array

    rgb_image = np.repeat(

        canvas[:, :, None],

        3,

        axis=2

    )

    return rgb_image



def generate_dwt_image(eeg_signal, image_size=224):
    """Convert one EEG observation into a CNN-compatible image."""

    representation = generate_dwt_representation(eeg_signal)

    return dwt_to_image(
        representation,
        image_size=image_size,
        gamma=FINAL_GAMMA
    )
