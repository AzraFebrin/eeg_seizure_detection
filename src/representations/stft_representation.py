"""STFT representation for EEG classification."""

import numpy as np
from scipy.signal import stft
from PIL import Image

N_CHANNELS = 18
N_SAMPLES = 2048
FS = 256.0
STFT_WINDOW = 'hann'
NPERSEG = 256
NOVERLAP = 128
NFFT = 256
EXPECTED_FREQ_BINS = 129
EXPECTED_TIME_FRAMES = 15
GRID_ROWS = 3
GRID_COLS = 6
STFT_VMIN = 0.0
STFT_VMAX = 0.19552095234394073
INTENSITY_EPSILON = 1e-12
FINAL_GAMMA = 0.25


def generate_stft(eeg_signal):

    eeg_signal = np.asarray(
        eeg_signal,
        dtype=np.float32
    )

    assert eeg_signal.shape == (
        N_CHANNELS,
        N_SAMPLES
    )

    frequencies, times, coefficients = stft(

        eeg_signal,

        fs=FS,

        window=STFT_WINDOW,

        nperseg=NPERSEG,

        noverlap=NOVERLAP,

        nfft=NFFT,

        detrend=False,

        return_onesided=True,

        boundary=None,

        padded=False,

        axis=-1

    )

    power = np.abs(coefficients) ** 2

    log_power = np.log1p(power).astype(
        np.float32
    )

    return frequencies, times, log_power


def stft_to_image(
    representation,
    image_size=224
):

    assert representation.shape == (
        N_CHANNELS,
        EXPECTED_FREQ_BINS,
        EXPECTED_TIME_FRAMES
    )

    assert np.isfinite(
        representation
    ).all()

    scaled = np.clip(

        (representation - STFT_VMIN)

        / max(
            STFT_VMAX - STFT_VMIN,
            INTENSITY_EPSILON
        ),

        0.0,
        1.0

    )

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

        channel_image = np.flipud(
            scaled[channel_idx]
        ).astype(np.float32)

        channel_image = Image.fromarray(
            channel_image
        )

        resized_channel = channel_image.resize(

            (tile_width, tile_height),

            resample=Image.Resampling.BILINEAR

        )

        resized_array = np.asarray(
            resized_channel,
            dtype=np.float32
        )

        resized_array = np.rint(
            np.clip(
                resized_array,
                0,
                1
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


def stft_to_gamma_image(
    representation,
    image_size=224,
    gamma=1.0
):

    assert gamma > 0

    scaled = np.clip(

        (representation - STFT_VMIN)

        / max(
            STFT_VMAX - STFT_VMIN,
            INTENSITY_EPSILON
        ),

        0.0,
        1.0

    )

    corrected = np.power(
        scaled,
        gamma
    ).astype(np.float32)

    corrected_representation = (

        corrected
        * (STFT_VMAX - STFT_VMIN)
        + STFT_VMIN

    )

    return stft_to_image(
        corrected_representation,
        image_size=image_size
    )



def generate_stft_image(eeg_signal, image_size=224):
    """Convert one EEG observation into a CNN-compatible image."""

    _, _, representation = generate_stft(eeg_signal)

    return stft_to_gamma_image(
        representation,
        image_size=image_size,
        gamma=FINAL_GAMMA
    )
