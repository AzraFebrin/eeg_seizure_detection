"""CWT representation for EEG classification."""

import numpy as np
import pywt
from PIL import Image

N_CHANNELS = 18
N_SAMPLES = 2048
FS = 256.0
CWT_WAVELET = 'cmor1.5-1.0'
CWT_METHOD = 'fft'
CWT_N_SCALES = 64
CWT_MIN_FREQ = 1.0
CWT_MAX_FREQ = 100.0
CWT_TIME_BINS = 256
CWT_POOL_SIZE = 8
GRID_ROWS = 3
GRID_COLS = 6
CWT_VMIN = 0.0
CWT_VMAX = 4.237295150756836
INTENSITY_EPSILON = 1e-12
FINAL_GAMMA = 0.25

CWT_SCALES = np.array([256.0, 237.95450620944618, 221.18104306789596, 205.58994486762276, 191.09786645547828, 177.62733769567197, 165.10634933856318, 153.4679680816489, 142.64997876498364, 132.59455178831902, 123.24793397207925, 114.56016120961151, 106.4847913746393, 98.97865605612573, 92.00162979339846, 85.51641557793909, 79.48834547519643, 73.88519530061028, 68.67701235916098, 63.835955327594476, 59.336145423382845, 55.15352806481623, 51.26574428270382, 47.65201119629112, 44.2930109144549, 41.17078726827627, 38.268649822956384, 35.571084655952326, 33.063671424381035, 30.733006278359237, 28.566630208198365, 26.552962442420668, 24.681238540563204, 22.941452849833087, 21.32430501800517, 19.82115027663685, 18.423953228829493, 17.125244894500213, 15.91808278354155, 14.79601378343248, 13.753039662909519, 12.783585007291263, 11.882467414048717, 11.04486978929608, 10.266314597107732, 9.54263992400625, 8.869977230669742, 8.244730671925971, 7.663557874484455, 7.123352069650242, 6.621225485506483, 6.154493909785528, 5.720662340906482, 5.317411650474129, 4.9425861859411215, 4.59418224716113, 4.270337375232152, 3.9693203963715207, 3.6895221676002663, 3.42944697476612, 3.1877045369216845, 2.963002574315668, 2.7541399002679783, 2.56], dtype=np.float64)
CWT_FREQUENCIES = np.array([1.0, 1.0758358985421788, 1.1574228805920572, 1.2451970847350329, 1.3396277245180157, 1.4412195967188537, 1.5505157798326246, 1.6681005372000588, 1.7946024402973164, 1.93069772888325, 2.0771139259664553, 2.234633726916594, 2.4040991835099716, 2.586416205275969, 2.7825594022071245, 2.9935772947204895, 3.220597918721083, 3.464834855730367, 3.72759372031494, 4.010279139495206, 4.314402261443781, 4.641588833612778, 4.993587893473147, 5.372281118324029, 5.779692884153313, 6.218001087320917, 6.689548786914143, 7.196856730011519, 7.742636826811269, 8.329806647658266, 8.961505019466045, 9.641108804907498, 10.37225095407057, 11.15883992507748, 12.005080577484073, 12.91549665014884, 13.894954943731374, 14.94869133709233, 16.082338776670415, 17.301957388458945, 18.614066873551213, 20.025681360431168, 21.544346900318832, 23.178181806008922, 24.935920049841585, 26.826957952797247, 28.861404414300882, 31.0501349512486, 33.404849835132445, 35.93813663804626, 38.6635375219241, 41.59562163071847, 44.75006297250449, 48.143724207843434, 51.7947467923121, 55.722647955071736, 59.94842503189409, 64.4946677103762, 69.38567878737184, 74.6476040841712, 80.30857221391513, 86.39884494839681, 92.95097898806489, 100.0], dtype=np.float64)

def generate_cwt_coefficients(eeg_signal):

    eeg_signal = np.asarray(

        eeg_signal,

        dtype=np.float32

    )

    assert eeg_signal.shape == (
        N_CHANNELS,
        N_SAMPLES
    )

    coefficients, frequencies = pywt.cwt(

        eeg_signal,

        scales=CWT_SCALES,

        wavelet=CWT_WAVELET,

        sampling_period=1.0 / FS,

        method=CWT_METHOD,

        axis=-1

    )

    assert coefficients.shape == (

        CWT_N_SCALES,

        N_CHANNELS,

        N_SAMPLES

    )

    assert np.isfinite(coefficients).all()

    assert np.allclose(
        frequencies,
        CWT_FREQUENCIES
    )

    return coefficients, frequencies


def generate_cwt_representation(eeg_signal):

    coefficients, frequencies = (
        generate_cwt_coefficients(eeg_signal)
    )

    power = np.abs(coefficients) ** 2

    pooled_power = power.reshape(

        CWT_N_SCALES,

        N_CHANNELS,

        CWT_TIME_BINS,

        CWT_POOL_SIZE

    ).mean(axis=-1)

    log_power = np.log1p(
        pooled_power
    )

    representation = np.transpose(

        log_power,

        (1, 0, 2)

    ).astype(np.float32)

    representation = np.ascontiguousarray(
        representation
    )

    assert representation.shape == (

        N_CHANNELS,

        CWT_N_SCALES,

        CWT_TIME_BINS

    )

    assert np.isfinite(representation).all()

    assert np.all(representation >= 0)

    return representation


def cwt_to_image(
    representation,
    image_size=224,
    gamma=1.0
):

    assert representation.shape == (
        N_CHANNELS,
        CWT_N_SCALES,
        CWT_TIME_BINS
    )

    assert np.isfinite(representation).all()

    assert gamma > 0

    scaled = np.clip(

        (representation - CWT_VMIN)

        / max(
            CWT_VMAX - CWT_VMIN,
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



def generate_cwt_image(eeg_signal, image_size=224):
    """Convert one EEG observation into a CNN-compatible image."""

    representation = generate_cwt_representation(eeg_signal)

    return cwt_to_image(
        representation,
        image_size=image_size,
        gamma=FINAL_GAMMA
    )
