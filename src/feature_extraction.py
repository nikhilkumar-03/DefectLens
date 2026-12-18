
import numpy as np
from skimage.feature import hog, local_binary_pattern


def extract_hog_features(image):
    """Extract shape and edge information using HOG."""

    return hog(
        image,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2"
    )


def extract_lbp_features(image):
    """Extract local texture patterns using LBP."""

    radius = 3
    n_points = 8 * radius

    lbp = local_binary_pattern(
        image,
        n_points,
        radius,
        method="uniform"
    )

    histogram, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, n_points + 3),
        range=(0, n_points + 2),
        density=True
    )

    return histogram


def extract_combined_features(image):
    """Combine HOG and LBP into one feature vector."""

    hog_features = extract_hog_features(image)
    lbp_features = extract_lbp_features(image)

    return np.concatenate((hog_features, lbp_features))
