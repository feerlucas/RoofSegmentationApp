from pathlib import Path

import cv2
import numpy as np
import pytest

from roof_segmentation.segmentation import (
    SegmentationConfig,
    build_roof_mask,
    overlay_mask,
    segment_roofs,
)


def test_build_roof_mask_keeps_large_regions_and_filters_noise() -> None:
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (90, 70), (220, 220, 220), -1)
    cv2.rectangle(image, (5, 5), (7, 7), (230, 230, 230), -1)

    result = build_roof_mask(
        image,
        SegmentationConfig(
            threshold_value=120,
            min_contour_area=200,
            blur_kernel_size=1,
            morphological_kernel_size=1,
        ),
    )

    assert result.contours_found == 2
    assert result.contours_kept == 1
    assert result.mask[40, 40] == 255
    assert result.mask[6, 6] == 0


def test_overlay_mask_preserves_shape_and_highlights_mask() -> None:
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:15, 5:15] = 255

    highlighted = overlay_mask(image, mask, SegmentationConfig(overlay_alpha=1))

    assert highlighted.shape == image.shape
    assert highlighted[10, 10].tolist() == [0, 255, 0]
    assert highlighted[0, 0].tolist() == [0, 0, 0]


def test_segment_roofs_saves_highlight_and_mask(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.png"
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (60, 50), (240, 240, 240), -1)
    assert cv2.imwrite(str(image_path), image)

    result = segment_roofs(
        image_path,
        tmp_path / "output",
        SegmentationConfig(
            threshold_value=120,
            min_contour_area=100,
            blur_kernel_size=1,
            morphological_kernel_size=1,
        ),
    )

    assert result.output_path.exists()
    assert result.mask_path is not None
    assert result.mask_path.exists()
    assert result.contours_kept == 1


def test_segment_roofs_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        segment_roofs(tmp_path / "missing.png")


def test_config_rejects_invalid_kernel_size() -> None:
    with pytest.raises(ValueError, match="blur_kernel_size"):
        SegmentationConfig(blur_kernel_size=4)
