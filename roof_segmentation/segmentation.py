"""Image-processing pipeline for roof segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SUPPORTED_IMAGE_EXTENSIONS = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


@dataclass(frozen=True)
class SegmentationConfig:
    """Parameters used by the threshold-based segmentation pipeline."""

    threshold_value: int = 120
    min_contour_area: float = 300.0
    blur_kernel_size: int = 5
    morphological_kernel_size: int = 5
    overlay_alpha: float = 0.45
    save_mask: bool = True

    def __post_init__(self) -> None:
        if not 0 <= self.threshold_value <= 255:
            raise ValueError("threshold_value must be between 0 and 255.")
        if self.min_contour_area < 0:
            raise ValueError("min_contour_area must be zero or greater.")
        _validate_optional_odd_kernel(self.blur_kernel_size, "blur_kernel_size")
        _validate_optional_odd_kernel(self.morphological_kernel_size, "morphological_kernel_size")
        if not 0 < self.overlay_alpha <= 1:
            raise ValueError("overlay_alpha must be greater than 0 and less than or equal to 1.")


@dataclass(frozen=True)
class MaskResult:
    """Segmentation mask and contour statistics."""

    mask: np.ndarray
    contours_found: int
    contours_kept: int


@dataclass(frozen=True)
class SegmentationResult:
    """Saved output metadata for a processed image."""

    input_path: Path
    output_path: Path
    mask_path: Path | None
    contours_found: int
    contours_kept: int


def default_output_dir() -> Path:
    """Return the default folder where processed images are saved."""

    desktop = Path.home() / "Desktop"
    base_dir = desktop if desktop.exists() else Path.home()
    return base_dir / "roofs"


def build_roof_mask(
    image: np.ndarray,
    config: SegmentationConfig | None = None,
) -> MaskResult:
    """Build a binary mask with candidate roof regions."""

    cfg = config or SegmentationConfig()
    gray = _to_grayscale(image)

    if cfg.blur_kernel_size > 1:
        gray = cv2.GaussianBlur(gray, (cfg.blur_kernel_size, cfg.blur_kernel_size), 0)

    _, threshold = cv2.threshold(gray, cfg.threshold_value, 255, cv2.THRESH_BINARY)

    if cfg.morphological_kernel_size > 1:
        kernel = np.ones((cfg.morphological_kernel_size, cfg.morphological_kernel_size), np.uint8)
        threshold = cv2.morphologyEx(threshold, cv2.MORPH_OPEN, kernel)
        threshold = cv2.morphologyEx(threshold, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    kept_contours = [
        contour for contour in contours if cv2.contourArea(contour) >= cfg.min_contour_area
    ]

    mask = np.zeros(gray.shape, dtype=np.uint8)
    if kept_contours:
        cv2.drawContours(mask, kept_contours, -1, 255, cv2.FILLED)

    return MaskResult(
        mask=mask,
        contours_found=len(contours),
        contours_kept=len(kept_contours),
    )


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    config: SegmentationConfig | None = None,
    color: tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """Blend the segmentation mask over the original image."""

    cfg = config or SegmentationConfig()
    base_image = _to_bgr(image)

    if mask.shape != base_image.shape[:2]:
        raise ValueError("mask shape must match image height and width.")

    colored_image = base_image.copy()
    colored_image[mask > 0] = color
    return cv2.addWeighted(colored_image, cfg.overlay_alpha, base_image, 1 - cfg.overlay_alpha, 0)


def segment_roofs(
    image_path: str | Path,
    output_dir: str | Path | None = None,
    config: SegmentationConfig | None = None,
) -> SegmentationResult:
    """Segment candidate roof regions and save the highlighted image."""

    cfg = config or SegmentationConfig()
    input_path = _resolve_image_path(image_path)
    image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Could not read image: {input_path}")

    mask_result = build_roof_mask(image, cfg)
    highlighted = overlay_mask(image, mask_result.mask, cfg)

    target_dir = Path(output_dir).expanduser() if output_dir else default_output_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    output_path = _next_available_path(target_dir / f"{input_path.stem}_segmented.png")
    _write_image(output_path, highlighted)

    mask_path: Path | None = None
    if cfg.save_mask:
        mask_path = _next_available_path(target_dir / f"{input_path.stem}_mask.png")
        _write_image(mask_path, mask_result.mask)

    return SegmentationResult(
        input_path=input_path,
        output_path=output_path,
        mask_path=mask_path,
        contours_found=mask_result.contours_found,
        contours_kept=mask_result.contours_kept,
    )


def _resolve_image_path(image_path: str | Path) -> Path:
    path = Path(image_path).expanduser()

    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    if not path.is_file():
        raise ValueError(f"Image path must be a file: {path}")
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        extensions = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
        raise ValueError(f"Unsupported image format '{path.suffix}'. Use one of: {extensions}.")

    return path.resolve()


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError("image must be a grayscale, BGR, or BGRA array.")


def _to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise ValueError("image must be a grayscale, BGR, or BGRA array.")


def _write_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save image: {path}")


def _next_available_path(path: Path) -> Path:
    if not path.exists():
        return path

    for index in range(1, 1000):
        candidate = path.with_name(f"{path.stem}_{index:03d}{path.suffix}")
        if not candidate.exists():
            return candidate

    raise FileExistsError(f"Could not find an available file name for: {path}")


def _validate_optional_odd_kernel(value: int, name: str) -> None:
    if value < 0:
        raise ValueError(f"{name} must be zero or greater.")
    if value not in (0, 1) and value % 2 == 0:
        raise ValueError(f"{name} must be 0, 1, or an odd number.")
