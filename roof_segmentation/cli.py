"""Command-line interface for batch roof segmentation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from roof_segmentation.segmentation import SegmentationConfig, segment_roofs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Segment candidate roof regions in aerial images.")
    parser.add_argument("images", nargs="+", type=Path, help="Image files to process.")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Folder where segmented images will be saved.",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=SegmentationConfig.threshold_value,
        help="Brightness threshold from 0 to 255.",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=SegmentationConfig.min_contour_area,
        help="Minimum contour area kept in the final mask.",
    )
    parser.add_argument("--no-mask", action="store_true", help="Do not save the binary mask image.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = SegmentationConfig(
        threshold_value=args.threshold,
        min_contour_area=args.min_area,
        save_mask=not args.no_mask,
    )

    for image_path in args.images:
        result = segment_roofs(image_path, args.output_dir, config)
        print(
            f"{result.input_path.name}: {result.contours_kept}/{result.contours_found} regions -> "
            f"{result.output_path}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
