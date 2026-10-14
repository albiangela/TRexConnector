#!/usr/bin/env python3
"""Run BAMBI's video extractor without writing per-frame image files.

The extractor still decodes the videos to build the correctly aligned ``poses.json``.
All image writes, including decoded frames and the distortion-mask PNG, are suppressed.
The calling pipeline passes the projection resolution explicitly instead of relying on
the mask image.

All command-line arguments are provided by and forwarded to
``bambi.extract_video_frames.main`` unchanged.
"""

import cv2

from bambi.extract_video_frames import main as extract_main


def main() -> None:
    original_imwrite = cv2.imwrite

    def suppress_image_write(filename, image, params=None):
        return True

    cv2.imwrite = suppress_image_write
    try:
        extract_main()
    finally:
        cv2.imwrite = original_imwrite


if __name__ == "__main__":
    main()
