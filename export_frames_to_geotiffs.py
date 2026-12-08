#!/usr/bin/env python3
"""Export BAMBI-extracted video frames as individual GeoTIFFs.

This is the per-frame GeoTIFF counterpart to ``render_warped_video.py``. It
accepts the files produced by this repository's pipeline directly:

* ``frames_w/poses.json`` and the undistorted images referenced by it;
* ``frames_w/mask_W.png`` (or the mask named in ``poses.json``);
* ``dem/flat_surface_dem.json`` and ``dem/flat_surface_dem.glb``; and
* an optional BAMBI flight-correction JSON.

For every pose, the four boundaries of its undistorted image are ray-cast onto
the same projection surface used by ``trex_to_bambi.py``. The resulting
quadrilateral is warped onto a north-up, fixed-resolution raster and written as
an RGBA GeoTIFF. The alpha band preserves the undistortion mask without
treating legitimate black image pixels as nodata. With ``--grayscale`` a single
gray band is written instead, and the undistortion mask is kept as a 1-bit
internal TIFF mask (about 4x smaller; suited to PIV tools such as PIVlab).

For the shark pipeline, pass ``--flat-surface-msl 0.0``. This creates the same
large sea-level projection plane as ``trex_to_bambi.py`` and avoids clipping at
the finite edge of the generated flat DEM mesh. Without that option, the GLB
mesh next to ``--dem-json`` is loaded and used for the four corner ray casts.
The four-corner homography is exact for a flat plane and is an approximation for
terrain whose elevation varies materially within one frame.

Example
-------
python export_frames_to_geotiffs.py \
    --frames-dir /path/to/sequence/frames_w \
    --dem-json /path/to/sequence/dem/flat_surface_dem.json \
    --flat-surface-msl 0.0 \
    --output-dir /path/to/sequence/geotiff_frames_w \
    --resolution 0.01 \
    --auto-fixed-size
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import ColorInterp, MaskFlags
from rasterio.transform import Affine, from_origin

cv2.setNumThreads(int(os.environ.get("OPENCV_NUM_THREADS", "4")))

from bambi.util.projection_util import pixel_to_world_coord

from trex_to_bambi import (
    Undistorter,
    get_camera_for_frame,
    load_correction,
    load_projection_mesh,
)


WorldCorners = np.ndarray
DISK_SPACE_EXIT_CODE = 75


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _resolve_relative_path(value: str, search_dirs: Sequence[Path]) -> Optional[Path]:
    """Resolve a path stored in ``poses.json`` against likely parent folders."""
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return candidate.resolve()

    for directory in search_dirs:
        path = directory / candidate
        if path.is_file():
            return path
        # Some pose files contain a stale directory prefix but a valid basename.
        basename_path = directory / candidate.name
        if basename_path.is_file():
            return basename_path
    return None


def resolve_frame_path(frame_data: dict, frames_dir: Path, poses_path: Path) -> Optional[Path]:
    image_file = frame_data.get("imagefile")
    if not image_file:
        return None
    return _resolve_relative_path(str(image_file), (frames_dir, poses_path.parent))


def resolve_mask_path(
    explicit_mask: Optional[str], poses: dict, frames_dir: Path, poses_path: Path,
) -> Optional[Path]:
    value = explicit_mask if explicit_mask is not None else poses.get("mask")
    if not value:
        return None
    return _resolve_relative_path(str(value), (frames_dir, poses_path.parent))


def extracted_frame_size(frames_dir: Path, raw_size: Tuple[int, int]) -> Tuple[int, int]:
    """Return the undistorted-frame size the poses were extracted for.

    Pose-only extractions record it in ``extraction_settings.json``; otherwise
    BAMBI's default square ``min(w, h)`` frame is assumed.
    """
    settings_path = frames_dir / "extraction_settings.json"
    if settings_path.is_file():
        settings = _read_json(settings_path)
        resolution = settings.get("projection_resolution")
        if resolution:
            return int(resolution[0]), int(resolution[1])
        if settings.get("preserve_aspect_ratio"):
            return raw_size
    side = min(raw_size)
    return side, side


class UndistortedVideoReader:
    """Read raw video frames in increasing order and undistort them like BAMBI.

    Pose-only extractions do not keep the undistorted JPGs, so the frames are
    regenerated from the source video with the same calibration and target size
    used by ``extract_video_frames.py``.
    """

    # Forward gaps up to this many frames are decoded instead of seeking.
    MAX_GRAB_GAP = 250
    # OpenCV's frame seek can land a frame late, so seek this far before the
    # target, identify the decoded frame from its timestamp, and decode forward.
    SEEK_BACK = 25

    def __init__(self, video_path: Path, calib_path: Path, new_size: Optional[Tuple[int, int]],
                 frames_dir: Path):
        self.video_path = video_path
        self.capture = self._open()
        raw_size = (
            int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self.frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        if new_size is None:
            new_size = extracted_frame_size(frames_dir, raw_size)
        self.undistorter = Undistorter(str(calib_path), raw_size, new_size=new_size)
        # Index of the most recently grabbed frame; -1 before the first grab.
        self.current_index = -1
        # Undistorting an all-valid frame yields BAMBI's validity mask.
        self.mask = self.undistorter.image(np.full(raw_size[::-1], 255, np.uint8))

    def _open(self) -> cv2.VideoCapture:
        capture = cv2.VideoCapture(str(self.video_path))
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {self.video_path}")
        return capture

    def _seek_before(self, frame_index: int) -> bool:
        """Position the capture on a known frame at or before ``frame_index``."""
        back = self.SEEK_BACK
        while frame_index - back > 0:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index - back)
            if not self.capture.grab():
                return False
            landed = int(round(self.capture.get(cv2.CAP_PROP_POS_MSEC) * self.fps / 1000.0))
            if landed <= frame_index:
                self.current_index = landed
                return True
            back *= 2
        # Near the start, decode from the beginning and count frames instead.
        self.capture.release()
        self.capture = self._open()
        self.current_index = -1
        return True

    def read(self, frame_index: int) -> Optional[np.ndarray]:
        gap = frame_index - self.current_index
        if gap <= 0 or gap > self.MAX_GRAB_GAP:
            if not self._seek_before(frame_index):
                return None
        while self.current_index < frame_index:
            if not self.capture.grab():
                return None
            self.current_index += 1
        ok, frame = self.capture.retrieve()
        if not ok:
            return None
        return self.undistorter.image(frame)

    def close(self) -> None:
        self.capture.release()


def crs_from_dem_metadata(dem_json: Path, override: Optional[str] = None) -> CRS:
    """Return the requested CRS, otherwise the CRS recorded by the DEM generator."""
    value = override
    if value is None:
        value = _read_json(dem_json).get("crs")
    if not value:
        raise ValueError(
            f"No CRS found in {dem_json}. Pass --crs (for example --crs EPSG:32643)."
        )
    return CRS.from_user_input(value)


def project_frame_corners(
    camera,
    tri_mesh,
    width: int,
    height: int,
    offsets: Tuple[float, float, float],
    flat_surface_local_z: Optional[float] = None,
) -> Optional[WorldCorners]:
    """Project the four image boundaries to global DEM-CRS X/Y coordinates.

    The ordering is top-left, top-right, bottom-right, bottom-left. Coordinates
    use image boundaries (0..width and 0..height), matching ALFS's normalized
    device-coordinate conversion.
    """
    xs = np.array([0.0, float(width), float(width), 0.0])
    ys = np.array([0.0, 0.0, float(height), float(height)])
    if flat_surface_local_z is None:
        hits = pixel_to_world_coord(
            xs, ys, width, height, tri_mesh, camera, include_misses=True,
        )
        if any(hit is None for hit in hits):
            return None
    else:
        # Intersect the rays analytically for flat-surface exports. Besides being
        # much faster than trimesh, this avoids its optional ``rtree`` dependency
        # and cannot clip at the edge of the generated four-vertex flat mesh.
        ndc_x = (2.0 * xs / width) - 1.0
        ndc_y = 1.0 - (2.0 * ys / height)
        tan_fov_y = np.tan(np.deg2rad(camera.fovy) / 2.0)
        camera_rays = np.stack(
            (
                ndc_x * camera.aspect_ratio * tan_fov_y,
                ndc_y * tan_fov_y,
                np.full_like(xs, -1.0),
            ),
            axis=-1,
        )
        ray_directions = camera_rays @ np.asarray(camera.transform.rotation.matrix33).T
        ray_origin = np.asarray(camera.transform.position, dtype=float)
        dz = ray_directions[:, 2]
        if np.any(np.abs(dz) < 1e-12):
            return None
        distances = (flat_surface_local_z - ray_origin[2]) / dz
        if np.any(distances <= 0):
            return None
        hits = ray_origin + distances[:, np.newaxis] * ray_directions

    x_offset, y_offset, _ = offsets
    corners = np.asarray(
        [[float(hit[0]) + x_offset, float(hit[1]) + y_offset] for hit in hits],
        dtype=np.float64,
    )
    if not np.isfinite(corners).all():
        return None
    return corners


def _polygon_area(corners: WorldCorners) -> float:
    x = corners[:, 0]
    y = corners[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def orthorectify_frame(
    image_bgr: np.ndarray,
    source_mask: np.ndarray,
    world_corners: WorldCorners,
    resolution: float,
    max_dimension: int,
    fixed_size_m: Optional[float] = None,
) -> Tuple[np.ndarray, Affine]:
    """Warp one frame to a north-up RGBA raster and return its affine transform."""
    if resolution <= 0:
        raise ValueError("--resolution must be greater than zero")
    if world_corners.shape != (4, 2) or _polygon_area(world_corners) <= 1e-8:
        raise ValueError("Projected frame footprint is empty or degenerate")

    min_x = float(world_corners[:, 0].min())
    max_x = float(world_corners[:, 0].max())
    min_y = float(world_corners[:, 1].min())
    max_y = float(world_corners[:, 1].max())
    if fixed_size_m is not None:
        if fixed_size_m <= 0:
            raise ValueError("--fixed-size-m must be greater than zero")
        # A fixed metric canvas is centred on the projected frame footprint. The
        # image keeps its true projected scale; empty corners remain transparent.
        center_x = (min_x + max_x) / 2.0
        center_y = (min_y + max_y) / 2.0
        out_size = max(1, int(np.ceil(fixed_size_m / resolution)))
        represented_size = out_size * resolution
        min_x = center_x - represented_size / 2.0
        max_x = center_x + represented_size / 2.0
        min_y = center_y - represented_size / 2.0
        max_y = center_y + represented_size / 2.0
        out_width = out_height = out_size
    else:
        out_width = max(1, int(np.ceil((max_x - min_x) / resolution)))
        out_height = max(1, int(np.ceil((max_y - min_y) / resolution)))
    if out_width > max_dimension or out_height > max_dimension:
        raise ValueError(
            f"Output would be {out_width}x{out_height} pixels at {resolution:g} m/pixel; "
            f"increase --resolution or --max-dimension (currently {max_dimension})."
        )

    height, width = image_bgr.shape[:2]
    if source_mask.shape != (height, width):
        source_mask = cv2.resize(
            source_mask, (width, height), interpolation=cv2.INTER_NEAREST,
        )
    source_mask = np.where(source_mask > 127, 255, 0).astype(np.uint8)

    # OpenCV coordinates refer to pixel centres, while both the camera rays and
    # GeoTIFF transform describe pixel boundaries. Subtracting half a pixel on
    # each side keeps the warp aligned with rasterio's corner-based transform.
    source_edges = np.array(
        [
            [-0.5, -0.5],
            [width - 0.5, -0.5],
            [width - 0.5, height - 0.5],
            [-0.5, height - 0.5],
        ],
        dtype=np.float32,
    )
    destination_edges = np.asarray(
        [
            [(x - min_x) / resolution - 0.5, (max_y - y) / resolution - 0.5]
            for x, y in world_corners
        ],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(source_edges, destination_edges)
    output_size = (out_width, out_height)
    warped_bgr = cv2.warpPerspective(
        image_bgr,
        homography,
        output_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    warped_alpha = cv2.warpPerspective(
        source_mask,
        homography,
        output_size,
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    warped_rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)
    rgba = np.dstack((warped_rgb, warped_alpha))
    return rgba, from_origin(min_x, max_y, resolution, resolution)


def automatic_fixed_size(
    poses: dict,
    flat_surface_local_z: float,
    aspect_ratio: float,
    padding: float,
    variation_warning: float,
    percentile: Optional[float] = None,
) -> float:
    """Derive one square metric canvas for a sequence from its flight height.

    The diagonal of the nadir camera footprint is used so the rectangular image
    can rotate freely inside a north-up square. ``padding`` provides headroom for
    ordinary altitude variation; unusually variable sequences are reported. By
    default the mean footprint is used; ``percentile`` uses that percentile of the
    per-frame footprints instead, so low take-off/landing frames cannot shrink the
    canvas below the footprint at working altitude.
    """
    if padding < 1.0:
        raise ValueError("--fixed-size-padding must be at least 1.0")
    if variation_warning < 0:
        raise ValueError("--altitude-variation-warning cannot be negative")

    heights = []
    footprint_diagonals = []
    for frame in poses["images"]:
        location = frame.get("location")
        fovy_value = frame.get("fovy")
        if not location or len(location) < 3 or fovy_value is None:
            continue
        fovy = fovy_value[0] if isinstance(fovy_value, (list, tuple)) else fovy_value
        height = float(location[2]) - float(flat_surface_local_z)
        if not np.isfinite(height) or height <= 0 or not np.isfinite(float(fovy)):
            continue
        vertical = 2.0 * height * np.tan(np.deg2rad(float(fovy)) / 2.0)
        horizontal = vertical * aspect_ratio
        heights.append(height)
        footprint_diagonals.append(float(np.hypot(horizontal, vertical)))

    if not heights:
        raise ValueError("Could not derive positive camera heights/FOVs from poses")

    heights_arr = np.asarray(heights, dtype=float)
    mean_height = float(heights_arr.mean())
    min_height = float(heights_arr.min())
    max_height = float(heights_arr.max())
    relative_range = (max_height - min_height) / mean_height
    if percentile is None:
        footprint = float(np.mean(footprint_diagonals))
        footprint_label = "mean footprint diagonal"
    else:
        footprint = float(np.percentile(footprint_diagonals, percentile))
        footprint_label = f"{percentile:g}th-percentile footprint diagonal"
    fixed_size_m = footprint * padding

    print(
        f"Sequence altitude above projection surface: mean={mean_height:.2f} m, "
        f"min={min_height:.2f} m, max={max_height:.2f} m "
        f"(range={relative_range:.1%})."
    )
    if relative_range > variation_warning:
        if percentile is None:
            consequence = ("The mean-altitude fixed canvas may not contain every unusually "
                           "high or tilted frame.")
        else:
            consequence = f"Frames above the {percentile:g}th-percentile altitude may be clipped."
        print(
            f"[warn] Altitude range is {relative_range:.1%}, above the configured "
            f"{variation_warning:.1%} threshold. {consequence}"
        )
    print(
        f"Automatic fixed canvas: {fixed_size_m:.2f} x {fixed_size_m:.2f} m "
        f"({footprint_label} x {padding:.3g} padding)."
    )
    return fixed_size_m


def write_geotiff(
    output_path: Path,
    rgba: np.ndarray,
    transform: Affine,
    crs: CRS,
    compression: Optional[str],
    frame_index: int,
    source_image: Path,
    grayscale: bool = False,
) -> None:
    """Atomically write and fully validate an RGBA (or gray + mask) GeoTIFF.

    The GeoTIFF is built and validated in the local temporary directory, because
    GDAL's tiled, seek-heavy writes are very slow on removable exFAT drives. The
    finished file is then copied sequentially to a temporary name beside the
    destination so ``os.replace`` stays on one filesystem. A failed write or
    validation leaves an existing output untouched and removes only temporary files.
    """
    height, width = rgba.shape[:2]
    band_count = 1 if grayscale else 4
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": band_count,
        "dtype": rgba.dtype,
        "crs": crs,
        "transform": transform,
        "BIGTIFF": "IF_SAFER",
    }
    if compression:
        profile["compress"] = compression
        # Lossless horizontal differencing roughly halves the size of aerial imagery.
        profile["predictor"] = 2
    if width >= 256 and height >= 256:
        profile.update(tiled=True, blockxsize=256, blockysize=256)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    local = tempfile.NamedTemporaryFile(
        prefix=f"{output_path.stem}.", suffix=".tif", delete=False,
    )
    local_path = Path(local.name)
    local.close()
    temporary = tempfile.NamedTemporaryFile(
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp.tif",
        delete=False,
    )
    temporary_path = Path(temporary.name)
    temporary.close()
    try:
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(local_path, "w", **profile) as dataset:
                if grayscale:
                    dataset.write(cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY), 1)
                    # The alpha band becomes a 1-bit internal mask, which readers that
                    # ignore masks (e.g. MATLAB imread) skip, seeing a plain gray image.
                    dataset.write_mask(rgba[..., 3])
                    dataset.colorinterp = (ColorInterp.gray,)
                else:
                    dataset.write(np.moveaxis(rgba, -1, 0))
                    dataset.colorinterp = (
                        ColorInterp.red,
                        ColorInterp.green,
                        ColorInterp.blue,
                        ColorInterp.alpha,
                    )
                dataset.update_tags(
                    frame_index=str(frame_index),
                    source_image=str(source_image),
                )

        validation_error = validate_geotiff(
            local_path,
            expected_frame_index=frame_index,
            expected_shape=(height, width),
            expected_crs=crs,
            expected_transform=transform,
            expected_band_count=band_count,
        )
        if validation_error is not None:
            raise RuntimeError(
                f"Validation failed for newly written {output_path.name}: "
                f"{validation_error}"
            )

        shutil.copyfile(local_path, temporary_path)
        # Push the completed file through the OS before exposing it under its
        # final name. This is especially important for removable drives and
        # filesystems without journaling.
        with temporary_path.open("rb") as stream:
            os.fsync(stream.fileno())
        if temporary_path.stat().st_size != local_path.stat().st_size:
            raise RuntimeError(f"Incomplete copy of {output_path.name} to {output_path.parent}")
        os.replace(temporary_path, output_path)
    finally:
        local_path.unlink(missing_ok=True)
        temporary_path.unlink(missing_ok=True)


def validate_geotiff(
    path: Path,
    expected_frame_index: Optional[int] = None,
    expected_shape: Optional[Tuple[int, int]] = None,
    expected_crs: Optional[CRS] = None,
    expected_transform: Optional[Affine] = None,
    expected_band_count: int = 4,
) -> Optional[str]:
    """Return ``None`` for a complete, decodable GeoTIFF or an error message.

    Opening a TIFF is insufficient: damaged LZW tiles can coexist with a valid
    header. GDAL checksums force every compressed tile in every band to be
    decoded while avoiding a full-frame array allocation. A band count other than
    ``expected_band_count`` (RGBA vs. gray) also counts as invalid, so switching
    ``--grayscale`` regenerates outputs written in the other layout.
    """
    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            with rasterio.open(path, "r") as dataset:
                if dataset.driver != "GTiff":
                    return f"unexpected driver {dataset.driver!r}"
                if dataset.count != expected_band_count:
                    return f"expected {expected_band_count} bands, found {dataset.count}"
                if expected_band_count == 1 and MaskFlags.per_dataset not in dataset.mask_flag_enums[0]:
                    return "missing internal mask"
                if dataset.width <= 0 or dataset.height <= 0:
                    return f"invalid raster size {dataset.width}x{dataset.height}"
                if expected_shape is not None and dataset.shape != expected_shape:
                    return f"expected shape {expected_shape}, found {dataset.shape}"
                if expected_crs is not None and dataset.crs != expected_crs:
                    return f"expected CRS {expected_crs}, found {dataset.crs}"
                if (
                    expected_transform is not None
                    and not dataset.transform.almost_equals(expected_transform)
                ):
                    return "affine transform does not match the generated frame"
                if expected_frame_index is not None:
                    stored_frame_index = dataset.tags().get("frame_index")
                    if stored_frame_index != str(expected_frame_index):
                        return (
                            f"expected frame_index={expected_frame_index}, "
                            f"found {stored_frame_index!r}"
                        )
                for band in dataset.indexes:
                    checksum = dataset.checksum(band)
                    if checksum < 0:
                        return f"band {band} could not be fully decoded"
                if expected_band_count == 1:
                    # Checksums don't cover the internal mask; decode it explicitly.
                    dataset.read_masks(1)
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--frames-dir", required=True,
        help="Folder containing BAMBI-extracted, undistorted frames.",
    )
    parser.add_argument(
        "--poses", default=None,
        help="Pose JSON. Defaults to <frames-dir>/poses.json.",
    )
    parser.add_argument(
        "--video", default=None,
        help="Source video. Frames are decoded and undistorted from it instead of read "
             "from extracted images (for pose-only extractions). Requires --calib.",
    )
    parser.add_argument(
        "--calib", default=None,
        help="Camera calibration JSON (mtx/dist) used to undistort --video frames.",
    )
    parser.add_argument(
        "--projection-resolution", type=int, nargs=2, default=None, metavar=("W", "H"),
        help="Undistorted frame size for --video. Defaults to "
             "<frames-dir>/extraction_settings.json, else a min(w, h) square.",
    )
    parser.add_argument(
        "--dem-json", required=True,
        help="DEM metadata JSON containing the global origin and normally the CRS.",
    )
    parser.add_argument(
        "--dem-glb", default=None,
        help="DEM mesh. Defaults to the --dem-json path with a .glb suffix; not used "
             "when --flat-surface-msl is supplied.",
    )
    parser.add_argument(
        "--flat-surface-msl", type=float, default=None, metavar="Z_MSL",
        help="Project onto an effectively unbounded plane at this MSL elevation instead "
             "of loading the DEM mesh. Use 0.0 for the shark/sea-surface workflow.",
    )
    parser.add_argument(
        "--correction", default=None,
        help="Optional BAMBI correction JSON containing translation and rotation.",
    )
    parser.add_argument(
        "--mask", default=None,
        help="Undistortion mask. Defaults to the mask recorded in poses.json.",
    )
    parser.add_argument(
        "--no-mask", action="store_true",
        help="Treat the entire extracted image as valid, ignoring any recorded mask.",
    )
    parser.add_argument("--output-dir", required=True, help="Destination for individual .tif files.")
    parser.add_argument(
        "--resolution", type=float, default=0.01,
        help="Ground resolution in metres per pixel (default: 0.01 = 1 cm/pixel).",
    )
    size_group = parser.add_mutually_exclusive_group()
    size_group.add_argument(
        "--fixed-size-m", type=float, default=None, metavar="METRES",
        help="Use one fixed north-up square canvas of this physical size for every frame. "
             "The image is not rescaled; areas outside its projected footprint are transparent.",
    )
    size_group.add_argument(
        "--auto-fixed-size", action="store_true",
        help="Derive one fixed square canvas for the sequence from mean camera height, "
             "vertical FOV, and frame aspect ratio. Requires --flat-surface-msl.",
    )
    parser.add_argument(
        "--fixed-size-padding", type=float, default=1.05, metavar="FACTOR",
        help="Multiplier applied to the automatically derived footprint diagonal "
             "(default: 1.05, adding 5%% headroom).",
    )
    parser.add_argument(
        "--fixed-size-percentile", type=float, default=None, metavar="P",
        help="With --auto-fixed-size, size the canvas from this percentile of the "
             "per-frame footprints (e.g. 95) instead of their mean.",
    )
    parser.add_argument(
        "--altitude-variation-warning", type=float, default=0.10, metavar="FRACTION",
        help="Warn when (max altitude - min altitude) / mean altitude exceeds this "
             "fraction (default: 0.10 = 10%%).",
    )
    parser.add_argument(
        "--crs", default=None,
        help="Output CRS override, such as EPSG:32643. Defaults to dem-json['crs'].",
    )
    parser.add_argument("--start-frame", type=int, default=0, help="First pose-array frame index.")
    parser.add_argument(
        "--end-frame", type=int, default=None,
        help="Exclusive final pose-array frame index (default: all poses).",
    )
    parser.add_argument("--step", type=int, default=1, help="Export every Nth frame (default: 1).")
    parser.add_argument(
        "--prefix", default="",
        help="Optional output filename prefix; files are <prefix>frame_00000000.tif.",
    )
    parser.add_argument(
        "--compression", choices=("lzw", "deflate", "none"), default="lzw",
        help="Lossless GeoTIFF compression, with a horizontal predictor (default: lzw).",
    )
    parser.add_argument(
        "--grayscale", action="store_true",
        help="Write one gray band plus a 1-bit internal mask instead of RGBA.",
    )
    parser.add_argument(
        "--max-dimension", type=int, default=10000,
        help="Refuse unexpectedly large rasters above this width/height (default: 10000).",
    )
    parser.add_argument(
        "--min-free-space-gb", type=float, default=0.0, metavar="GB",
        help="Stop before writing another TIFF when free space on the output filesystem "
             "is at or below this many GiB (default: 0, disabled). Exits with status 75.",
    )
    parser.add_argument(
        "--validate-existing", action="store_true",
        help="Fully decode existing GeoTIFFs before skipping them. Missing or corrupt "
             "outputs are regenerated and atomically replaced.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing GeoTIFFs.")
    parser.add_argument("--quiet", action="store_true", help="Only report warnings and the summary.")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.step <= 0:
        raise ValueError("--step must be greater than zero")
    if args.start_frame < 0:
        raise ValueError("--start-frame cannot be negative")
    if args.max_dimension <= 0:
        raise ValueError("--max-dimension must be greater than zero")
    if args.min_free_space_gb < 0:
        raise ValueError("--min-free-space-gb cannot be negative")
    if args.resolution <= 0:
        raise ValueError("--resolution must be greater than zero")
    if args.fixed_size_m is not None and args.fixed_size_m <= 0:
        raise ValueError("--fixed-size-m must be greater than zero")
    if args.fixed_size_padding < 1.0:
        raise ValueError("--fixed-size-padding must be at least 1.0")
    if args.altitude_variation_warning < 0:
        raise ValueError("--altitude-variation-warning cannot be negative")
    if args.fixed_size_percentile is not None and not 0 < args.fixed_size_percentile <= 100:
        raise ValueError("--fixed-size-percentile must be in (0, 100]")

    frames_dir = Path(args.frames_dir).expanduser().resolve()
    poses_path = Path(args.poses).expanduser().resolve() if args.poses else frames_dir / "poses.json"
    dem_json = Path(args.dem_json).expanduser().resolve()
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Frames directory not found: {frames_dir}")
    if not poses_path.is_file():
        raise FileNotFoundError(f"Poses file not found: {poses_path}")
    if not dem_json.is_file():
        raise FileNotFoundError(f"DEM metadata file not found: {dem_json}")

    dem_glb: Optional[Path] = None
    if args.flat_surface_msl is None:
        dem_glb = (
            Path(args.dem_glb).expanduser().resolve()
            if args.dem_glb
            else dem_json.with_suffix(".glb")
        )
        if not dem_glb.is_file():
            raise FileNotFoundError(
                f"DEM mesh not found: {dem_glb}. Pass --dem-glb or use --flat-surface-msl."
            )

    poses = _read_json(poses_path)
    images = poses.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError(f"No images found in poses file: {poses_path}")

    output_crs = crs_from_dem_metadata(dem_json, args.crs)
    tri_mesh, offsets = load_projection_mesh(
        str(dem_json), str(dem_glb) if dem_glb else None, args.flat_surface_msl,
    )
    correction_path = str(Path(args.correction).expanduser().resolve()) if args.correction else None
    if correction_path and not Path(correction_path).is_file():
        raise FileNotFoundError(f"Correction file not found: {correction_path}")
    cor_rotation_eulers, cor_translation = load_correction(correction_path)

    video_reader = None
    if args.video:
        video_path = Path(args.video).expanduser().resolve()
        calib_path = Path(args.calib).expanduser().resolve() if args.calib else None
        if calib_path is None or not calib_path.is_file():
            raise FileNotFoundError(f"--video requires an existing --calib file: {args.calib}")
        video_reader = UndistortedVideoReader(
            video_path, calib_path,
            tuple(args.projection_resolution) if args.projection_resolution else None,
            frames_dir,
        )
        if video_reader.frame_count != len(images):
            print(
                f"[warn] {video_path.name} has {video_reader.frame_count} frames but "
                f"{poses_path.name} has {len(images)} poses."
            )
        if not args.quiet:
            width, height = video_reader.undistorter.new_size
            print(f"Reading frames from {video_path} (undistorted to {width}x{height}).")

    mask_path = None
    if not args.no_mask and video_reader is None:
        mask_path = resolve_mask_path(args.mask, poses, frames_dir, poses_path)
    if args.mask and mask_path is None and video_reader is None:
        raise FileNotFoundError(f"Mask file not found: {args.mask}")
    if video_reader is not None and not args.no_mask:
        source_mask = video_reader.mask
    elif mask_path is None:
        source_mask = None
        if not args.quiet:
            print("No mask used; the complete extracted image will be valid.")
    else:
        source_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if source_mask is None:
            raise ValueError(f"Could not read mask image: {mask_path}")
        if not args.quiet:
            print(f"Mask: {mask_path}")

    end_frame = len(images) if args.end_frame is None else min(args.end_frame, len(images))
    if end_frame <= args.start_frame:
        raise ValueError(f"Empty frame range: [{args.start_frame}, {end_frame})")
    frame_indices = range(args.start_frame, end_frame, args.step)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    min_free_space_bytes = int(args.min_free_space_gb * 1024 ** 3)
    compression = None if args.compression == "none" else args.compression
    flat_surface_local_z = None
    if args.flat_surface_msl is not None:
        flat_surface_local_z = float(args.flat_surface_msl) - float(offsets[2])

    fixed_size_m = args.fixed_size_m
    if args.auto_fixed_size:
        if flat_surface_local_z is None:
            raise ValueError("--auto-fixed-size currently requires --flat-surface-msl")
        if source_mask is not None:
            source_height, source_width = source_mask.shape[:2]
        elif video_reader is not None:
            source_width, source_height = video_reader.undistorter.new_size
        else:
            first_source = resolve_frame_path(images[0], frames_dir, poses_path)
            first_image = cv2.imread(str(first_source), cv2.IMREAD_COLOR) if first_source else None
            if first_image is None:
                raise ValueError("Could not read the first frame to determine its aspect ratio")
            source_height, source_width = first_image.shape[:2]
        fixed_size_m = automatic_fixed_size(
            poses,
            flat_surface_local_z,
            source_width / source_height,
            args.fixed_size_padding,
            args.altitude_variation_warning,
            args.fixed_size_percentile,
        )
    elif fixed_size_m is not None:
        print(f"Fixed canvas: {fixed_size_m:.2f} x {fixed_size_m:.2f} m.")

    exported = 0
    existing = 0
    validated_existing = 0
    repaired = 0
    missing = 0
    projection_misses = 0
    fixed_canvas_exceeded = 0
    for frame_index in frame_indices:
        output_path = output_dir / f"{args.prefix}frame_{frame_index:08d}.tif"
        repairing = False
        if output_path.exists() and not args.overwrite:
            validation_error = None
            if args.validate_existing:
                validation_error = validate_geotiff(
                    output_path, expected_frame_index=frame_index,
                    expected_band_count=1 if args.grayscale else 4,
                )
            if validation_error is None:
                existing += 1
                if args.validate_existing:
                    validated_existing += 1
                if not args.quiet:
                    detail = "exists and is valid" if args.validate_existing else "already exists"
                    print(f"[skip] frame {frame_index}: {output_path.name} {detail}")
                continue
            repairing = True
            print(
                f"[repair] frame {frame_index}: {output_path.name} is invalid: "
                f"{validation_error}"
            )

        if min_free_space_bytes:
            free_bytes = shutil.disk_usage(output_dir).free
            if free_bytes <= min_free_space_bytes:
                free_gib = free_bytes / 1024 ** 3
                print(
                    f"[stop] Free space on {output_dir} is {free_gib:.2f} GiB, at or below "
                    f"the configured {args.min_free_space_gb:g} GiB reserve. "
                    "No additional TIFF was written."
                )
                return DISK_SPACE_EXIT_CODE

        if video_reader is not None:
            source_path = f"{video_reader.video_path}#frame={frame_index}"
            image_bgr = video_reader.read(frame_index)
            if image_bgr is None:
                missing += 1
                print(f"[warn] frame {frame_index}: could not decode {video_reader.video_path.name}")
                continue
        else:
            source_path = resolve_frame_path(images[frame_index], frames_dir, poses_path)
            if source_path is None:
                missing += 1
                print(
                    f"[warn] frame {frame_index}: image not found "
                    f"({images[frame_index].get('imagefile')!r})"
                )
                continue
            image_bgr = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                missing += 1
                print(f"[warn] frame {frame_index}: could not read {source_path}")
                continue

        height, width = image_bgr.shape[:2]
        camera = get_camera_for_frame(
            poses,
            frame_index,
            cor_rotation_eulers,
            cor_translation,
            aspect_ratio=width / height,
        )
        corners = project_frame_corners(
            camera,
            tri_mesh,
            width,
            height,
            offsets,
            flat_surface_local_z=flat_surface_local_z,
        )
        if corners is None:
            projection_misses += 1
            print(f"[warn] frame {frame_index}: at least one image corner missed the projection surface")
            continue

        if fixed_size_m is not None:
            footprint_width = float(np.ptp(corners[:, 0]))
            footprint_height = float(np.ptp(corners[:, 1]))
            if footprint_width > fixed_size_m or footprint_height > fixed_size_m:
                fixed_canvas_exceeded += 1
                if fixed_canvas_exceeded <= 5:
                    print(
                        f"[warn] frame {frame_index}: projected footprint is "
                        f"{footprint_width:.2f} x {footprint_height:.2f} m, exceeding "
                        f"the {fixed_size_m:.2f} m fixed canvas; edges will be clipped."
                    )

        mask = source_mask if source_mask is not None else np.full((height, width), 255, np.uint8)
        rgba, transform = orthorectify_frame(
            image_bgr, mask, corners, args.resolution, args.max_dimension,
            fixed_size_m=fixed_size_m,
        )
        write_geotiff(
            output_path,
            rgba,
            transform,
            output_crs,
            compression,
            frame_index,
            source_path,
            grayscale=args.grayscale,
        )
        exported += 1
        if repairing:
            repaired += 1
        if not args.quiet:
            action = "repaired" if repairing else "ok"
            print(
                f"[{action}] frame {frame_index}: {output_path.name} "
                f"({rgba.shape[1]}x{rgba.shape[0]}, {args.resolution:g} m/pixel)"
            )

    attempted = len(frame_indices)
    print(
        f"Done: exported {exported}/{attempted} frame(s) to {output_dir} "
        f"(existing={existing}, validated_existing={validated_existing}, repaired={repaired}, "
        f"missing_image={missing}, projection_miss={projection_misses}, "
        f"fixed_canvas_exceeded={fixed_canvas_exceeded})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
