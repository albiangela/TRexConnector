#!/usr/bin/env python3
"""Build ``sequence_inputs.csv``: one row per survey sequence, linking it to the
input files the georeferencing pipeline needs (AirData flight log, SRT, video,
camera calibration) on the lab share.

The spreadsheet (``overview`` sheet, column ``airdata-file``) says which flight log
belongs to which sequence. Its paths point at old drives, so each log is looked up
by file name under ``flight-logs/airdata/{blue,pink}/``. The sub-folder tells which
drone flew, and therefore which calibration to use. ``AIRDATA_OVERRIDES`` below holds
sequences where the spreadsheet is wrong; it takes precedence.

Paths in the CSV are relative to the ``working-data`` root, so the table keeps
working wherever the share is mounted.

Re-run this after editing the spreadsheet or adding logs::

    python build_sequence_inputs.py \
        --working-data /media/maldives/working-data
"""
import argparse
import re
from pathlib import Path

import pandas as pd

INPUT_SUBDIR = Path("georeferenced-sequences/input-data")
VIDEO_SUBDIR = Path("video-tracking-data")
PIPELINE_SUBDIR = Path("georeferenced-sequences/sequence-data")

# sequence -> (drone, AirData file name, reason). Takes precedence over the sheet.
AIRDATA_OVERRIDES = {
    "sequence_20240301_173646238_DJI_0895": (
        "blue", "Mar-1st-2024-05-31PM-Flight-Airdata.csv",
        "sheet lists the pink log, but the video was shot by the blue drone "
        "(continuous 17:36:46-17:58:02 recording; blue log matches the SRT to "
        "0.5 s / 3 cm height / 0.5 m GPS)"),
}

SEQUENCE_RE = re.compile(r"^(sequence_)?\d{8}_\d{9}_(\w+_)?DJI_\d{4}$")


def parse_concat_list(path):
    """Clip file names from an ffmpeg-concat-style ``file <name>`` list."""
    names = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("file "):
            names.append(line[len("file "):].strip().strip("'\""))
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--working-data", default="/media/maldives/working-data", type=Path)
    ap.add_argument("--output", type=Path, default=None,
                    help="default: <working-data>/georeferenced-sequences/input-data/"
                         "sequence_inputs.csv")
    args = ap.parse_args()

    root = args.working_data
    inputs = root / INPUT_SUBDIR
    airdata_root = inputs / "flight-logs" / "airdata"
    srt_dir = inputs / "flight-logs" / "srt"
    out_csv = args.output or inputs / "sequence_inputs.csv"

    airdata_by_name = {}
    for csv in airdata_root.glob("*/*.csv"):
        airdata_by_name.setdefault(csv.name, []).append(csv)

    def rel(path):
        return str(path.relative_to(root)) if path is not None else ""

    overview = pd.read_excel(inputs / "spreadsheet" / "shark-data-info.ods",
                             sheet_name="overview", engine="odf")
    rows = []
    for _, sheet_row in overview.iterrows():
        seq = str(sheet_row["Sequence"]).strip()
        if not SEQUENCE_RE.match(seq):
            continue
        # Pipeline sequences only: merged "sequence_*" videos or rows with a log.
        if not seq.startswith("sequence_") and pd.isna(sheet_row["airdata-file"]):
            continue
        issues = []
        airdata_note = ""

        # AirData flight log -> drone
        airdata = drone = None
        if seq in AIRDATA_OVERRIDES:
            drone, name, reason = AIRDATA_OVERRIDES[seq]
            airdata = airdata_root / drone / name
            source = "override"
            airdata_note = reason
        elif pd.notna(sheet_row["airdata-file"]):
            source = "spreadsheet"
            name = Path(str(sheet_row["airdata-file"])).name
            matches = airdata_by_name.get(name, [])
            if len(matches) > 1:
                # Both drones can have a log with the same name: use the drone
                # folder in the sheet path to pick one.
                sheet_parts = Path(str(sheet_row["airdata-file"])).parts
                matches = [m for m in matches if m.parent.name in sheet_parts]
            if len(matches) == 1:
                airdata = matches[0]
                drone = airdata.parent.name
            else:
                issues.append(f"{len(matches)} AirData files named {name}")
        else:
            source = ""
            issues.append("no AirData log in spreadsheet")
        if airdata is not None and not airdata.is_file():
            issues.append(f"AirData file missing: {rel(airdata)}")

        # Clips and SRT
        concat = srt_dir / f"{seq}.txt"
        clips = parse_concat_list(concat) if concat.is_file() else []
        if len(clips) > 1:
            srt = srt_dir / f"{seq}_merged.SRT"
        else:
            srt = srt_dir / f"{seq.removeprefix('sequence_')}.SRT"
        if not srt.is_file():
            issues.append("SRT missing" + (" (built by run_shark_pipeline step 0)"
                                          if len(clips) > 1 else ""))

        video = next((p for p in (root / VIDEO_SUBDIR / f"{seq}{ext}"
                                  for ext in (".MP4", ".mp4")) if p.is_file()), None)
        if video is None:
            issues.append("video missing")

        calib = inputs / "camera-calibration" / f"{drone}_drone_combined.json" if drone else None
        pipeline_dir = root / PIPELINE_SUBDIR / seq

        rows.append({
            "sequence": seq,
            "drone": drone or "",
            "airdata_file": rel(airdata),
            "airdata_source": source,
            "airdata_note": airdata_note,
            "srt_file": rel(srt) if srt.is_file() else "",
            "clip_list": rel(concat) if concat.is_file() else "",
            "n_clips": len(clips) or 1,
            "video_file": rel(video),
            "calibration_file": rel(calib),
            "pipeline_dir": rel(pipeline_dir) if pipeline_dir.is_dir() else "",
            "ready": not issues,
            "issues": "; ".join(issues),
        })

    df = pd.DataFrame(rows).sort_values("sequence")
    df.to_csv(out_csv, index=False)
    print(df[["sequence", "drone", "airdata_file", "ready", "issues"]].to_string(index=False))
    print(f"\n{int(df['ready'].sum())}/{len(df)} sequences ready -> {out_csv}")


if __name__ == "__main__":
    main()
