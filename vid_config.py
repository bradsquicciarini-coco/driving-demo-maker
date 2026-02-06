import argparse
import csv
import os
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from torchcodec.decoders import VideoDecoder

from orientation import rot_from_euler, rot_from_quat
from visualize import draw_path


def build_idxs(max_val: float, size: int) -> np.ndarray:
    """Quadratically space out points."""
    return np.array([max_val * ((i / (size - 1)) ** 2) for i in range(size)])


def camera_config(input_dir: str) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int], int, bool]:
    """Return camera intrinsics/extrinsics configuration for a given clip."""
    input_h, input_w = 1080, 1920
    focal = 790
    k = np.array([[focal, 0, input_w / 2.0], [0, focal, input_h / 2.0], [0, 0, 1]])
    d = np.array([-0.03054249, 0.00974967, -0.00679687, 0.00238449])
    offset_ms = 100
    should_rotate = False

    special_cases = [
        "all_data/CHI/snow/20250215_075823/C10668__20250215_075823-20250215_080005",
    ]
    if "HEL" in input_dir or input_dir in special_cases:
        offset_ms = 100
        input_h, input_w = 1280, 720
        focal = 430
        k = np.array([[focal, 0, input_w / 2.0], [0, focal, input_h / 2.0], [0, 0, 1]])
        d = np.array([-0.03902752, 0.05059457, -0.05272288, 0.01720146])
        should_rotate = True

    return k, d, (input_h, input_w), offset_ms, should_rotate


def load_reference_frame(video_fp: Path, rotate: bool) -> np.ndarray:
    """Grab the first frame from the video for calibration."""
    decoder = VideoDecoder(video_fp, dimension_order="NHWC")
    frame = None
    for frame in decoder:
        break

    if frame is None:
        raise RuntimeError(f"Unable to decode frame from {video_fp}")

    if not isinstance(frame, np.ndarray):
        frame = frame.numpy()

    if rotate:
        frame = np.rot90(frame, k=-1)

    return frame


def compute_future_poses(
    frame_positions: np.ndarray,
    frame_orientations: np.ndarray,
    frame_times_s: np.ndarray,
) -> np.ndarray:
    """Compute the ego-centric future path used for overlay."""
    plan_len_seconds = 3
    plan_len_points = 10
    num_pts = plan_len_seconds * 20
    t_anchors = build_idxs(plan_len_seconds, plan_len_points)

    available = min(num_pts, frame_positions.shape[0], frame_times_s.shape[0])
    if available < 2:
        raise ValueError("Not enough pose samples to compute future path.")

    odom_from_local = rot_from_quat(frame_orientations[0])
    local_from_odom = odom_from_local.T

    frame_positions_local = np.einsum(
        "ij,kj->ki", local_from_odom, frame_positions[:available] - frame_positions[0]
    ).astype(np.float32)

    t_local = frame_times_s[:available] - frame_times_s[0]
    x_interp = np.interp(t_anchors, t_local, frame_positions_local[:, 0])
    y_interp = np.interp(t_anchors, t_local, frame_positions_local[:, 1])

    future_poses = np.hstack(
        [
            x_interp.reshape(-1, 1),
            y_interp.reshape(-1, 1),
            np.zeros_like(y_interp.reshape(-1, 1)),
        ]
    )
    return future_poses


def ensure_csv_header(csv_path: Path) -> None:
    if not csv_path.exists():
        with csv_path.open("w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["filename", "yaw", "pitch"])


def interactive_calibration(
    clip_dir: str,
    csv_path: Path,
    step_degrees: float,
    initial_pitch: float,
    initial_yaw: float,
    input_root: Path,
) -> None:
    """Interactive pitch/yaw calibration for a single clip directory."""
    clip_path = Path(clip_dir)
    window_name = clip_path.name
    k, d, _, offset_ms, should_rotate = camera_config(clip_dir)

    video_fp = clip_path / "front.mp4"
    frame_times_s = np.load(clip_path / "frame_times.npy") / 1e9 - offset_ms / 1e3
    frame_positions = np.load(clip_path / "frame_positions.npy")
    frame_orientations = np.load(clip_path / "frame_orientations.npy")

    base_frame = load_reference_frame(video_fp, rotate=should_rotate)
    future_poses = compute_future_poses(frame_positions, frame_orientations, frame_times_s)

    current_pitch = initial_pitch
    current_yaw = initial_yaw

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, base_frame.shape[1] // 2, base_frame.shape[0] // 2)

    def render_frame(pitch_deg: float, yaw_deg: float) -> None:
        """Draw the path with the current calibration and show it."""
        frame = base_frame.copy()
        rotation = rot_from_euler([np.radians(pitch_deg), -np.radians(yaw_deg), 0])
        overlay = draw_path(
            future_poses,
            frame,
            K=k,
            R=rotation,
            D=d,
            fill_color=(66, 237, 66),
            line_color=None,
            width=0.25,
        )
        msg = f"yaw: {yaw_deg:.2f} | pitch: {pitch_deg:.2f} | step: {step_degrees} | Enter=save, q/Esc=skip"
        cv2.putText(
            overlay,
            msg,
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(window_name, overlay)

    render_frame(current_pitch, current_yaw)

    while True:
        key = cv2.waitKey(0)
        if key == -1:
            continue

        if key in (81, ord("a")):  # left arrow / 'a'
            current_yaw -= step_degrees
        elif key in (83, ord("d")):  # right arrow / 'd'
            current_yaw += step_degrees
        elif key in (82, ord("w")):  # up arrow / 'w'
            current_pitch += step_degrees
        elif key in (84, ord("s")):  # down arrow / 's'
            current_pitch -= step_degrees
        elif key in (13, 10):  # Enter
            relative_name = clip_path.relative_to(input_root)
            ensure_csv_header(csv_path)
            with csv_path.open("a", newline="") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([str(relative_name), f"{current_yaw:.4f}", f"{current_pitch:.4f}"])
            break
        elif key in (27, ord("q")):  # Esc or 'q' to skip without saving
            break
        else:
            continue

        render_frame(current_pitch, current_yaw)

    cv2.destroyWindow(window_name)


def find_clip_directories(root: str) -> list:
    """Collect all clip directories under root that contain front.mp4, following draw_path filtering."""
    dirs_to_process = []
    skip_tokens = {"HEL", "C10668__20250215_075823-20250215_080005"}
    already_done = [
        "C11093__20250425_104914-20250425_104955",
        "C10527__20250424_150906-20250424_150959",
        "C11093__20250428_162730-20250428_162741",
        "C10815__20250427_172858-20250427_172917",
        "C11016__20250404_151053-20250404_151201",
        "C10498__20250424_165142-20250424_165221",
        "C11093__20250425_105334-20250425_105413",
        "C10668__20250215_075823-20250215_080005",
    ]

    for root_dir, _, files in os.walk(root):
        if any(token in root_dir for token in skip_tokens):
            continue
        if any(done in root_dir for done in already_done):
            continue
        if "front.mp4" in files:
            dirs_to_process.append(root_dir)
    return sorted(dirs_to_process)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive yaw/pitch calibration for video clips.")
    parser.add_argument("--input", required=True, help="Root directory containing clip subdirectories.")
    parser.add_argument(
        "--csv",
        default="vid_config.csv",
        help="Path to CSV file where calibration values will be appended.",
    )
    parser.add_argument("--pitch", type=float, default=0.0, help="Initial pitch in degrees.")
    parser.add_argument("--yaw", type=float, default=0.0, help="Initial yaw in degrees.")
    parser.add_argument("--step", type=float, default=0.5, help="Adjustment step size in degrees.")

    args = parser.parse_args()
    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input directory {args.input} does not exist.")

    clip_dirs = find_clip_directories(args.input)
    if not clip_dirs:
        print(f"No clip directories with front.mp4 found under {args.input}")
        return

    csv_path = Path(args.csv)
    input_root = Path(args.input)

    for clip_dir in clip_dirs:
        print(f"Configuring {clip_dir} ...")
        try:
            interactive_calibration(
                clip_dir,
                csv_path,
                step_degrees=args.step,
                initial_pitch=args.pitch,
                initial_yaw=args.yaw,
                input_root=input_root,
            )
        except Exception as err:
            print(f"Failed to configure {clip_dir}: {err}")
            continue


if __name__ == "__main__":
    main()
