import traceback
import os
from datetime import datetime
from pathlib import Path
from typing import List
import subprocess

import av
import numpy as np
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory as ProtobufDecoderFactory
from mcap_ros1.decoder import DecoderFactory as ROS1DecoderFactory
from foxglove_data_platform.client import Client, OutputFormat
from torchcodec.decoders import VideoDecoder


from visualize import draw_path


def copy_ffmpeg_stream(input_path, output_path):
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "quiet", "-i", input_path, "-c", "copy", "-y", output_path]
    subprocess.run(cmd, check=True)


def get_aligned_data(input_filepath):
    OFFSET_MS = 150
    encoded_frames, frame_times = [], []
    poses, pose_times = [], []
    speeds = []
    plans = []
    autopilot_state = 0
    frame_states = []

    # collect all data
    with open(input_filepath, "rb") as stream:
        reader = make_reader(stream, decoder_factories=[ROS1DecoderFactory(), ProtobufDecoderFactory()])
        found_keyframe = False
        for _, channel, _, d_msg in reader.iter_decoded_messages(
            topics=[
                "robot.h264_video.front",
                "/odom",
                "/speed_fb",
                "/global_planner/plan",
                "/autopilot/state",
            ]
        ):
            # frames
            if channel.topic == "robot.h264_video.front":
                ts = int(d_msg.timestamp.seconds * 1e9 + d_msg.timestamp.nanos)
                encoded_frame = d_msg.data
                # TODO(Brad): For pyav to decode the first frame, we need to append the 4 byte start code. not sure why, but we if just dump
                # the h264 stream and use ffmpeg to convert it to an mp4 with: ffmpeg -i test.h264 -c copy test.mp4 we appear to get the proper
                # frame count
                if not found_keyframe:
                    if not d_msg.keyframe:
                        continue
                    found_keyframe = True

                encoded_frames.append(encoded_frame)
                frame_times.append(ts)
                frame_states.append(autopilot_state)
            elif channel.topic == "/autopilot/state":
                autopilot_state = d_msg.state
            # Odom
            elif channel.topic == "/odom":
                pose_ts = int(d_msg.header.stamp.to_time() * 1e9)
                pose_times.append(pose_ts)
                poses.append(
                    [
                        d_msg.pose.pose.position.x,
                        d_msg.pose.pose.position.y,
                        d_msg.pose.pose.position.z,
                        d_msg.pose.pose.orientation.w,
                        d_msg.pose.pose.orientation.x,
                        d_msg.pose.pose.orientation.y,
                        d_msg.pose.pose.orientation.z,
                        d_msg.twist.twist.linear.x,
                        d_msg.twist.twist.linear.y,
                        d_msg.twist.twist.linear.z,
                        d_msg.twist.twist.angular.x,
                        d_msg.twist.twist.angular.y,
                        d_msg.twist.twist.angular.z,
                    ]
                )
            # speeds
            elif channel.topic == "/speed_fb":
                speeds.append([d_msg.speed_timestamp * 1e3, d_msg.car_speed])

            elif channel.topic == "/global_planner/plan":
                plan_ts = int(d_msg.header.stamp.to_time() * 1e9)
                path = [(p.pose.position.x, p.pose.position.y) for p in d_msg.poses]
                plans.append([plan_ts, path])

    frame_times = np.array(frame_times) - OFFSET_MS * 1e6  # TODO(Brad): do we want to do this here? or later
    pose_times = np.array(pose_times)
    poses = np.array(poses)
    speeds = np.array(speeds)

    frame_paths = []
    path_idx = 0
    for frame_ts in frame_times:
        # fast forward until path_idx within 100ms of frame
        while plans[path_idx][0] < int(frame_ts - 100 / 1000 * 1e9):
            path_idx += 1
            if path_idx > len(plans):
                raise ValueError(f"Went past plans: {path_idx=} {len(plans)=}")
        frame_paths.append(plans[path_idx][1])

    pose_interp = np.array([np.interp(frame_times, pose_times, poses[:, i]) for i in range(poses.shape[1])]).T

    # (Brad): I don't know why we did this but linear.z speed is the scalar speed
    speed_interp = np.interp(frame_times, speeds[:, 0], speeds[:, 1]).astype(np.float32)

    return dict(
        frame_times=frame_times,
        encoded_frames=encoded_frames,
        frame_speeds=speed_interp,
        frame_positions=pose_interp[:, :3],
        frame_orientations=pose_interp[:, 3:7],
        frame_linear_velocities=pose_interp[:, 7:10],
        frame_angular_velocities=pose_interp[:, 10:13],
        frame_paths=np.array(frame_paths),
        frame_states=np.array(frame_states),
    )


def format_mcap(input_fp, output_dir):
    data = get_aligned_data(input_fp)
    prefix = os.path.splitext(os.path.basename(input_fp))[0]
    output_dir = os.path.join(output_dir, prefix)

    # dump to disk
    os.makedirs(output_dir, exist_ok=True)

    # video
    n_frames = len(data["encoded_frames"])
    output_bytestream = os.path.join(output_dir, "front.h264")
    with open(output_bytestream, "wb") as w:
        for f in data["encoded_frames"]:
            w.write(f)

    copy_ffmpeg_stream(output_bytestream, os.path.join(output_dir, "front.mp4"))
    os.remove(output_bytestream)

    # frame speeds
    keys = [
        "frame_times",
        "frame_speeds",
        "frame_positions",
        "frame_orientations",
        "frame_linear_velocities",
        "frame_angular_velocities",
        "frame_paths",
        "frame_states",
    ]
    for key in keys:
        output_path = os.path.join(output_dir, f"{key}.npy")
        assert data[key].shape[0] == n_frames, f"{key=} in {input_fp=} does not have correct n_elements: {data[key].shape[0]} != {n_frames=}"
        np.save(output_path, data[key])
    return output_dir


def prepare_data(device_id, start, end, output_dir, py):
    fmt = "%Y%m%d_%H%M%S"
    prefix = f"{device_id}__{start.strftime(fmt)}-{end.strftime(fmt)}"
    tmp_dir = "/tmp/vaporware"
    os.makedirs(tmp_dir, exist_ok=True)
    output_path = os.path.join(tmp_dir, f"{prefix}.mcap")

    # download clip from foxglove
    download_data(
        output_path,
        device_id,
        start,
        end,
        topics=[
            "/odom",
            "robot.h264_video.front",
            "/speed_fb",
            "/global_planner/plan",
            "/autopilot/state",
        ],
        overwrite=False,
    )

    # convert mcap into frame align mp4 + positions
    output_dir = format_mcap(output_path, output_dir)

    # # draw path on it
    # draw(output_dir, "./videos", py)


def rot_from_quat(quats):
    quats = np.array(quats)
    input_shape = quats.shape
    quats = np.atleast_2d(quats)
    Rs = np.zeros((quats.shape[0], 3, 3))
    q0 = quats[:, 0]
    q1 = quats[:, 1]
    q2 = quats[:, 2]
    q3 = quats[:, 3]
    Rs[:, 0, 0] = q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3
    Rs[:, 0, 1] = 2 * (q1 * q2 - q0 * q3)
    Rs[:, 0, 2] = 2 * (q0 * q2 + q1 * q3)
    Rs[:, 1, 0] = 2 * (q1 * q2 + q0 * q3)
    Rs[:, 1, 1] = q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3
    Rs[:, 1, 2] = 2 * (q2 * q3 - q0 * q1)
    Rs[:, 2, 0] = 2 * (q1 * q3 - q0 * q2)
    Rs[:, 2, 1] = 2 * (q0 * q1 + q2 * q3)
    Rs[:, 2, 2] = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3

    if len(input_shape) < 2:
        return Rs[0]
    else:
        return Rs


def build_idxs(max_val: float, size: int):
    """Quadratically space out points https://github.com/commaai/openpilot/blob/7d3ad941bc4ba4c923af7a1d7b48544bfc0d3e13/selfdrive/common/modeldata.h#L14-L25"""
    return np.array([max_val * ((i / (size - 1)) ** 2) for i in range(size)])


from orientation import rot_from_euler


def draw(input_dir, output_dir, py):
    os.makedirs(output_dir, exist_ok=True)
    basename = os.path.basename(input_dir)
    INPUT_H, INPUT_W = 1080, 1920
    FOCAL = 790
    K = np.array([[FOCAL, 0, INPUT_W / 2.0], [0, FOCAL, INPUT_H / 2.0], [0, 0, 1]])
    D = np.array([-0.03054249, 0.00974967, -0.00679687, 0.00238449])
    input_dir = Path(input_dir)
    video_fp = input_dir / "front.mp4"
    frame_times_s = np.load(input_dir / "frame_times.npy") / 1e9
    frame_positions = np.load(input_dir / "frame_positions.npy")
    frame_orientations = np.load(input_dir / "frame_orientations.npy")
    output_path = os.path.join(output_dir, basename + ".mp4")
    decoder = VideoDecoder(video_fp, dimension_order="NHWC")
    plan_len_seconds = 3
    plan_len_points = 10
    t_anchors = build_idxs(plan_len_seconds, plan_len_points)
    NUM_PTS = plan_len_seconds * 20

    output = av.open(output_path, mode="w")
    stream = output.add_stream("h264", rate=20)
    # stream = output.add_stream("h264_videotoolbox", rate=20)
    stream.width = INPUT_W
    stream.height = INPUT_H
    stream.pix_fmt = "yuv420p"

    for i, frame in enumerate(decoder[:-NUM_PTS]):

        odom_from_local = rot_from_quat(frame_orientations[i])
        local_from_odom = odom_from_local.T
        frame_positions_local = np.einsum("ij,kj->ki", local_from_odom, frame_positions[i : i + NUM_PTS] - frame_positions[i]).astype(np.float32)

        t_local = frame_times_s[i : i + NUM_PTS] - frame_times_s[i]
        x_interp = np.interp(t_anchors, t_local, frame_positions_local[:, 0])
        y_interp = np.interp(t_anchors, t_local, frame_positions_local[:, 1])

        future_poses = np.hstack(
            [
                x_interp.reshape(-1, 1),
                y_interp.reshape(-1, 1),
                np.zeros_like(y_interp.reshape(-1, 1)),
            ]
        )
        # future_poses = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [5, 0, 0], [10, 0, 0]])

        # project path to image pts
        img = np.array(frame.numpy())

        p, y = py
        R = rot_from_euler([np.radians(p), -np.radians(y), 0])
        img = draw_path(future_poses, img.copy(), K=K, R=R, D=D, pt_color=(255, 0, 255), pt_size=10)
        av_frame = av.VideoFrame.from_ndarray(img)
        packet = stream.encode(av_frame)
        if packet:
            output.mux(packet)

    # Flush
    packet = stream.encode(None)
    if packet:
        output.mux(packet)
    output.close()


def download_data(
    output_file: str,
    device_name: str,
    start: datetime,
    end: datetime,
    topics: List[str],
    overwrite: bool = False,
):
    """Download trip data from Foxglove API and save to disk"""

    dir_path = os.path.dirname(output_file)
    if not os.path.exists(dir_path):
        print(f"Creating directory: {dir_path}")
        os.makedirs(dir_path)
    print(f"{output_file=}")
    if os.path.exists(output_file) and not overwrite:
        print(f"File {output_file} already exists. Skipping download")
        return

    client = Client(token=os.environ["FOXGLOVE_API_TOKEN"])
    data = client.download_data(device_name=device_name, start=start, end=end, topics=topics, output_format=OutputFormat.mcap0)
    print(f"Writing to {output_file}")
    with open(output_file, "wb") as f:
        f.write(data)


import pandas as pd


def main():

    os.environ["FOXGLOVE_API_TOKEN"] = "fox_sk_C31RNl8ohYHvfGTyWpNca3SkK5c1XC5g"
    df = pd.read_csv("clips.csv")
    for idx, row in df.iterrows():
        print(f"[{str(idx).zfill(2)}/{str(df.shape[0]).zfill(2)}]")
        DEVICE_ID = row.device_id
        start = datetime.fromtimestamp(float(row.start_ts))
        end = datetime.fromtimestamp(float(row.end_ts))
        # pitch, yaw = row.pitch, row.yaw
        pitch, yaw = 0, 0
        city = row["City"]
        group = row["Group"]
        date_fmt = start.strftime("%Y%m%d_%H%M%S")
        output_dir = f"./all_data/{city}/{group}/{date_fmt}/"
        try:
            prepare_data(DEVICE_ID, start, end, output_dir, py=[pitch, yaw])
        except Exception as e:
            print(f"{DEVICE_ID=}, {start=}, {end=}, {output_dir=}, {e=}")
            print(traceback.print_exc())


if __name__ == "__main__":
    main()
