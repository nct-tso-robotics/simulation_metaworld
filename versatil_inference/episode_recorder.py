"""Video and trajectory recording for evaluation episodes."""

import csv
from enum import Enum
from pathlib import Path

import cv2
import numpy as np


class VideoCodec(str, Enum):
    """Supported video codec fourcc codes."""

    MJPG = "MJPG"


class EpisodeRecorder:
    """Records video frames and trajectory data for a single environment.

    Buffers frames and flushes them periodically to a video writer.
    On save, renames the video file to include the success/failure result
    and writes the trajectory as a CSV with named columns.
    """

    BUFFER_SIZE = 10

    def __init__(
        self,
        environment_id: str,
        output_folder: str,
        language_instruction: str,
        trajectory_columns: list[str],
    ):
        self.output_folder = output_folder
        self.safe_instruction = (
            language_instruction.replace(" ", "_").replace("/", "-")
        )
        self.trajectory_columns = trajectory_columns
        self.frames_buffer: list[np.ndarray] = []
        self.trajectory_rows: list[dict[str, float]] = []
        self.writer: cv2.VideoWriter | None = None
        self.filepath: Path | None = None
        self.environment_id = environment_id
        self.num_saves = 0

    def _init_writer(self) -> None:
        """Initialize the video writer from the first buffered frame."""
        output_directory = Path(self.output_folder)
        output_directory.mkdir(parents=True, exist_ok=True)
        filename = (
            f"{self.environment_id}_unknown_"
            f"{self.safe_instruction}_{self.num_saves}.avi"
        )
        self.filepath = output_directory / filename
        height, width = self.frames_buffer[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*VideoCodec.MJPG.value)
        self.writer = cv2.VideoWriter(
            str(self.filepath), fourcc, 30, (width, height)
        )

    def _flush_buffer(self) -> None:
        """Write buffered frames to the video file."""
        if not self.frames_buffer:
            return
        if self.writer is None:
            self._init_writer()
        for frame in self.frames_buffer:
            if frame.dtype != np.uint8:
                frame = (frame * 255).astype(np.uint8)
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            self.writer.write(bgr)
        self.frames_buffer = []

    def add_observation(
        self,
        frame: np.ndarray,
        trajectory_row: dict[str, float],
        reward: float,
    ) -> None:
        """Buffer a frame and trajectory row. Flushes video when buffer is full."""
        self.frames_buffer.append(frame)
        trajectory_row["reward"] = reward
        self.trajectory_rows.append(trajectory_row)
        if len(self.frames_buffer) >= self.BUFFER_SIZE:
            self._flush_buffer()

    def reset(self) -> None:
        """Release the writer and clear all buffers for a new episode."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.frames_buffer = []
        self.trajectory_rows = []
        self.filepath = None

    def save(self, was_success: bool) -> None:
        """Flush remaining frames, rename video with result, write trajectory CSV."""
        if not self.frames_buffer and self.writer is None:
            return
        self._flush_buffer()
        self.writer.release()
        self.writer = None
        output_directory = Path(self.output_folder)
        result = "success" if was_success else "fail"
        file_prefix = (
            f"{self.environment_id}_{result}_"
            f"{self.safe_instruction}_{self.num_saves}"
        )
        new_video_path = output_directory / f"{file_prefix}.avi"
        self.filepath.rename(new_video_path)
        csv_columns = self.trajectory_columns + ["reward"]
        csv_path = output_directory / f"{file_prefix}_trajectory.csv"
        with open(csv_path, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=csv_columns)
            writer.writeheader()
            writer.writerows(self.trajectory_rows)
        self.filepath = None
        self.num_saves += 1