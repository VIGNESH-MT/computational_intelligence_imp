"""Annotated video writer."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class AnnotatedVideoWriter:
    def __init__(
        self,
        path: str | Path,
        *,
        fps: float,
        frame_size: tuple[int, int],
        fourcc: str = "mp4v",
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = max(float(fps), 1.0)
        self.frame_size = frame_size  # (width, height)
        self._writer = cv2.VideoWriter(
            str(self.path),
            cv2.VideoWriter_fourcc(*fourcc),
            self.fps,
            self.frame_size,
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"Could not open video writer: {self.path}")

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[1] != self.frame_size[0] or frame.shape[0] != self.frame_size[1]:
            frame = cv2.resize(frame, self.frame_size)
        self._writer.write(frame)

    def release(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> "AnnotatedVideoWriter":
        return self

    def __exit__(self, *args) -> None:
        self.release()
