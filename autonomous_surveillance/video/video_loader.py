"""Image, video-file, and webcam acquisition helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Iterator

import cv2
import numpy as np


@dataclass
class VideoMeta:
    width: int
    height: int
    fps: float
    frame_count: int
    source: str


class ImageSource:
    """Single-image source that yields one frame."""

    def __init__(self, path_or_array: str | Path | np.ndarray) -> None:
        if isinstance(path_or_array, np.ndarray):
            self._frame = path_or_array.copy()
            self.source = "array"
        else:
            path = Path(path_or_array)
            frame = cv2.imread(str(path))
            if frame is None:
                raise FileNotFoundError(f"Could not read image: {path}")
            self._frame = frame
            self.source = str(path)
        h, w = self._frame.shape[:2]
        self.meta = VideoMeta(width=w, height=h, fps=1.0, frame_count=1, source=self.source)

    def frames(self) -> Generator[tuple[int, np.ndarray], None, None]:
        yield 0, self._frame.copy()

    def release(self) -> None:
        return None


class VideoSource:
    """OpenCV VideoCapture wrapper for files or webcam devices."""

    def __init__(self, source: str | int, max_frames: int | None = None) -> None:
        self.source = source
        self.max_frames = max_frames
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")

        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 1e-3:
            fps = 30.0
        frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.meta = VideoMeta(
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            source=str(source),
        )

    def frames(self) -> Generator[tuple[int, np.ndarray], None, None]:
        idx = 0
        while True:
            if self.max_frames is not None and idx >= self.max_frames:
                break
            ok, frame = self.cap.read()
            if not ok or frame is None:
                break
            yield idx, frame
            idx += 1

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self.cap.read()

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *args) -> None:
        self.release()


def open_source(
    mode: str,
    *,
    path: str | Path | None = None,
    image_array: np.ndarray | None = None,
    webcam_index: int = 0,
    max_frames: int | None = None,
) -> ImageSource | VideoSource:
    mode = mode.lower()
    if mode == "image":
        if image_array is not None:
            return ImageSource(image_array)
        if path is None:
            raise ValueError("Image mode requires path or image_array")
        return ImageSource(path)
    if mode == "video":
        if path is None:
            raise ValueError("Video mode requires a file path")
        return VideoSource(str(path), max_frames=max_frames)
    if mode == "webcam":
        return VideoSource(int(webcam_index), max_frames=max_frames)
    raise ValueError(f"Unknown mode: {mode}. Use image, video, or webcam.")


def iterate_frames(source: ImageSource | VideoSource) -> Iterator[tuple[int, np.ndarray]]:
    yield from source.frames()
