#!/usr/bin/env python3
"""Convert a silent AVI video to MP4 with OpenCV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用 OpenCV 将静音 AVI 视频转换为 MP4 格式。"
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="输入 AVI 视频文件路径。",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "输出 MP4 文件路径或已存在的输出目录。"
            "不设置时，在输入文件所在目录生成同名 .mp4 文件。"
        ),
    )
    return parser.parse_args()


def resolve_output_path(input_path: Path, output: Path | None) -> Path:
    """Resolve the final MP4 path from the input and optional output value."""
    if output is None:
        return input_path.with_suffix(".mp4")

    if output.exists() and output.is_dir():
        return output / f"{input_path.stem}.mp4"

    if output.suffix.lower() != ".mp4":
        return output.with_suffix(".mp4")

    return output


def convert_avi_to_mp4(input_path: Path, output_path: Path) -> None:
    """Convert an AVI video to a silent MP4 video with OpenCV."""
    if not input_path.exists():
        raise FileNotFoundError(f"输入文件不存在：{input_path}")
    if not input_path.is_file():
        raise ValueError(f"--input 必须是一个文件：{input_path}")
    if input_path.suffix.lower() != ".avi":
        raise ValueError(f"输入文件必须是 AVI 格式：{input_path}")

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "未安装 OpenCV，请先执行：pip install opencv-python"
        ) from exc

    input_path = input_path.resolve()
    output_path = output_path.resolve()
    if input_path == output_path:
        raise ValueError("输入文件和输出文件不能是同一个文件。")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"正在转换：{input_path}")
    print(f"输出文件：{output_path}")

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"无法打开输入视频：{input_path}")

    writer = None
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if width <= 0 or height <= 0:
            raise RuntimeError("无法获取输入视频的宽度或高度。")
        if fps <= 0:
            print("警告：无法获取原视频帧率，将使用 25 FPS。", file=sys.stderr)
            fps = 25.0

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(output_path), fourcc, fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError(
                "无法创建 MP4 文件，请确认当前 OpenCV 支持 mp4v 编码。"
            )

        converted_frames = 0
        while True:
            success, frame = capture.read()
            if not success:
                break
            writer.write(frame)
            converted_frames += 1

            if total_frames > 0 and converted_frames % 100 == 0:
                progress = min(converted_frames / total_frames * 100, 100.0)
                print(
                    f"\r转换进度：{converted_frames}/{total_frames} "
                    f"({progress:.1f}%)",
                    end="",
                    flush=True,
                )

        if converted_frames == 0:
            raise RuntimeError("输入视频中没有读取到任何有效帧。")

        if total_frames > 0:
            print(
                f"\r转换进度：{converted_frames}/{total_frames} (100.0%)"
            )
        print(f"转换完成，共写入 {converted_frames} 帧。")
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser()
    output_arg = args.output.expanduser() if args.output is not None else None
    output_path = resolve_output_path(input_path, output_arg)

    try:
        convert_avi_to_mp4(input_path, output_path.expanduser())
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
