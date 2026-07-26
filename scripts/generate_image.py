#!/usr/bin/env python3
"""Generate or edit an image through ordered OpenAI-compatible providers."""

from __future__ import annotations

import argparse
import base64
import json
import math
import mimetypes
import os
import re
import struct
import sys
import time
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MIN_PIXELS = 655_360
MAX_PIXELS = 8_294_400
MAX_EDGE = 3_840
LEVEL_EDGE = {"1k": 1_024, "2k": 2_048, "4k": 3_840}
KNOWN_SIZES = {
    "1k": {
        "1:1": "1024x1024", "9:16": "720x1280", "16:9": "1280x720",
        "3:4": "768x1024", "4:3": "1024x768", "1:2": "576x1152",
        "2:1": "1152x576", "9:21": "576x1344", "21:9": "1344x576",
        "1:3": "480x1440", "3:1": "1440x480",
    },
    "2k": {
        "1:1": "2048x2048", "9:16": "1152x2048", "16:9": "2048x1152",
        "3:4": "1536x2048", "4:3": "2048x1536", "1:2": "1024x2048",
        "2:1": "2048x1024", "9:21": "864x2016", "21:9": "2016x864",
        "1:3": "672x2016", "3:1": "2016x672",
    },
    "4k": {
        "1:1": "2880x2880", "9:16": "2160x3840", "16:9": "3840x2160",
        "3:4": "2448x3264", "4:3": "3264x2448", "1:2": "1920x3840",
        "2:1": "3840x1920", "9:21": "1584x3696", "21:9": "3696x1584",
        "1:3": "1280x3840", "3:1": "3840x1280",
    },
}


class ProviderError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", action="append", default=[], help="Source image; repeat if supported")
    parser.add_argument("--mask", help="Optional mask image")
    parser.add_argument("--resolution", choices=("auto", "1k", "2k", "4k"), default="1k")
    parser.add_argument("--ratio", default="auto", help="auto or W:H")
    parser.add_argument("--quality", choices=("auto", "low", "medium", "high"), default="auto")
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--timeout", type=float, default=300.0)
    return parser.parse_args()


def parse_ratio(value: str) -> tuple[int, int, str]:
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\s*", value)
    if not match:
        raise ValueError("比例必须是 W:H，例如 16:9")
    left, right = float(match.group(1)), float(match.group(2))
    if left <= 0 or right <= 0:
        raise ValueError("比例数值必须大于 0")
    if max(left, right) / min(left, right) > 3.0 + 1e-9:
        raise ValueError("长边与短边的比例不能超过 3:1")
    fraction = Fraction(left / right).limit_denominator(64)
    width_ratio, height_ratio = fraction.numerator, fraction.denominator
    divisor = math.gcd(width_ratio, height_ratio)
    width_ratio //= divisor
    height_ratio //= divisor
    return width_ratio, height_ratio, f"{width_ratio}:{height_ratio}"


def calculate_size(resolution: str, ratio: str) -> str:
    if resolution == "auto" or ratio.strip().lower() == "auto":
        return "auto"
    width_ratio, height_ratio, normalized = parse_ratio(ratio)
    lookup_ratio = {"3:7": "9:21", "7:3": "21:9"}.get(normalized, normalized)
    if lookup_ratio in KNOWN_SIZES[resolution]:
        return KNOWN_SIZES[resolution][lookup_ratio]

    unit_pixels = width_ratio * height_ratio * 16 * 16
    target_scale = max(1, round(LEVEL_EDGE[resolution] / (max(width_ratio, height_ratio) * 16)))
    min_scale = math.ceil(math.sqrt(MIN_PIXELS / unit_pixels))
    max_scale_pixels = math.floor(math.sqrt(MAX_PIXELS / unit_pixels))
    max_scale_edge = MAX_EDGE // (max(width_ratio, height_ratio) * 16)
    max_scale = min(max_scale_pixels, max_scale_edge)
    if max_scale < min_scale or max_scale < 1:
        raise ValueError("无法为该比例计算满足尺寸限制的 16 像素倍数")
    scale = min(max(target_scale, min_scale), max_scale)
    width, height = width_ratio * 16 * scale, height_ratio * 16 * scale
    validate_dimensions(width, height)
    return f"{width}x{height}"


def validate_dimensions(width: int, height: int) -> None:
    pixels = width * height
    if width % 16 or height % 16:
        raise ValueError("宽和高必须是 16 的倍数")
    if max(width, height) > MAX_EDGE:
        raise ValueError("最大边长不能超过 3840")
    if max(width, height) / min(width, height) > 3.0 + 1e-9:
        raise ValueError("长边与短边的比例不能超过 3:1")
    if not MIN_PIXELS <= pixels <= MAX_PIXELS:
        raise ValueError("总像素数超出 655360 到 8294400 的范围")


def load_providers(path: Path) -> list[tuple[str, str, str]]:
    if not path.exists():
        raise ProviderError(f"供应商配置不存在：{path}")
    providers = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = [field.strip() for field in line.split("|")]
        if len(fields) != 3 or not all(fields):
            raise ProviderError(f"{path.name} 第 {line_number} 行格式错误，应为 BASE_API_URL|API_KEY|MODEL")
        base_url, api_key, model = fields
        if not base_url.lower().startswith(("https://", "http://")):
            raise ProviderError(f"{path.name} 第 {line_number} 行 API 地址必须以 http:// 或 https:// 开头")
        providers.append((base_url.rstrip("/"), api_key, model))
    if not providers:
        raise ProviderError(f"未配置可用供应商：{path}")
    return providers


def multipart_body(fields: Iterable[tuple[str, str]], files: Iterable[tuple[str, Path]]) -> tuple[bytes, str]:
    boundary = f"----CodexImageBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.extend([
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
            value.encode("utf-8"), b"\r\n",
        ])
    for name, path in files:
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        chunks.extend([
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="{name}"; filename="{path.name}"\r\n'.encode(),
            f"Content-Type: {mime}\r\n\r\n".encode(),
            path.read_bytes(), b"\r\n",
        ])
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def request_json(url: str, api_key: str, body: bytes, content_type: str, timeout: float) -> dict:
    request = Request(url, data=body, method="POST", headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": content_type,
        "Accept": "application/json",
        "User-Agent": "codex-gpt-image-2-generator/1.0",
    })
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except HTTPError as exc:
        detail = exc.read(2_000).decode("utf-8", "replace").replace(api_key, "[REDACTED]")
        raise ProviderError(f"HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise ProviderError(str(exc).replace(api_key, "[REDACTED]")) from exc
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProviderError(f"响应不是有效 JSON：{raw[:300]!r}") from exc
    if not isinstance(payload, dict):
        raise ProviderError("响应 JSON 顶层不是对象")
    return payload


def infer_extension(data: bytes, content_type: str = "") -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith((b"RIFF",)) and data[8:12] == b"WEBP":
        return ".webp"
    guessed = mimetypes.guess_extension(content_type.split(";", 1)[0].strip())
    return guessed or ".png"


def image_dimensions(data: bytes) -> tuple[int, int]:
    """Read dimensions from PNG, JPEG, or WebP bytes without re-encoding the image."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        return struct.unpack(">II", data[16:24])

    if data.startswith(b"\xff\xd8\xff"):
        offset = 2
        sof_markers = {*range(0xC0, 0xC4), *range(0xC5, 0xC8), *range(0xC9, 0xCC), *range(0xCD, 0xD0)}
        while offset < len(data):
            if data[offset] != 0xFF:
                offset += 1
                continue
            while offset < len(data) and data[offset] == 0xFF:
                offset += 1
            if offset >= len(data):
                break
            marker = data[offset]
            offset += 1
            if marker in {0xD8, 0xD9, *range(0xD0, 0xD8)}:
                continue
            if offset + 2 > len(data):
                break
            segment_length = struct.unpack(">H", data[offset:offset + 2])[0]
            if segment_length < 2 or offset + segment_length > len(data):
                break
            if marker in sof_markers and segment_length >= 7:
                height, width = struct.unpack(">HH", data[offset + 3:offset + 7])
                return width, height
            offset += segment_length

    if data.startswith(b"RIFF") and data[8:12] == b"WEBP" and len(data) >= 30:
        chunk = data[12:16]
        if chunk == b"VP8X":
            width = int.from_bytes(data[24:27], "little") + 1
            height = int.from_bytes(data[27:30], "little") + 1
            return width, height
        if chunk == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":
            width = struct.unpack("<H", data[26:28])[0] & 0x3FFF
            height = struct.unpack("<H", data[28:30])[0] & 0x3FFF
            return width, height
        if chunk == b"VP8L" and data[20:21] == b"\x2f" and len(data) >= 25:
            width = 1 + data[21] + ((data[22] & 0x3F) << 8)
            height = 1 + (data[22] >> 6) + (data[23] << 2) + ((data[24] & 0x0F) << 10)
            return width, height

    raise ProviderError("无法识别返回图片的真实分辨率")


def download_image(url: str, timeout: float) -> tuple[bytes, str]:
    try:
        with urlopen(Request(url, headers={"User-Agent": "codex-gpt-image-2-generator/1.0"}), timeout=timeout) as response:
            return response.read(), response.headers.get("Content-Type", "")
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise ProviderError(f"下载返回图片失败：{exc}") from exc


def save_images(payload: dict, output_dir: Path, timeout: float) -> list[tuple[Path, tuple[int, int]]]:
    entries = payload.get("data")
    if not isinstance(entries, list) or not entries:
        error = payload.get("error")
        raise ProviderError(f"响应中没有图片数据：{error or payload}")
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_id = uuid.uuid4().hex[:8]
    saved = []
    for index, item in enumerate(entries, 1):
        if not isinstance(item, dict):
            raise ProviderError("图片数据项格式错误")
        if item.get("b64_json"):
            try:
                image_data = base64.b64decode(item["b64_json"], validate=True)
            except (ValueError, TypeError) as exc:
                raise ProviderError("b64_json 图片数据无效") from exc
            content_type = ""
        elif item.get("url"):
            image_data, content_type = download_image(str(item["url"]), timeout)
        else:
            raise ProviderError("图片数据项不含 b64_json 或 url")
        extension = infer_extension(image_data, content_type)
        dimensions = image_dimensions(image_data)
        destination = output_dir / f"gpt-image-{stamp}-{run_id}-{index}{extension}"
        destination.write_bytes(image_data)
        saved.append((destination.resolve(), dimensions))
    return saved


def main() -> int:
    args = parse_args()
    try:
        if args.mask and not args.image:
            raise ValueError("--mask 只能与 --image 一起使用")
        image_paths = [Path(value).expanduser().resolve() for value in args.image]
        mask_path = Path(args.mask).expanduser().resolve() if args.mask else None
        for path in [*image_paths, *([mask_path] if mask_path else [])]:
            if not path.is_file():
                raise ValueError(f"输入文件不存在：{path}")

        size = calculate_size(args.resolution, args.ratio)
        skill_dir = Path(__file__).resolve().parent.parent
        provider_file = skill_dir / "providers" / ("4k.txt" if args.resolution in {"2k", "4k"} else "1k.txt")
        providers = load_providers(provider_file)
        endpoint = "/images/edits" if image_paths else "/images/generations"
        errors = []

        for index, (base_url, api_key, model) in enumerate(providers, 1):
            try:
                if image_paths:
                    fields = [("prompt", args.prompt), ("model", model), ("n", "1"), ("size", size), ("quality", args.quality)]
                    files = [("image", path) for path in image_paths]
                    if mask_path:
                        files.append(("mask", mask_path))
                    body, content_type = multipart_body(fields, files)
                else:
                    body = json.dumps({
                        "model": model, "prompt": args.prompt, "n": 1,
                        "quality": args.quality, "size": size,
                    }, ensure_ascii=False).encode("utf-8")
                    content_type = "application/json"
                payload = request_json(base_url + endpoint, api_key, body, content_type, args.timeout)
                saved = save_images(payload, Path(args.output_dir).expanduser(), args.timeout)
                for path, (width, height) in saved:
                    print(path)
                    print(f"本地保存图片实际分辨率: {width}x{height}")
                print(f"请求 quality: {args.quality}")
                print(f"请求成功参数 size: {size}")
                print(f"API 地址: {base_url}")
                print(f"模型名称: {model}")
                return 0
            except Exception as exc:  # Continue through every configured upstream.
                safe_error = str(exc).replace(api_key, "[REDACTED]")
                errors.append(f"供应商 {index} ({base_url})：{safe_error}")
                print(errors[-1], file=sys.stderr)

        print("生成失败", file=sys.stderr)
        return 1
    except (ValueError, ProviderError) as exc:
        print(f"生成失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
