from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


DEFAULT_ANALYSIS_SAMPLE_RATE = 2000
DEFAULT_ANALYSIS_WINDOW_SECONDS = 40.0
DEFAULT_ANALYSIS_SCENES = 14
DEFAULT_ANALYSIS_MIN_START_SECONDS = 120.0
DEFAULT_ANALYSIS_END_MARGIN_SECONDS = 180.0
DEFAULT_SCENE_SEPARATION_SECONDS = 180.0
DEFAULT_COARSE_SEARCH_SECONDS = 45.0
DEFAULT_FINE_SEARCH_SECONDS = 1.5
DEFAULT_INTERNAL_COARSE_SEARCH_SECONDS = 20.0
DEFAULT_INTERNAL_FINE_SEARCH_SECONDS = 1.0
DEFAULT_MATCH_PICK_STEP_SECONDS = 0.5
DEFAULT_MATCH_ENERGY_WINDOW_SECONDS = 2.0
DEFAULT_AUDIO_CODEC = "auto"
DEFAULT_AC3_BITRATE = "640k"
DEFAULT_EAC3_BITRATE = "640k"
DEFAULT_AAC_BITRATE = "256k"
DEFAULT_OPUS_BITRATE = "384k"
DEFAULT_VORBIS_BITRATE = "320k"
DEFAULT_MP3_BITRATE = "320k"
PADDING_SECONDS = 30.0
CODEC_FAMILY_ALIASES = {
    "aac_mf": "aac",
    "ac3_fixed": "ac3",
    "ac3_mf": "ac3",
    "dca": "dts",
    "libmp3lame": "mp3",
    "libopus": "opus",
    "libshine": "mp3",
    "libtwolame": "mp2",
    "libvorbis": "vorbis",
    "mp3_mf": "mp3",
}
PREFERRED_ENCODERS_BY_CODEC = {
    "aac": ("aac", "aac_mf"),
    "ac3": ("ac3", "ac3_fixed", "ac3_mf"),
    "alac": ("alac",),
    "dts": ("dca",),
    "eac3": ("eac3",),
    "flac": ("flac",),
    "mlp": ("mlp",),
    "mp2": ("mp2", "libtwolame", "mp2fixed"),
    "mp3": ("libmp3lame", "mp3_mf", "libshine"),
    "opus": ("libopus", "opus"),
    "truehd": ("truehd",),
    "tta": ("tta",),
    "vorbis": ("libvorbis", "vorbis"),
    "wavpack": ("wavpack",),
}
BITRATE_CODEC_FAMILIES = {"aac", "ac3", "dts", "eac3", "mp2", "mp3", "opus", "vorbis"}


@dataclass
class AudioSettings:
    channels: int
    channel_layout: str
    sample_rate: int
    codec_name: str
    codec_profile: str | None
    bit_rate: int | None
    bits_per_raw_sample: int | None
    sample_format: str | None


@dataclass
class OutputCodecPlan:
    encoder_name: str
    codec_family: str
    is_experimental: bool
    message: str


@dataclass
class MatchPoint:
    target_center_seconds: float
    source_center_seconds: float
    offset_seconds: float
    score: float


@dataclass
class LinearMapping:
    intercept_seconds: float
    stretch_factor: float
    rmse_seconds: float
    max_abs_seconds: float
    matches: list[MatchPoint]

    def predict(self, target_seconds: float) -> float:
        return self.intercept_seconds + (self.stretch_factor * target_seconds)


@dataclass
class RenderPlan:
    stretch_factor: float
    trim_seconds: float
    delay_samples: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sync an external dub by aligning a common-language reference track from the "
            "source media to a reference track in the target movie, then applying that "
            "transform to the dub track."
        )
    )
    parser.add_argument("--video", required=True, help="Path to the target movie file")
    parser.add_argument("--audio", required=True, help="Path to the source media or audio file")
    parser.add_argument("--output", required=True, help="Path to the final muxed output file")
    parser.add_argument("--target-audio-stream", default="0:a:0")
    parser.add_argument("--source-audio-stream", default="0:a:0")
    parser.add_argument("--analysis-source-audio-stream", default=None)
    parser.add_argument("--analysis-sample-rate", type=int, default=DEFAULT_ANALYSIS_SAMPLE_RATE)
    parser.add_argument("--analysis-window-seconds", type=float, default=DEFAULT_ANALYSIS_WINDOW_SECONDS)
    parser.add_argument("--analysis-scenes", type=int, default=DEFAULT_ANALYSIS_SCENES)
    parser.add_argument("--analysis-min-start-seconds", type=float, default=DEFAULT_ANALYSIS_MIN_START_SECONDS)
    parser.add_argument("--analysis-end-margin-seconds", type=float, default=DEFAULT_ANALYSIS_END_MARGIN_SECONDS)
    parser.add_argument("--scene-separation-seconds", type=float, default=DEFAULT_SCENE_SEPARATION_SECONDS)
    parser.add_argument("--coarse-search-seconds", type=float, default=DEFAULT_COARSE_SEARCH_SECONDS)
    parser.add_argument("--fine-search-seconds", type=float, default=DEFAULT_FINE_SEARCH_SECONDS)
    parser.add_argument("--internal-coarse-search-seconds", type=float, default=DEFAULT_INTERNAL_COARSE_SEARCH_SECONDS)
    parser.add_argument("--internal-fine-search-seconds", type=float, default=DEFAULT_INTERNAL_FINE_SEARCH_SECONDS)
    parser.add_argument("--mode", choices=("add", "replace"), default="add")
    parser.add_argument(
        "--audio-codec",
        default=DEFAULT_AUDIO_CODEC,
        help=(
            "Output audio codec. Default: auto, which preserves the source dub codec "
            "when local ffmpeg can encode it and otherwise falls back to lossless PCM."
        ),
    )
    parser.add_argument("--audio-bitrate", default=None)
    parser.add_argument("--audio-language", default="und")
    parser.add_argument("--audio-title", default="Synced External Audio")
    parser.add_argument("--default-track", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prepared-audio-output")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def require_tool(name: str) -> str:
    resolved = shutil.which(name)
    if not resolved:
        raise SystemExit(f"Missing required tool: {name}")
    return resolved


def ensure_input_file(path_text: str, label: str) -> Path:
    path = Path(path_text).expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"{label} not found: {path}")
    return path


def ensure_output_path(path_text: str, video_path: Path) -> Path:
    path = Path(path_text).expanduser().resolve()
    if path == video_path:
        raise SystemExit("Output path must be different from the input video path.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def run_command(command: list[str], dry_run: bool = False) -> None:
    print(subprocess.list2cmdline(command))
    if dry_run:
        return
    subprocess.run(command, check=True)


def probe_media(ffprobe_path: str, media_path: Path) -> dict:
    command = [
        ffprobe_path,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(media_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(completed.stdout)


def probe_audio_encoders(ffmpeg_path: str) -> dict[str, bool]:
    completed = subprocess.run(
        [ffmpeg_path, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=True,
    )
    encoder_text = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
    encoders: dict[str, bool] = {}
    for raw_line in encoder_text.splitlines():
        line = raw_line.lstrip()
        if not line.startswith("A"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        flags = parts[0]
        name = parts[1]
        encoders[name] = "X" in flags
    return encoders


def get_duration_seconds(payload: dict) -> float:
    format_section = payload.get("format") or {}
    duration = format_section.get("duration")
    if duration is None:
        raise SystemExit("Could not determine media duration from ffprobe.")
    try:
        return float(duration)
    except (TypeError, ValueError) as exc:
        raise SystemExit("Could not parse media duration from ffprobe.") from exc


def count_audio_streams(payload: dict) -> int:
    streams = payload.get("streams") or []
    return sum(1 for stream in streams if stream.get("codec_type") == "audio")


def resolve_audio_stream(payload: dict, stream_spec: str) -> dict:
    streams = payload.get("streams") or []
    audio_streams = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if not audio_streams:
        raise SystemExit("No audio streams were found in the selected media.")

    normalized = (stream_spec or "").strip()
    if normalized in {"", "a", "0:a", "0:a:0"}:
        return audio_streams[0]

    if normalized.startswith("0:a:") or normalized.startswith("a:"):
        try:
            audio_index = int(normalized.split(":")[-1])
        except ValueError as exc:
            raise SystemExit(f"Unsupported audio stream spec: {stream_spec}") from exc
        if 0 <= audio_index < len(audio_streams):
            return audio_streams[audio_index]
        raise SystemExit(f"Audio stream spec did not match any audio stream: {stream_spec}")

    if normalized.startswith("0:"):
        normalized = normalized[2:]

    if normalized.isdigit():
        stream_index = int(normalized)
        for stream in audio_streams:
            if stream.get("index") == stream_index:
                return stream
        raise SystemExit(f"Audio stream spec did not match any audio stream: {stream_spec}")

    raise SystemExit(f"Unsupported audio stream spec: {stream_spec}")


def resolve_audio_settings(payload: dict, stream_spec: str) -> AudioSettings:
    stream = resolve_audio_stream(payload, stream_spec)

    channels_value = stream.get("channels") or 2
    try:
        channels = int(channels_value)
    except (TypeError, ValueError):
        channels = 2

    sample_rate_value = stream.get("sample_rate") or 48000
    try:
        sample_rate = int(sample_rate_value)
    except (TypeError, ValueError):
        sample_rate = 48000

    channel_layout = stream.get("channel_layout")
    if not channel_layout:
        if channels == 1:
            channel_layout = "mono"
        elif channels == 2:
            channel_layout = "stereo"
        else:
            channel_layout = f"{channels}c"

    codec_name = str(stream.get("codec_name") or "unknown").lower()
    codec_profile_value = stream.get("profile")
    codec_profile = str(codec_profile_value) if codec_profile_value else None

    bit_rate: int | None
    bit_rate_value = stream.get("bit_rate")
    if bit_rate_value is None:
        bit_rate = None
    else:
        try:
            bit_rate = int(bit_rate_value)
        except (TypeError, ValueError):
            bit_rate = None

    sample_format_value = stream.get("sample_fmt")
    sample_format = str(sample_format_value).lower() if sample_format_value else None

    bits_per_raw_sample: int | None
    bits_value = stream.get("bits_per_raw_sample")
    if bits_value is None:
        bits_value = stream.get("bits_per_sample")
    if bits_value is None:
        bits_per_raw_sample = infer_bits_per_raw_sample(sample_format)
    else:
        try:
            bits_per_raw_sample = int(bits_value)
        except (TypeError, ValueError):
            bits_per_raw_sample = infer_bits_per_raw_sample(sample_format)

    return AudioSettings(
        channels=channels,
        channel_layout=channel_layout,
        sample_rate=sample_rate,
        codec_name=codec_name,
        codec_profile=codec_profile,
        bit_rate=bit_rate,
        bits_per_raw_sample=bits_per_raw_sample,
        sample_format=sample_format,
    )


def infer_bits_per_raw_sample(sample_format: str | None) -> int | None:
    if not sample_format:
        return None
    lowered = sample_format.lower()
    if lowered in {"u8", "s8"}:
        return 8
    if lowered.startswith("s16") or lowered.startswith("u16"):
        return 16
    if lowered.startswith("s24") or lowered.startswith("u24"):
        return 24
    if lowered.startswith("s32") or lowered.startswith("u32") or lowered.startswith("flt"):
        return 32
    if lowered.startswith("s64") or lowered.startswith("u64") or lowered.startswith("dbl"):
        return 64
    return None


def normalize_codec_family(codec_name: str) -> str:
    normalized = (codec_name or "").strip().lower()
    return CODEC_FAMILY_ALIASES.get(normalized, normalized)


def describe_audio_codec(audio_settings: AudioSettings) -> str:
    description = audio_settings.codec_name
    if audio_settings.codec_profile:
        description += f" ({audio_settings.codec_profile})"
    return description


def select_encoder_name(codec_family: str, available_encoders: dict[str, bool]) -> str | None:
    preferred = PREFERRED_ENCODERS_BY_CODEC.get(codec_family, ())
    for encoder_name in preferred:
        if encoder_name in available_encoders:
            return encoder_name

    if codec_family.startswith("pcm_") and codec_family in available_encoders:
        return codec_family

    if codec_family in available_encoders:
        return codec_family

    return None


def select_pcm_fallback_codec(source_audio_settings: AudioSettings) -> str:
    sample_format = source_audio_settings.sample_format or ""
    if sample_format.startswith("dbl"):
        return "pcm_f64le"
    if sample_format.startswith("flt"):
        return "pcm_f32le"

    bit_depth = source_audio_settings.bits_per_raw_sample
    if bit_depth is None:
        return "pcm_s24le"
    if bit_depth <= 16:
        return "pcm_s16le"
    if bit_depth <= 24:
        return "pcm_s24le"
    return "pcm_s32le"


def default_bitrate_for_codec(codec_name: str) -> str | None:
    lowered = normalize_codec_family(codec_name)
    if lowered == "ac3":
        return DEFAULT_AC3_BITRATE
    if lowered == "eac3":
        return DEFAULT_EAC3_BITRATE
    if lowered == "aac":
        return DEFAULT_AAC_BITRATE
    if lowered == "opus":
        return DEFAULT_OPUS_BITRATE
    if lowered == "vorbis":
        return DEFAULT_VORBIS_BITRATE
    if lowered == "mp3":
        return DEFAULT_MP3_BITRATE
    return None


def resolve_output_codec(
    requested_codec: str,
    source_audio_settings: AudioSettings,
    available_encoders: dict[str, bool],
) -> OutputCodecPlan:
    normalized = (requested_codec or "").strip().lower()
    if normalized in {"", "auto", "source", "original"}:
        source_family = normalize_codec_family(source_audio_settings.codec_name)
        encoder_name = select_encoder_name(source_family, available_encoders)
        if encoder_name:
            is_experimental = available_encoders.get(encoder_name, False)
            message = (
                "Auto output codec: preserving source dub codec "
                f"'{describe_audio_codec(source_audio_settings)}' via encoder '{encoder_name}'."
            )
            if is_experimental:
                message += " Encoder is experimental; the script will add '-strict -2'."
            return OutputCodecPlan(
                encoder_name=encoder_name,
                codec_family=source_family,
                is_experimental=is_experimental,
                message=message,
            )

        pcm_fallback = select_pcm_fallback_codec(source_audio_settings)
        encoder_name = select_encoder_name(pcm_fallback, available_encoders) or pcm_fallback
        is_experimental = available_encoders.get(encoder_name, False)
        message = (
            "Auto output codec fallback: source dub codec "
            f"'{describe_audio_codec(source_audio_settings)}' is not available as a local ffmpeg "
            f"encoder, using lossless PCM '{pcm_fallback}' instead."
        )
        return OutputCodecPlan(
            encoder_name=encoder_name,
            codec_family=normalize_codec_family(pcm_fallback),
            is_experimental=is_experimental,
            message=message,
        )

    requested_family = normalize_codec_family(normalized)
    encoder_name = select_encoder_name(requested_family, available_encoders) or normalized
    is_experimental = available_encoders.get(encoder_name, False)
    message = f"Requested output codec: '{normalized}'."
    if is_experimental:
        message += " Encoder is experimental; the script will add '-strict -2'."
    return OutputCodecPlan(
        encoder_name=encoder_name,
        codec_family=requested_family,
        is_experimental=is_experimental,
        message=message,
    )


def resolve_output_bitrate(
    requested_bitrate: str | None,
    output_plan: OutputCodecPlan,
    source_audio_settings: AudioSettings,
) -> tuple[str | None, str]:
    if requested_bitrate:
        return requested_bitrate, f"Requested output bitrate: {requested_bitrate}."

    source_family = normalize_codec_family(source_audio_settings.codec_name)
    if (
        output_plan.codec_family in BITRATE_CODEC_FAMILIES
        and output_plan.codec_family == source_family
        and source_audio_settings.bit_rate is not None
    ):
        return (
            str(source_audio_settings.bit_rate),
            "Auto output bitrate: preserving source dub bitrate "
            f"{source_audio_settings.bit_rate}.",
        )

    fallback_bitrate = default_bitrate_for_codec(output_plan.codec_family)
    if fallback_bitrate:
        return fallback_bitrate, f"Default bitrate for '{output_plan.codec_family}': {fallback_bitrate}."

    return None, f"Bitrate left to encoder default for '{output_plan.encoder_name}'."


def build_atempo_chain(stretch_factor: float) -> list[str]:
    if stretch_factor <= 0:
        raise SystemExit("Stretch factor must be greater than 0.")

    if abs(stretch_factor - 1.0) < 1e-9:
        return []

    stages: list[str] = []
    remaining = stretch_factor

    while remaining > 2.0:
        stages.append("atempo=2.0")
        remaining /= 2.0

    while remaining < 0.5:
        stages.append("atempo=0.5")
        remaining /= 0.5

    stages.append(f"atempo={remaining:.12f}".rstrip("0").rstrip("."))
    return stages


def extract_mono_samples(
    ffmpeg_path: str,
    media_path: Path,
    stream_spec: str,
    sample_rate: int,
) -> np.ndarray:
    command = [
        ffmpeg_path,
        "-v",
        "error",
        "-i",
        str(media_path),
        "-map",
        stream_spec,
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "-",
    ]
    completed = subprocess.run(command, capture_output=True, check=True)
    samples = np.frombuffer(completed.stdout, dtype=np.float32)
    if samples.size == 0:
        raise SystemExit(f"Failed to decode analysis audio from: {media_path}")
    return samples


def pick_scene_centers(
    samples: np.ndarray,
    sample_rate: int,
    min_start_seconds: float,
    end_margin_seconds: float,
    scene_count: int,
    separation_seconds: float,
) -> list[float]:
    duration_seconds = len(samples) / sample_rate
    max_time = duration_seconds - end_margin_seconds
    if max_time <= min_start_seconds:
        raise SystemExit("Analysis window was too small to pick reference scenes.")

    hop = int(round(sample_rate * DEFAULT_MATCH_PICK_STEP_SECONDS))
    energy_window = int(round(sample_rate * DEFAULT_MATCH_ENERGY_WINDOW_SECONDS))
    candidates: list[tuple[float, float]] = []

    for start in range(0, len(samples) - energy_window, hop):
        center_seconds = (start + (energy_window / 2)) / sample_rate
        if center_seconds < min_start_seconds or center_seconds > max_time:
            continue
        segment = samples[start : start + energy_window]
        energy = float(np.sqrt(np.mean(segment * segment)))
        candidates.append((energy, center_seconds))

    candidates.sort(reverse=True)
    selected: list[float] = []
    for _, center_seconds in candidates:
        if all(abs(center_seconds - previous) >= separation_seconds for previous in selected):
            selected.append(center_seconds)
        if len(selected) >= scene_count:
            break

    if len(selected) < 3:
        raise SystemExit("Could not find enough strong scenes for automatic alignment.")

    selected.sort()
    return selected


def build_feature_vector(samples: np.ndarray) -> np.ndarray:
    derivative = np.abs(np.diff(samples, prepend=samples[:1]))
    mean = derivative.mean()
    stddev = derivative.std()
    return (derivative - mean) / max(stddev, 1e-9)


def match_center(
    target_samples: np.ndarray,
    source_samples: np.ndarray,
    sample_rate: int,
    target_center_seconds: float,
    guess_source_center_seconds: float,
    window_seconds: float,
    search_radius_seconds: float,
) -> MatchPoint | None:
    half_window_samples = int(round(window_seconds * sample_rate / 2))
    search_radius_samples = int(round(search_radius_seconds * sample_rate))

    target_center_samples = int(round(target_center_seconds * sample_rate))
    target_start = target_center_samples - half_window_samples
    target_end = target_center_samples + half_window_samples
    if target_start < 0 or target_end > len(target_samples):
        return None

    target_segment = target_samples[target_start:target_end]
    target_feature = build_feature_vector(target_segment)

    guess_source_center_samples = int(round(guess_source_center_seconds * sample_rate))
    source_start = guess_source_center_samples - half_window_samples - search_radius_samples
    source_end = guess_source_center_samples + half_window_samples + search_radius_samples
    if source_start < 0 or source_end > len(source_samples):
        return None

    source_segment = source_samples[source_start:source_end]
    source_feature = build_feature_vector(source_segment)
    if len(source_feature) < len(target_feature):
        return None

    correlation = np.correlate(source_feature, target_feature, mode="valid")
    best_index = int(np.argmax(correlation))
    best_score = float(correlation[best_index] / max(len(target_feature), 1))
    source_center_samples = source_start + best_index + half_window_samples
    source_center_seconds = source_center_samples / sample_rate

    return MatchPoint(
        target_center_seconds=target_center_seconds,
        source_center_seconds=source_center_seconds,
        offset_seconds=source_center_seconds - target_center_seconds,
        score=best_score,
    )


def fit_line(matches: list[MatchPoint]) -> tuple[float, float, np.ndarray]:
    if len(matches) < 2:
        raise SystemExit("Not enough matches were found to fit a timeline mapping.")

    target = np.array([match.target_center_seconds for match in matches], dtype=float)
    source = np.array([match.source_center_seconds for match in matches], dtype=float)
    matrix = np.vstack([np.ones_like(target), target]).T
    coefficients, *_ = np.linalg.lstsq(matrix, source, rcond=None)
    intercept_seconds = float(coefficients[0])
    stretch_factor = float(coefficients[1])
    residuals = source - (intercept_seconds + (stretch_factor * target))
    return intercept_seconds, stretch_factor, residuals


def robust_fit(matches: list[MatchPoint], minimum_threshold_seconds: float) -> LinearMapping:
    filtered = list(matches)
    if len(filtered) < 2:
        raise SystemExit("Not enough matches were found to fit a timeline mapping.")

    for _ in range(3):
        intercept_seconds, stretch_factor, residuals = fit_line(filtered)
        if len(filtered) <= 3:
            break
        median = float(np.median(residuals))
        mad = float(np.median(np.abs(residuals - median)))
        threshold = max(minimum_threshold_seconds, mad * 4.0)
        next_filtered = [
            match
            for match, residual in zip(filtered, residuals)
            if abs(float(residual) - median) <= threshold
        ]
        if len(next_filtered) < 3 or len(next_filtered) == len(filtered):
            break
        filtered = next_filtered

    intercept_seconds, stretch_factor, residuals = fit_line(filtered)
    return LinearMapping(
        intercept_seconds=intercept_seconds,
        stretch_factor=stretch_factor,
        rmse_seconds=float(np.sqrt(np.mean(residuals * residuals))),
        max_abs_seconds=float(np.max(np.abs(residuals))),
        matches=filtered,
    )


def estimate_mapping(
    target_samples: np.ndarray,
    source_samples: np.ndarray,
    sample_rate: int,
    target_duration_seconds: float,
    source_duration_seconds: float,
    centers: list[float],
    window_seconds: float,
    coarse_search_seconds: float,
    fine_search_seconds: float,
) -> LinearMapping:
    duration_ratio = source_duration_seconds / target_duration_seconds
    coarse_centers = centers[::2] if len(centers) > 6 else centers
    coarse_matches = [
        match
        for center_seconds in coarse_centers
        if (
            match := match_center(
                target_samples=target_samples,
                source_samples=source_samples,
                sample_rate=sample_rate,
                target_center_seconds=center_seconds,
                guess_source_center_seconds=duration_ratio * center_seconds,
                window_seconds=window_seconds,
                search_radius_seconds=coarse_search_seconds,
            )
        )
        is not None
    ]
    if len(coarse_matches) < 2:
        raise SystemExit("The coarse analysis pass did not find enough usable matches.")

    coarse_mapping = robust_fit(coarse_matches, minimum_threshold_seconds=2.0)
    fine_matches = [
        match
        for center_seconds in centers
        if (
            match := match_center(
                target_samples=target_samples,
                source_samples=source_samples,
                sample_rate=sample_rate,
                target_center_seconds=center_seconds,
                guess_source_center_seconds=coarse_mapping.predict(center_seconds),
                window_seconds=window_seconds,
                search_radius_seconds=fine_search_seconds,
            )
        )
        is not None
    ]
    if len(fine_matches) < 3:
        raise SystemExit("The fine analysis pass did not find enough usable matches.")

    return robust_fit(fine_matches, minimum_threshold_seconds=0.35)


def compose_mappings(
    outer_mapping: LinearMapping,
    inner_mapping: LinearMapping | None,
) -> LinearMapping:
    if inner_mapping is None:
        return outer_mapping

    intercept_seconds = (
        inner_mapping.intercept_seconds
        + (inner_mapping.stretch_factor * outer_mapping.intercept_seconds)
    )
    stretch_factor = inner_mapping.stretch_factor * outer_mapping.stretch_factor
    return LinearMapping(
        intercept_seconds=intercept_seconds,
        stretch_factor=stretch_factor,
        rmse_seconds=max(outer_mapping.rmse_seconds, inner_mapping.rmse_seconds),
        max_abs_seconds=max(outer_mapping.max_abs_seconds, inner_mapping.max_abs_seconds),
        matches=[],
    )


def build_render_plan(mapping: LinearMapping, sample_rate: int) -> RenderPlan:
    shift_seconds = -mapping.intercept_seconds / mapping.stretch_factor
    if shift_seconds >= 0:
        return RenderPlan(
            stretch_factor=mapping.stretch_factor,
            trim_seconds=0.0,
            delay_samples=int(round(shift_seconds * sample_rate)),
        )

    return RenderPlan(
        stretch_factor=mapping.stretch_factor,
        trim_seconds=abs(shift_seconds),
        delay_samples=0,
    )


def resolve_prepared_audio_path(temp_dir: Path, codec_name: str) -> Path:
    lowered = codec_name.lower()
    if lowered == "flac":
        return temp_dir / "prepared_audio.flac"
    if lowered == "ac3":
        return temp_dir / "prepared_audio.ac3"
    if lowered == "eac3":
        return temp_dir / "prepared_audio.eac3"
    return temp_dir / "prepared_audio.mka"


def build_prepared_audio_command(
    ffmpeg_path: str,
    source_media_path: Path,
    source_stream_spec: str,
    output_audio_path: Path,
    output_duration_seconds: float,
    audio_settings: AudioSettings,
    render_plan: RenderPlan,
    codec_name: str,
    strict_experimental: bool,
    bitrate: str | None,
    overwrite: bool,
) -> list[str]:
    filter_chain = build_atempo_chain(render_plan.stretch_factor)
    if render_plan.trim_seconds > 0:
        filter_chain.append(f"atrim=start={render_plan.trim_seconds:.6f}")
        filter_chain.append("asetpts=PTS-STARTPTS")
    elif render_plan.delay_samples > 0:
        filter_chain.append(f"adelay={render_plan.delay_samples}S:all=true")
    filter_chain.append(f"apad=pad_dur={PADDING_SECONDS:.6f}")

    command = [
        ffmpeg_path,
        "-y" if overwrite else "-n",
        "-i",
        str(source_media_path),
        "-map",
        source_stream_spec,
        "-vn",
        "-sn",
        "-dn",
        "-af",
        ",".join(filter_chain),
        "-t",
        f"{output_duration_seconds:.6f}",
        "-ac",
        str(audio_settings.channels),
        "-ar",
        str(audio_settings.sample_rate),
        "-channel_layout",
        audio_settings.channel_layout,
    ]
    if strict_experimental:
        command += ["-strict", "-2"]
    command += [
        "-c:a",
        codec_name,
    ]
    if bitrate:
        command += ["-b:a", bitrate]
    command.append(str(output_audio_path))
    return command


def build_mux_command(
    ffmpeg_path: str,
    video_path: Path,
    prepared_audio_path: Path,
    output_path: Path,
    mode: str,
    audio_language: str,
    audio_title: str,
    default_track: bool,
    existing_audio_count: int,
    overwrite: bool,
) -> list[str]:
    command = [ffmpeg_path, "-y" if overwrite else "-n", "-i", str(video_path), "-i", str(prepared_audio_path)]
    command += ["-map_metadata", "0", "-map_chapters", "0"]

    if mode == "add":
        command += ["-map", "0:v?", "-map", "1:a:0", "-map", "0:a?", "-map", "0:s?", "-map", "0:d?", "-map", "0:t?", "-c", "copy"]
        if default_track:
            for audio_index in range(existing_audio_count):
                command += [f"-disposition:a:{audio_index + 1}", "0"]
            command += ["-disposition:a:0", "default"]
    else:
        command += ["-map", "0:v?", "-map", "0:s?", "-map", "0:d?", "-map", "0:t?", "-map", "1:a:0", "-c", "copy"]
        if default_track:
            command += ["-disposition:a:0", "default"]

    command += ["-metadata:s:a:0", f"language={audio_language}"]
    command += ["-metadata:s:a:0", f"title={audio_title}"]
    command.append(str(output_path))
    return command


def print_media_summary(
    video_duration_seconds: float,
    source_duration_seconds: float,
    target_stream_spec: str,
    source_ref_stream_spec: str,
    source_dub_stream_spec: str,
    source_dub_codec: str,
) -> None:
    print(f"Target duration: {video_duration_seconds:.3f}s")
    print(f"Source duration: {source_duration_seconds:.3f}s")
    print(f"Target reference stream: {target_stream_spec}")
    print(f"Source reference stream: {source_ref_stream_spec}")
    print(f"Source dub stream: {source_dub_stream_spec}")
    print(f"Source dub codec: {source_dub_codec}")


def print_mapping_summary(title: str, mapping: LinearMapping) -> None:
    print(title)
    print(
        "  "
        f"source = {mapping.intercept_seconds:.6f} + {mapping.stretch_factor:.12f} * target"
    )
    print(
        "  "
        f"rmse={mapping.rmse_seconds:.4f}s max_abs={mapping.max_abs_seconds:.4f}s "
        f"matches={len(mapping.matches)}"
    )
    for match in mapping.matches:
        print(
            "    "
            f"target={match.target_center_seconds:8.3f}s "
            f"source={match.source_center_seconds:8.3f}s "
            f"offset={match.offset_seconds:+7.3f}s "
            f"score={match.score:.3f}"
        )


def maybe_copy_prepared_audio(source_path: Path, destination_text: str | None) -> None:
    if not destination_text:
        return
    destination_path = Path(destination_text).expanduser().resolve()
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, destination_path)
    print(f"Copied prepared audio: {destination_path}")


def main() -> None:
    args = parse_args()

    ffmpeg_path = require_tool("ffmpeg")
    ffprobe_path = require_tool("ffprobe")
    available_encoders = probe_audio_encoders(ffmpeg_path)

    video_path = ensure_input_file(args.video, "Video file")
    audio_path = ensure_input_file(args.audio, "Audio file")
    output_path = ensure_output_path(args.output, video_path)

    video_probe = probe_media(ffprobe_path, video_path)
    audio_probe = probe_media(ffprobe_path, audio_path)

    video_duration_seconds = get_duration_seconds(video_probe)
    source_duration_seconds = get_duration_seconds(audio_probe)
    existing_audio_count = count_audio_streams(video_probe)

    source_reference_stream_spec = args.analysis_source_audio_stream or args.source_audio_stream
    source_dub_stream_spec = args.source_audio_stream
    dub_audio_settings = resolve_audio_settings(audio_probe, source_dub_stream_spec)

    print_media_summary(
        video_duration_seconds=video_duration_seconds,
        source_duration_seconds=source_duration_seconds,
        target_stream_spec=args.target_audio_stream,
        source_ref_stream_spec=source_reference_stream_spec,
        source_dub_stream_spec=source_dub_stream_spec,
        source_dub_codec=describe_audio_codec(dub_audio_settings),
    )

    target_reference_samples = extract_mono_samples(
        ffmpeg_path=ffmpeg_path,
        media_path=video_path,
        stream_spec=args.target_audio_stream,
        sample_rate=args.analysis_sample_rate,
    )
    source_reference_samples = extract_mono_samples(
        ffmpeg_path=ffmpeg_path,
        media_path=audio_path,
        stream_spec=source_reference_stream_spec,
        sample_rate=args.analysis_sample_rate,
    )

    scene_centers = pick_scene_centers(
        samples=target_reference_samples,
        sample_rate=args.analysis_sample_rate,
        min_start_seconds=args.analysis_min_start_seconds,
        end_margin_seconds=args.analysis_end_margin_seconds,
        scene_count=args.analysis_scenes,
        separation_seconds=args.scene_separation_seconds,
    )

    target_to_source_reference = estimate_mapping(
        target_samples=target_reference_samples,
        source_samples=source_reference_samples,
        sample_rate=args.analysis_sample_rate,
        target_duration_seconds=video_duration_seconds,
        source_duration_seconds=source_duration_seconds,
        centers=scene_centers,
        window_seconds=args.analysis_window_seconds,
        coarse_search_seconds=args.coarse_search_seconds,
        fine_search_seconds=args.fine_search_seconds,
    )
    print_mapping_summary("Target reference -> source reference", target_to_source_reference)

    source_internal_mapping: LinearMapping | None = None
    if source_reference_stream_spec != source_dub_stream_spec:
        source_dub_samples = extract_mono_samples(
            ffmpeg_path=ffmpeg_path,
            media_path=audio_path,
            stream_spec=source_dub_stream_spec,
            sample_rate=args.analysis_sample_rate,
        )
        internal_scene_centers = pick_scene_centers(
            samples=source_reference_samples,
            sample_rate=args.analysis_sample_rate,
            min_start_seconds=args.analysis_min_start_seconds,
            end_margin_seconds=args.analysis_end_margin_seconds,
            scene_count=args.analysis_scenes,
            separation_seconds=args.scene_separation_seconds,
        )
        source_internal_mapping = estimate_mapping(
            target_samples=source_reference_samples,
            source_samples=source_dub_samples,
            sample_rate=args.analysis_sample_rate,
            target_duration_seconds=source_duration_seconds,
            source_duration_seconds=source_duration_seconds,
            centers=internal_scene_centers,
            window_seconds=args.analysis_window_seconds,
            coarse_search_seconds=args.internal_coarse_search_seconds,
            fine_search_seconds=args.internal_fine_search_seconds,
        )
        print_mapping_summary("Source reference -> source dub", source_internal_mapping)

    final_mapping = compose_mappings(target_to_source_reference, source_internal_mapping)
    shift_seconds = -final_mapping.intercept_seconds / final_mapping.stretch_factor
    print("Composed target -> source dub mapping")
    print(
        "  "
        f"source = {final_mapping.intercept_seconds:.6f} + "
        f"{final_mapping.stretch_factor:.12f} * target"
    )
    if shift_seconds >= 0:
        print(f"  delay after stretch: {shift_seconds:.6f}s")
    else:
        print(f"  trim after stretch: {abs(shift_seconds):.6f}s")

    render_plan = build_render_plan(final_mapping, dub_audio_settings.sample_rate)
    output_plan = resolve_output_codec(args.audio_codec, dub_audio_settings, available_encoders)
    audio_bitrate, bitrate_message = resolve_output_bitrate(args.audio_bitrate, output_plan, dub_audio_settings)
    print(output_plan.message)
    print(bitrate_message)

    if args.dry_run:
        temp_dir = output_path.parent / "movie-audio-sync-dry-run"
        prepared_audio_path = resolve_prepared_audio_path(temp_dir, output_plan.codec_family)
        render_command = build_prepared_audio_command(
            ffmpeg_path=ffmpeg_path,
            source_media_path=audio_path,
            source_stream_spec=source_dub_stream_spec,
            output_audio_path=prepared_audio_path,
            output_duration_seconds=video_duration_seconds,
            audio_settings=dub_audio_settings,
            render_plan=render_plan,
            codec_name=output_plan.encoder_name,
            strict_experimental=output_plan.is_experimental,
            bitrate=audio_bitrate,
            overwrite=args.overwrite,
        )
        mux_command = build_mux_command(
            ffmpeg_path=ffmpeg_path,
            video_path=video_path,
            prepared_audio_path=prepared_audio_path,
            output_path=output_path,
            mode=args.mode,
            audio_language=args.audio_language,
            audio_title=args.audio_title,
            default_track=args.default_track,
            existing_audio_count=existing_audio_count,
            overwrite=args.overwrite,
        )
        print("Prepared-audio command:")
        print(subprocess.list2cmdline(render_command))
        print("Mux command:")
        print(subprocess.list2cmdline(mux_command))
        return

    with tempfile.TemporaryDirectory(prefix="movie-audio-sync-", dir=str(output_path.parent)) as temp_dir_text:
        temp_dir = Path(temp_dir_text)
        prepared_audio_path = resolve_prepared_audio_path(temp_dir, output_plan.codec_family)
        render_command = build_prepared_audio_command(
            ffmpeg_path=ffmpeg_path,
            source_media_path=audio_path,
            source_stream_spec=source_dub_stream_spec,
            output_audio_path=prepared_audio_path,
            output_duration_seconds=video_duration_seconds,
            audio_settings=dub_audio_settings,
            render_plan=render_plan,
            codec_name=output_plan.encoder_name,
            strict_experimental=output_plan.is_experimental,
            bitrate=audio_bitrate,
            overwrite=args.overwrite,
        )

        print("Prepared-audio command:")
        run_command(render_command, dry_run=False)
        maybe_copy_prepared_audio(prepared_audio_path, args.prepared_audio_output)

        mux_command = build_mux_command(
            ffmpeg_path=ffmpeg_path,
            video_path=video_path,
            prepared_audio_path=prepared_audio_path,
            output_path=output_path,
            mode=args.mode,
            audio_language=args.audio_language,
            audio_title=args.audio_title,
            default_track=args.default_track,
            existing_audio_count=existing_audio_count,
            overwrite=args.overwrite,
        )
        print("Mux command:")
        run_command(mux_command, dry_run=False)

    print(f"Created synced file: {output_path}")


if __name__ == "__main__":
    main()
