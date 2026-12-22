"""설정 로딩. 파이프라인 동작은 config.yaml, 화면 스타일은 styles/*.yaml 에서 바꾼다."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    # 오타 난 설정 키를 조용히 무시하지 않도록 한다.
    model_config = ConfigDict(extra="forbid")


class PathsCfg(_Model):
    input_dir: str = "input"
    workspace_dir: str = "workspace"
    output_dir: str = "output"
    models_dir: str = "models"
    assets_dir: str = "assets"  # 자료 영상·이미지(레이아웃 D)


class IngestCfg(_Model):
    extensions: list[str] = [".mp4", ".mov", ".mkv", ".m4v", ".webm", ".avi"]
    stable_seconds: float = 5.0  # 이 시간 동안 크기가 안 변해야 복사 완료로 본다
    proxy_height: int = 540  # 검수용 저해상도 프록시


class TranscribeCfg(_Model):
    model: str = "large-v3"
    device: str = "auto"
    compute_type: str = "auto"
    language: str = "ko"
    beam_size: int = 5
    vad_filter: bool = True
    # 추임새를 지우지 않고 받아쓰도록 유도한다. 고유명사를 추가하면 인식률이 오른다.
    initial_prompt: str = "음, 어, 그러니까 오늘은 편하게 이야기해 보겠습니다."
    # 재인식: Whisper 가 말하다 만 문장을 뒤 문장에 합치거나 단어 시각을 밀어 쓴 구간을
    # 말소리 덩어리 단위로 따로 다시 인식한다(재촬영 앞부분을 드러내기 위함).
    repair: bool = True
    repair_min_rate: float = 0.8  # 초당 단어 수가 이보다 낮은 덩어리는 누락을 의심
    repair_max_island: float = 30.0  # 이보다 긴 덩어리는 건드리지 않는다(배경음악 등)


class SilenceCfg(_Model):
    enabled: bool = True
    noise_db: float = -35.0  # 무음 판정 상한
    adaptive: bool = True  # 말소리가 -23 LUFS 보다 작게 녹음됐으면 그만큼 임계값을 낮춘다
    protect_words: bool = True  # 음성 인식된 단어와 겹치는 구간은 무음으로 보지 않는다
    min_silence: float = 0.7  # 이보다 긴 무음만 후보로 올린다
    keep_padding: float = 0.18  # 무음 양끝에 남기는 호흡


class FillerCfg(_Model):
    enabled: bool = True
    # strict: 기본 삭제 / soft: 후보로만 제시(기본 유지) — 의미가 있을 수 있는 말
    strict: list[str] = ["어", "어어", "음", "음음", "으음", "에", "저기", "아"]
    soft: list[str] = ["그", "뭐", "이제", "약간", "막", "그니까", "뭐랄까"]
    max_duration: float = 1.5


class RepeatCfg(_Model):
    enabled: bool = True
    max_ngram: int = 4
    similarity: float = 0.8  # 문장 재시작(말실수) 판정 임계값
    lookahead: int = 2
    # 강조를 위해 일부러 반복하는 말. 반복돼도 기본 유지로 둔다.
    emphasis: list[str] = ["정말", "진짜", "너무", "아주", "매우", "많이", "훨씬", "계속", "꼭", "절대", "very", "really", "so", "blah"]


class DetectCfg(_Model):
    silence: SilenceCfg = SilenceCfg()
    filler: FillerCfg = FillerCfg()
    repeat: RepeatCfg = RepeatCfg()


class EditCfg(_Model):
    min_keep: float = 0.3  # 이보다 짧게 남는 조각은 함께 잘라낸다
    audio_fade_ms: int = 12  # 컷 지점 클릭 노이즈 방지용 마이크로 페이드
    crf: int = 16
    preset: str = "medium"


class AudioCfg(_Model):
    normalize: bool = True
    denoise: Literal["off", "light", "strong"] = "off"  # 방 소음(에어컨·PC 팬) 줄이기
    target_lufs: float = -14.0
    true_peak: float = -1.5
    lra: float = 11.0
    bitrate: str = "192k"


class ShortsCfg(_Model):
    count_min: int = 3
    count_max: int = 5
    min_duration: float = 20.0
    max_duration: float = 58.0
    target_duration: float = 40.0


class ReframeCfg(_Model):
    sample_fps: float = 5.0
    min_confidence: float = 0.5
    smoothing_sec: float = 1.2
    deadzone: float = 0.06  # 크롭 폭 대비. 얼굴이 이 범위 안에서 움직이면 화면 고정
    max_speed: float = 0.25  # 초당 최대 이동량(크롭 폭 대비)
    face_y_anchor: float = 0.42  # 세로 크롭이 필요할 때 얼굴을 둘 높이


class LLMCfg(_Model):
    provider: Literal["none", "anthropic"] = "none"
    model: str = "claude-opus-5-5"
    effort: Literal["low", "medium", "high"] = "medium"


class MetadataCfg(_Model):
    title_count: int = 5
    hashtag_count: int = 12
    channel_name: str = ""
    channel_tone: str = "지적이고 차분한 인사이트 채널. 과장·낚시성 표현 금지."
    fixed_hashtags: list[str] = []
    description_footer: str = ""


class PlatformCfg(_Model):
    kind: Literal["longform", "short"]
    width: int
    height: int
    fps: float = 0  # 0이면 원본 fps
    crf: int = 18
    preset: str = "medium"
    max_duration: float = 0  # 0이면 제한 없음
    # 플랫폼 UI에 가려지는 영역(세로 비율). 자막이 이 안으로 들어가지 않는다.
    safe_bottom: float = 0.0
    enabled: bool = True


def _default_platforms() -> dict[str, PlatformCfg]:
    return {
        "youtube": PlatformCfg(kind="longform", width=1920, height=1080),
        "youtube_shorts": PlatformCfg(
            kind="short", width=1080, height=1920, max_duration=60, safe_bottom=0.18
        ),
        "instagram_reels": PlatformCfg(
            kind="short", width=1080, height=1920, max_duration=90, safe_bottom=0.24
        ),
    }


class MatteCfg(_Model):
    model: Literal["rvm", "birefnet", "mediapipe"] = "rvm"
    rvm_variant: Literal["mobilenetv3", "resnet50"] = "mobilenetv3"
    device: Literal["auto", "cuda", "dml", "cpu"] = "auto"
    downsample_ratio: float = 0.0  # 0 = 해상도에 맞춰 자동
    # 알파 정리: floor 이하는 완전 투명, ceil 이상은 완전 불투명으로 편다(배경이 옅게 비치는 것을 막는다)
    floor: float = 0.12
    ceil: float = 0.88


class LayoutCfg(_Model):
    enabled: bool = False  # true: 배경을 지우고 인물을 브랜드 배경·장표와 합성한다
    slide_seconds: float = 12.0  # 끝 시각을 적지 않은 장표가 머무는 시간


class RenderCfg(_Model):
    renderer: Literal["ffmpeg", "remotion"] = "ffmpeg"
    remotion_dir: str = "remotion"
    browser_executable: str = ""
    concurrency: int = 0
    preview_height: int = 480
    platforms: dict[str, PlatformCfg] = Field(default_factory=_default_platforms)


# ---------------------------------------------------------------- 스타일


class CaptionStyle(_Model):
    enabled: bool = True
    font_size: float = 0.044  # 영상 높이 대비
    max_chars: int = 22  # 한 줄 최대 글자 수
    max_lines: int = 2
    bottom_margin: float = 0.085  # 영상 높이 대비 (safe_bottom 위에 더해진다)
    min_duration: float = 0.9
    max_duration: float = 5.0
    linger: float = 0.25  # 말이 끝난 뒤 자막이 머무는 시간


class KeywordStyle(_Model):
    enabled: bool = True
    max_per_line: int = 1  # 줄마다 과하게 칠하지 않는다
    top_k: int = 12
    repeat_gap: float = 20.0  # 같은 키워드는 이 시간 안에 다시 강조하지 않는다
    highlight_numbers: bool = True
    always: list[str] = []
    never: list[str] = []


class TitleBarStyle(_Model):
    enabled: bool = True  # 숏폼 상단에 주제 한 줄
    font_size: float = 0.030
    top_margin: float = 0.11
    max_chars: int = 16


class BrandStyle(_Model):
    """브랜드 색. 배경·장표·썸네일이 모두 이 값을 쓴다."""

    background: str = "#17191D"  # 차콜
    background_edge: str = "#0D0F12"  # 가장자리로 갈수록 어두워진다
    text: str = "#F2EFE8"
    muted: str = "#A39E93"
    accent: str = "#C6A769"  # 뮤트 골드


class LayoutStyle(_Model):
    """인물·장표 배치. 길이는 화면 폭(x)·높이(y, 글자 크기) 대비 비율."""

    transition: float = 0.6  # 레이아웃 전환 시간(초)
    person_x: float = 0.5  # A: 인물 중심의 가로 위치
    person_x_slide: float = 0.79  # B: 장표가 있을 때
    person_height: float = 0.0  # 원본 프레임을 화면 높이의 몇 배로 놓을지. 0 = 머리 위치에 맞춰 자동
    person_top: float = 0.12  # 자동일 때 머리 꼭대기가 놓일 높이
    slide_x: float = 0.07
    slide_y: float = 0.17
    slide_width: float = 0.50
    title_size: float = 0.062
    body_size: float = 0.036
    note_size: float = 0.022
    statement_size: float = 0.082  # C: 풀스크린 문장
    statement_width: float = 0.74
    short_statement_size: float = 0.043
    short_statement_width: float = 0.84
    # 숏폼(9:16): 장표는 위, 인물은 아래
    short_person_height: float = 0.0  # 0 = 자동
    short_person_top: float = 0.40
    short_slide_x: float = 0.08
    short_slide_y: float = 0.17
    short_slide_width: float = 0.84
    short_title_size: float = 0.031
    short_body_size: float = 0.021
    short_note_size: float = 0.014


class StyleCfg(_Model):
    name: str = "calm_insight"
    font_family: str = "Pretendard"
    font_fallbacks: list[str] = ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo", "Malgun Gothic"]
    font_weight: int = 600
    text_color: str = "#F5F3EE"
    highlight_color: str = "#E3C68A"
    highlight_weight: int = 700
    outline_color: str = "#101418"
    outline_width: float = 0.0022  # 영상 높이 대비
    box_color: str = "#101418"
    box_opacity: float = 0.55  # 0이면 박스 없이 외곽선만
    fade_ms: int = 140
    letter_spacing: float = -0.01  # em
    line_height: float = 1.32
    caption: CaptionStyle = CaptionStyle()
    caption_short: CaptionStyle = CaptionStyle(
        font_size=0.034, max_chars=13, max_lines=2, bottom_margin=0.06
    )
    keywords: KeywordStyle = KeywordStyle()
    title_bar: TitleBarStyle = TitleBarStyle()
    brand: BrandStyle = BrandStyle()
    layout: LayoutStyle = LayoutStyle()
    font_file: str = ""  # 장표용 폰트 파일 경로(비우면 font_family 로 찾는다)
    font_file_bold: str = ""


class Config(_Model):
    style: str = "calm_insight"
    paths: PathsCfg = PathsCfg()
    ingest: IngestCfg = IngestCfg()
    transcribe: TranscribeCfg = TranscribeCfg()
    detect: DetectCfg = DetectCfg()
    edit: EditCfg = EditCfg()
    audio: AudioCfg = AudioCfg()
    matte: MatteCfg = MatteCfg()
    layout: LayoutCfg = LayoutCfg()
    shorts: ShortsCfg = ShortsCfg()
    reframe: ReframeCfg = ReframeCfg()
    llm: LLMCfg = LLMCfg()
    metadata: MetadataCfg = MetadataCfg()
    render: RenderCfg = RenderCfg()

    # 로딩 시 채워지는 값 (YAML에 쓰지 않는다)
    root: Path = Field(default=Path("."), exclude=True)
    style_cfg: StyleCfg = Field(default_factory=StyleCfg, exclude=True)

    def path(self, name: str) -> Path:
        p = Path(getattr(self.paths, name))
        return p if p.is_absolute() else (self.root / p)

    @property
    def input_dir(self) -> Path:
        return self.path("input_dir")

    @property
    def workspace_dir(self) -> Path:
        return self.path("workspace_dir")

    @property
    def output_dir(self) -> Path:
        return self.path("output_dir")


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_config(config_path: str | Path | None = None, root: str | Path | None = None) -> Config:
    """config/config.yaml 과 config/styles/<style>.yaml 을 읽는다. 파일이 없으면 기본값."""
    root = Path(root or ".").resolve()
    cfg_path = Path(config_path) if config_path else root / "config" / "config.yaml"
    if config_path and not cfg_path.exists():
        raise FileNotFoundError(f"설정 파일이 없습니다: {cfg_path}")
    cfg = Config(**_read_yaml(cfg_path))
    cfg.root = root
    style_path = cfg_path.parent / "styles" / f"{cfg.style}.yaml"
    if not style_path.exists() and cfg.style != "calm_insight":
        raise FileNotFoundError(f"스타일 파일이 없습니다: {style_path}")
    cfg.style_cfg = StyleCfg(**_read_yaml(style_path))
    return cfg
