import { AbsoluteFill, OffthreadVideo, interpolate, staticFile, useCurrentFrame, useVideoConfig } from "remotion";
import type { Cue, Props, Style } from "./types";

const fontStack = (s: Style) =>
  [s.font_family, ...s.font_fallbacks].map((f) => `"${f}"`).join(", ") + ", sans-serif";

const rgba = (hex: string, alpha: number) => {
  const n = parseInt(hex.replace("#", ""), 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
};

// 박스가 없을 때만 외곽선으로 가독성을 확보한다.
const outline = (s: Style, height: number) =>
  s.box_opacity > 0
    ? {}
    : { WebkitTextStroke: `${s.outline_width * height * 2}px ${s.outline_color}`, paintOrder: "stroke fill" as const };

// 등장·퇴장은 짧은 페이드만. 위치·크기 애니메이션은 쓰지 않는다.
const fade = (t: number, cue: Cue, fadeSec: number) => {
  if (fadeSec <= 0) return 1;
  const d = Math.min(fadeSec, (cue.end - cue.start) / 2);
  return interpolate(t, [cue.start, cue.start + d, cue.end - d, cue.end], [0, 1, 1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
};

const Caption = ({ cue, style, height, safeBottom, t }: { cue: Cue; style: Style; height: number; safeBottom: number; t: number }) => {
  const size = style.caption.font_size * height;
  return (
    <AbsoluteFill
      style={{
        justifyContent: "flex-end",
        alignItems: "center",
        paddingBottom: (style.caption.bottom_margin + safeBottom) * height,
        opacity: fade(t, cue, style.fade_ms / 1000),
      }}
    >
      <div
        style={{
          maxWidth: "88%",
          padding: `${size * 0.28}px ${size * 0.55}px`,
          borderRadius: size * 0.16,
          backgroundColor: style.box_opacity > 0 ? rgba(style.box_color, style.box_opacity) : "transparent",
          fontFamily: fontStack(style),
          fontSize: size,
          fontWeight: style.font_weight,
          lineHeight: style.line_height,
          letterSpacing: `${style.letter_spacing}em`,
          color: style.text_color,
          textAlign: "center",
          wordBreak: "keep-all",
          ...outline(style, height),
        }}
      >
        {cue.lines.map((line, i) => (
          <div key={i} style={{ whiteSpace: "nowrap" }}>
            {line.map((tok, j) => (
              <span key={j} style={tok.hl ? { color: style.highlight_color, fontWeight: style.highlight_weight } : undefined}>
                {tok.text}
                {j < line.length - 1 ? " " : ""}
              </span>
            ))}
          </div>
        ))}
      </div>
    </AbsoluteFill>
  );
};

const TitleBar = ({ title, style, height }: { title: string; style: Style; height: number }) => (
  <AbsoluteFill style={{ alignItems: "center", paddingTop: style.title_bar.top_margin * height }}>
    <div
      style={{
        fontFamily: fontStack(style),
        fontSize: style.title_bar.font_size * height,
        fontWeight: 700,
        letterSpacing: `${style.letter_spacing}em`,
        color: style.text_color,
        WebkitTextStroke: `${style.outline_width * height * 2}px ${style.outline_color}`,
        paintOrder: "stroke fill",
      }}
    >
      {title}
    </div>
  </AbsoluteFill>
);

export const Captioned = ({ videoSrc, cues, title, safeBottom, style }: Props) => {
  const frame = useCurrentFrame();
  const { fps, height } = useVideoConfig();
  const t = frame / fps;
  const cue = cues.find((c) => t >= c.start && t < c.end);
  return (
    <AbsoluteFill style={{ backgroundColor: "#14171b" }}>
      {videoSrc ? <OffthreadVideo src={staticFile(videoSrc)} /> : null}
      {title && style.title_bar.enabled ? <TitleBar title={title} style={style} height={height} /> : null}
      {cue ? <Caption cue={cue} style={style} height={height} safeBottom={safeBottom} t={t} /> : null}
    </AbsoluteFill>
  );
};
