import { Composition } from "remotion";
import { Captioned } from "./Captioned";
import type { Props } from "./types";

// Studio 에서 열었을 때 보이는 예시. 실제 렌더링에서는 --props 로 덮어쓴다.
const defaultProps: Props = {
  videoSrc: "",
  width: 1080,
  height: 1920,
  fps: 30,
  durationInFrames: 150,
  title: "공부의 방향",
  safeBottom: 0.18,
  cues: [
    {
      start: 0.2,
      end: 4.5,
      lines: [
        [
          { text: "입시에서", hl: false, t: 0.2 },
          { text: "중요한", hl: false, t: 0.8 },
          { text: "것은", hl: false, t: 1.2 },
        ],
        [
          { text: "양이", hl: false, t: 1.6 },
          { text: "아니라", hl: false, t: 2.0 },
          { text: "방향입니다.", hl: true, t: 2.6 },
        ],
      ],
    },
  ],
  style: {
    font_family: "Pretendard",
    font_fallbacks: ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo", "Malgun Gothic"],
    font_weight: 600,
    text_color: "#F5F3EE",
    highlight_color: "#E3C68A",
    highlight_weight: 700,
    outline_color: "#101418",
    outline_width: 0.0022,
    box_color: "#101418",
    box_opacity: 0.55,
    fade_ms: 140,
    letter_spacing: -0.01,
    line_height: 1.32,
    caption: { enabled: true, font_size: 0.034, bottom_margin: 0.06 },
    title_bar: { enabled: true, font_size: 0.03, top_margin: 0.11 },
  },
};

export const Root = () => (
  <Composition
    id="Captioned"
    component={Captioned}
    defaultProps={defaultProps}
    width={defaultProps.width}
    height={defaultProps.height}
    fps={defaultProps.fps}
    durationInFrames={defaultProps.durationInFrames}
    calculateMetadata={({ props }) => ({
      width: props.width,
      height: props.height,
      fps: props.fps,
      durationInFrames: props.durationInFrames,
    })}
  />
);
