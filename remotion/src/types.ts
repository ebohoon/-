// autoedit/render.py 가 넘겨주는 props. 스타일 값은 config/styles/*.yaml 에서 온다.

export type Token = { text: string; hl: boolean; t: number; src?: number | null };
export type Cue = { start: number; end: number; lines: Token[][] };

export type CaptionStyle = {
  enabled: boolean;
  font_size: number; // 영상 높이 대비
  bottom_margin: number;
};

export type Style = {
  font_family: string;
  font_fallbacks: string[];
  font_weight: number;
  text_color: string;
  highlight_color: string;
  highlight_weight: number;
  outline_color: string;
  outline_width: number;
  box_color: string;
  box_opacity: number;
  fade_ms: number;
  letter_spacing: number;
  line_height: number;
  caption: CaptionStyle;
  title_bar: { enabled: boolean; font_size: number; top_margin: number };
};

export type Props = {
  videoSrc: string;
  width: number;
  height: number;
  fps: number;
  durationInFrames: number;
  cues: Cue[];
  title: string;
  safeBottom: number;
  style: Style;
};
