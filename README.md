# autoedit — AI 영상 편집 자동화

토킹헤드 원본 영상을 넣으면 **컷 편집 → 자막 → 숏폼 → 업로드 정보**까지 만들어 주는 로컬 파이프라인.
지적이고 차분한 인사이트 콘텐츠를 기준으로 설계했다: 효과음·줌·이모지 없이, 깔끔한 컷과 읽기 편한 자막만 남긴다.

- 원본 영상은 절대 수정하지 않는다 (입력 폴더는 코드 수준에서 쓰기 차단).
- AI 는 제안만 한다. **컷 적용 전**과 **최종 렌더 전**, 두 번 사람이 검수·승인한다.
- 편집 스타일은 `config/styles/*.yaml` 에서 바꾼다.

설계 상세: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## 설치

```bash
# 필수: Python 3.10+, FFmpeg (libass 포함)
pip install -e ".[all]"          # faster-whisper, mediapipe, anthropic, kiwipiepy 포함

# 선택: Remotion 렌더러를 쓸 때만 (Node 18+)
cd remotion && npm install
```

한글 폰트가 필요하다. 기본값은 Pretendard 이며, 없으면 `font_fallbacks` 순서로 설치된 폰트를 고른다.

## 사용 흐름

```bash
# 0) 원본을 input/ 에 넣는다
autoedit scan                      # 인식된 영상 목록

# 1) 분석: 음성 인식 + 삭제 후보 탐지
autoedit analyze                   # 신규 영상 전체 (또는: autoedit analyze 파일명)

# 2) 컷 검수 (브라우저) — 후보를 재생해 보며 삭제/유지 결정 후 [컷 승인]
autoedit review <프로젝트>

# 3) 빌드: 컷 편집·음량 정규화 → 자막 → 숏폼 후보 → 제목/설명/해시태그 → 미리보기
autoedit build <프로젝트>

# 4) 최종 검수 (브라우저) — 미리보기 확인, 숏폼 선택, 제목·설명 수정 후 [최종 승인]
autoedit review <프로젝트>

# 5) 플랫폼별 렌더링
autoedit render <프로젝트>          # output/<프로젝트>/youtube|youtube_shorts|instagram_reels/
```

| 명령 | 설명 |
|---|---|
| `autoedit status` | 프로젝트별 현재 단계와 다음에 실행할 명령 |
| `autoedit watch` | 입력 폴더를 감시하며 새 영상을 자동 분석(검수 대기 상태까지) |
| `autoedit analyze <p> --redetect` | 음성 인식은 그대로 두고 삭제 후보만 다시 탐지 (탐지 설정을 바꿨을 때) |
| `autoedit build <p> --from captions` | 특정 단계부터 다시 (`edit` `captions` `shorts` `metadata` `preview`) |
| `autoedit render <p> --platform youtube` | 특정 플랫폼만 렌더링 |
| `autoedit approve <p> cuts\|final` | 화면 없이 승인 (자동화용) |

최종 검수 화면의 **자막 교정**에서 오인식된 글자를 고칠 수 있다. 텍스트만 바뀌므로 컷·영상은 그대로이고, 저장 후 `autoedit build <프로젝트>` 가 미리보기만 다시 만든다. 교정 내용은 `corrections.json` 에 남아 컷을 다시 해도 유지된다.

### 결과물

```
output/<프로젝트>/
├── youtube/           <프로젝트>.mp4 (16:9, 자막 포함) · .srt · .txt (제목/설명/챕터/해시태그)
├── youtube_shorts/    <프로젝트>_s1_<제목>.mp4 (9:16) · .txt
└── instagram_reels/   <프로젝트>_s1_<제목>.mp4 (9:16, 하단 안전영역 확대) · .txt
```

## 설정

**파이프라인** — `config/config.yaml`

| 항목 | 용도 |
|---|---|
| `transcribe.model` | `large-v3`(정확) ↔ `medium`/`small`(빠름). `initial_prompt` 에 고유명사를 넣으면 인식률 향상 |
| `detect.silence.*` | 무음 기준(dB·길이)과 컷 앞뒤 호흡. 호흡이 급하게 느껴지면 `keep_padding` 을 키운다 |
| `detect.filler.strict / soft` | 기본 삭제할 추임새 / 후보로만 올릴 습관어 |
| `audio.target_lufs` | 목표 음량 (기본 -14 LUFS) |
| `shorts.*` | 숏폼 개수·길이 범위 |
| `llm.provider` | `anthropic` 으로 두면 숏폼 선정과 제목·설명·해시태그를 Claude 가 작성 |
| `render.renderer` | `ffmpeg`(빠름) / `remotion`(React 컴포넌트 기반, 디자인 확장 용이) |
| `render.platforms` | 플랫폼별 해상도·길이 제한·자막 안전영역. 항목을 추가하면 새 플랫폼이 된다 |

**스타일** — `config/styles/<이름>.yaml`, `config.yaml` 의 `style:` 로 선택

| 항목 | 용도 |
|---|---|
| `font_family`, `font_weight` | 자막 폰트 |
| `text_color`, `highlight_color` | 본문·강조 색 (기본: 따뜻한 흰색 + 채도 낮은 골드) |
| `box_opacity` | 자막 뒤 반투명 박스. 0 이면 외곽선만 |
| `fade_ms` | 자막 등장·퇴장 페이드 |
| `caption` / `caption_short` | 롱폼·숏폼별 글자 크기, 줄당 글자 수, 위치 |
| `keywords.*` | 줄당 강조 개수, 재강조 간격, 항상/절대 강조할 단어 |
| `title_bar` | 숏폼 상단 주제 한 줄 |

새 스타일은 파일을 복사해 값만 바꾸면 된다 (`minimal_outline.yaml` 참고).

## 레이아웃: 배경 제거 + 장표 (선택)

방에서 그대로 찍은 영상의 배경을 지우고, 인물을 브랜드 배경(차콜)과 장표 위에 합성한다.
`config/config.yaml` 에서 `layout.enabled: true` 로 켠다. 끄면 기존 방식(원본 화면 + 자막) 그대로다.

| 레이아웃 | 화면 | 상태 |
|---|---|---|
| A | 배경을 지운 인물 중심 | 구현 |
| B | 인물 + 장표 (롱폼: 장표 왼쪽·인물 오른쪽 / 숏폼: 장표 위·인물 아래) | 구현 |
| C | 핵심 문장·숫자 풀스크린 (인물이 잠시 사라진다) | 구현 |
| D | 자료 영상·이미지 + 내레이션. `assets/` 폴더에 넣은 파일을 지정한다 | 구현 |

```bash
pip install -e ".[layout]"
autoedit doctor                       # PC 사양과 권장 설정
autoedit matte-test input/촬영본.mp4 --start 10 --seconds 8   # 배경 제거 모델 비교
```

`matte-test` 는 같은 구간을 모델별로 처리해 속도·떨림 수치와 합성 영상을 `workspace/_matte_test/` 에 만든다.
영상을 직접 보고 `matte.model` 을 고른다.

| 모델 | 특징 | 라이선스 |
|---|---|---|
| `rvm` (기본) | 영상 전용. 앞 프레임을 기억해 떨림이 적고 빠르다. `rvm_variant: resnet50` 은 경계가 조금 더 깔끔하다 | GPL-3.0 |
| `birefnet` | 경계가 가장 선명하지만 프레임을 따로 처리해 매우 느리다(GPU 권장) | MIT |
| `mediapipe` | 가장 가볍다. 배경이 비쳐 남는 경우가 있다 | Apache-2.0 |

MatAnyone 은 비상업 라이선스(S-Lab License 1.0)라 수익화 채널에 쓸 수 없어 제외했다.
Windows 에서 GPU 를 쓰려면 `onnxruntime` 대신 `onnxruntime-gpu`(NVIDIA) 또는 `onnxruntime-directml`(그 외 GPU)을 설치한다.

**장표 쓰기** — 첫 `build` 가 `workspace/<프로젝트>/slides.md` 틀을 만든다(문장별 시각이 참고용으로 들어 있다).

```markdown
## 00:12 | AI가 대체하는 것은 직무가 아니라 과업이다
- 직무는 **수십 개의 과업** 묶음이다
- 자동화는 과업 단위로 일어난다
> 출처: …
~ 00:31

## "지능이 무료가 되면" | 무엇이 비싸질까
- 판단과 책임
```

```markdown
## 00:40 | [C] 지능이 무료가 되면 **판단**이 비싸진다
## 00:52 | [D: city.mp4] 화면 설명(선택)
> 출처: Pexels / 촬영자
```

`[C]` 는 풀스크린 문장, `[D: 파일]` 은 자료 화면이다. D 의 소리는 쓰지 않고 내레이션이 이어지며, 자료가 장면보다 짧으면 마지막 프레임에서 멈춘다.
자료의 저작권·출처는 직접 확인하고 `>` 줄에 적는다(화면 왼쪽 아래에 표시된다).

제목 앞은 편집본 기준 시각이거나, 따옴표 안의 말이 나오는 순간이다. `**굵게**` 는 강조색이 된다.
고친 뒤 `autoedit build <프로젝트> --from scenes` 로 미리보기만 다시 만든다(컷·배경 제거는 다시 하지 않는다).
**썸네일** — `autoedit thumbnail <프로젝트> --text "지능이 무료가 되면 **무엇이** 비싸질까" --time 42`
브랜드 배경 + 배경을 지운 인물 + 문구로 1280×720 PNG 를 만든다. `--time` 은 표정이 좋은 편집본 시각이다.

**카드뉴스** — `autoedit cards <프로젝트>` 는 표지와 장표(B)·문장(C)을 1080×1350 이미지로 `output/<프로젝트>/instagram_cards/` 에 만든다.

**장표 초안** — `llm.provider: anthropic` 이면 `autoedit slides <프로젝트>` 가 대본을 읽고 장표·문장 초안을 `slides.md` 끝에 붙인다. 대본에 없는 문구를 기준으로 삼은 장면은 자동으로 버린다. 초안은 반드시 읽고 고친다.

장표는 최종 검수 화면의 "장표·장면"에서도 고칠 수 있다.

`matte.floor` / `matte.ceil` 은 알파를 정리한다(옅게 비치는 배경 제거). 머리 바로 뒤에 물건이 있으면 어떤 모델이든 함께 남을 수 있으니, 머리 뒤는 비워 두고 찍는다.

색·위치·글자 크기는 `config/styles/visual_essay.yaml` 의 `brand`, `layout` 에서 바꾼다.

### LLM 사용 (선택)

```bash
pip install -e ".[llm]"
ant auth login            # 또는 ANTHROPIC_API_KEY 설정
# config.yaml → llm.provider: anthropic
```

LLM 호출이 실패하거나 꺼져 있으면 휴리스틱 결과로 자동 대체된다. 대본 텍스트만 전송하며 영상·음성은 로컬에서만 처리한다.

### Remotion 렌더러 (선택)

```bash
# config.yaml → render.renderer: remotion
cd remotion && npm run studio     # 자막 디자인을 브라우저에서 확인·수정
```

Remotion 이 헤드리스 브라우저를 내려받지 못하는 환경이면 `render.browser_executable` 에 Chrome 경로를 지정한다.
FFmpeg 렌더러보다 느리지만(데모 실측 약 7배), 자막 박스·타이틀을 React 컴포넌트로 자유롭게 확장할 수 있다.

## 테스트

```bash
pip install -e ".[dev]" && pytest
```

단위 테스트와, 합성 영상을 실제 FFmpeg 로 처리하는 E2E 테스트(검수 게이트·원본 보호 포함)가 들어 있다.

## 알아둘 점

- 재촬영 앞부분(말하다 멈춘 문장)은 의심 구간만 따로 재인식해 '문장 재시작' 후보로 올린다(`transcribe.repair`). 무음 없이 바로 이어 다시 말한 경우는 덩어리가 나뉘지 않아 놓칠 수 있으므로 **수동 컷**으로 지운다.
- 무음 기준은 녹음 음량에 맞춰 자동으로 낮아지고(`detect.silence.adaptive`), 음성 인식된 단어와 겹치는 구간은 무음으로 보지 않는다(`protect_words`).
- 얼굴 추적은 한 컷으로 찍은 토킹헤드를 전제로 한다. 자료 화면이 섞인 영상에서는 장면 전환을 인식하지 못해 크롭 위치가 천천히 따라간다.
- 키워드·추임새·숏폼 점수 규칙은 한국어 기준이다. 다른 언어는 `transcribe.language` 와 `detect.filler` 를 바꿔 컷·자막까지는 쓸 수 있지만 키워드 강조 품질은 떨어진다.
- Whisper 는 추임새를 받아쓰지 않는 경우가 있다. 그런 구간은 무음이 아니어서 후보에 안 잡히므로 검수 화면의 **수동 컷**으로 지정한다.
- 문장 재시작 탐지는 유사한 문장이 연달아 나오는 대본(나열식 설명)에서 오탐할 수 있다. 검수 화면에서 유지로 바꾸면 된다.
- 피크가 큰 음성은 True Peak 한도 때문에 목표 음량에 못 미칠 수 있다. 실제 측정값은 최종 검수 화면에 표시된다.
- 얼굴이 검출되지 않는 구간은 직전 위치를 유지하고, 전혀 없으면 중앙 크롭한다.
