# 아키텍처

## 1. 설계 원칙

| 원칙 | 구현 |
|---|---|
| **원본 불변** | 원본은 FFmpeg 의 `-i` 입력으로만 쓴다. 모든 쓰기는 `ffmpeg.safe_output()` 을 거치며, 입력 폴더·원본 경로면 `UnsafeOutputError` 로 중단한다. |
| **사람이 결정, AI 는 제안** | 탐지 단계는 `candidates.json`(후보)만 만든다. 컷은 검수 승인 후에만 적용된다. |
| **검수 게이트 2개** | ① 컷 검수 → ② 최종 렌더 전 검수. 승인 없이는 `build`/`render` 가 `GateError` 로 거절된다. |
| **단계 = 파일** | 각 단계는 workspace 의 JSON/미디어를 읽고 쓴다. 중간 결과를 직접 열어 고칠 수 있고, 어느 단계에서든 재개된다. |
| **앞 단계가 바뀌면 뒤는 무효** | `Project.mark(stage)` 가 뒤 단계 완료 표시(승인 포함)를 지운다. 오래된 미리보기로 승인하는 사고를 막는다. |
| **스타일은 코드 밖** | 화면 스타일은 `config/styles/*.yaml`, 파이프라인 동작은 `config/config.yaml`. FFmpeg(ASS)·Remotion 두 렌더러가 같은 값을 읽는다. |
| **선택 의존성은 대체 경로** | LLM 없음 → 휴리스틱, MediaPipe 없음/얼굴 없음 → 중앙 크롭, kiwipiepy 없음 → 조사 제거 휴리스틱, Remotion 없음 → FFmpeg 렌더러. |

## 2. 처리 흐름

```
input/영상.mp4  (읽기 전용)
   │
   ▼  autoedit analyze
┌─ ingest ─────┐  ffprobe, 검수용 프록시(proxy.mp4)
├─ transcribe ─┤  Faster Whisper → transcript.json (단어 타임스탬프)
└─ detect ─────┘  무음·추임새·반복·문장 재시작 → candidates.json
   │
   ▼  autoedit review        ◀── 게이트 ① 컷 검수 (review.json)
   │
   ▼  autoedit build
┌─ edit ───────┐  컷 적용 + 2-pass loudnorm → edited.mp4, edl.json
├─ captions ───┤  자막 큐 + 키워드 → captions.json/.srt, keywords.json
├─ shorts ─────┤  숏폼 후보 3~5개 → shorts.json
├─ metadata ───┤  제목·설명·해시태그 → metadata.json
└─ preview ────┘  저해상도 미리보기 → previews/*.mp4
   │
   ▼  autoedit review        ◀── 게이트 ② 최종 검수
   │
   ▼  autoedit render
output/<프로젝트>/<플랫폼>/*.mp4 (+ .srt, 업로드용 .txt)
```

## 3. 폴더 구조

```
.
├── autoedit/                 Python 패키지
│   ├── cli.py                명령줄 진입점
│   ├── pipeline.py           단계 오케스트레이션 + 검수 게이트
│   ├── config.py             설정/스타일 스키마(pydantic) 및 로딩
│   ├── project.py            프로젝트별 작업 폴더·단계 상태
│   ├── ffmpeg.py             FFmpeg 래퍼 + 원본 보호(safe_output)
│   ├── ingest.py             [1] 입력 폴더 스캔, 프록시 생성
│   ├── transcribe.py         [2] Faster Whisper 음성 인식
│   ├── detect.py             [3] 삭제 후보 탐지
│   ├── review/               [4] 검수 서버 + 화면(static/index.html)
│   ├── timeline.py           컷 ↔ 편집 타임라인 변환(순수 함수)
│   ├── edit.py               [5] 컷 편집, 음량 정규화
│   ├── captions.py           [6] 자막 큐, SRT/ASS 출력
│   ├── keywords.py           [6] 핵심 키워드 추출
│   ├── shorts.py             [7] 숏폼 후보 추출
│   ├── reframe.py            [8] MediaPipe 얼굴 추적 → 9:16 크롭 경로
│   ├── metadata.py           [9] 제목·설명·해시태그
│   ├── llm.py                [7][9] Claude API 연동(선택)
│   ├── render.py             [10] 미리보기·플랫폼별 렌더링
│   └── ko.py                 한국어 텍스트 유틸
├── remotion/                 React/Remotion 디자인 레이어(자막·타이틀)
├── config/
│   ├── config.yaml           파이프라인 설정
│   └── styles/*.yaml         편집 스타일 프리셋
├── tests/                    단위 + 실제 FFmpeg E2E 테스트
├── input/                    원본 영상 (git 제외)
├── workspace/<프로젝트>/      중간 산출물 (git 제외)
└── output/<프로젝트>/         최종 결과물 (git 제외)
```

## 4. 모듈별 핵심 로직

**[3] detect** — 네 가지 후보를 만든다. 각 후보는 `default`(cut/keep)를 갖고, 검수 화면에서 뒤집을 수 있다.
- `silence`: FFmpeg `silencedetect` 실측. 양끝에 `keep_padding` 만큼 호흡을 남긴다.
- `filler`: `strict`(어·음…)는 기본 삭제, `soft`(이제·약간…)는 문맥상 의미가 있을 수 있어 기본 유지.
- `repeat`: 바로 이어지는 n-gram 반복. 마지막 발화만 남긴다.
- `restart`: 문장을 말하다 멈추고 다시 시작한 경우(말실수·재촬영). 앞 시도를 지운다.
- `unclear`: 한 글자에 1초 넘게 걸린 '단어'. 숨소리·소음을 받아쓴 경우가 대부분이다.

**[2] transcribe (재인식)** — Whisper 는 말하다 멈춘 문장을 뒤 문장과 합쳐 받아쓰거나 단어 시각을 무음 쪽으로 밀어 쓰는 경우가 있다. 실측 무음으로 나눈 말소리 덩어리 중 단어 수가 비정상적으로 적거나 단어가 무음에 놓인 덩어리만 따로 다시 인식해 교체한다. 그 결과 재촬영 앞부분이 독립된 문장으로 드러나 `restart` 로 잡힌다.

**[5] edit** — 남길 구간을 프레임 격자에 맞춰 영상·음성 길이를 일치시킨다. 영상은 `select` 한 번, 음성은 구간별 `atrim` + 12ms 페이드(클릭 노이즈 방지) 후 `concat`. 음량은 컷이 적용된 음성을 먼저 측정한 뒤 linear 모드로 정규화한다(펌핑 없음).

**[6] captions** — 문장·쉼 단위로 묶고, 화면에 안 들어가는 문장은 길이가 비슷한 조각으로 나눈다. 키워드 강조는 줄당 1개, 같은 단어는 20초 내 재강조하지 않는다.

**[7] shorts** — 문장 경계로만 자른다. LLM 이 있으면 문장 번호로 구간을 고르게 하고(길이·중복 검증 후 채택), 없으면 도입부 훅·결론 종결·키워드 밀도·길이로 점수화한다.

**[8] reframe** — 5fps 로 얼굴을 샘플링 → 이동 평균 → 데드존(작은 움직임 무시) → 속도 제한. 결과를 FFmpeg `sendcmd` 로 넘겨 크롭 창을 움직인다. 전체 프레임에서 얼굴을 못 찾으면 정사각 타일로 재검출한다.

**[10] render** — 픽셀·오디오는 항상 FFmpeg. 자막·타이틀은 `renderer: ffmpeg`(ASS 번인) 또는 `renderer: remotion`(React 컴포넌트) 중 선택. 미리보기는 속도를 위해 항상 FFmpeg.

## 5. 작업 폴더 산출물

| 파일 | 내용 | 직접 수정 |
|---|---|---|
| `project.json` | 원본 경로·지문, 단계 완료 시각 | ✕ |
| `transcript.json` | 원본 기준 단어 타임스탬프 | 오인식 교정 가능 |
| `candidates.json` | 삭제 후보 | ✕ |
| `review.json` | 컷 결정(`decisions`, `manual`), 승인 여부 | 검수 화면 |
| `edl.json` | 남긴 구간, 길이, 음량 측정값 | ✕ |
| `corrections.json` | 자막 교정(원본 단어 번호 → 고친 글자) | 검수 화면 |
| `keywords.json` | 강조 키워드 (`edited: true` 로 두면 재생성 안 함) | ○ |
| `shorts.json` | 숏폼 후보(구간·제목·선정 이유·선택 여부) | 검수 화면 |
| `metadata.json` | 제목 후보·설명·해시태그·챕터 | 검수 화면 |

## 6. 단계별 구현 로드맵

| 단계 | 범위 | 상태 |
|---|---|---|
| **MVP** | 폴더 인식, 음성 인식, 후보 탐지, 컷 검수, 컷 편집, 음량 정규화, SRT | 구현 |
| **2** | 스타일 자막·키워드 강조, 설정 파일 기반 스타일, Remotion 렌더러 | 구현 |
| **3** | 숏폼 후보 추출, 얼굴 추적 9:16 변환 | 구현 |
| **4** | 메타데이터 생성, 플랫폼별 렌더링, 최종 검수 | 구현 |
| **다음** | 검수 화면에서 컷 경계 미세 조정·자막 오타 수정, 화자 분리, B-roll/자료 화면 삽입, 유튜브 API 업로드, 썸네일 후보 프레임 추출 | 미구현 |


## 레이아웃 합성 (layout.enabled)

```
edit ─▶ matte ─▶ captions ─▶ shorts ─▶ metadata ─▶ scenes ─▶ preview
        alpha.mp4                                  scenes.json
        matte.json(인물 위치)                       ← slides.md (사용자 작성)
```

- **matte** (`matte.py`): 편집본의 프레임별 알파를 회색조 영상 `alpha.mp4` 로 저장한다. 모델은 ONNX Runtime 으로 실행해 CUDA·DirectML·CPU 를 같은 코드로 지원한다. 인물의 중심·머리 높이를 `matte.json` 에 남긴다.
- **scenes** (`compose.py`): 장면 정보는 영상에서 추론하지 않고 사용자가 쓴 `slides.md` 에서 받는다. 장표가 있는 구간이 B, 나머지가 A.
- **합성**: 배경·장표는 Pillow 로 한 번만 그린 PNG, 움직임(인물 좌우 이동, 장표 페이드)은 FFmpeg 식으로 처리한다. 롱폼·숏폼·미리보기가 같은 함수(`compose.stage`)를 쓴다. 레이아웃이 켜지면 숏폼은 얼굴 추적 크롭 대신 인물을 세로 화면에 다시 배치한다.
- **디자인 토큰**: 색은 스타일 파일의 `brand`, 배치는 `layout`. 자막·장표·배경이 같은 값을 쓴다. C/D 레이아웃과 썸네일도 이 토큰을 쓰도록 추가할 예정이다.
- `scenes` 가 `preview` 바로 앞에 있으므로 장표를 고쳐도 컷·배경 제거·숏폼 선택은 유지된다.
