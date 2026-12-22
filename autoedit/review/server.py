"""[4] 검수 서버. 로컬(127.0.0.1)에서만 열리며, 결정은 workspace 의 JSON 으로 저장된다."""

from __future__ import annotations

import json
import mimetypes
import re
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..captions import write_captions
from ..edit import remap_transcript
from ..project import Project
from ..timeline import distribute

STATIC = Path(__file__).parent / "static"
_RANGE = re.compile(r"bytes=(\d*)-(\d*)")


def build_state(proj: Project) -> dict:
    proj.state = proj.read("project.json")
    return {
        "project": {"id": proj.id, "source": proj.source.name, "info": proj.info, "stages": proj.state.get("stages", {}), "next": proj.next_stage()},
        "candidates": proj.read("candidates.json", []),
        "review": proj.read("review.json", {}) or {},
        "edl": proj.read("edl.json"),
        "shorts": proj.read("shorts.json", []),
        "metadata": proj.read("metadata.json"),
        "previews": proj.read("previews.json", []),
        "keywords": (proj.read("keywords.json") or {}).get("keywords", []),
        "layout": proj.cfg.layout.enabled,
        "slides_md": proj.p("slides.md").read_text(encoding="utf-8") if proj.p("slides.md").exists() else "",
        "slide_warnings": (proj.read("scenes.json", {}) or {}).get("warnings", []),
        "captions": [
            {
                "start": c["start"],
                "end": c["end"],
                "text": " ".join(t["text"] for line in c["lines"] for t in line),
                "src": [t.get("src") for line in c["lines"] for t in line],
            }
            for c in (proj.read("captions.json") or {}).get("cues", [])
        ],
    }


def save_cuts(proj: Project, body: dict) -> dict:
    ids = {c["id"] for c in proj.read("candidates.json", [])}
    review = {
        "decisions": {k: v for k, v in body.get("decisions", {}).items() if k in ids and v in ("cut", "keep")},
        "adjust": {k: [float(v[0]), float(v[1])] for k, v in body.get("adjust", {}).items() if k in ids},
        "manual": [
            {"start": float(m["start"]), "end": float(m["end"])}
            for m in body.get("manual", [])
            if float(m["end"]) > float(m["start"])
        ],
        "approved": bool(body.get("approved")),
    }
    proj.write("review.json", review)
    # 컷이 바뀌면 이후 산출물은 모두 무효다.
    if review["approved"]:
        proj.mark("cut_review")
    else:
        proj.unmark("cut_review")
    return {"ok": True, "next": proj.next_stage()}


def save_final(proj: Project, body: dict) -> dict:
    if not proj.done("preview"):
        return {"ok": False, "error": "미리보기가 없습니다. build 를 먼저 실행하세요."}
    shorts = proj.read("shorts.json", [])
    incoming = {s["id"]: s for s in body.get("shorts", [])}
    for s in shorts:
        if s["id"] in incoming:
            s["selected"] = bool(incoming[s["id"]].get("selected", True))
            s["title"] = str(incoming[s["id"]].get("title", s["title"]))[:40]
    proj.write("shorts.json", shorts)
    meta = proj.read("metadata.json", {}) or {}
    m = body.get("metadata", {})
    for key in ("title", "description"):
        if isinstance(m.get(key), str):
            meta[key] = m[key]
    if isinstance(m.get("hashtags"), list):
        meta["hashtags"] = [str(t) for t in m["hashtags"]]
    for sid, sm in (m.get("shorts") or {}).items():
        if sid in meta.get("shorts", {}):
            meta["shorts"][sid].update({k: sm[k] for k in ("title", "caption") if isinstance(sm.get(k), str)})
    proj.write("metadata.json", meta)
    if body.get("approved"):
        proj.mark("final_review")
    else:
        proj.unmark("final_review")
    return {"ok": True, "next": proj.next_stage()}


def save_slides(proj: Project, body: dict) -> dict:
    """장표(slides.md) 저장. 장면만 다시 해석하고 미리보기는 build 가 다시 만든다."""
    from .. import compose, ffmpeg as ff

    if not proj.done("scenes") or not proj.cfg.layout.enabled:
        return {"ok": False, "error": "레이아웃이 꺼져 있거나 아직 build 하지 않았습니다."}
    text = str(body.get("text", ""))
    if len(text) > 200_000:
        return {"ok": False, "error": "내용이 너무 깁니다."}
    ff.safe_output(proj.p("slides.md")).write_text(text, encoding="utf-8")
    proj.unmark("scenes")
    slides = compose.scenes(proj)  # 장면 해석까지만. 미리보기·최종 승인은 다시 필요하다
    return {"ok": True, "slides": len(slides), "warnings": proj.read("scenes.json")["warnings"], "next": proj.next_stage()}


def save_captions(proj: Project, body: dict) -> dict:
    """자막 오타 교정. 텍스트만 바뀌므로 컷·영상은 그대로이고 미리보기만 다시 만들면 된다."""
    if not proj.done("captions"):
        return {"ok": False, "error": "자막이 아직 없습니다. build 를 먼저 실행하세요."}
    current = {tuple(c["src"]): c for c in build_state(proj)["captions"]}
    corrections = proj.read("corrections.json", {}) or {}
    changed = 0
    for cue in body.get("cues", []):
        src = tuple(cue.get("src") or [])
        text = " ".join(str(cue.get("text", "")).split())
        if src not in current or current[src]["text"] == text or any(i is None for i in src):
            continue
        # 한 단어가 여러 어절로 나뉘어 있으면(이전 교정) 자리 하나로 묶는다.
        slots: dict[int, list[str]] = {}
        for i, tok in zip(src, current[src]["text"].split()):
            slots.setdefault(i, []).append(tok)
        old = [" ".join(v) for v in slots.values()]
        for i, before, after in zip(slots, old, distribute(old, text.split())):
            if after != before:
                corrections[str(i)] = after
        changed += 1
    if changed:
        proj.write("corrections.json", corrections)
        remap_transcript(proj)
        write_captions(proj)
        proj.unmark("preview")  # 미리보기·최종 승인은 다시 필요하다
    return {"ok": True, "changed": changed, "next": proj.next_stage()}


def make_handler(proj: Project):
    media = {"proxy.mp4": proj.p("proxy.mp4")}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # 조용히
            pass

        def _json(self, data, status=HTTPStatus.OK):
            raw = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _file(self, path: Path):
            if not path.is_file():
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            size = path.stat().st_size
            start, end = 0, size - 1
            m = _RANGE.match(self.headers.get("Range", ""))
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
                else:
                    start = max(0, size - int(m.group(2)))
                if start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with path.open("rb") as f:
                f.seek(start)
                left = end - start + 1
                try:
                    while left > 0:
                        chunk = f.read(min(1 << 16, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # 브라우저가 탐색하며 연결을 끊는 것은 정상

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                return self._file(STATIC / "index.html")
            if path == "/api/state":
                return self._json(build_state(proj))
            if path.startswith("/media/previews/"):
                name = Path(path).name  # 경로 탈출 방지: 파일명만 쓴다
                return self._file(proj.p("previews") / name)
            if path.startswith("/media/"):
                target = media.get(Path(path).name)
                return self._file(target) if target else self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self):
            # 다른 사이트에서 보낸 요청은 거절한다(로컬 서버 CSRF 방지).
            origin = self.headers.get("Origin")
            if origin and origin.split("//")[-1] != self.headers.get("Host"):
                return self._json({"error": "forbidden"}, HTTPStatus.FORBIDDEN)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/api/cuts":
                    return self._json(save_cuts(proj, body))
                if self.path == "/api/slides":
                    return self._json(save_slides(proj, body))
                if self.path == "/api/captions":
                    return self._json(save_captions(proj, body))
                if self.path == "/api/final":
                    return self._json(save_final(proj, body))
            except (ValueError, KeyError, TypeError) as e:
                return self._json({"ok": False, "error": str(e)}, HTTPStatus.BAD_REQUEST)
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    return Handler


def serve(proj: Project, port: int = 8765, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(proj))
    url = f"http://127.0.0.1:{port}/"
    print(f"검수 화면: {url}  (Ctrl+C 로 종료)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
