#!/usr/bin/env python3
"""Compare speech models on the user's own dictations (macOS). All local.

1. Set "collect_recordings": 50 in settings.json — the app then keeps that many
   dictations in <runtime dir>/recordings (see flow/recordings.py).
2. stt_compare.py review   — a page to listen and correct what was recognized.
3. stt_compare.py run      — every model on every corrected dictation.
4. stt_compare.py delete   — remove the recordings and the report.

The candidate runs in its own venv so that the app's stays untouched.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import secrets
import statistics
import subprocess
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RUNTIME = Path.home() / "Library/Application Support/Flow"
RECORDINGS = RUNTIME / "recordings"
TEST_VENV = Path.home() / "Library/Application Support/PrivaVox-stt-test/venv/bin/python"
CANDIDATE = "sk4l/GovorBG-Parakeet-0.6B-MLX"
CANDIDATE_VERSION = "7e05088b82f48df0d0f89d85e4f9c00765cfe137"
REPO = Path(__file__).resolve().parent.parent


def load(folder: Path) -> list[dict]:
    clips = []
    for meta in sorted(folder.glob("*.json")):
        wav = meta.with_suffix(".wav")
        if wav.exists():
            clips.append({**json.loads(meta.read_text(encoding="utf-8")),
                          "id": meta.stem, "wav": str(wav)})
    return clips


# --- scoring ------------------------------------------------------------------

_HESITATION = re.compile(r"^(ъ+|ъ+м+|ъ+х*|м{2,}|х+м+|а{2,}|е{2,}|u+h+|u+m+|e+r+m*|h+m+)$")


def words(text: str) -> list[str]:
    """Lower-case words without punctuation or hesitation sounds, which some
    models write and others leave out."""
    text = re.sub(r"[^\w\s]", " ", text.lower().replace("ѝ", "и"))
    return [w for w in text.split() if not _HESITATION.match(w)]


def align(ref: list, hyp: list) -> tuple[int, list[bool]]:
    """Edit distance and, for each reference item, whether it was recognized."""
    rows = [list(range(len(hyp) + 1))]
    for i, r in enumerate(ref, 1):
        row = [i]
        for j, h in enumerate(hyp, 1):
            row.append(min(rows[-1][j] + 1, row[j - 1] + 1, rows[-1][j - 1] + (r != h)))
        rows.append(row)
    right, i, j = [False] * len(ref), len(ref), len(hyp)
    while i and j:
        if rows[i][j] == rows[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            right[i - 1] = ref[i - 1] == hyp[j - 1]
            i, j = i - 1, j - 1
        elif rows[i][j] == rows[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return rows[-1][-1], right


def score(reference: str, output: str) -> dict:
    ref, hyp = words(reference), words(output)
    errors, right = align(ref, hyp)
    chars, _ = align(list(" ".join(ref)), list(" ".join(hyp)))
    def missed(test) -> tuple[int, int]:
        picked = [ok for w, ok in zip(ref, right) if test(w)]
        return picked.count(False), len(picked)
    return {"errors": errors, "words": len(ref), "chars": chars,
            "ref_chars": len(" ".join(ref)),
            "r": missed(lambda w: "р" in w),
            "latin": missed(lambda w: re.search("[a-z]", w) is not None)}


def rate(scores: list[dict], top: str = "errors", bottom: str = "words") -> float:
    return 100 * sum(s[top] for s in scores) / max(1, sum(s[bottom] for s in scores))


def difference(a: list[dict], b: list[dict]) -> tuple[float, float]:
    """95% range of WER(b) − WER(a), resampling whole dictations."""
    rng, n, found = random.Random(0), len(a), []
    for _ in range(2000):
        pick = [rng.randrange(n) for _ in range(n)]
        found.append(rate([b[i] for i in pick]) - rate([a[i] for i in pick]))
    found.sort()
    return found[50], found[1949]


# --- models -------------------------------------------------------------------

def whisper(clips: list[dict], accurate: bool) -> dict:
    """The app's own path: same language setting, dictionary and loop filter."""
    sys.path.insert(0, str(REPO))
    import mlx.core as mx
    from flow import stt
    from flow.config import FlowConfig

    config = FlowConfig(dictionary_path=str(RUNTIME / "dictionary.txt"))
    try:
        saved = json.loads((RUNTIME / "settings.json").read_text())
        config.language_mode = saved.get("language_mode", "auto")
    except (OSError, ValueError):
        pass
    if accurate and stt.resolve_accurate_model(config) is None:
        sys.exit("whisper-large-v3 не е свален")
    stt.warm_up(config)
    mx.reset_peak_memory()
    out = []
    for clip in clips:
        audio = stt._get_engine(config).load_audio(clip["wav"])
        t0 = time.perf_counter()
        r = stt.transcribe(audio, clip.get("force_language"), config, accurate=accurate)
        out.append([r["text"], time.perf_counter() - t0])
    return {"out": out, "memory_gb": mx.get_peak_memory() / 1e9}


def dictionary_booster(model):
    """The personal dictionary as Parakeet's counterpart of Whisper's prompt."""
    from parakeet_mlx import boost

    try:
        lines = (RUNTIME / "dictionary.txt").read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    terms = {t.strip().lower(): 4.0 for t in lines if t.strip() and not t.lstrip().startswith("#")}
    return boost.lift(boost.prebind(str.lower, boost.words(terms)), model.vocabulary)


def parakeet(clips: list[dict], boost: bool) -> dict:
    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from parakeet_mlx import DecodingConfig, Beam, from_pretrained

    model = from_pretrained(snapshot_download(CANDIDATE, revision=CANDIDATE_VERSION),
                            dtype=mx.bfloat16)
    config = DecodingConfig()
    if boost:
        config = DecodingConfig(decoding=Beam(beam_size=4, booster=dictionary_booster(model)))
    model.transcribe(clips[0]["wav"], decoding_config=config)  # warm up
    mx.reset_peak_memory()
    out = []
    for clip in clips:
        t0 = time.perf_counter()
        text = model.transcribe(clip["wav"], decoding_config=config).text
        out.append([text.strip(), time.perf_counter() - t0])
    return {"out": out, "memory_gb": mx.get_peak_memory() / 1e9}


MODELS = {
    "Whisper large-v3 (сега)": ("whisper", True),
    "Whisper turbo (сега, на живо)": ("whisper", False),
    "GovorBG": ("parakeet", False),
    "GovorBG + речник": ("parakeet", True),
}


def run_model(name: str, clips: list[dict]) -> dict:
    """In a process of its own: clean memory figures, and the right venv."""
    kind, _ = MODELS[name]
    python = str(TEST_VENV) if kind == "parakeet" else sys.executable
    done = subprocess.run([python, __file__, "_worker", name], input=json.dumps(clips),
                          capture_output=True, text=True,
                          env={**os.environ, "HF_HUB_OFFLINE": "1"})
    if done.returncode:
        sys.exit(f"{name}: {done.stderr[-1500:]}")
    return json.loads(done.stdout.splitlines()[-1])


# --- review page ----------------------------------------------------------------

PAGE = """<!doctype html><html lang="bg"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Поправи текстовете</title>
<style>
:root{color-scheme:light dark;--line:light-dark(#d5d5da,#44444a);--accent:light-dark(#0a5fd0,#6cb0ff)}
body{font:17px/1.5 -apple-system,sans-serif;max-width:720px;margin:48px auto;padding:0 20px}
h1{font-size:24px;margin:0 0 6px}p{margin:0 0 20px}audio{width:100%;margin:8px 0 14px}
textarea{width:100%;box-sizing:border-box;font:inherit;font-size:20px;padding:12px;min-height:130px;
border:1px solid var(--line);border-radius:8px;resize:vertical}
button{font:inherit;padding:8px 16px;border:1px solid var(--line);border-radius:8px;background:none;color:inherit;cursor:pointer}
button.main{background:var(--accent);color:light-dark(#fff,#08213f);border-color:transparent}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.row{display:flex;gap:10px;flex-wrap:wrap;margin-top:14px}.gap{flex:1}#state{min-height:1.5em;margin-top:14px}
</style>
<h1 id="count"></h1>
<p>Изслушай записа и напиши думите, които си казал. Ако „р“ е чуто като „л“, напиши правилната дума.
Числата, латиницата и пунктуацията остави, както ти харесват.</p>
<div id="clip"><audio id="sound" controls></audio>
<label for="text">Какво си казал</label><textarea id="text" lang="bg" spellcheck="true"></textarea>
<div class="row"><button class="main" id="save">Запази и напред (⌘↩)</button>
<button id="skip">Не го ползвай</button><span class="gap"></span>
<button id="back">Назад</button><button id="next">Напред</button></div></div>
<div id="state" role="status"></div>
<script>
let clips=[],at=0;const $=id=>document.getElementById(id);
const done=c=>c.skip||c.reference!==undefined;
function show(){const n=clips.filter(done).length,c=clips[at];
 if(!c){$("count").textContent="Още няма записи";$("clip").hidden=true;return}
 $("count").textContent=`Запис ${at+1} от ${clips.length} · готови ${n}`;
 play(c.id);$("text").value=c.reference??c.raw;
 $("state").textContent=n==clips.length?"Всички са готови. Можеш да затвориш страницата.":
  c.skip?"Този запис няма да се ползва.":c.reference!==undefined?"Запазен.":"";
 $("back").disabled=at==0;$("next").disabled=at==clips.length-1;$("text").focus()}
async function play(id){const s=$("sound");s.removeAttribute("src"); // as a blob: Safari needs byte ranges otherwise
 const b=await(await fetch("audio/"+id)).blob();if(clips[at].id!=id)return;
 URL.revokeObjectURL(s.dataset.url);s.src=s.dataset.url=URL.createObjectURL(b);s.play().catch(()=>{})}
async function send(change){const c=clips[at];
 try{const r=await fetch("save/"+c.id,{method:"POST",body:JSON.stringify(change)});if(!r.ok)throw 0}
 catch{$("state").textContent="Не се запази. Пусни пак командата за прегледа.";return}
 delete c.skip;delete c.reference;Object.assign(c,change);
 const later=clips.findIndex((x,i)=>i>at&&!done(x)),any=clips.findIndex(x=>!done(x));
 at=later>=0?later:any>=0?any:at;show()}
$("save").onclick=()=>{const t=$("text").value.trim();
 if(t)send({reference:t});else $("state").textContent="Напиши какво си казал или избери „Не го ползвай“."};
$("skip").onclick=()=>send({skip:true});
$("back").onclick=()=>{at--;show()};$("next").onclick=()=>{at++;show()};
$("text").onkeydown=e=>{if(e.metaKey&&e.key=="Enter")$("save").click()};
fetch("clips").then(r=>r.json()).then(x=>{clips=x;at=Math.max(0,x.findIndex(c=>!done(c)));show()});
</script></html>"""


def review(folder: Path, open_page: bool = True) -> None:
    secret = secrets.token_urlsafe(16)  # other pages in the browser cannot guess it

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def reply(self, body: bytes, kind: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def route(self) -> list[str] | None:
            parts = self.path.split("/")
            if len(parts) < 3 or parts[1] != secret:
                self.reply(b"", "text/plain", 404)
                return None
            return parts[2:]

        def do_GET(self):
            match self.route():
                case None:
                    return
                case [""]:
                    self.reply(PAGE.encode(), "text/html; charset=utf-8")
                case ["clips"]:
                    self.reply(json.dumps(load(folder)).encode(), "application/json")
                case ["audio", name] if name in {c["id"] for c in load(folder)}:
                    self.reply((folder / f"{name}.wav").read_bytes(), "audio/wav")
                case _:
                    self.reply(b"", "text/plain", 404)

        def do_POST(self):
            match self.route():
                case None:
                    return
                case ["save", name] if name in {c["id"] for c in load(folder)}:
                    change = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    path = folder / f"{name}.json"
                    meta = json.loads(path.read_text(encoding="utf-8"))
                    meta.pop("skip", None)
                    meta.pop("reference", None)
                    if change.get("skip") is True:
                        meta["skip"] = True
                    else:
                        meta["reference"] = str(change["reference"])
                    fresh = path.with_suffix(".tmp")
                    fresh.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
                    fresh.replace(path)
                    self.reply(b"{}", "application/json")
                case _:
                    self.reply(b"", "text/plain", 404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_port}/{secret}/"
    print(f"{len(load(folder))} записа. Страницата: {url}\nСпиране: Ctrl+C", flush=True)
    if open_page:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


# --- report -------------------------------------------------------------------

def run(folder: Path) -> None:
    clips = [c for c in load(folder) if c.get("reference") and not c.get("skip")]
    if not clips:
        sys.exit("Няма поправени записи — първо: stt_compare.py review")
    known = json.loads((REPO / "test_audio/references.json").read_text(encoding="utf-8"))
    extra = [{"id": n, "wav": str(REPO / "test_audio" / n), "reference": r["text"],
              "force_language": "en"} for n, r in known.items() if r["lang"] == "en"]
    quiet = [{"id": "silence", "wav": str(REPO / "test_audio/silence_2s.wav"), "reference": ""}]
    results = {}
    for name in MODELS:
        print(f"{name}…", flush=True)
        results[name] = run_model(name, clips + extra + quiet)

    n, lines = len(clips), []
    scores = {m: [score(c["reference"], o[0]) for c, o in zip(clips, r["out"])]
              for m, r in results.items()}
    plain = [i for i, c in enumerate(clips)
             if not any(re.search(r"\d", t) for t in
                        [c["reference"], *(r["out"][i][0] for r in results.values())])]
    now = next(iter(MODELS))
    lines += [f"# Сравнение на {n} диктовки", "",
              "| Модел | Грешни думи | Без числа | Грешни знаци | Пропуснати думи с „р“ "
              "| Пропуснати латински | Време (средно / най-бавно) | Памет | Английски (3 клипа) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for m, r in results.items():
        s, took = scores[m], [o[1] for o in r["out"][:n]]
        english = [score(c["reference"], o[0]) for c, o in zip(extra, r["out"][n:])]
        part = lambda key: "{}/{}".format(*(sum(x[key][k] for x in s) for k in (0, 1)))
        lines.append(f"| {m} | {rate(s):.1f}% | "
                     + (f"{rate([s[i] for i in plain]):.1f}%" if plain else "–")
                     + f" | {rate(s, 'chars', 'ref_chars'):.1f}% | {part('r')} | {part('latin')} "
                     f"| {statistics.median(took):.2f} / {max(took):.2f} s | {r['memory_gb']:.1f} GB "
                     f"| {rate(english):.1f}% |")
    lines += ["", f"Разлика в грешните думи спрямо „{now}“ (95% интервал; под нулата = по-добър):", ""]
    for m in list(MODELS)[1:]:
        low, high = difference(scores[now], scores[m])
        verdict = "по-добър" if high < 0 else "по-лош" if low > 0 else "няма сигурна разлика"
        lines.append(f"- {m}: от {low:+.1f} до {high:+.1f} пункта — {verdict}")
    kinds = [c.get("model", "mlx") for c in clips]
    started = f"Whisper: {len(clips) - kinds.count('govorbg')}, GovorBG: {kinds.count('govorbg')}"
    lines += ["", "При тишина (правилно е празно): "
              + "; ".join(f"{m}: „{r['out'][-1][0]}“" for m, r in results.items()), "",
              f"„Без числа“ е върху {len(plain)} диктовки, в които никой не е писал цифри: „3“ и „три“ "
              "иначе се броят за грешка. Еталонът е тръгнал от разпознатото при диктовката "
              f"({started}), което леко облагодетелства същия модел. Паметта на Whisper е за двата модела заедно: приложението държи и двата.", "", "## Къде се различават", ""]
    for i, c in enumerate(clips):
        if len({tuple(words(r["out"][i][0])) for r in results.values()} | {tuple(words(c["reference"]))}) > 1:
            lines.append(f"**{c['id']}** казано: {c['reference']}")
            lines += [f"- {m} ({scores[m][i]['errors']}): {r['out'][i][0]}" for m, r in results.items()]
            lines.append("")
    report = folder / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[: lines.index("## Къде се различават")]))
    print(f"Всички разлики: {report}")


def delete(folder: Path) -> None:
    files = [p for p in folder.glob("*") if p.suffix in (".wav", ".json", ".tmp") or p.name == "report.md"]
    if not files or input(f"Да изтрия ли завинаги {len(files)} файла в {folder}? (да/не) ").strip() != "да":
        return print("Нищо не е изтрито.")
    for p in files:
        p.unlink()
    print("Изтрити.")


def main() -> None:
    if sys.argv[1:2] == ["_worker"]:
        kind, option = MODELS[sys.argv[2]]
        print(json.dumps(globals()[kind](json.load(sys.stdin), option), ensure_ascii=False))
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("step", choices=("review", "run", "delete"))
    parser.add_argument("--folder", type=Path, default=RECORDINGS)
    args = parser.parse_args()
    {"review": review, "run": run, "delete": delete}[args.step](args.folder)


if __name__ == "__main__":
    main()
