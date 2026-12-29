# PrivaVox

**Диктовка, която остава при теб.** / *Dictation that stays on your machine.*

PrivaVox is a fully-local, privacy-first dictation tool for macOS and Windows:
**hold the push-to-talk key → speak (English or Bulgarian) → release** — your
words are transcribed locally (Whisper), cleaned up locally (BgGPT via Ollama:
fillers removed, self-corrections resolved, punctuation fixed), and pasted
into whatever app has focus. No audio or text ever leaves the machine. A
personal dictionary biases transcription and cleanup toward your own names,
brands, and jargon.

## Инсталация / Install

### Най-лесно (без предупреждения за сигурност)

Тъй като PrivaVox не е платено-подписан, свален-през-браузър инсталатор удря
Gatekeeper (macOS) / SmartScreen (Windows). Един ред в терминала ги заобикаля
изцяло — сваля и пуска последната версия наготово:

**macOS** (Terminal):
```
curl -fsSL https://github.com/NPashofff/PrivaVox/releases/latest/download/install-macos.sh | tr -d "\r" | zsh
```

**Windows** (PowerShell):
```
irm https://github.com/NPashofff/PrivaVox/releases/latest/download/install-windows.ps1 | iex
```

### Ръчно (сваляне на архив)

| | |
|---|---|
| 🍎 **macOS** (Apple Silicon) | [PrivaVox-macOS.zip](https://github.com/NPashofff/PrivaVox/releases/latest/download/PrivaVox-macOS.zip) |
| 🪟 **Windows** (10/11, 64-bit) | [PrivaVox-Windows.zip](https://github.com/NPashofff/PrivaVox/releases/latest/download/PrivaVox-Windows.zip) |

Всички издания: [Releases](https://github.com/NPashofff/PrivaVox/releases).

**macOS:** разархивирай → **десен клик** на `Инсталирай PrivaVox.command` →
**Open** → в диалога пак **Open**. (Двойният клик показва „Apple could not
verify…" — десният клик → Open го заобикаля еднократно; на macOS 15+:
System Settings → Privacy & Security → **Open Anyway**.) Инсталаторът
проверява/инсталира всичко (Ollama, Python средата, Whisper модела), пита кой
AI модел да свали (BgGPT 4B препоръчителен, 2.5 GB — размерите са в диалога),
слага PrivaVox в Applications и по избор в Login Items. При първия старт macOS
иска стандартните разрешения (Accessibility, Input Monitoring, Микрофон) —
натискаш Allow и PrivaVox продължава сам.
Ползване: **задръж дясната ⌥ (Option) → говори → пусни**.

**Windows:** разархивирай → двоен клик на **`Install-PrivaVox.bat`**. (Ако
SmartScreen покаже „Windows protected your PC" → **More info → Run anyway**.)
Инсталаторът ползва winget за Ollama и uv, разпознава хардуера (NVIDIA →
GPU режим; иначе избор бърз/качествен CPU режим), сваля избраните модели и
слага пряк път в Start Menu (+ автостарт по избор). GPU режимът иска
инсталирани CUDA 12 и cuDNN 9; ако ги няма, инсталаторът го казва и
разпознаването върви на процесора.
Ползване: **задръж дясната Ctrl → говори → пусни**.

**Обновяване:** пусни инсталатора отново. Той сам спира работещия PrivaVox и
накрая го пуска пак; речникът и настройките остават.

**Дължина:** една диктовка е най-много 3 минути. Балончето отброява последните
секунди, после записът спира сам и казаното дотогава се вмъква.

**Текст на живо (macOS).** Докато диктуваш, текстът излиза около веднъж в
секунда. Избира се от менюто → **Текст на живо**:

| Режим | Докато говориш | При пускане на клавиша |
|---|---|---|
| Изключен | нищо | вмъква се изчистеният текст |
| **В балончето на екрана** (по подразбиране) | преглед в балончето; думите, които още може да се променят, са по-бледи | вмъква се изчистеният текст |
| В полето, с чистене накрая | потвърдените думи се пишат направо в полето | заменят се с изчистения текст |
| В полето, без чистене | потвърдените думи се пишат направо в полето | дописва се само краят — най-бързо, но без корекциите на AI модела |

Ако кликнеш другаде или смениш приложението по средата, PrivaVox не трие нищо:
написаното остава, а целият текст е в клипборда (Cmd+V). При Remote Desktop
режимите „в полето" показват преглед в балончето.

**По-точно разпознаване (macOS, по избор).** Ако моделът
`mlx-community/whisper-large-v3-mlx` (3 GB) е свален, PrivaVox сам го ползва за
крайния текст — по-малко грешни думи срещу малко по-дълго чакане. При дълга
диктовка частите, завършени с пауза, се разпознават още докато говориш. Текстът
на живо остава на бързия модел. PrivaVox никога не го сваля сам; изключва се
със `stt_accurate_model_repo = ""` във `flow/config.py`.

Менюто е зад иконата в горната лента на macOS (няма икона в Dock) и в системната
лента до часовника на Windows: текст на живо (само macOS), език (авто/BG/EN),
клавиш за диктовка, AI модел, личният речник и логът. На macOS иконата е червена,
докато записва, и синьо-зелена, докато обработва; мести се с ⌘ + влачене.

**Деинсталиране:** macOS — двоен клик на `Деинсталирай PrivaVox.command`;
Windows — `Uninstall-PrivaVox.bat`. Премахва приложението, кода, настройките и
лога. Личният речник и записаните диктовки остават на мястото си, освен ако
изрично не избереш да се изтрият. От AI моделите се трият само тези, които
отбележиш в списъка. Ollama остава инсталиран.

## Отстраняване на проблеми / Troubleshooting

**„Apple could not verify…" (macOS) / „Windows protected your PC" (Windows)**
Приложението не е платено-подписано. Използвай инсталацията с един ред (горе) —
тя заобикаля предупреждението. Или: macOS — десен клик → **Open**; Windows —
**More info → Run anyway**.

**Диктовката вмъква разбъркан текст („Проба" → „–ü—Ä–æ–±–∞")**
Стар проблем с кодировката (локал), решен в актуалната версия — преинсталирай.

**Числата или кратки думи се разпознават грешно (напр. „едно" → „одно")**
Авто-разпознаването на езика греши на къси клипове. Задай изрично езика:
менюто → **Език на диктовката → Само български** (или English). По-надеждно е
от „auto" за един основен език.

**Приложението не се вижда / няма икона (Windows)**
Иконата може да е в скритите икони — цъкни стрелката **^** до часовника. Ако го
няма и там, виж лога (по-долу) за грешка.

**Разпознаването е бавно на компютър с NVIDIA (Windows)**
Без CUDA 12 и cuDNN 9 PrivaVox минава на процесора. Инсталирай ги от NVIDIA и
пусни инсталатора отново — той пробва видеокартата с истинско разпознаване.

**Нищо не се вмъква; текстът остава в клипборда (macOS)**
Липсва разрешение **Accessibility**. System Settings → Privacy & Security →
Accessibility → включи PrivaVox, после рестартирай приложението (или Cmd+V ръчно).

**Диктовка в Remote Desktop / „Windows App"**
Отдалечените клиенти НЕ приемат синтетични клавишни комбинации от Mac-а —
изпробвано е: ⌘V/Ctrl+V, изпратени програмно, пристигат като гол клавиш
(„ж"/„v"), не като „Постави". Затова при отдалечена сесия PrivaVox само
**копира текста в клипборда**, а ти го поставяш с **ръчен Ctrl+V** — той
работи надеждно (клиентът го препраща към отдалеченото „Постави").
Изисква: Connection → **Devices & Audio → Clipboard mode: Bidirectional**.
Клиентът на Microsoft праща клипборда към отдалечената машина само когато
прозорецът му стане активен — затова PrivaVox сам превърта фокуса (невидимо,
работи и на цял екран), копира текста, докато клиентът е неактивен, и изчаква
синхронизацията, преди да покаже „Готово за Ctrl+V". Ако диктовка все пак
постави СТАРО съдържание: изчакай секунда и натисни Ctrl+V пак, или вдигни
`remote_clipboard_settle_s` (например на `1.5`) в `settings.json`.
Забележка: за най-чиста работа диктувай на машината, на която физически си, с
локален микрофон — RDP клипбордът през няколко хопа може да закъснява.

**Ollama да спира заедно с PrivaVox**
По подразбиране PrivaVox спира Ollama на изход — но само ако **той го е
пуснал**. Ако Ollama вече върви (macOS: `brew services`; Windows: самото
приложение Ollama), той е чужд процес и си остава. За да го поеме PrivaVox,
махни го веднъж от автостарт: macOS — `brew services stop ollama`; Windows —
изход от Ollama и премахване от Startup. Превключвателят е в менюто:
**Спирай Ollama с PrivaVox**.

**Диктовката не се чисти / излиза суров текст**
Ollama не отговаря. Рестартирай го: macOS `brew services restart ollama`;
Windows — от Ollama приложението. Провери, че моделът е наличен: `ollama ls`.

**Инсталаторът иска да тегли модел, който вече имаш**
Актуалната версия проверява кеша и маркира „вече наличен". Ако все пак тегли,
свали наново последната версия (командата с един ред тегли latest).

**Логът (най-полезен при проблем):**
macOS — `~/Library/Logs/Flow.log`; Windows — `%LOCALAPPDATA%\PrivaVox\PrivaVox.log`
(и от менюто: **Покажи лога**). В него има време, избран модел, продължителност
и грешки, но не и какво си диктувал — вместо текста стои само дължината му.
Когато порасне над 2 MB, логът се премества в `Flow.log.1` / `PrivaVox.log.1`
на мястото на предишния. Остава на компютъра ти; PrivaVox не го праща никъде.
По-старите версии записваха и самия текст, затова прегледай лога, преди да го
дадеш на някого.
Ако търсиш защо дадена дума се разпознава грешно, можеш временно да включиш и
текста от менюто: **Записвай текста в лога** (на macOS е в **Настройки**).
Действа веднага, без рестарт. По подразбиране е изключено.

## Quickstart (manual, for development)

Prereqs (from Phase 0): Python 3.12 venv at `.venv/` with `mlx-whisper`,
`ffmpeg` via brew, Ollama running (`brew services run ollama` — `run`, not
`start`: no login autostart, so the app owns its lifecycle) with
`todorov/bggpt` pulled, and `mlx-community/whisper-large-v3-turbo` in the HF
cache.

```bash
uv pip install --python .venv/bin/python sounddevice pynput pyobjc-framework-Quartz

# grant your terminal Microphone + Input Monitoring + Accessibility in
# System Settings -> Privacy & Security, then:
.venv/bin/python -m flow
```

Hold **right Option**, speak, release. Esc while recording cancels.

Other modes:

```bash
.venv/bin/python -m flow --dry-run                    # print instead of paste
.venv/bin/python -m flow --file clip.wav --lang bg    # run pipeline on a file
.venv/bin/python -m pytest tests/test_pipeline.py -v  # headless test suite
.venv/bin/python -m flow.server                       # ASR sidecar, http://127.0.0.1:8880
.venv/bin/python -m pytest tests/test_server.py -v    # sidecar test suite
```

## Status

- **Phase 0 — done**: model benchmarks. STT = whisper-large-v3-turbo,
  cleanup LLM = BgGPT-Gemma-3-4B via Ollama.
- **Phase 1 — done**: working Python MVP daemon; ~2 s warm end-to-end
  per dictation (EN ≈ 1.98 s, BG ≈ 2.22 s avg); 14/14 tests pass; the Phase 0
  Bulgarian self-correction bug is fixed via a few-shot prompt.
- **ASR sidecar**: localhost OpenAI-compatible `/v1/audio/transcriptions`
  HTTP server wrapping the same STT pipeline, for pluggability into openless
  or any OpenAI-audio-compatible client — `.venv/bin/python -m flow.server`.
- **Phase 3 — done**: personal dictionary. Add names/brands/jargon (EN or BG,
  one per line) to `dictionary.txt` and restart the daemon/sidecar — terms
  bias Whisper decoding (`initial_prompt`) and get their spelling normalized
  during cleanup.
- **Rhotacism compensation — optional accessibility feature**: the cleanup
  prompt can carry a gated speaker-profile block that restores "р"/"r" in
  words Whisper mis-hears when the speaker has rhotacism (р→л/в, r→w/l
  substitutions) — "отволи влатата" → "отвори вратата", "wead the wepowt" →
  "read the report" — while never touching legitimate л/в/w/l words
  ("молив" stays "молив", "walk" stays "walk"). Off by default: enable it
  with `{"speaker_rhotacism": true}` in the app's `settings.json`
  (macOS: `~/Library/Application Support/Flow/`, Windows:
  `%LOCALAPPDATA%\PrivaVox\`) or `FlowConfig(speaker_rhotacism=True)`.

## Layout

```
flow/        the package: config, audio, stt, cleanup, insert, hotkey, __main__
tests/       headless pipeline tests + LLM fixtures
test_audio/  synthetic EN/BG test clips (macOS `say`) + silence
scripts/     Phase 0 benchmark harnesses + release/runtime sync helpers
```
