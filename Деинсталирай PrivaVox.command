#!/bin/zsh
# PrivaVox деинсталатор за macOS — двоен клик.
# Премахва: работещото приложение, Flow.app (от /Applications или ~/Applications),
# ~/Library/Application Support/Flow (код, venv, настройки), ~/Library/Logs/Flow.log
# и login item-а. Личният речник и записаните диктовки остават на мястото си,
# освен ако изрично не поискаш и тяхното изтриване (нова инсталация си ги намира).
# По избор маха и AI модели — само посочените поименно.
# Ollama остава инсталиран (споделен инструмент).
set -e
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
APP_SUPPORT="$HOME/Library/Application Support/Flow"
LOG="$HOME/Library/Logs/Flow.log"
HF_HUB="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
# Моделите за реч, които PrivaVox ползва (flow/config.py, flow/platform_darwin/stt_govorbg.py).
SPEECH_MODELS=(
  mlx-community/whisper-large-v3-turbo
  mlx-community/whisper-large-v3-mlx
  sk4l/GovorBG-Parakeet-0.6B-MLX
)

step() { print -P "\n%F{cyan}==>%f %B$1%b" }
ok()   { print -P "    %F{green}✓%f $1" }
warn() { print -r -- "    (!) $1" }
# Двуезичен помощник, както в инсталатора; езикът е този на приложението.
t() { if [[ "$UILANG" == "en" ]]; then print -r -- "$2"; else print -r -- "$1"; fi }
setting() { /usr/bin/plutil -extract "$1" raw -o - "$APP_SUPPORT/settings.json" 2>/dev/null || true }
# ask "въпрос" "Бутон1" ["Бутон2" ...] — последният е default; печата натиснатия; нищо при Esc/грешка.
# Текстът минава като аргумент, не вътре в скрипта: имената не се екранират.
ask() {
  /usr/bin/osascript - "$@" 2>/dev/null <<'OSA' || true
on run argv
  set b to items 2 thru -1 of argv
  return button returned of (display dialog (item 1 of argv) buttons b default button (count of b) with title "PrivaVox" with icon caution)
end run
OSA
}

# --- Спиране на работещото приложение ---
# Само нашият процес: Python-ът от Application Support/Flow, пуснат с -m flow.app.
# С „top" — само родителят; той предава SIGTERM на детето си и го изчаква.
app_pids() {
  ps -axo pid=,ppid=,command= | APP_PY="$APP_SUPPORT/venv/bin/python " awk -v top="$1" '
    { pid = $1; ppid = $2; sub(/^ *[0-9]+ +[0-9]+ +/, "")
      if (index($0, ENVIRON["APP_PY"]) == 1 && / -m flow\.app( |$)/) parent[pid] = ppid }
    END { for (p in parent) if (!top || !(parent[p] in parent)) print p }'
}
# Връща 0, ако нищо не върви накрая. SIGTERM оставя приложението да спре и своя
# Ollama (до ~7 s); KILL е само за заседнал процес.
stop_app() {
  local i
  [[ -z "$(app_pids)" ]] && return 0
  kill -TERM $(app_pids top) 2>/dev/null || true
  for i in {1..${1:-75}}; do
    [[ -z "$(app_pids)" ]] && return 0
    sleep 0.2
  done
  kill -KILL $(app_pids) 2>/dev/null || true
  sleep 0.5
  [[ -z "$(app_pids)" ]]
}

# --- Файловете ---
recordings_count() {
  local found=("$APP_SUPPORT"/recordings/*.wav(N))
  print -r -- $#found
}
# remove_app_support keep|all — „keep" оставя речника и записите.
remove_app_support() {
  [ -d "$APP_SUPPORT" ] || return 0
  if [[ "$1" == "all" ]]; then
    rm -rf "$APP_SUPPORT"
  else
    find "$APP_SUPPORT" -mindepth 1 -maxdepth 1 ! -name dictionary.txt ! -name recordings -exec rm -rf {} +
    rmdir "$APP_SUPPORT" 2>/dev/null || true   # нямало е нищо лично
  fi
}

# --- Моделите ---
speech_model_dir() { print -r -- "$HF_HUB/models--${1//\//--}" }
ollama_up() { curl -s --noproxy '*' --max-time 2 http://localhost:11434/api/version > /dev/null }
# Ollama, пуснат от PrivaVox, спира заедно с него, а `ollama rm` иска сървър.
OLLAMA_TMP=""
start_ollama() {
  command -v ollama > /dev/null || return 1
  ollama_up && return 0
  ollama serve > /dev/null 2>&1 &
  OLLAMA_TMP=$!
  local i
  for i in {1..15}; do ollama_up && return 0; sleep 1; done
  return 1
}
stop_ollama() {
  [[ -n "$OLLAMA_TMP" ]] && kill "$OLLAMA_TMP" 2>/dev/null || true   # може вече да е спрял сам
  OLLAMA_TMP=""
  return 0
}
# Наличните модели, по един на ред: „ollama:таг<TAB>размер" или „hf:репо<TAB>размер".
# От Ollama — само избраният в PrivaVox ($1) и BgGPT; другите не са негови.
list_models() {
  local repo dir
  for repo in $SPEECH_MODELS; do
    dir="$(speech_model_dir "$repo")"
    [ -d "$dir" ] && print -r -- "hf:$repo"$'\t'"$(du -sh "$dir" | awk '{print $1}')"
  done
  ollama ls 2>/dev/null | awk -v m="$1" '
    BEGIN { if (m != "" && m !~ /:/) m = m ":latest" }
    NR > 1 && $1 != "" && ($1 == m || tolower($1) ~ /bggpt/) { print "ollama:" $1 "\t" $3 " " $4 }' || true
}
remove_model() {
  local name="${1#*:}" dir
  if [[ "$1" == ollama:* ]]; then
    ollama rm "$name" > /dev/null 2>&1
  else
    dir="$(speech_model_dir "$name")"
    rm -rf "$dir" "$HF_HUB/.locks/${dir:t}"
  fi
}
# Списък с отметки; печата избраните редове. Нищо не е избрано предварително.
choose_models() {
  /usr/bin/osascript - "$@" 2>/dev/null <<'OSA' || true
on run argv
  set picked to choose from list (items 4 thru -1 of argv) with title "PrivaVox" with prompt (item 1 of argv) OK button name (item 2 of argv) cancel button name (item 3 of argv) with multiple selections allowed and empty selection allowed
  if picked is false then return ""
  set AppleScript's text item delimiters to linefeed
  return picked as text
end run
OSA
}

# ============================ деинсталиране ===================================

UILANG="$(setting ui_language)"
MODEL="$(setting ollama_model)"   # преди триенето на настройките

print -P "%B%F{magenta}"
print -r -- "$(t '  PrivaVox — деинсталиране' '  PrivaVox — uninstall')"
print -P "%f%b"

REMOVE="$(t 'Премахни' 'Remove')"
ANSWER="$(ask "$(t $'Да премахна ли PrivaVox от този Mac?\n\nЩе се изтрият: приложението Flow.app, работната му среда и настройките (~/Library/Application Support/Flow), логът (~/Library/Logs/Flow.log) и автостартът.\n\nЗа личния речник, записите и AI моделите ще те попитам отделно.' $'Remove PrivaVox from this Mac?\n\nThis deletes: the Flow.app application, its runtime and settings (~/Library/Application Support/Flow), the log (~/Library/Logs/Flow.log) and the login item.\n\nYou will be asked separately about your personal dictionary, recordings and AI models.')" "$(t 'Отказ' 'Cancel')" "$REMOVE")"
[[ "$ANSWER" == "$REMOVE" ]] || { echo "$(t 'Отказано.' 'Cancelled.')"; exit 0; }

PERSONAL=keep
RECORDINGS="$(recordings_count)"
if [ -f "$APP_SUPPORT/dictionary.txt" ] || (( RECORDINGS )); then
  DELETE="$(t 'Изтрий и тях' 'Delete them too')"
  ANSWER="$(ask "$(t $'Да запазя ли личните ти данни?\n\n• личният речник (dictionary.txt)\n• записани диктовки: '"$RECORDINGS"$'\n\nЗапазени, те остават в ~/Library/Application Support/Flow и нова инсталация ги намира сама. Изтрити, не могат да се върнат.' $'Keep your personal data?\n\n• your personal dictionary (dictionary.txt)\n• recorded dictations: '"$RECORDINGS"$'\n\nIf kept, they stay in ~/Library/Application Support/Flow and a new installation finds them. If deleted, they cannot be recovered.')" "$DELETE" "$(t 'Запази ги' 'Keep them')")"
  if [[ "$ANSWER" == "$DELETE" ]]; then PERSONAL=all; fi
fi

step "$(t 'Спиране на PrivaVox' 'Stopping PrivaVox')"
if ! stop_app; then
  warn "$(t 'PrivaVox още работи. Излез от него (иконата горе → Спри PrivaVox) и пусни деинсталатора отново.' 'PrivaVox is still running. Quit it (menu bar icon → Quit PrivaVox) and run the uninstaller again.')"
  exit 1
fi
ok "$(t 'Приложението е спряно' 'The application is stopped')"

step "$(t 'Премахване на Flow.app' 'Removing Flow.app')"
for dest in "/Applications/Flow.app" "$HOME/Applications/Flow.app"; do
  if [ -e "$dest" ]; then rm -rf "$dest"; ok "$(t 'премахнато' 'removed'): $dest"; fi
done

step "$(t 'Премахване на login item-а' 'Removing the login item')"
/usr/bin/osascript -e 'tell application "System Events" to delete (every login item whose name is "Flow")' > /dev/null 2>&1 || true
ok "$(t 'login item премахнат (ако е имало)' 'login item removed (if there was one)')"

step "$(t 'Премахване на файловете' 'Removing the files')"
remove_app_support "$PERSONAL"
rm -f "$LOG" "$LOG.1"
ok "$(t 'кодът, настройките и логът са премахнати' 'the code, settings and log are removed')"
if [ -d "$APP_SUPPORT" ]; then ok "$(t 'личният речник и записите са запазени в' 'your dictionary and recordings are kept in'): $APP_SUPPORT"; fi

# по избор: AI моделите
step "$(t 'AI модели' 'AI models')"
start_ollama || true
typeset -A LABEL2MODEL
LABELS=()
for line in ${(f)"$(list_models "$MODEL")"}; do
  label="${${line%%$'\t'*}#*:}  —  ${line#*$'\t'}"
  LABELS+=("$label"); LABEL2MODEL[$label]="${line%%$'\t'*}"
done
if (( ! $#LABELS )); then
  ok "$(t 'няма свалени модели' 'no downloaded models')"
else
  PICKED="$(choose_models "$(t 'Кои AI модели да изтрия, за да освободя място? Отбележи ги (⌘ + клик за няколко). Други програми също може да ги ползват; неотбелязаните остават.' 'Which AI models should be deleted to free up space? Select them (⌘-click for several). Other programs may use them too; the ones you leave out stay.')" "$(t 'Изтрий избраните' 'Delete selected')" "$(t 'Запази всички' 'Keep all')" "${LABELS[@]}")"
  if [[ -z "$PICKED" ]]; then ok "$(t 'всички модели остават' 'all models are kept')"; fi
  for label in ${(f)PICKED}; do
    if remove_model "${LABEL2MODEL[$label]}"; then ok "$(t 'премахнат' 'removed'): $label"
    else warn "$(t 'не се изтри' 'could not be deleted'): $label"; fi
  done
fi
stop_ollama

ask "$(t $'PrivaVox е премахнат.\n\nOllama остана инсталиран — ако не го ползваш за друго: brew uninstall ollama (или го спри с brew services stop ollama).' $'PrivaVox is removed.\n\nOllama is still installed — if nothing else uses it: brew uninstall ollama (or stop it with brew services stop ollama).')" "$(t 'Готово' 'Done')" > /dev/null
print -P "\n%F{green}%B$(t 'Готово!' 'Done!')%b%f $(t 'Този прозорец може да се затвори.' 'You can close this window.')\n"
