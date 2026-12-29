#Requires -Version 5.1
# PrivaVox uninstaller for Windows 10/11 — double-click "Uninstall-PrivaVox.bat".
# Removes: the running app, the runtime at %LOCALAPPDATA%\PrivaVox (code, venv,
# settings, log, icons), and the Start Menu + Startup shortcuts. The personal
# dictionary and recordings stay in place unless their deletion is asked for (a
# new installation finds them). Leaves Ollama and uv installed (shared system
# tools). Optionally removes AI models, only the ones picked by name.
#
# Keep this file UTF-8 WITH BOM: PowerShell 5.1 reads Cyrillic wrong without it
# and stops with syntax errors.
$ErrorActionPreference = 'Stop'
$ProgressPreference    = 'SilentlyContinue'

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

$AppDir   = Join-Path $env:LOCALAPPDATA 'PrivaVox'
# преди триенето на настройките: езикът на приложението и избраният модел
$settings = $null
try { $settings = Get-Content (Join-Path $AppDir 'settings.json') -Raw -Encoding UTF8 | ConvertFrom-Json } catch { $settings = $null }

# Двуезичен избор на текст, както в инсталатора; езикът е този на приложението.
function T { param([string]$bg, [string]$en) if ($settings.ui_language -eq 'en') { $en } else { $bg } }

function Write-Step { param($t) Write-Host ''; Write-Host '==> ' -ForegroundColor Cyan -NoNewline; Write-Host $t }
function Write-Ok   { param($t) Write-Host '    ' -NoNewline; Write-Host "OK $t" -ForegroundColor Green }
function Write-Warn { param($t) Write-Host "    (!) $t" -ForegroundColor Yellow }

# Тихо извикване на външна програма (защо е нужно — виж Install-PrivaVox.ps1).
function Invoke-Quiet {
    param([Parameter(Mandatory)][string]$File, [string[]]$Arguments = @())
    $ErrorActionPreference = 'Continue'
    try { & $File @Arguments *> $null; return $LASTEXITCODE } catch { return 1 }
}
function Invoke-QuietOut {
    param([Parameter(Mandatory)][string]$File, [string[]]$Arguments = @())
    $ErrorActionPreference = 'Continue'
    try { return @(& $File @Arguments 2>$null) } catch { return @() }
}

# Процесите на работещия PrivaVox (същата функция е в Install-PrivaVox.ps1).
function Get-PrivaVoxProcess {
    $venvPrefix = (Join-Path $AppDir 'venv') + '\'
    $python = @(Get-CimInstance Win32_Process -Filter "Name='pythonw.exe' OR Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match '-m\s+"?flow\.app' })
    $ours = @($python | Where-Object {
        $_.ExecutablePath -and $_.ExecutablePath.StartsWith($venvPrefix, [StringComparison]::OrdinalIgnoreCase) })
    $ids = @($ours | ForEach-Object { $_.ProcessId })
    return @($python | Where-Object { ($ids -contains $_.ProcessId) -or ($ids -contains $_.ParentProcessId) })
}

# Последният бутон е default (Enter); X/Esc връща първия. С -Safe и двете дават
# посочения бутон.
function Show-Dialog {
    param([string]$Message, [string[]]$Buttons = @('OK'), [switch]$Caution, [string]$Safe)
    $f = New-Object System.Windows.Forms.Form
    $f.Text = (T 'PrivaVox — деинсталиране' 'PrivaVox — uninstall')
    $f.Font = New-Object System.Drawing.Font('Segoe UI', 9.75)
    $f.FormBorderStyle = 'FixedDialog'; $f.MaximizeBox = $false; $f.MinimizeBox = $false
    $f.StartPosition = 'CenterScreen'; $f.TopMost = $true
    $pic = New-Object System.Windows.Forms.PictureBox
    $pic.Size = New-Object System.Drawing.Size(32, 32)
    $pic.Location = New-Object System.Drawing.Point(18, 20)
    if ($Caution) { $pic.Image = [System.Drawing.SystemIcons]::Warning.ToBitmap() }
    else          { $pic.Image = [System.Drawing.SystemIcons]::Information.ToBitmap() }
    $f.Controls.Add($pic)
    $lbl = New-Object System.Windows.Forms.Label
    $lbl.AutoSize = $true; $lbl.MaximumSize = New-Object System.Drawing.Size(400, 0)
    $lbl.Location = New-Object System.Drawing.Point(62, 20); $lbl.Text = $Message
    $f.Controls.Add($lbl)
    $pool = @([System.Windows.Forms.DialogResult]::No, [System.Windows.Forms.DialogResult]::Yes, [System.Windows.Forms.DialogResult]::Retry)
    $btns = @()
    for ($i = 0; $i -lt $Buttons.Count; $i++) {
        $b = New-Object System.Windows.Forms.Button
        $b.Text = $Buttons[$i]; $b.DialogResult = $pool[$i]
        $w = [System.Windows.Forms.TextRenderer]::MeasureText($b.Text, $f.Font).Width + 28
        if ($w -lt 88) { $w = 88 }
        $b.Size = New-Object System.Drawing.Size($w, 27); $btns += $b; $f.Controls.Add($b)
    }
    $f.AcceptButton = $btns[-1]; $f.CancelButton = $btns[0]
    if ($Safe) {
        $safeBtn = $btns[[array]::IndexOf($Buttons, $Safe)]
        $f.AcceptButton = $safeBtn; $f.CancelButton = $safeBtn
    }
    $tw = $lbl.PreferredSize.Width; $th = $lbl.PreferredSize.Height
    $cw = 62 + $tw + 24; if ($cw -lt 360) { $cw = 360 }
    $bh = $th; if ($bh -lt 34) { $bh = 34 }
    $by = 20 + $bh + 18; $x = $cw - 12
    for ($i = $btns.Count - 1; $i -ge 0; $i--) { $x -= $btns[$i].Width; $btns[$i].Location = New-Object System.Drawing.Point($x, $by); $x -= 8 }
    $f.ClientSize = New-Object System.Drawing.Size($cw, ($by + 27 + 14))
    $r = $f.ShowDialog(); $f.Dispose()
    for ($i = 0; $i -lt $Buttons.Count; $i++) { if ($pool[$i] -eq $r) { return $Buttons[$i] } }
    if ($Safe) { return $Safe }
    return $Buttons[0]
}

# Списък с отметки. Връща номерата на избраните редове; нищо не е отметнато предварително.
function Show-ModelChoice {
    param([string]$Message, [string[]]$Items)
    $f = New-Object System.Windows.Forms.Form
    $f.Text = (T 'PrivaVox — деинсталиране' 'PrivaVox — uninstall')
    $f.Font = New-Object System.Drawing.Font('Segoe UI', 9.75)
    $f.FormBorderStyle = 'FixedDialog'; $f.MaximizeBox = $false; $f.MinimizeBox = $false
    $f.StartPosition = 'CenterScreen'; $f.TopMost = $true
    $lbl = New-Object System.Windows.Forms.Label
    $lbl.AutoSize = $true; $lbl.MaximumSize = New-Object System.Drawing.Size(520, 0)
    $lbl.Location = New-Object System.Drawing.Point(16, 14); $lbl.Text = $Message
    $f.Controls.Add($lbl)
    $list = New-Object System.Windows.Forms.CheckedListBox
    $list.CheckOnClick = $true; $list.IntegralHeight = $false; $list.HorizontalScrollbar = $true
    foreach ($item in $Items) { [void]$list.Items.Add($item) }
    $ly = 14 + $lbl.PreferredSize.Height + 10
    $lh = [Math]::Min($Items.Count, 10) * 22 + 10
    $list.Location = New-Object System.Drawing.Point(16, $ly)
    $list.Size = New-Object System.Drawing.Size(520, $lh)
    $f.Controls.Add($list)
    $keep = New-Object System.Windows.Forms.Button
    $keep.Text = (T 'Запази всички' 'Keep all'); $keep.DialogResult = [System.Windows.Forms.DialogResult]::No
    $delete = New-Object System.Windows.Forms.Button
    $delete.Text = (T 'Изтрий отметнатите' 'Delete checked'); $delete.DialogResult = [System.Windows.Forms.DialogResult]::Yes
    $by = $ly + $lh + 12; $x = 536
    foreach ($b in @($keep, $delete)) {
        $w = [System.Windows.Forms.TextRenderer]::MeasureText($b.Text, $f.Font).Width + 28
        $b.Size = New-Object System.Drawing.Size($w, 27)
        $x -= $w; $b.Location = New-Object System.Drawing.Point($x, $by); $x -= 8
        $f.Controls.Add($b)
    }
    $f.AcceptButton = $keep; $f.CancelButton = $keep
    $f.ClientSize = New-Object System.Drawing.Size(552, ($by + 27 + 14))
    $r = $f.ShowDialog()
    $picked = @($list.CheckedIndices | ForEach-Object { $_ })
    $f.Dispose()
    if ($r -eq [System.Windows.Forms.DialogResult]::Yes) { return $picked }
    return @()
}

Write-Host ''
Write-Host (T '  PrivaVox — деинсталиране' '  PrivaVox — uninstall') -ForegroundColor Magenta

$remove = (T 'Премахни' 'Remove')
$ask = (T "Да премахна ли PrivaVox от този компютър?`r`n`r`nЩе се изтрият: приложението с работната му среда, настройките и логът (%LOCALAPPDATA%\PrivaVox), преките пътища и автостартът.`r`n`r`nЗа личния речник, записите и AI моделите ще те попитам отделно." "Remove PrivaVox from this computer?`r`n`r`nThis deletes: the application with its runtime, the settings and the log (%LOCALAPPDATA%\PrivaVox), the shortcuts and the autostart.`r`n`r`nYou will be asked separately about your personal dictionary, recordings and AI models.")
if ((Show-Dialog -Caution -Message $ask -Buttons (T 'Отказ' 'Cancel'), $remove) -ne $remove) {
    Write-Host (T 'Отказано.' 'Cancelled.'); exit 0
}

# Личните данни остават, освен ако изрично не се поиска изтриването им.
$personal   = @('dictionary.txt', 'recordings')
$recordings = @(Get-ChildItem (Join-Path $AppDir 'recordings\*.wav') -ErrorAction SilentlyContinue).Count
if ((Test-Path (Join-Path $AppDir 'dictionary.txt')) -or $recordings) {
    $delete = (T 'Изтрий и тях' 'Delete them too')
    $keep   = (T 'Запази ги' 'Keep them')
    $ask = (T "Да запазя ли личните ти данни?`r`n`r`n• личният речник (dictionary.txt)`r`n• записани диктовки: {0}`r`n`r`nЗапазени, те остават в %LOCALAPPDATA%\PrivaVox и нова инсталация ги намира сама. Изтрити, не могат да се върнат." "Keep your personal data?`r`n`r`n• your personal dictionary (dictionary.txt)`r`n• recorded dictations: {0}`r`n`r`nIf kept, they stay in %LOCALAPPDATA%\PrivaVox and a new installation finds them. If deleted, they cannot be recovered.") -f $recordings
    if ((Show-Dialog -Caution -Message $ask -Buttons $delete, $keep -Safe $keep) -eq $delete) { $personal = @() }
}

# --- 1. Спри приложението (само нашия Python, не чужди) ---
Write-Step (T 'Спиране на PrivaVox' 'Stopping PrivaVox')
$ids = @(Get-PrivaVoxProcess | ForEach-Object { $_.ProcessId })
# Ollama, пуснат от него, го надживява; спираме го накрая, след моделите
$appOllama = @(Get-CimInstance Win32_Process -Filter "Name='ollama.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $ids -contains $_.ParentProcessId } | ForEach-Object { $_.ProcessId })
foreach ($id in $ids) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }
for ($i = 0; $i -lt 30 -and @(Get-PrivaVoxProcess).Count -gt 0; $i++) { Start-Sleep -Milliseconds 500 }
Write-Ok (T 'Приложението е спряно' 'The application is stopped')

# --- 2. Шорткъти ---
Write-Step (T 'Премахване на преките пътища' 'Removing the shortcuts')
$lnks = @(
    (Join-Path ([Environment]::GetFolderPath('Programs')) 'PrivaVox.lnk'),
    (Join-Path ([Environment]::GetFolderPath('Startup'))  'PrivaVox.lnk')
)
foreach ($l in $lnks) { if (Test-Path $l) { Remove-Item -Force -ErrorAction SilentlyContinue $l } }
Write-Ok (T 'Преките пътища са премахнати' 'The shortcuts are removed')

# --- 3. Работната папка (код, venv, настройки, лог) ---
Write-Step (T 'Премахване на файловете (%LOCALAPPDATA%\PrivaVox)' 'Removing the files (%LOCALAPPDATA%\PrivaVox)')
if (Test-Path $AppDir) {
    try {
        Get-ChildItem -Force $AppDir | Where-Object { $personal -notcontains $_.Name } | Remove-Item -Recurse -Force
        if (@(Get-ChildItem -Force $AppDir).Count -eq 0) { Remove-Item -Force $AppDir }
        Write-Ok (T 'Кодът, настройките и логът са премахнати' 'The code, settings and log are removed')
        if (Test-Path $AppDir) { Write-Ok ((T 'Личният речник и записите са запазени в: {0}' 'Your dictionary and recordings are kept in: {0}') -f $AppDir) }
    } catch {
        [void](Show-Dialog -Caution -Message ((T 'Част от файловете не се изтриха (може PrivaVox още да върви):' 'Some files could not be deleted (PrivaVox may still be running):') + "`r`n`r`n" + $_.Exception.Message + "`r`n`r`n" + (T 'Затвори PrivaVox и пусни деинсталатора отново.' 'Close PrivaVox and run the uninstaller again.')))
        exit 1
    }
} else {
    Write-Ok (T 'Няма какво да се трие (папката липсва)' 'Nothing to delete (the folder is missing)')
}

# --- 4. По избор: AI модели, всеки поименно ---
Write-Step (T 'AI модели' 'AI models')
$models = @()
# моделите за реч, които Install-PrivaVox.ps1 сваля ("small" е вторият)
if ($env:HF_HUB_CACHE) { $hub = $env:HF_HUB_CACHE }
elseif ($env:HF_HOME)  { $hub = Join-Path $env:HF_HOME 'hub' }
else                   { $hub = Join-Path $env:USERPROFILE '.cache\huggingface\hub' }
foreach ($repo in @('deepdml/faster-whisper-large-v3-turbo-ct2', 'Systran/faster-whisper-small')) {
    $dir = Join-Path $hub ('models--' + $repo.Replace('/', '--'))
    if (Test-Path $dir) {
        $gb = (Get-ChildItem $dir -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum / 1GB
        $models += [pscustomobject]@{ Kind = 'speech'; Name = $repo; Path = $dir; Label = ('{0}  —  {1:N1} GB' -f $repo, $gb) }
    }
}
# от Ollama: само избраният в PrivaVox и BgGPT; другите не са негови
if (Get-Command ollama -ErrorAction SilentlyContinue) {
    $chosen = [string]$settings.ollama_model
    if ($chosen -and $chosen -notmatch ':') { $chosen = $chosen + ':latest' }
    foreach ($line in (@(Invoke-QuietOut 'ollama' @('list')) | Select-Object -Skip 1)) {
        $col = @(([string]$line).Trim() -split '\s+')
        if ($col[0] -and ($col[0] -eq $chosen -or $col[0] -match 'bggpt')) {
            $models += [pscustomobject]@{ Kind = 'ollama'; Name = $col[0]; Path = ''; Label = ('{0}  —  {1} {2}' -f $col[0], $col[2], $col[3]) }
        }
    }
}
if ($models.Count -eq 0) {
    Write-Ok (T 'Няма свалени модели' 'No downloaded models')
} else {
    $picked = @(Show-ModelChoice -Items @($models | ForEach-Object { $_.Label }) -Message (T 'Кои AI модели да изтрия, за да освободя място? Други програми също може да ги ползват; неотметнатите остават.' 'Which AI models should be deleted to free up space? Other programs may use them too; the unchecked ones stay.'))
    if ($picked.Count -eq 0) { Write-Ok (T 'Всички модели остават' 'All models are kept') }
    foreach ($n in $picked) {
        $m = $models[$n]
        if ($m.Kind -eq 'ollama') {
            $gone = ((Invoke-Quiet 'ollama' @('rm', $m.Name)) -eq 0)
        } else {
            Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $m.Path
            $gone = -not (Test-Path $m.Path)
        }
        if ($gone) { Write-Ok ((T 'Премахнат: {0}' 'Removed: {0}') -f $m.Name) }
        else       { Write-Warn ((T 'Не се изтри: {0}' 'Could not be deleted: {0}') -f $m.Name) }
    }
}
foreach ($id in $appOllama) {
    $proc = Get-Process -Id $id -ErrorAction SilentlyContinue
    if ($proc -and $proc.ProcessName -eq 'ollama') { [void](Invoke-Quiet 'taskkill.exe' @('/PID', "$id", '/T', '/F')) }
}

[void](Show-Dialog -Message ((T 'PrivaVox е премахнат.' 'PrivaVox is removed.') + "`r`n`r`n" + (T 'Ollama и uv останаха инсталирани — ако не ги ползваш за друго, махни ги от Settings → Apps.' 'Ollama and uv are still installed — if nothing else uses them, remove them from Settings → Apps.')) -Buttons (T 'Готово' 'Done'))
Write-Host ''
Write-Host (T 'Готово! Този прозорец може да се затвори.' 'Done! You can close this window.') -ForegroundColor Green
