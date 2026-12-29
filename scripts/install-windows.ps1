# PrivaVox — bootstrap инсталатор за Windows (без SmartScreen предупреждение).
#
# Пусни в PowerShell:
#   irm https://github.com/NPashofff/PrivaVox/releases/latest/download/install-windows.ps1 | iex
#
# Стартиран през `iex` (in-process), няма свален .exe/.bat за двоен клик, затова
# SmartScreen „unknown publisher" не се появява. Сваля последното издание,
# премахва Mark-of-the-Web от файловете и пуска истинския инсталатор.
#
# Този файл е UTF-8 БЕЗ BOM (за разлика от другите .ps1): `irm` в PowerShell 5.1
# го чете като Latin-1 и BOM-ът би станал непозната команда на първия ред.
$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072

# Кирилицата, прочетена като Latin-1, се връща обратно до UTF-8 преди показване.
function Show-Text {
    param([string]$Text, [string]$Color = 'Cyan')
    if ('я'.Length -gt 1) {
        $Text = [Text.Encoding]::UTF8.GetString([Text.Encoding]::GetEncoding(28591).GetBytes($Text))
    }
    Write-Host $Text -ForegroundColor $Color
}

$tmp = Join-Path $env:TEMP ('privavox-boot-' + [guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$zip = Join-Path $tmp 'PrivaVox-Windows.zip'

Show-Text '==> Сваляне на последната версия…'
Invoke-WebRequest 'https://github.com/NPashofff/PrivaVox/releases/latest/download/PrivaVox-Windows.zip' -OutFile $zip -UseBasicParsing
Show-Text '==> Разархивиране…'
Expand-Archive -Path $zip -DestinationPath $tmp -Force
# махни Mark-of-the-Web, за да не тропа SmartScreen на .bat/.ps1
Get-ChildItem -Recurse $tmp | Unblock-File -ErrorAction SilentlyContinue

$installer = Join-Path $tmp 'PrivaVox-Windows\Install-PrivaVox.ps1'
if (-not (Test-Path $installer)) {
    Show-Text 'Грешка: инсталаторът липсва в архива.' 'Red'
    return   # `exit` би затворил прозореца, преди да се прочете грешката
}
Show-Text '==> Стартиране на инсталатора…'
# Отделен процес с Bypass, както в Install-PrivaVox.bat: Windows по подразбиране
# не изпълнява .ps1 файлове („running scripts is disabled on this system").
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $installer
