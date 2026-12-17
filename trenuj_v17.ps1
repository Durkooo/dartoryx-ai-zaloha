# DartOryx – model v17 (z v15) zameraný na CUDZIE terče, na tvojom PC.
#  • sada zápasov sa rozdelí podľa terča: zapasy_ja (tvoj), cudzi_a, cudzi_b → každý terč má v tréningu
#    vlastný podiel (cudzie sa ukazujú častejšie) a vlastnú kontrolu,
#  • silnejšie úpravy fotiek (iné svetlo, vyváženie bielej, horšia kamera, pohyb) – --aug 2,
#  • oprava: na Windows procesy načítania (workers) nepoužívali nastavenia sigma 1,5 / off3 – teraz áno,
#  • strážca: epocha sa uloží, len ak je celkovo lepšia a ŽIADNY terč neklesne viac ako o svoju toleranciu.
# Spusti v priečinku dartoryx_trening_v13:
#   powershell -ExecutionPolicy Bypass -File .\trenuj_v17.ps1
# Voľby: -Epochy 8  -Davka 6  (pri „out of memory“ daj -Davka 4)
param([int]$Epochy = 8, [int]$Davka = 6)
$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location $PSScriptRoot

if (-not (Test-Path .venv\Scripts\python.exe)) { Write-Host 'Chýba .venv – rozbaľ balík do priečinka dartoryx_trening_v13.' -ForegroundColor Yellow; exit 1 }
foreach ($f in 'modely\v15.pt', 'kod\rozdel_terce.py', 'kod\terce_2026-12-17.json') {
  if (-not (Test-Path $f)) { Write-Host "Chýba $f – rozbaľ balík v17 do dartoryx_trening_v13." -ForegroundColor Yellow; exit 1 }
}
foreach ($f in 'data\moje\tesne', 'data\moje\stare_v3', 'data\hroty\dartpose6') {
  if (-not (Test-Path "$f\images\train")) { Write-Host "Chýba stará sada $f – bez nej by model zabúdal. Napíš mi." -ForegroundColor Yellow; exit 1 }
}
if (-not (Test-Path data\moje\zapasy_2026-12-17) -and -not (Test-Path data\moje\zapasy_ja)) {
  Write-Host 'Chýba data\moje\zapasy_2026-12-17 (sada z balíka v16). Napíš mi.' -ForegroundColor Yellow; exit 1
}
$vpy = (Resolve-Path .venv\Scripts\python.exe).Path
$stamp = Get-Date -Format yyyyMMdd_HHmm
$log = "trening_v17_$stamp.log"

Write-Host '== Rozdelenie zápasov podľa terča ==' -ForegroundColor Cyan
& $vpy -u kod\rozdel_terce.py --root . --sada zapasy_2026-12-17 --mapa kod\terce_2026-12-17.json 2>&1 | Tee-Object -FilePath $log

$cuda = (& $vpy -c "import torch;print(torch.cuda.is_available())") -eq 'True'
$workers = if ($cuda) { 4 } else { 0 }
if (Test-Path modely\ms) { Move-Item modely\ms "modely\ms_pred_v17_$stamp" -Force }
Copy-Item modely\v15.pt modely\aktualny.pt -Force
Write-Host "== Model v17 z v15: $Epochy epoch, dávka $Davka, $(if ($cuda) {'grafická karta'} else {'procesor (pomalé)'}) ==" -ForegroundColor Cyan
& $vpy -u kod\kolo_ms.py --root . --ver v17 --epochs $Epochy --batch $Davka --lr 8e-5 --aug 2 --max-drop 0.02 --eval-sizes 512,640,832 --workers $workers 2>&1 | Tee-Object -FilePath $log -Append

Write-Host ''
if (Test-Path modely\ms\dartoryx_kp_v17_640.onnx) {
  Write-Host 'HOTOVO – v17 je lepší. Zabaľ do jedného zipu a pošli mi: priečinok modely\ms a súbor' $log -ForegroundColor Green
} else {
  Write-Host 'v17 sa nezlepšil bez zabúdania – ostáva v15. Pošli mi len súbor' $log -ForegroundColor Yellow
}
Start-Process explorer.exe (Resolve-Path .).Path
