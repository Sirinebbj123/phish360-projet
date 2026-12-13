# Phish360 - fin du Sprint 2 : tâches 9, 10 et 12 (à lancer depuis la racine du projet, .venv activé)
# Usage :  powershell -ExecutionPolicy Bypass -File .\run_final.ps1
#          powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -From 10    (reprendre à la tâche 10)
param([int]$From = 9)
$ErrorActionPreference = "Continue"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
New-Item -ItemType Directory -Force logs | Out-Null

function Step($n, $title, $cmd) {
    if ($n -lt $From) { Write-Host "-- tâche $n déjà faite, on passe"; return }
    Write-Host "`n===== Tâche $n : $title =====" -ForegroundColor Cyan
    $t0 = Get-Date
    Invoke-Expression "$cmd 2>&1" | Tee-Object -FilePath "logs\tache$n.log"
    if ($LASTEXITCODE -ne 0) { Write-Error "Tâche $n en échec (voir logs\tache$n.log)"; exit 1 }
    Write-Host ("Tâche {0} terminée en {1:N0} min" -f $n, ((Get-Date) - $t0).TotalMinutes) -ForegroundColor Green
}

Step 9  "Fusion des modalités + ablation"     "python src\fusion.py"
Step 10 "Évaluation finale RQ1 / RQ2"         "python src\evaluate_final.py"
Step 12 "Explicabilité et erreurs"            "python src\explain.py --gradcam 6 --tokens 5"
Write-Host "`nTerminé : envoyer results\rapport_sprint2.md et les logs\tache9.log, tache10.log, tache12.log" -ForegroundColor Green
