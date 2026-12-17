param(
    [int]$MaxSamples = 3000,
    [double]$Eps = 0.15,
    [int]$Steps = 10,
    [int]$AttackBatchSize = 256,
    [int]$Epochs = 8,
    [int]$Patience = 3,
    [double]$LearningRate = 0.0001,
    [int]$AdvRepeat = 4
)

$ErrorActionPreference = "Stop"
$ProjectPath = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonPath = Join-Path $ProjectPath ".venv\Scripts\python.exe"
$TabularBenchPath = Join-Path $ProjectPath ".tools\tabularbench"
$ImageName = "ids-ia-tabularbench:local"

if (-not (Test-Path -LiteralPath $PythonPath)) { throw "Environnement Python introuvable : $PythonPath" }
if (-not (Test-Path -LiteralPath (Join-Path $ProjectPath "data\processed\unsw_nb15_binary.npz"))) { throw "Le dataset préparé n’est pas présent." }

Push-Location $ProjectPath
try {
    Write-Host "1/4 - Sélection d’attaques TCP dans les seules données d’entraînement"
    & $PythonPath -m ids_ia.attacks.select_defense_train_cohort --max-samples $MaxSamples
    if ($LASTEXITCODE -ne 0) { throw "La sélection train-only a échoué (code $LASTEXITCODE)." }

    Write-Host "2/4 - Préparation des contraintes et de l’adaptateur"
    & $PythonPath -m ids_ia.attacks.export_caa_adapter --profile tcp_coherent --cohort train --output artifacts/runs/unsw_nb15_phase3_caa_adapter_train.json
    if ($LASTEXITCODE -ne 0) { throw "L’export de l’adaptateur train-only a échoué (code $LASTEXITCODE)." }

    if (-not (Test-Path -LiteralPath $TabularBenchPath)) { throw "TabularBench absent : $TabularBenchPath" }
    $ImageIds = & docker image ls -q $ImageName
    if ($LASTEXITCODE -ne 0) { throw "Docker n’est pas disponible ou le service n’est pas démarré." }
    if (-not $ImageIds) {
        Write-Host "Construction de l’image TabularBench (une seule fois)"
        & docker build -t $ImageName -f (Join-Path $TabularBenchPath "Dockerfile") $TabularBenchPath
        if ($LASTEXITCODE -ne 0) { throw "La construction de l’image TabularBench a échoué (code $LASTEXITCODE)." }
    }

    Write-Host "3/4 - Génération CAPGD dans Docker, uniquement sur des lignes d’entraînement"
    $Mount = "type=bind,source=$ProjectPath,target=/workspace"
    & docker run --rm --mount $Mount --workdir /workspace --env PYTHONPATH=/workspace/src:/workspace/.tools/tabularbench $ImageName python -m ids_ia.attacks.run_caa_train_augmentation --eps $Eps --steps $Steps --batch-size $AttackBatchSize
    if ($LASTEXITCODE -ne 0) { throw "La génération CAPGD a échoué (code $LASTEXITCODE)." }

    Write-Host "4/4 - Fine-tuning du MLP (CUDA utilisée automatiquement si disponible)"
    & $PythonPath -m ids_ia.defenses.train_adversarial --epochs $Epochs --patience $Patience --learning-rate $LearningRate --adv-repeat $AdvRepeat
    if ($LASTEXITCODE -ne 0) { throw "Le fine-tuning adversarial a échoué (code $LASTEXITCODE)." }

    Write-Host "Terminé. Modèle et rapport :"
    Write-Host "  artifacts/models/unsw_nb15_mlp_adversarial.pt"
    Write-Host "  reports/results/unsw_nb15_mlp_adversarial_training.json"
    Write-Host "Le test officiel reste réservé à l’évaluation finale indépendante."
}
finally { Pop-Location }
