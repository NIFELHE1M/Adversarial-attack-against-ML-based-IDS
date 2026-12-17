param(
    [ValidateSet("tcp_header", "tcp_coherent", "relaxed_numeric")]
    [string]$Profile = "tcp_coherent",
    [double]$Eps = 0.15,
    [int]$Steps = 30,
    [int]$Generations = 20,
    [int]$Offsprings = 20,
    [int]$Jobs = 2
)

$ErrorActionPreference = "Stop"
$ProjectPath = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonPath = Join-Path $ProjectPath ".venv\Scripts\python.exe"
$ToolRoot = Join-Path $ProjectPath ".tools"
$TabularBenchPath = Join-Path $ToolRoot "tabularbench"
$ImageName = "ids-ia-tabularbench:local"

if (-not (Test-Path -LiteralPath $PythonPath)) {
    throw "Environnement du projet introuvable : $PythonPath"
}

Push-Location $ProjectPath
try {
    & $PythonPath -m ids_ia.attacks.select_mlp_main_cohort
    if ($LASTEXITCODE -ne 0) {
        throw "La sélection du cohort principal MLP a échoué (code $LASTEXITCODE)."
    }

    & $PythonPath -m ids_ia.attacks.export_caa_adapter --profile $Profile --cohort main
    if ($LASTEXITCODE -ne 0) {
        throw "L’export de l’adaptateur MLP a échoué (code $LASTEXITCODE)."
    }

    if (-not (Test-Path -LiteralPath $TabularBenchPath)) {
        New-Item -ItemType Directory -Path $ToolRoot -Force | Out-Null
        & git clone --depth 1 https://github.com/serval-uni-lu/tabularbench.git $TabularBenchPath
        if ($LASTEXITCODE -ne 0) {
            throw "Le téléchargement du dépôt TabularBench a échoué (code $LASTEXITCODE)."
        }
    }

    & docker build -t $ImageName -f (Join-Path $TabularBenchPath "Dockerfile") $TabularBenchPath
    if ($LASTEXITCODE -ne 0) {
        throw "La construction de l’environnement TabularBench a échoué (code $LASTEXITCODE)."
    }

    $Mount = "type=bind,source=$ProjectPath,target=/workspace"
    & docker run --rm --mount $Mount --workdir /workspace --env PYTHONPATH=/workspace/src:/workspace/.tools/tabularbench $ImageName python -m ids_ia.attacks.run_caa_mlp --cohort main --eps $Eps --steps $Steps --generations $Generations --offsprings $Offsprings --jobs $Jobs
    if ($LASTEXITCODE -ne 0) {
        throw "L’évaluation principale MLP a échoué (code $LASTEXITCODE)."
    }

    & $PythonPath -m ids_ia.evaluation.plot_phase2_mlp --profile $Profile
    if ($LASTEXITCODE -ne 0) {
        throw "La génération des graphiques Phase 2 a échoué (code $LASTEXITCODE)."
    }
}
finally {
    Pop-Location
}
