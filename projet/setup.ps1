# 0. Retire toute les variable d'ewnvironnement actuelle
$env:VIRTUAL_ENV = $null
# 1. Installer uv s'il n'est pas présent
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installation de uv..."
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    # Recharger le PATH dans la session courante
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
}

# 2. Créer un projet minimal si aucun pyproject.toml n'existe
if (-not (Test-Path "pyproject.toml")) {
    uv init --bare
}

# 3. Synchroniser les dépendances du projet sans installer torch/torchvision depuis PyPI
uv sync --no-install-package torch --no-install-package torchvision --no-install-package torchaudio

# 4. Installer PyTorch avec détection automatique du GPU (CUDA / ROCm / XPU / CPU)
uv pip install torch torchvision torchaudio --torch-backend=auto

# 5. Vérifier le matériel détecté
uv run python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"