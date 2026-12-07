# 0. Nettoyer l'environnement actuel et supprimer l'ancien .venv corrompu
$env:VIRTUAL_ENV = $null
$env:PYTHONPATH = $null
$env:PYTHONHOME = $null

if (Test-Path ".venv") {
    Remove-Item -Recurse -Force .venv
}

# 1. Installer uv s'il n'est pas présent
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installation de uv..."
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
}

# 2. Télécharger un Python propre géré par uv (évite C:\Apps\Python)
uv python install 3.12

# 3. Créer un projet minimal si aucun pyproject.toml n'existe
if (-not (Test-Path "pyproject.toml")) {
    uv init --bare --python 3.12
}

# 4. Créer le .venv avec ce Python propre et synchroniser les dépendances
uv sync --python 3.12 --python-preference only-managed --no-install-package torch --no-install-package torchvision --no-install-package torchaudio

# 5. Installer PyTorch avec détection automatique du GPU
uv pip install torch torchvision torchaudio --torch-backend=auto

# 6. Vérifier le matériel détecté
uv run --python-preference only-managed python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
