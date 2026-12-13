# Phish360 - lance l'interface web (à exécuter depuis la racine du projet, .venv activé)
# Usage :  powershell -ExecutionPolicy Bypass -File .\lancer_interface.ps1
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
python -c "import streamlit, plotly" 2>$null
if ($LASTEXITCODE -ne 0) { pip install "streamlit>=1.40" "plotly>=5.20" }
streamlit run app\phish360_app.py
