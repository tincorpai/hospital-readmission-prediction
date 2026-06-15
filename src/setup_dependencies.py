"""
setup_dependencies.py
--------------------

A reusable utility module for installing dependencies and generating a requirements.txt file
for reproducible ML experiments.

Usage:
    python setup_dependencies.py
"""

import subprocess
import sys
from pathlib import Path

# Dependencies list
# Includes: RandomForest (via scikit-learn), XGBoost, LightGBM, and a Neural Network stack (PyTorch).
DEPENDENCIES = [
    "pandas",
    "numpy",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "xgboost",
    "lightgbm",
    "torch",         # CPU build by default
    "torchvision",   # handy for model utilities; safe to include
    "imbalanced-learn",
    "shap",
    "jupyterlab",
    "streamlit"
]

REQUIREMENTS_CONTENT = """\
pandas>=1.5.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.5.0
seaborn>=0.11.0
xgboost>=1.5.0
lightgbm>=3.3.0
torch>=2.3.0
torchvision>=0.18.0
imbalanced-learn>=0.9.0
shap>=0.41.0
jupyterlab>=3.4.0
streamlit>=1.12.0
"""

def install_dependencies():
    """
    Install all listed dependencies using pip.
    """
    print("## 📦 Installing Dependencies ##")
    for package in DEPENDENCIES:
        print(f"Installing: {package} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])
    print("✅ All dependencies installed successfully.\n")

def create_requirements_txt(output_path: str = "requirements.txt"):
    """
    Creates (or overwrites) a requirements.txt file with pinned versions.
    """
    req_path = Path(output_path)
    req_path.write_text(REQUIREMENTS_CONTENT.strip() + "\n", encoding="utf-8")
    print(f"📝 requirements.txt created at: {req_path.resolve()}\n")

def setup_environment():
    """
    Installs dependencies and generates a requirements.txt file with pinned versions.
    """
    install_dependencies()
    create_requirements_txt()

# Allow direct execution
if __name__ == "__main__":
    setup_environment()
