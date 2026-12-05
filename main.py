"""AquaVision CLI & Application Launcher
"""

import sys
import subprocess
from pathlib import Path

def main():
    workspace = Path(__file__).resolve().parent
    venv_streamlit = workspace / ".venv" / "Scripts" / "streamlit.exe"
    app_file = workspace / "app" / "streamlit_app.py"

    if not app_file.exists():
        print(f"Error: {app_file} not found.")
        sys.exit(1)

    print("==================================================")
    print("           Launching AquaVision Web UI            ")
    print("==================================================")
    print("Classification Modes:")
    print("  - Enhanced image classification: FUnIE-GAN V2 + cleaned EfficientNet-B0")
    print("  - Direct image classification: cleaned EfficientNet-B0")
    print(f"App Target: {app_file}")
    print("--------------------------------------------------")

    cmd = [
        str(venv_streamlit) if venv_streamlit.exists() else "streamlit",
        "run",
        str(app_file),
        "--server.headless", "false"
    ]

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nAquaVision application stopped.")

if __name__ == "__main__":
    main()
