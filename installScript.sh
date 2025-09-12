#!/bin/sh
# installScript.sh
# Create a Python virtual environment named pyCRTYolo-env, activate it,
# install this project's requirements first, then YOLOv5's, and ensure ffmpeg is installed.

set -e

ENV_NAME="pyCRTYolo-env"
ORIG_DIR=$(pwd)

# Create environment if not exists
if [ ! -d "$ENV_NAME" ]; then
  python3 -m venv "$ENV_NAME"
  echo "Environment $ENV_NAME created."
else
  echo "Environment $ENV_NAME already exists."
fi

# Activate environment (persist only if script is sourced)
. "$ENV_NAME/bin/activate"
echo "Environment $ENV_NAME activated."

echo
echo "To activate the environment again later, run:"
echo "  source $ENV_NAME/bin/activate   # Linux/macOS"
echo "  .\\$ENV_NAME\\Scripts\\activate  # Windows PowerShell/cmd"
echo

# Ensure git
if ! command -v git >/dev/null 2>&1; then
  echo "git not found. Installing with apt..."
  sudo apt update && sudo apt install -y git
else
  echo "git is already installed."
fi

# Upgrade pip and install THIS project's requirements first
echo "Upgrading pip..."
pip install --upgrade pip
echo "Installing local project requirements (from $ORIG_DIR/requirements.txt)..."
pip install -r "$ORIG_DIR/requirements.txt"

# Clone YOLOv5 if needed
if [ ! -d "yolov5" ]; then
  echo "Cloning YOLOv5 repository..."
  git clone https://github.com/ultralytics/yolov5
else
  echo "YOLOv5 repository already exists."
fi

# Install YOLOv5 requirements
cd yolov5
echo "Installing YOLOv5 requirements..."
pip install -r requirements.txt

# Return to project root
cd "$ORIG_DIR"

# Ensure ffmpeg
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg not found. Installing with apt..."
  sudo apt update && sudo apt install -y ffmpeg
else
  echo "ffmpeg is already installed."
fi

echo
echo "Setup complete. Environment: $ENV_NAME"
