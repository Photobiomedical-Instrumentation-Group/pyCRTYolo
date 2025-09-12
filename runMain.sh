#!/bin/sh
# runMain.sh
# Activate pyCRTYolo-env and run mainprocess.py with passed arguments

ENV_NAME="pyCRTYolo-env"

# Check if environment exists
if [ ! -d "$ENV_NAME" ]; then
  echo "Environment $ENV_NAME not found. Run installScript.sh first."
  exit 1
fi

# Activate environment
. "$ENV_NAME/bin/activate"

# Run mainprocess.py with forwarded arguments
python mainprocess.py "$@"
