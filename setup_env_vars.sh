#!/bin/bash
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
cat > $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh << EOF
export MUJOCO_GL=egl
export PYTHONPATH=$(pwd)/dm_overlay:$PYTHONPATH
EOF