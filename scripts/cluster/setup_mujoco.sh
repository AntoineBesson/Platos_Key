#!/bin/bash
#SBATCH --job-name=pkw_mujoco
#SBATCH --output=/home/infres/abesson-24/pkw_jobs/%x_%j.out
#SBATCH --partition=CPU
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=0:30:00
# PointMaze: mujoco-py 2.1 built in user space against the nodes' EGL/GL (no root, no GL headers).
#   cd ~/pkw && sbatch scripts/cluster/setup_mujoco.sh
# Run it once after every `uv sync --extra cu126 --extra wm --extra maze` (a sync reinstalls
# mujoco-py, which drops the builder patch and the compiled extension). Runtime env vars for
# PointMaze jobs: see scripts/cluster/e0.sh.
set -euxo pipefail
module purge; unset PYTHONPATH
export PATH=$HOME/pkw/.venv/bin:$HOME/.local/bin:$PATH UV_NO_SYNC=1
cd ~/pkw
MJ=$HOME/.mujoco; EXTRA=$MJ/pkw_gl; mkdir -p $EXTRA/include/GL $EXTRA/include/X11 $EXTRA/lib
[ -d $MJ/mujoco210 ] || (cd $MJ && curl -sL https://github.com/google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz | tar xz)
# GLEW header (the only GL header mujoco-py EGL shim needs; EGL/KHR headers are vendored)
[ -f $EXTRA/include/GL/glew.h ] || (cd /tmp && curl -sL https://github.com/nigels-com/glew/releases/download/glew-2.1.0/glew-2.1.0.tgz | tar xz glew-2.1.0/include && cp glew-2.1.0/include/GL/*.h $EXTRA/include/GL/)
# eglplatform.h (vendored, old) includes X11 on unix: stub the three types it names.
printf '%s
' '#ifndef PKW_XLIB_STUB' '#define PKW_XLIB_STUB' 'typedef struct _XDisplay Display;'     'typedef unsigned long XID;' 'typedef XID Pixmap;' 'typedef XID Window;' '#endif' > $EXTRA/include/X11/Xlib.h
echo '/* pkw stub */' > $EXTRA/include/X11/Xutil.h
ln -sf /usr/lib64/libEGL.so.1 $EXTRA/lib/libEGL.so; ln -sf /usr/lib64/libGL.so.1 $EXTRA/lib/libGL.so
ln -sf /usr/lib64/libGL.so.1 $EXTRA/lib/libOpenGL.so.0  # no glvnd libOpenGL here; libGL exports the same GL symbols
.venv/bin/python -c "import importlib.util as u; assert u.find_spec('mujoco_py'), 'sync with --extra maze first'"
SITE=$(.venv/bin/python -c "import site; print(site.getsitepackages()[0])")
# Let MUJOCO_PY_NVIDIA_LIB choose the EGL builder (its own probe only knows Ubuntu/docker paths).
grep -q MUJOCO_PY_NVIDIA_LIB $SITE/mujoco_py/builder.py || sed -i "s|^def get_nvidia_lib_dir():|def get_nvidia_lib_dir():\n    if os.environ.get(\"MUJOCO_PY_NVIDIA_LIB\"):\n        return os.environ[\"MUJOCO_PY_NVIDIA_LIB\"]|" $SITE/mujoco_py/builder.py
grep -n "def get_nvidia_lib_dir" -A3 $SITE/mujoco_py/builder.py
export MUJOCO_PY_NVIDIA_LIB=/usr/lib64 C_INCLUDE_PATH=$EXTRA/include LIBRARY_PATH=$EXTRA/lib
export CFLAGS="-DGLEW_NO_GLU -Wno-error=incompatible-pointer-types -Wno-error=int-conversion -Wno-error=implicit-function-declaration"
export LDFLAGS="-L$EXTRA/lib -lEGL -lGL" LD_LIBRARY_PATH=$MJ/mujoco210/bin:$EXTRA/lib:/usr/lib64
.venv/bin/python -c "import mujoco_py; print('mujoco_py ok', mujoco_py.__file__)"
.venv/bin/python scripts/cluster/maze_test.py 2>&1 | grep -vE "Warn|warn" | tail -15
echo JOB_END
