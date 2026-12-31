# Sourced by the start scripts and the Makefile's setup, from the project folder: sets PYTHON to one that has every
# package the backend imports (backend/env_check.py is the judge).
#
#   1. backend_env/, the project's own virtual environment; if it lacks packages, only those are added
#   2. the system's python3, if it happens to be complete (it is never changed)
#   3. otherwise backend_env/ is created and the requirements are installed into it

VENV_PYTHON="$PWD/backend_env/bin/python"
PYTHON=""

if [ -x "$VENV_PYTHON" ]; then
    if ! "$VENV_PYTHON" -c pass 2>/dev/null; then
        echo "note: backend_env's Python doesn't run (the Python it was made from was moved or removed), so it is being skipped."
        echo "      rebuild it with: python3 -m venv --clear backend_env && backend_env/bin/pip install -r backend/requirements.txt"
    else
        # An environment that predates a dependency is brought up to date: only what is missing is installed,
        # and only into this folder's own virtual environment, never into the system Python
        if ! "$VENV_PYTHON" backend/env_check.py --quiet 2>/dev/null; then
            echo "backend_env is missing packages; installing them..."
            "$VENV_PYTHON" backend/env_check.py --repair --quiet 2>&1 | sed 's/^/      /'
        fi
        if "$VENV_PYTHON" backend/env_check.py --quiet 2>/dev/null; then
            PYTHON="$VENV_PYTHON"
        else
            echo "note: backend_env is still missing packages, so it is being skipped:"
            "$VENV_PYTHON" backend/env_check.py 2>&1 | sed 's/^/      /'
        fi
    fi
elif [ -z "$SETUP" ] && python3 backend/env_check.py --quiet 2>/dev/null; then
    PYTHON=python3
else
    echo "first run: creating backend_env and installing the backend's packages into it (this takes a few minutes)..."
    if python3 -m venv backend_env && "$VENV_PYTHON" -m pip install --disable-pip-version-check -r backend/requirements.txt; then
        PYTHON="$VENV_PYTHON"
    fi
fi

# An environment that couldn't be completed isn't the end of it: the system's python3 may do
if [ -z "$PYTHON" ] && python3 backend/env_check.py --quiet 2>/dev/null; then
    PYTHON=python3
fi
if [ -z "$PYTHON" ]; then
    echo "no Python with the backend's packages was found. python3 has this to say:"
    python3 backend/env_check.py
    echo "install them with: python3 -m venv --clear backend_env && backend_env/bin/pip install -r backend/requirements.txt"
    exit 1
fi
