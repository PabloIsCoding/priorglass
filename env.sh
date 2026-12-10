#!/usr/bin/env bash
# Source in Bash. Resolve paths from this file so callers can use any working directory.
_priorglass_root=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || return 1
export XDG_CACHE_HOME="$_priorglass_root/.cache"
unset _priorglass_root

export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export UV_PYTHON_INSTALL_DIR="$XDG_CACHE_HOME/uv-python"
export UV_PYTHON_BIN_DIR="$XDG_CACHE_HOME/bin"
export PLAYWRIGHT_BROWSERS_PATH="$XDG_CACHE_HOME/ms-playwright"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export ARVIZ_DATA="$XDG_CACHE_HOME/arviz"
export TMPDIR="$XDG_CACHE_HOME/tmp"
mkdir -p -m 700 -- "$TMPDIR" || return 1

# Preserve caller-supplied PyTensor settings, including an explicit compilation directory.
case ",${PYTENSOR_FLAGS-}," in
    *,base_compiledir=*|*,compiledir=*) ;;
    *) export PYTENSOR_FLAGS="${PYTENSOR_FLAGS:+$PYTENSOR_FLAGS,}base_compiledir=$XDG_CACHE_HOME/pytensor" ;;
esac
