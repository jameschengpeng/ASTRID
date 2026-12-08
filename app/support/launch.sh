#!/bin/bash
# ASTRID's launcher for Macs with Apple Silicon, started by "Start ASTRID (Mac).command" (bash 3.2, as macOS has).
#
# First start: downloads uv (Astral's installer, one program, checked against the SHA-256 in pins.txt), which
# installs its own Python and the packages pinned in requirements-lock.txt into one folder,
# ~/Library/Application Support/ASTRID; a self-test fits a small synthetic recording and checks the window's parts;
# then the window opens.
# Later starts: the window opens directly (no download, also offline). A new version of the app (other pins, lock,
# launcher or package) sets up a fresh environment once, from uv's cache.
# Nothing outside that folder changes: no administrator rights, no PATH or shell settings, any other Python
# (including the system's python3) is left alone and never called. Deleting the folder uninstalls everything.
#
# For tests: ASTRID_APP_HOME sets another folder; ASTRID_LAUNCH=smoke runs the window's smoke test instead of
# opening it, ASTRID_LAUNCH=none stops before opening it.

set -u
SUPPORT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_HOME="${ASTRID_APP_HOME:-$HOME/Library/Application Support/ASTRID}"
LOG_DIR="$APP_HOME/logs"
mkdir -p "$LOG_DIR" || { echo "ASTRID could not create $LOG_DIR"; exit 1; }
LOG="$LOG_DIR/setup-$(date +%Y%m%d-%H%M%S).log"
LOCK_DIR="$APP_HOME/setup.lock"
HOLD_LOCK=0

say() { echo "$*"; echo "$(date +%H:%M:%S) $*" >> "$LOG"; }
fail() {
    say ""
    say "ASTRID could not be set up: $*"
    say "The messages are saved in $LOG"
    [ "$HOLD_LOCK" = 1 ] && rm -rf "$LOCK_DIR"
    exit 1
}
pin() { grep -E "^$1=" "$SUPPORT/pins.txt" | head -n 1 | cut -d= -f2- | tr -d '\r'; }
# runs a program, shows its messages and saves them in the log; its exit code
logged() {
    echo "  > $*" >> "$LOG"
    "$@" 2>&1 | tee -a "$LOG"
    return "${PIPESTATUS[0]}"
}

# --------------------------------------------------------------------------------------------- a clean start
# settings of other Python installations would reach ASTRID's Python and its window: they are cleared, on every
# start; of uv's own settings, only those for package indexes and certificates are kept
unset PYTHONHOME PYTHONPATH PYTHONSTARTUP PYTHONEXECUTABLE PYTHONUSERBASE VIRTUAL_ENV CONDA_PREFIX \
      TCL_LIBRARY TK_LIBRARY TIX_LIBRARY
for v in $(env | sed -n 's/^\(UV_[A-Za-z0-9_]*\)=.*/\1/p'); do
    case "$v" in
        UV_INDEX*|UV_DEFAULT_INDEX|UV_EXTRA_INDEX_URL|UV_INSECURE_HOST|UV_HTTP_TIMEOUT|UV_SYSTEM_CERTS|UV_NATIVE_TLS) ;;
        *) unset "$v" ;;
    esac
done

# --------------------------------------------------------------------------------------------- this Mac
[ "$(uname -s)" = "Darwin" ] || fail "this launcher is for macOS."
[ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = "1" ] \
    || fail "ASTRID's app needs a Mac with Apple Silicon (M1 or later)."
MACOS="$(sw_vers -productVersion)"
[ "${MACOS%%.*}" -ge "$(pin MIN_MACOS)" ] || fail "ASTRID needs macOS $(pin MIN_MACOS) or later; this Mac has $MACOS."
for k in UV_VERSION UV_URL_MACOS UV_SHA256_MACOS PYTHON_MACOS; do
    [ -n "$(pin $k)" ] || fail "pins.txt has no $k."
done

# --------------------------------------------------------------------------------------------- what to install
LOCK="$SUPPORT/requirements-lock.txt"
WHEEL="$(ls "$SUPPORT"/astrid_demix-*.whl 2>/dev/null | head -n 1)"
if [ -n "$WHEEL" ]; then
    PACKAGE="$WHEEL"
    FILES=("$WHEEL")
else
    # a copy of the repository (a clone or its zip): the package is two folders up
    REPO="$(cd "$SUPPORT/../.." && pwd)"
    [ -f "$REPO/pyproject.toml" ] \
        || fail "the package is missing. Unzip the whole folder, then start ASTRID from the unzipped folder."
    PACKAGE="$REPO"
    FILES=("$REPO/pyproject.toml")
    while IFS= read -r f; do FILES+=("$f"); done < <(find "$REPO/src/astrid" -name '*.py' | LC_ALL=C sort)
fi
# the environment's key: what it was built from (the pins, the lock, this script, the package)
PARTS="$(for f in "$SUPPORT/pins.txt" "$LOCK" "$SUPPORT/launch.sh" "${FILES[@]}"; do
    printf '%s %s\n' "${f##*/}" "$(shasum -a 256 < "$f" | cut -d' ' -f1)"
done)"
KEY="$(printf '%s' "$PARTS" | shasum -a 256 | cut -c1-16)"
ENV_DIR="$APP_HOME/envs/$KEY"
PY="$ENV_DIR/bin/python"
STAMP="$ENV_DIR/astrid-ready.txt"
# matplotlib's settings and font cache of the environment's own, apart from other matplotlib installations
export MPLCONFIGDIR="$ENV_DIR/matplotlib"

open_window() {
    export ASTRID_APP_HOME="$APP_HOME"
    case "${ASTRID_LAUNCH:-}" in
        smoke)
            logged "$PY" -m astrid.gui --smoke-test "$APP_HOME/smoke" || fail "the window's smoke test failed."
            say "The window's smoke test passed."
            exit 0 ;;
        none)
            exit 0 ;;
    esac
    say "Opening the ASTRID window..."
    logged "$PY" -I "$SUPPORT/open_window.py" || fail "the ASTRID window did not start (its messages are above)."
    say "The ASTRID window is open. You can close this Terminal window."
}

# --------------------------------------------------------------------------------------------- later starts
if [ -f "$STAMP" ] && [ -x "$PY" ]; then
    say "ASTRID is set up ($ENV_DIR)."
    open_window
    exit 0
fi

# --------------------------------------------------------------------------------------------- the first start
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
    if [ -n "$(find "$LOCK_DIR" -maxdepth 0 -mmin -30 2>/dev/null)" ]; then
        say "ASTRID is being set up by another start. Wait until that window has finished, then start ASTRID again."
        say "(If no other window is setting ASTRID up, delete the folder $LOCK_DIR and start again.)"
        exit 1
    fi
    rm -rf "$LOCK_DIR"
    mkdir "$LOCK_DIR" || fail "could not create $LOCK_DIR."
fi
HOLD_LOCK=1
say "Setting up ASTRID. This happens once (and again after an update): it downloads about 150 MB and takes a"
say "few minutes. Everything goes into $APP_HOME."
say ""

# uv and the download go through this Mac's proxy, if it has one (uv and curl read only HTTPS_PROXY)
if [ -z "${HTTPS_PROXY:-}${https_proxy:-}${ALL_PROXY:-}" ]; then
    SC="$(scutil --proxy 2>/dev/null)"
    if echo "$SC" | grep -q "HTTPSEnable : 1"; then
        PROXY_HOST="$(echo "$SC" | awk '/HTTPSProxy :/ {print $3}')"
        PROXY_PORT="$(echo "$SC" | awk '/HTTPSPort :/ {print $3}')"
        if [ -n "$PROXY_HOST" ]; then
            PROXY="http://$PROXY_HOST${PROXY_PORT:+:$PROXY_PORT}"
            export HTTPS_PROXY="$PROXY" HTTP_PROXY="$PROXY" https_proxy="$PROXY" http_proxy="$PROXY"
            say "Using this Mac's proxy, $PROXY_HOST${PROXY_PORT:+:$PROXY_PORT}"
        fi
    fi
fi

UV_VERSION="$(pin UV_VERSION)"
UV_DIR="$APP_HOME/uv/$UV_VERSION"
UV="$UV_DIR/uv"
if [ -x "$UV" ] && ! "$UV" --version >/dev/null 2>&1; then
    rm -rf "$UV_DIR"                                       # a broken earlier download
fi
if [ ! -x "$UV" ]; then
    say "Step 1 of 4: downloading uv $UV_VERSION, the installer (about 20 MB)"
    DOWNLOAD="$APP_HOME/download"
    rm -rf "$DOWNLOAD"
    mkdir -p "$DOWNLOAD"
    curl --fail --location --silent --show-error --connect-timeout 20 --retry 3 -o "$DOWNLOAD/uv.tar.gz" \
        "$(pin UV_URL_MACOS)" || fail "the download of uv failed. Check the internet connection and start ASTRID again."
    GOT="$(shasum -a 256 "$DOWNLOAD/uv.tar.gz" | cut -d' ' -f1)"
    [ "$GOT" = "$(pin UV_SHA256_MACOS)" ] \
        || fail "the downloaded uv is not the expected file (its SHA-256 is $GOT). Start ASTRID again; if this repeats, the download is being changed on its way."
    tar -xzf "$DOWNLOAD/uv.tar.gz" -C "$DOWNLOAD" || fail "uv's download could not be unpacked."
    mkdir -p "$UV_DIR"
    mv "$DOWNLOAD/uv-aarch64-apple-darwin/uv" "$UV" || fail "uv is not where the download should have put it."
    rm -rf "$DOWNLOAD"
else
    say "Step 1 of 4: uv $UV_VERSION is already here"
fi

# uv works only inside the app's folder, with its own Python, whatever this Mac's settings
export UV_PYTHON_INSTALL_DIR="$APP_HOME/python"
export UV_CACHE_DIR="$APP_HOME/cache"
export UV_NO_CONFIG=1
export UV_MANAGED_PYTHON=1
export UV_PYTHON_DOWNLOADS=automatic

run_uv() {
    local what="$1"
    shift
    say "$what"
    logged "$UV" "$@" && return 0
    if [ -z "${UV_SYSTEM_CERTS:-}" ]; then
        say "  Trying again with this Mac's own certificates (needed on some institutional networks)"
        export UV_SYSTEM_CERTS=1
        logged "$UV" "$@" && return 0
    fi
    fail "$(echo "$what" | sed 's/^ *//') did not work (uv's messages are above). Check the internet connection and start ASTRID again."
}

run_uv "Step 2 of 4: installing Python (about 20 MB)" python install "$(pin PYTHON_MACOS)" --no-bin
rm -rf "$ENV_DIR"
run_uv "Step 3 of 4: making ASTRID's environment" venv "$ENV_DIR" --python "$(pin PYTHON_MACOS)" --quiet
run_uv "            installing the packages (about 110 MB)" pip sync --python "$PY" "$LOCK"
run_uv "            installing ASTRID" pip install --python "$PY" --no-deps --reinstall-package astrid-demix "$PACKAGE"

say "Step 4 of 4: checking the installation on a small synthetic recording (about a minute)"
export ASTRID_APP_HOME="$APP_HOME"
logged "$PY" -m astrid.gui --self-test || fail "the self-test failed (its message is above)."

{ echo "set up $(date) from:"; echo "$PARTS"; } > "$STAMP"
# the app's own "astrid" command, for the command lines the window writes (it follows updates)
printf '#!/bin/bash\nexec "$(dirname "$0")/envs/%s/bin/python" -m astrid "$@"\n' "$KEY" > "$APP_HOME/astrid"
chmod +x "$APP_HOME/astrid"
for old in "$APP_HOME"/envs/*; do
    name="${old##*/}"
    if [ -d "$old" ] && [ "$old" != "$ENV_DIR" ] && echo "$name" | grep -qE '^[0-9a-f]{16}$'; then
        rm -f "$old/astrid-ready.txt"
        rm -rf "$old"
    fi
done
rm -rf "$LOCK_DIR"
HOLD_LOCK=0
say ""
say "ASTRID is set up. From now on, \"Start ASTRID (Mac)\" opens the window directly."
open_window
exit 0
