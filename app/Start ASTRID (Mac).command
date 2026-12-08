#!/bin/bash
# ASTRID for Macs with Apple Silicon. The first start installs what ASTRID needs (a few minutes; it needs the
# internet once); later starts open the window directly. See README.txt.
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ ! -f "$HERE/support/launch.sh" ]; then
    echo "The folder \"support\" is missing next to this file: unzip the whole folder, then open"
    echo "\"Start ASTRID (Mac)\" from the unzipped folder."
    exit 1
fi
exec /bin/bash "$HERE/support/launch.sh"
