#!/bin/bash
# Copy the git-tracked files of the working tree to BlueHive (~/fingercoach).
# BlueHive only accepts password (+ Duo) logins, so open an SSH master connection once
# in your own terminal and keep it alive; this script reuses it:
#   ssh -M -S ~/.ssh/cm-bluehive -fN dzhou9@bluehive3.circ.rochester.edu
#   scripts/bluehive_sync.sh
# Close it with: ssh -S ~/.ssh/cm-bluehive -O exit dzhou9@bluehive3.circ.rochester.edu
# Files deleted locally are not deleted remotely.
set -euo pipefail
HOST=${BLUEHIVE_HOST:-dzhou9@bluehive3.circ.rochester.edu}
SOCKET=${BLUEHIVE_SOCKET:-$HOME/.ssh/cm-bluehive}
cd "$(git rev-parse --show-toplevel)"
# COPYFILE_DISABLE / --no-xattrs keep macOS metadata (._* files, xattrs) out of the archive.
git ls-files -z | COPYFILE_DISABLE=1 tar --null -T - --no-xattrs -czf - |
    ssh -S "$SOCKET" -o BatchMode=yes "$HOST" 'mkdir -p ~/fingercoach/logs && tar -xzf - -C ~/fingercoach'
echo "synced $(git ls-files | wc -l | tr -d ' ') files ($(git rev-parse --short HEAD)) to $HOST:~/fingercoach"
