#!/bin/zsh
set -euo pipefail

LABEL="com.wma.tradingbot"

/bin/launchctl bootout "gui/$(id -u)/$LABEL" >/dev/null 2>&1 || true
/bin/launchctl remove "$LABEL" >/dev/null 2>&1 || true
