#!/usr/bin/env bash
set -euo pipefail

SPEC_DIR="$(cd "$(dirname "$0")" && pwd)"
TLA_JAR="${TLA_JAR:-$HOME/.cache/tla/tla2tools.jar}"

if [[ ! -f "$TLA_JAR" ]]; then
    echo "Downloading tla2tools.jar to $TLA_JAR..."
    mkdir -p "$(dirname "$TLA_JAR")"
    curl -fsSL -o "$TLA_JAR" https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar
fi

run_tlc() {
    local cfg="$1"
    local tla="$2"
    java -XX:+UseParallelGC -cp "$TLA_JAR" tlc2.TLC -workers auto -cleanup -metadir /tmp/tlc_meta -config "$cfg" "$tla"
}

echo "=== 1. RollupProtocol (fixed: UseDedupFix=TRUE) ==="
run_tlc "$SPEC_DIR/RollupProtocol_fixed.cfg" "$SPEC_DIR/RollupProtocol.tla"

echo ""
echo "=== 2. DayNightExposure (hysteresis + watchdog safety) ==="
run_tlc "$SPEC_DIR/DayNightExposure.cfg" "$SPEC_DIR/DayNightExposure.tla"
