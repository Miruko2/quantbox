#!/usr/bin/env bash
# One-time root installer for the atomic release helper and trusted unit bundle.
# It saves the legacy units but does not deploy code, daemon-reload, restart or
# enable services. The first release switch activates the new unit bundle.
set -Eeuo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELPER=${1:-${SRC_DIR}/quantbox-release}
SUDOERS=${2:-${SRC_DIR}/quantbox-release.sudoers}
STATE=/var/lib/quantbox
BUNDLES=${STATE}/unit-bundles
LEGACY=${STATE}/unit-backups/legacy

UNITS=(
  quantbox-dashboard.service
  quantbox-exec-bootstrap.service
  quantbox-exec-watch.service
  quantbox-ashare-trigger.service
  quantbox-ashare-trigger.timer
  quantbox-exec-audit.service
  quantbox-exec-audit.timer
  quantbox-data-contract.service
  quantbox-data-contract.timer
  quantbox-strict-replay.service
  quantbox-strict-replay.timer
  quantbox-trading-calendar.service
  quantbox-trading-calendar.timer
  quantbox-corpus-maintenance.service
  quantbox-corpus-maintenance.timer
  quantbox-oi-collect.service
  quantbox-oi-collect.timer
  quantbox-liquidation-collect.service
  quantbox-liquidation-collect.timer
  quantbox-rubik-stats-collect.service
  quantbox-rubik-stats-collect.timer
  quantbox-binance-liq-watch.service
  quantbox-binance-liq-audit.service
  quantbox-binance-liq-audit.timer
  quantbox-okx-micro-watch.service
  quantbox-okx-micro-audit.service
  quantbox-okx-micro-audit.timer
  quantbox-okx-micro-universe-watch.service
  quantbox-okx-micro-universe-audit.service
  quantbox-okx-micro-universe-audit.timer
  quantbox-taker-shadow-status.service
  quantbox-taker-shadow-status.timer
  quantbox-market-brief.service
  quantbox-market-brief.timer
  quantbox-perp-refresh.service
  quantbox-perp-refresh.timer
  quantbox-paper-trading.service
  quantbox-paper-trading.timer
)

if [[ ${EUID} -ne 0 ]]; then
  echo "error: run once as root" >&2
  exit 1
fi
id quantops >/dev/null 2>&1 || { echo "error: quantops user missing" >&2; exit 1; }
id quantbox >/dev/null 2>&1 || { echo "error: quantbox service user missing" >&2; exit 1; }
[[ -f ${HELPER} && -f ${SUDOERS} ]] || { echo "error: helper/sudoers source missing" >&2; exit 1; }
for unit in "${UNITS[@]}"; do
  [[ -f ${SRC_DIR}/${unit} ]] || { echo "error: unit source missing: ${unit}" >&2; exit 1; }
done

install -d -o root -g root -m 0755 "${STATE}" "${BUNDLES}" "${STATE}/unit-backups"
install -d -o quantops -g quantops -m 0750 "${STATE}/incoming"

# Capture the original active units once so the first migration can roll back.
# A root-owned absence marker is equally important: newly introduced units
# must be stopped/removed when rolling back to a layout that never had them.
record_legacy_unit() {
  local destination=$1 unit=$2 marker=${1}/.absent-${2}
  if [[ -f /etc/systemd/system/${unit} && ! -L /etc/systemd/system/${unit} ]]; then
    install -o root -g root -m 0644 "/etc/systemd/system/${unit}" "${destination}/${unit}"
  else
    install -o root -g root -m 0644 /dev/null "${marker}"
  fi
}

if [[ ! -d ${LEGACY} ]]; then
  legacy_stage=${STATE}/unit-backups/.legacy-staging-$$
  rm -rf -- "${legacy_stage}"
  install -d -o root -g root -m 0755 "${legacy_stage}"
  for unit in "${UNITS[@]}"; do
    record_legacy_unit "${legacy_stage}" "${unit}"
  done
  mv -- "${legacy_stage}" "${LEGACY}"
else
  for unit in "${UNITS[@]}"; do
    if [[ ! -f ${LEGACY}/${unit} && ! -f ${LEGACY}/.absent-${unit} ]]; then
      record_legacy_unit "${LEGACY}" "${unit}"
    fi
  done
fi

bundle_stage=${BUNDLES}/.staging-$$
rm -rf -- "${bundle_stage}"
install -d -o root -g root -m 0755 "${bundle_stage}"
for unit in "${UNITS[@]}"; do
  install -o root -g root -m 0644 "${SRC_DIR}/${unit}" "${bundle_stage}/${unit}"
done
bundle_hash=$(/usr/bin/python3 - "${bundle_stage}" "${UNITS[@]}" <<'PY'
import hashlib
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
h = hashlib.sha256()
for name in sys.argv[2:]:
    h.update(name.encode("utf-8") + b"\0")
    h.update((root / name).read_bytes())
    h.update(b"\0")
print(h.hexdigest())
PY
)
bundle_final=${BUNDLES}/${bundle_hash}
if [[ ! -d ${bundle_final} ]]; then
  mv -- "${bundle_stage}" "${bundle_final}"
else
  rm -rf -- "${bundle_stage}"
fi
bundle_link=${BUNDLES}/release
bundle_link_tmp=${BUNDLES}/.release-new-$$
ln -s "${bundle_hash}" "${bundle_link_tmp}"
mv -Tf -- "${bundle_link_tmp}" "${bundle_link}"
printf '%s\n' "${bundle_hash}" > "${STATE}/unit_bundle_sha256.tmp"
mv -f "${STATE}/unit_bundle_sha256.tmp" "${STATE}/unit_bundle_sha256"
chmod 0644 "${STATE}/unit_bundle_sha256"

# Validate sudoers before installing it, avoiding a broken active fragment.
sudoers_tmp=$(mktemp)
trap 'rm -f -- "${sudoers_tmp}"' EXIT
install -o root -g root -m 0440 "${SUDOERS}" "${sudoers_tmp}"
visudo -cf "${sudoers_tmp}" >/dev/null
install -o root -g root -m 0440 "${sudoers_tmp}" /etc/sudoers.d/quantbox-release
install -o root -g root -m 0755 "${HELPER}" /usr/local/sbin/quantbox-release

echo "release helper initialized; active code and services were not changed"
echo "unit_bundle=${bundle_hash}"
echo "test: sudo -n /usr/local/sbin/quantbox-release status"
