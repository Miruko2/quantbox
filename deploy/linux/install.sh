#!/usr/bin/env bash
# Quantbox Linux systemd unit installer (idempotent).
#
# Copies the unit files into /etc/systemd/system and runs daemon-reload.
# It DELIBERATELY does not enable or start anything. Enabling/starting must be
# done explicitly, and only after: dependencies installed, targeted tests pass,
# qeval smoke passes, and the first `perp-data exec-update` backfill succeeds.
#
# Public-data collection only. Do not add API keys, accounts, Demo/live entry,
# proxies/VPN, panels, or Docker on this host.
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST=/etc/systemd/system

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
  echo "error: must run as root to install units into ${DEST}" >&2
  exit 1
fi

for u in "${UNITS[@]}"; do
  if [[ ! -f "${SRC_DIR}/${u}" ]]; then
    echo "error: missing unit file ${SRC_DIR}/${u}" >&2
    exit 1
  fi
  install -m 0644 "${SRC_DIR}/${u}" "${DEST}/${u}"
  echo "installed ${DEST}/${u}"
done

systemctl daemon-reload
echo
echo "daemon-reload done. Units are installed but NOT enabled and NOT started."
echo "Next steps (manual, in order):"
echo "  1) install deps + run targeted tests + qeval smoke"
echo "  2) systemctl start quantbox-exec-bootstrap.service   # one-time backfill"
echo "  3) systemctl enable --now quantbox-exec-watch.service"
echo "  4) systemctl enable --now quantbox-dashboard.service"
echo "  5) systemctl enable --now quantbox-ashare-trigger.timer"
echo "  6) systemctl enable --now quantbox-exec-audit.timer"
echo "     systemctl enable --now quantbox-taker-shadow-status.timer"
echo "  7) systemctl enable --now quantbox-data-contract.timer"
echo "  8) systemctl enable --now quantbox-trading-calendar.timer"
echo "     then: systemctl start quantbox-trading-calendar.service   # first snapshot"
echo "  9) MANUAL governance, once, in this order (never automated):"
echo "       quantbox.cli corpus-ledger init --role authoritative"
echo "       quantbox.cli corpus-ledger freeze-month 2026-08"
echo "       quantbox.cli corpus-ledger freeze-month 2026-09"
echo "       quantbox.cli corpus-ledger verify --require-authoritative"
echo " 10) systemctl enable --now quantbox-corpus-maintenance.timer"
echo "     (enable it only AFTER step 9: the chain refuses to run the formal check"
echo "      without a role=authoritative ledger, which is the intended behaviour)"
