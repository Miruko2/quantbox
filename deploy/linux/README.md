# Quantbox Linux deployment (public-data collection only)

Reproducible systemd units and an atomic release helper for the public-data VPS: BTC/ETH 60-second execution data, loopback dashboard, A-share PIT/events trigger, daily read-only execution audit, and an independent weekly data-contract audit.

## Hard boundaries

- Public market data only: no OKX key/account, Demo/live trading, order placement, alpha/holdout scans, or 5x/10x/20x entry.
- No proxy/VPN, Docker, panel, or unrelated service. The only public entry is the read-only HTTPS page in `public_entrance/` (Caddy on 80/443 for one host name, no password), which shows only the paper-trading page. The dashboard itself stays on `127.0.0.1:8321`; the full console is reached only by SSH tunnel.
- Never store the server IP, password, or private-key contents in the repository or logs.

## Runtime units

| Unit | Purpose |
|---|---|
| `quantbox-dashboard.service` | Loopback read-only dashboard. |
| `quantbox-exec-bootstrap.service` | Manual one-time historical execution-data backfill; never enabled. |
| `quantbox-exec-watch.service` | Resident BTC/ETH public collector, 60-second cadence. |
| `quantbox-ashare-trigger.service/.timer` | Trading-day-aware loopback API trigger, four weekday retries in Asia/Shanghai. |
| `quantbox-exec-audit.service/.timer` | Daily UTC read-only 90-complete-day audit. |
| `quantbox-data-contract.service/.timer` | Weekly independent public-data contract audit; any skip remains degraded/failed. |
| `quantbox-strict-replay.service/.timer` | Weekday 18:30 Asia/Shanghai read-only strict PIT replay; writes the audit artifact that `retirement-status` counts independent signal dates from. Exit 2 means the 5-date data gate is not met yet and is the expected immature state. |
| `quantbox-oi-collect.service/.timer` | Daily UTC 00:20 OKX rubik OI collection for 35 ccys (1D+1H). |
| `quantbox-liquidation-collect.service/.timer` | Hourly UTC :40 OKX public liquidation-order collection (`all-live` SWAP families). |
| `quantbox-rubik-stats-collect.service/.timer` | Daily UTC 00:30 OKX rubik long-short ratio + taker volume for the same 35 ccys (1D+1H; retention identical to OI, measured 2026-08-19). Separate unit so an OI failure cannot skip stats (oneshot ExecStart lines stop at first failure). |
| `quantbox-binance-liq-watch.service` | Resident Binance USDS-M force-order WS collector (sampled stream, zero lookback). |
| `quantbox-binance-liq-audit.service/.timer` | Every 15 min UTC watchdog: stale heartbeat, long-open blind window, or a connected-but-silent stream all stay red. |
| `quantbox-okx-micro-watch.service` | Resident BTC/ETH OKX public BBO/books5/taker-trade collector; five-second execution buckets, not a full tick tape. |
| `quantbox-okx-micro-audit.service/.timer` | Every 5 min UTC watchdog: heartbeat, blind window, all six subscriptions, and per-channel silence are fail-closed. |
| `quantbox-okx-micro-universe-watch.service` | Resident OKX public BBO/books5/taker-trade collector for the 29 research-admitted perps (`--stream microstructure_ws_universe`, 60-second buckets, ~65 MB/day). Physically separate stream: own directory, health, blind-window ledger and lock, so it can never mark a BTC/ETH execution-evidence day incomplete. Exists so the taker cost surface gets a measured denominator for the coins a cross-sectional candidate would actually trade (the frozen 10 bps thin-tier slippage is an assumption, not a measurement). |
| `quantbox-okx-micro-universe-audit.service/.timer` | Every 5 min UTC watchdog for the universe stream only (87 subscriptions). Independent of the BTC/ETH audit and never gates a release. |
| `quantbox-taker-shadow-status.service/.timer` | Daily UTC 00:17 offline v3 maturity audit. Counts a day only when both BTC/ETH closed five-second BBO+books5 files pass 95% coverage, edge, gap, blind-window, and integrity gates. Exit 2 is the expected pre-90-day state. |
| `quantbox-market-brief.service/.timer` | Daily UTC 00:50 read-only market-structure brief (`perp-data market-brief`). Writes `reports/crypto_market_structure/` only; not a signal and not a shadow ledger. |
| `quantbox-perp-refresh.service/.timer` | Daily UTC 00:05 incremental OKX funding/basis/ohlcv refresh (`perp-data update --existing-only`). Same 35 ccys as oi-collect. Refuses to start a 2021 backfill on an unseeded folder. |

### Why the oi-collect unit exists

Measured on 2026-08-17: OKX's rubik `open-interest-volume` endpoint retains only a
sliding window (~180 days for 1D, ~30 days for 1H, ~2 days for 5m) and publishes no
archive - **a missed run is permanent data loss**, so the timer is `Persistent=true`
and a partial failure must stay red (no `SuccessExitStatus` rewriting). The ccy list is
hardcoded in the unit on purpose: a change to the pool is a reviewed decision that
should surface as a unit/bundle change, not silently track a code constant.
2026-08-18 (batch-1 pool expansion, `CRYPTO_DATA_AUDIT_BATCH0.md` S7): 24 -> **35
ccys**, deliberately wider than the 29-symbol research whitelist. It also covers the 6
downloaded-but-not-admitted symbols (ATOM DYDX GALA MASK PEOPLE TRX, held back by the
liquidity floor pending a per-symbol slippage model), because not collecting a ccy
today is irreversible while collecting one that never gets admitted costs ~2
requests/day - a one-sided asymmetry. All 35 verified against the endpoint on
2026-08-18. The data lands in
`data/crypto_perp/okx/rubik_oi/<CCY>/` with per-file provenance
(`trust_mode=okx_public_rubik`). Note for consumers: it is ccy-level aggregated
(USDT+USD margin contracts combined), USD-denominated, and 1D rows are stamped at
16:00 UTC (OKX daily bucket boundary), and the collector keeps the **in-flight**
bucket (it re-fetches the last two periods to absorb endpoint revisions), so the
newest stored 1D row is normally ~8h old at brief time, not 24h.
The server->local sync manifest **does** cover `rubik_oi` since 2026-08-19
(dataset `okx_rubik_cumulative`, cumulative-rewrite semantics with a
row-count-monotonic import guard); the earlier "not covered yet" note here was
stale. Since the Binance sync extension, it also covers historical
`liquidations_ws` daily JSONL under dataset `binance_liquidation_cumulative`.
It also covers historical OKX execution buckets under dataset
`okx_microstructure_cumulative`. Only files whose UTC day is strictly before the
manifest generation day are published; the active day and dynamic `_stream/`
state remain excluded. Both JSONL datasets are frozen stream snapshots at manifest
time, not complete tapes, and the importer rejects row-count shrinkage for the same
path.

### Why the liquidation-collect unit exists

Measured on 2026-08-18: OKX `public/liquidation-orders` retains **~23 hours**
(BTC/ETH/KAITO 22.5~23.1h), not the ~90-day window third-party docs advertised,
and publishes no archive. A missed calendar day is permanent loss, so the timer
is hourly UTC :40 (`Persistent=true`) rather than daily. Partial failure stays
red (no `SuccessExitStatus`). Universe is `--families all-live` (every live SWAP
`instFamily`): a newly listed contract's first 23h is the only salvage chance,
so a hardcoded list that lags listings would itself be permanent loss. That is
the opposite of rubik OI (180-day window, hardcoded 35-ccy list is safe).
Response groups may contain Jackson-style `{"$ref":"$.data[0]"}` aliases; the
collector skips them. Dedup key is `ts+instId+side+sz+bkPx` (0 collisions on
531 real BTC rows). Data lands in
`data/crypto_perp/okx/liquidations/<FAMILY>/` with
`trust_mode=okx_public_liquidation`. **Enabled 2026-08-19** with release
`af25d78` (`quantbox-liquidation-collect.timer` enabled+active).

### Why the binance-liq units exist

Measured 2026-08-18: Binance `!forceOrder@arr` has **zero lookback**. The
documented `/ws/` path stayed silent for 12s; `/market/ws/` delivered a real
forceOrder. The collector is therefore a resident WS process (SIGINT flush,
planned 23h reconnect, blind windows on disconnect) plus a 15-minute heartbeat
audit — a dead process with no watchdog is indistinguishable from a quiet
market and is permanent loss. The audit fails on any of: stale heartbeat
(process dead), a blind window open >15 min (reconnect loop keeps health fresh
while the stream is blind), or a connected stream with zero events for >2h
(the silently-throttled `/ws/` failure shape from the probe — a market-wide
liquidation stream is never quiet that long). Process restarts are also
accounted: on startup the collector recovers the previous health marker and
books the gap as a `process_gap` blind window. The stream is sampled (at most
one snapshot per symbol per 1000ms); provenance
`trust_mode=binance_public_ws_sampled` says so.
**Enabled 2026-08-19** with release `af25d78` (watch service + audit timer
enabled+active). The sync extension was later published in `18b7cad`; its first
server→local snapshot was imported on 2026-08-21 with 1,700 historical Binance
JSONL files. The sampled stream remains zero-lookback: synchronization recovers
what was collected, but cannot reconstruct events from before the watcher existed.
The "Enabled 2026-08-19" sentences themselves landed in docs commit `7044fe2`
(after the release); `af25d78` still said the units were waiting for
authorization. Functionally the units were in `af25d78` and were enabled during
that deploy.

### Why the okx-micro units exist

Admission for market/IOC entry needs forward evidence about the price actually
available to a taker: top-of-book spread, five-level contract depth, and trade flow
whose `side` is explicitly the OKX taker side. REST candles cannot reconstruct those
facts. The public `bbo-tbt`, `books5`, and aggregated `trades` channels are therefore
combined into one five-second execution bucket per instrument. The output records
blind windows and never claims to be a full tick tape.

The resident process is intentionally BTC/ETH-only and public-data-only: no API key,
account read, Demo/live order, maker path, or auto trading. A 2026-08-24 30-second
Windows probe observed 3,407 source events across all six symbol/channel subscriptions,
0 bad messages, 0 reconnects, 12 persisted buckets, 2/2 daily audits passing, 32.8 MiB
baseline/peak RSS, and 2.9% of one CPU core. The unit sets `MemoryHigh=64M` and
`MemoryMax=96M`; crossing the hard ceiling fails and restarts the service instead of
competing with the server's research jobs. At that probe rate the uncompressed daily
JSONL is about 52.4 MiB/day. The closed-day sync manifest now includes this dataset
with SHA-256 plus a row-count-monotonic import guard; before first enablement on the
VPS, generate one real closed-day manifest and verify its measured size and local
import so retention is based on server evidence rather than this short probe.


### Why the perp-refresh unit exists

The market-brief timer photographs whatever is already on disk under
`data/crypto_perp/okx/<SYM>/`. OI, rubik stats, and liquidations each have
their own collector; until 2026-08-19 nothing ran `perp-data update` on the
server. A daily brief generated from a July funding/basis snapshot is an
honest stale page, not "current cross-coin basis percentiles" — the only
validated finding the brief exists to display. `--existing-only` is
mandatory: an unseeded folder must stay red rather than grow a short-history
corpus that looks fresh but cannot compute 3.5y percentiles. Seed the 35
symbol folders first (rsync the research corpus); funding/basis is
backfillable, so a missed night is recoverable.
**Enabled 2026-08-19** with release `3dc378c` (`quantbox-perp-refresh.timer`
enabled+active; 35-ccy research corpus seeded first).
As with the two units above, this "Enabled" sentence itself landed in the
later docs commit `0fd77e2`, not in `3dc378c`; the unit was in `3dc378c` and
was enabled during that deploy.

One run advances at most 20 pages x 100 mark/index bars = ~83 days, not the
~8 months a 300-bar page size would suggest (`ready` needs `coverage.end_ok`
on ohlcv, mark and index; ccxt/OKX caps mark and index candles at 100/page).
A longer outage converges over consecutive nights and stays red until it does.
`quantbox-market-brief.service` carries `After=quantbox-perp-refresh.service`
(ordering only, no dependency) because the 45-minute calendar gap is not
ordering once `Persistent=true` catch-ups put both timers in one transaction.

Every service runs as the unprivileged `quantbox` user with systemd hardening. Python services resolve through `/opt/quantbox/current`, an atomic symlink to a versioned release. Persistent `data`, `logs`, `reports`, and holdings remain in `/opt/quantbox` and are symlinked into each release.

### Why the strict-replay unit exists

`retirement-status` derives `ashare_frozen_v1.independent_signal_dates` from the newest
artifact under `reports/automation/strict_pit_replay/`. Measured on 2026-07-27: the server
had accumulated 12 PIT snapshots yet the counter still read 0, because **nothing was
writing that artifact** — the observation deadline (2026-12-31) would eventually fire
`retire_or_fix_pipeline` for a purely procedural reason rather than because the strategy
failed.

Running the replay from an operator shell does not fix it either: `/opt/quantbox/reports`
is owned by `quantbox`, so a `quantops` session computes the result and then dies with
`PermissionError` before persisting the audit. Hence a timer-driven unit that runs as
`quantbox`.

The unit is granted `ReadWritePaths=/opt/quantbox/reports` and deliberately **not**
`/opt/quantbox/data`: a read-only diagnostic must never be able to modify the
irreplaceable corpus it reads. It also runs serial (no `--workers 0`) so it cannot starve
the resident collector sharing the box.

## Release layout

```text
/opt/quantbox/
  current -> releases/<git-commit>
  releases/<git-commit>/
  venvs/<requirements-sha256>/
  data/  logs/  reports/  ashare_holdings.json
/var/lib/quantbox/
  incoming/                 # quantops upload-only area
  unit-bundles/<sha256>/    # versioned root-owned systemd policies
  unit-bundles/release      # latest root-authorized policy pointer
  unit-backups/legacy/      # first-migration rollback
  current_commit  previous_commit  deploy-history.log
```

`install_release_helper.sh` is a one-time root action. It saves legacy units, freezes the new trusted unit bundle, validates the sudoers fragment, and installs the root-owned helper. It deliberately does not deploy, reload, enable, start, or restart services.

Daily releases enter only through:

```bash
sudo -n /usr/local/sbin/quantbox-release deploy \
  /var/lib/quantbox/incoming/quantbox-src-<commit>.tar.gz \
  <sha256> <commit> all
```

The Windows wrapper builds this command from validated fixed fields. The helper rejects unexpected paths, owners, archive types, secrets/runtime state, oversize archives, unit-policy drift, and bad hashes. It runs tests and `qeval smoke` as `quantbox` before switching. A post-switch failure restores the previous release. Manual rollback is `quantbox-release rollback`.

The older `install.sh` remains only for audited manual/bootstrap installation. It copies units and runs `daemon-reload`, but never enables or starts them.

The data-contract timer runs on Sunday at 03:20 Asia/Shanghai (with a bounded randomized delay). It calls the same locked runner as the Dashboard's manual button, writes JUnit evidence under `logs/data_contract_checks/`, and appends an atomic record to `logs/task_history.json`. The Dashboard only displays or manually supplements this audit; it is no longer the weekly scheduler. A pytest skip means the source could not be verified and therefore returns a degraded non-zero result rather than a false green status.

## Dashboard access

```text
ssh -i <private-key> -N -L 8321:127.0.0.1:8321 quantops@<server>
```

Then open `http://127.0.0.1:8321`. Never bind port 8321 to `0.0.0.0` and never proxy the full console; the read-only public entrance in `public_entrance/` is the only reverse proxy allowed.
`http://127.0.0.1:8321/#paper` opens the M1 paper-trading page directly (it is mobile-friendly; on a
phone, forward the same port with an SSH client app and add the page to the home screen).

## Public read-only page (`public_entrance/`)

`https://<public host>/` shows the M1 paper-trading page to anyone with the link. There is no password: it is read-only paper data, meant to be shared.

- Caddy (official apt repo, signing key fingerprint pinned in the installer) serves HTTPS for exactly one host name with a Let's Encrypt certificate. `http://<host>` redirects to https; plain-http requests for any other host or the bare IP are aborted, and TLS without that host name fails.
- Two layers apply the same whitelist: Caddy forwards only GET/HEAD for the 11 paths in `quantbox/web/public_entrance.py` (`PUBLIC_PATHS`) and answers 403 to everything else; it adds `X-Quantbox-Public-Entrance: 1` to forwarded requests, and the app's `PublicEntranceGate` repeats the whitelist for any request carrying that header. `/` then returns only the paper page, and public `/api/paper-trading` requests always use the default capital (the query string is dropped), so strangers cannot force recomputes. `tests/test_public_entrance.py` keeps the template and the module identical.
- The whitelist matches exact paths, so a new static file (font, image, script) is 403 on the public host until both `PUBLIC_PATHS` and `Caddyfile.template` list it and the installer is run again (sudo). The paper page therefore keeps its assets inside the whitelisted files: the weekly report card's brush-font subset (Ma Shan Zheng, OFL) and its ink stroke are `data:` URIs in `qb.css`.
- Nothing can be triggered from the public page: no task, holdings, AI, Demo, or data-preparation route is reachable.
- Caddy runs with `CPUQuota=50%` and `MemoryMax=256M` (drop-in `caddy.service.d/quantbox-public.conf`), `admin off`, `persist_config off`, and an access log capped at about 25 MiB (`/var/log/caddy/quantbox-public-access.log`, request headers not logged). Residual risk: a flood of requests can slow the public page and the dashboard process; the collectors are separate services.
- Install, check, and close from Windows with `deploy\windows\install_public_entrance.bat`, `check_public_entrance.bat`, and `disable_public_entrance.bat`. Install uploads the committed `public_entrance/` files, runs `install_public_entrance.sh preflight` (read-only, no root), then `sudo /bin/bash install_public_entrance.sh install` in an `ssh -t` window. Install fails closed: if the certificate or the self-check fails, it runs `systemctl disable --now caddy`.
- Release the app first: the installer refuses unless the dashboard already answers the gate (403 `public_read_only` for `/api/holdings` with the header). After changing `PUBLIC_PATHS` or `Caddyfile.template`, release the app, then run `install_public_entrance.bat` again. Before rolling back to `b6c7b86` or earlier (no gate in the app), run `sudo systemctl disable --now caddy` first.
- Caddy from this repo is not covered by Ubuntu's unattended security updates. Upgrade with `sudo apt-get update && sudo apt-get install --only-upgrade caddy`, then `sudo systemctl restart caddy` and run the check. `systemctl reload caddy` does not work with `admin off`; always restart.
- Certificate renewal is automatic (about 30 days before expiry). `check_public_entrance.bat` fails when fewer than `max(7, 0.25 × lifetime)` days are left; on the server, `journalctl -u caddy --since -14d | grep -iE "obtain|renew|error"`.
- Close it with `sudo systemctl disable --now caddy` (what `disable_public_entrance.bat` does); the two ufw rules commented `quantbox-public` can stay or be removed with `sudo ufw delete allow 80/tcp` and `sudo ufw delete allow 443/tcp`.

## M1 paper forward test (`quantbox-paper-trading`)

Protocol `quantbox/research/protocols/paper_m1_v1.json`. Paper only: public OKX REST and Binance
Vision, no API key, no account, no order path. The timer runs `v2-paper cycle` at 11:40 and 22:40
Asia/Shanghai: it appends public data and makes one logged read only when the data moved on. The
first read whose data cover the whole membership (about 2027-03-22) is the protocol's final read and
records its one verdict; later cycles only report that the test is over. The unit is not a release
gate, runs at `Nice=19`/idle I/O with `MemoryHigh=1G` (a read builds a ~1.3 GB join on this 2 GB
host), and `Persistent=false` keeps it out of the boot-time catch-up pile.

The paper ledger is hash-chained and has one writer. It moves from the local Windows checkout to
this server once: `v2-paper export-seed` on Windows packs the paper corpus, the frozen v1 panel and
join, the ledger and its read artifacts, and leaves a marker that makes the local `update-data`,
`read --confirm` and `cycle` refuse. On the server, as the service user:

```bash
cd /opt/quantbox/current && sudo -u quantbox ./.venv/bin/python -m quantbox.cli \
  v2-paper import-seed /tmp/quantbox-paper-seed/<archive>.tar.gz --sha256 <archive_sha256>
```

The import checks the archive hash, every file against the manifest and the ledger chain, and
refuses to overwrite any different file; re-running it is a no-op. Until it has run, `cycle` exits 2
(`not_seeded`) and touches nothing: it never seeds on its own, because the protocol's seed is the
2026-09-28 copy of the research corpus, not this server's newer one.

## The 90-complete-day gate

`exec-audit` exits 2 until there are at least 90 complete UTC days. This is the expected immature state, preserved by `SuccessExitStatus=2`. A complete day requires about 24-hour coverage (at least 95% of 60-second snapshots, covered endpoints, and no disconnect longer than five minutes). Reaching 90 days only unlocks evaluation of a 5x execution-quality candidate; it does not prove alpha or permit trading.

The v3 taker shadow has a separate clock because five-level OKX WebSocket depth cannot be backfilled from the older 60-second corpus. `taker-shadow-status` counts only closed UTC dates for which **both** BTC and ETH have at least 95% executable BBO+books5 buckets, begin/end coverage within two five-second intervals, no gap longer than five intervals, and no blind-window overlap longer than that same limit. Its rebuildable SQLite index is not evidence: source JSONL stats changing causes a full re-audit, a previously indexed source disappearing fails closed, and `--full-audit` bypasses the index.

The daily unit writes only a self-hashed status projection and the derived index. It has no network address family, account/Demo access, maker path, or order path. Ninety valid v3 days mean only that public execution evidence is mature enough to inspect; `alpha_validated`, `promotion_allowed`, `demo_start_allowed`, and `order_entry_allowed` remain false. The older forward-radar day count cannot be transferred into this gate.
