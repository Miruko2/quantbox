#!/usr/bin/env bash
# QuantBox 公网只读页：Caddy 只为一个主机名提供 HTTPS，只转发模拟交易页要用的 11 个路径，不要密码。
# 控制台仍只监听 127.0.0.1:8321；Caddy 给转发的请求加 X-Quantbox-Public-Entrance 头，
# App 的 PublicEntranceGate 见到这个头再执行同一份白名单（两层一致由 tests/test_public_entrance.py 锁住）。
#
# 由 Windows 上的 deploy/windows/public_entrance.ps1 上传本目录后调用：
#   bash install_public_entrance.sh preflight <Caddyfile.template> <主机名> <服务器IPv4>   只读，不需要 root
#   sudo /bin/bash install_public_entrance.sh install <Caddyfile.template> <主机名> <服务器IPv4>
#   sudo /bin/bash install_public_entrance.sh disable
# install 失败时停用 Caddy（服务器不对外开放任何页面）；只有自检全部通过，Caddy 才保持开机启动。
# 环境变量 QB_LIB_ONLY=1 时只定义函数后返回（本地测试 source 后调用 qb_valid_host 等）。
set -Eeuo pipefail
umask 077
# 正则里的 [a-z] 在某些 locale 下也匹配大写；统一用 C locale（输出的中文是原样字节，不受影响）
export LC_ALL=C

CADDY_KEY_FPR=65760C51EDEA2017CEA2CA15155B6D79CA56EA34
CADDY_KEY_URL=https://dl.cloudsmith.io/public/caddy/stable/gpg.key
CADDY_DEB_URL=https://dl.cloudsmith.io/public/caddy/stable/deb/debian
CADDY_KEYRING=/usr/share/keyrings/caddy-stable-archive-keyring.gpg
CADDY_LIST=/etc/apt/sources.list.d/caddy-stable.list
CADDY_MIN_VERSION=2.10.0
STATE_DIR=/etc/caddy/quantbox-public
CADDYFILE=/etc/caddy/Caddyfile
LOG_DIR=/var/log/caddy
ACCESS_LOG=/var/log/caddy/quantbox-public-access.log
DROPIN_DIR=/etc/systemd/system/caddy.service.d
DROPIN=/etc/systemd/system/caddy.service.d/quantbox-public.conf
AUTOSAVE=/var/lib/caddy/.config/caddy/autosave.json
POLICY_RC=/usr/sbin/policy-rc.d
APP=http://127.0.0.1:8321
GATE_HEADER='X-Quantbox-Public-Entrance: 1'
CERT_WAIT_S=120

STEP=开始
WORK=
NONCE=
CADDY_TOUCHED=0
CADDY_OK=0
POLICY_CREATED=0
SELF_FAILS=0

say() { printf '%s\n' "$*"; }
warn() { printf '注意：%s\n' "$*" >&2; }
die() { printf '失败：%s\n' "$*" >&2; exit 1; }

usage() {
  die "用法：$0 preflight|install <Caddyfile.template> <主机名> <服务器IPv4>；或 $0 disable"
}

# 小写 FQDN，长度 4–253，不是 IP。POSIX ERE 不支持前瞻，长度单独检查。
qb_valid_host() {
  local host=${1-}
  local re='^([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$'
  (( ${#host} >= 4 && ${#host} <= 253 )) || return 1
  [[ $host =~ $re ]] || return 1
  ! [[ $host =~ ^[0-9.]+$ ]]
}

qb_valid_ipv4() {  # 点分十进制，不带前导零
  local octet='(25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])'
  local re="^$octet\\.$octet\\.$octet\\.$octet\$"
  [[ ${1-} =~ $re ]]
}

# qb_version_ge 2.11.7 2.10.0 -> 真
qb_version_ge() {
  local -a a b
  local i x y
  IFS=. read -r -a a <<<"${1-}"
  IFS=. read -r -a b <<<"${2-}"
  for i in 0 1 2; do
    x=${a[i]:-0}; y=${b[i]:-0}
    x=${x%%[!0-9]*}; y=${y%%[!0-9]*}
    x=${x:-0}; y=${y:-0}
    (( 10#$x > 10#$y )) && return 0
    (( 10#$x < 10#$y )) && return 1
  done
  return 0
}

need_tools() {
  local t
  for t in "$@"; do
    command -v "$t" >/dev/null 2>&1 || die "服务器上没有 $t"
  done
}

check_args() {  # 模板 主机名 IP
  [[ -f ${1-} && -r ${1-} ]] || die "找不到模板文件：${1-}"
  grep -q '__QB_PUBLIC_HOST__' "$1" || die "模板里没有 __QB_PUBLIC_HOST__ 占位符：$1"
  qb_valid_host "${2-}" || die "主机名不合法：${2-}（要小写的完整域名，不能是 IP）"
  qb_valid_ipv4 "${3-}" || die "服务器 IP 不合法：${3-}"
}

# 打印状态码；连不上或被断开时打印 000。只对本机发请求。
http_code() {
  curl -sS -o /dev/null -w '%{http_code}' --max-time 15 "$@" 2>/dev/null || true
}

check_app_gate() {
  local out code
  out=$(curl -sS --max-time 15 -H "$GATE_HEADER" -w '\n%{http_code}' "$APP/api/holdings" 2>/dev/null) || true
  code=${out##*$'\n'}
  [[ $code == 403 && $out == *'"public_read_only"'* ]] \
    || die "控制台还是旧版本，没有公网闸门（带标记头 GET /api/holdings 应得 403 public_read_only，实际 ${code:-无响应}）。先双击 update_quantbox_server.bat 发布。"
  code=$(http_code -H "$GATE_HEADER" "$APP/api/paper-trading")
  [[ $code == 200 ]] || die "带标记头 GET /api/paper-trading 应得 200，实际 $code"
  out=$(curl -sS --max-time 15 -H "$GATE_HEADER" "$APP/" 2>/dev/null) || true
  [[ $out == *'data-qb-access="public"'* ]] || die "带标记头 GET / 没有返回公网版首页"
}

doh_answers() {  # 主机名 DoH地址 -> 每行一个 A 记录；查询失败返回 1
  local json
  json=$(curl -fsS --max-time 10 -H 'accept: application/dns-json' "$2?name=$1&type=A" 2>/dev/null) || return 1
  python3 -c '
import json, sys
doc = json.loads(sys.stdin.read())
if doc.get("Status") != 0:
    sys.exit(1)
for a in doc.get("Answer") or []:
    if a.get("type") == 1:
        print(a.get("data", ""))
' <<<"$json"
}

check_dns() {  # 主机名 IP
  local url answers ok=0
  for url in https://cloudflare-dns.com/dns-query https://dns.google/resolve; do
    if answers=$(doh_answers "$1" "$url"); then
      [[ -n $answers ]] || die "$url 查不到 $1 的 A 记录"
      [[ $(sort -u <<<"$answers") == "$2" ]] \
        || die "$1 的 A 记录是 $(tr '\n' ' ' <<<"$answers")，不是这台服务器 $2（$url）"
      ok=1
    else
      warn "DoH 查询失败：$url"
    fi
  done
  (( ok )) || die "两个 DoH 服务都查不了，无法确认 $1 指向这台服务器"
}

ours_running() {
  [[ -f $STATE_DIR/host ]] && systemctl is-active --quiet caddy
}

check_ports() {
  local busy
  busy=$(ss -Hltn 2>/dev/null | awk '{print $4}' | grep -E '(^|:)(80|443)$' || true)
  [[ -z $busy ]] && return 0
  ours_running && return 0
  die "80/443 端口已被别的程序占用：$(tr '\n' ' ' <<<"$busy")"
}

preflight() {  # 模板 主机名 IP；只读，不改服务器
  check_args "$@"
  need_tools curl python3 gpg ss systemctl awk grep sort tr
  say "检查控制台的公网闸门 ..."
  check_app_gate
  say "检查域名解析（DoH）..."
  check_dns "$2" "$3"
  say "检查 80/443 端口 ..."
  check_ports
  say "检查 Caddy 官方软件源 ..."
  curl -fsSI --max-time 20 "$CADDY_KEY_URL" >/dev/null 2>&1 || die "连不上 Caddy 官方软件源 dl.cloudsmith.io"
  say "预检通过。"
}

on_err() {
  printf '出错的步骤：%s（第 %s 行）\n' "$STEP" "${1-?}" >&2
}

on_exit() {
  local rc=$?
  if (( POLICY_CREATED )); then
    rm -f -- "$POLICY_RC"
  fi
  if (( CADDY_TOUCHED && ! CADDY_OK )); then
    systemctl disable --now caddy >/dev/null 2>&1 || true
    printf '已停用 Caddy：服务器没有对外开放任何页面。修好后重新双击 install_public_entrance.bat。\n' >&2
  fi
  if [[ -n $WORK ]]; then
    rm -rf -- "$WORK"
  fi
  exit "$rc"
}

check_code() {  # 期望码 说明 curl参数...
  local want=$1 what=$2 got
  shift 2
  got=$(http_code "$@")
  if [[ $got == "$want" ]]; then
    say "  通过  $what -> $got"
  else
    say "  失败  $what -> $got（应为 $want）"
    SELF_FAILS=$((SELF_FAILS + 1))
  fi
}

check_body() {  # 说明 应含的文字 curl参数...
  local what=$1 needle=$2 out code
  shift 2
  out=$(curl -sS --max-time 15 -w '\n%{http_code}' "$@" 2>/dev/null) || true
  code=${out##*$'\n'}
  if [[ $code == 200 && $out == *"$needle"* ]]; then
    say "  通过  $what -> 200"
  else
    say "  失败  $what -> ${code:-000}（应为 200 且含 $needle）"
    SELF_FAILS=$((SELF_FAILS + 1))
  fi
}

self_check() {  # 主机名
  local h=$1 base loc
  local -a tls=(--resolve "$h:443:127.0.0.1")
  base="https://$h"
  say "自检（不带任何凭据，查询串 qbcheck=$NONCE）："
  check_body "GET /" 'data-qb-access="public"' "${tls[@]}" "$base/?qbcheck=$NONCE"
  check_body "GET /api/paper-trading" '"schema_version"' "${tls[@]}" "$base/api/paper-trading?qbcheck=$NONCE"
  check_code 200 "GET /static/js/paper.js" "${tls[@]}" "$base/static/js/paper.js?qbcheck=$NONCE"
  check_code 403 "GET /api/holdings" "${tls[@]}" "$base/api/holdings?qbcheck=$NONCE"
  check_code 403 "GET /static/js/tasks.js" "${tls[@]}" "$base/static/js/tasks.js?qbcheck=$NONCE"
  check_code 403 "GET /docs" "${tls[@]}" "$base/docs?qbcheck=$NONCE"
  check_code 403 "POST /api/tasks/run" "${tls[@]}" -X POST --data '' "$base/api/tasks/run?kind=screen&qbcheck=$NONCE"
  check_code 403 "POST /api/paper-trading" "${tls[@]}" -X POST --data '' "$base/api/paper-trading?qbcheck=$NONCE"
  check_code 301 "GET http://$h/" --resolve "$h:80:127.0.0.1" "http://$h/?qbcheck=$NONCE"
  loc=$(curl -sS -o /dev/null -w '%{redirect_url}' --max-time 15 --resolve "$h:80:127.0.0.1" "http://$h/" 2>/dev/null || true)
  if [[ $loc == "https://$h/" ]]; then
    say "  通过  http 跳到 $loc"
  else
    say "  失败  http 跳到 ${loc:-（没有跳转）}（应为 https://$h/）"
    SELF_FAILS=$((SELF_FAILS + 1))
  fi
  check_code 000 "GET http://127.0.0.1/（直接用 IP）" "http://127.0.0.1/?qbcheck=$NONCE"
  check_code 000 "GET https://127.0.0.1/（直接用 IP）" -k "https://127.0.0.1/?qbcheck=$NONCE"
}

install_cmd() {  # 模板 主机名 IP
  [[ $EUID -eq 0 ]] || die "install 要用 root 运行：sudo /bin/bash $0 install ..."
  local template=$1 host=$2 ip=$3 fpr ver policy ufw_state new_keyring=0 new_list=0 waited=0 code=000

  STEP=预检
  preflight "$template" "$host" "$ip"
  need_tools apt-get apt-cache install runuser journalctl od
  WORK=$(mktemp -d /tmp/qb-public-XXXXXX)
  NONCE=$(od -An -N6 -tx1 /dev/urandom | tr -d ' \n')

  STEP="核对 Caddy 软件源公钥"
  install -d -m 0700 "$WORK/gnupg"
  curl -fsSL --proto '=https' --max-time 60 -o "$WORK/caddy.key" "$CADDY_KEY_URL"
  fpr=$(gpg --batch --no-options --homedir "$WORK/gnupg" --show-keys --with-colons "$WORK/caddy.key" 2>/dev/null \
    | awk -F: '$1 == "pub" {p = 1; next} p && $1 == "fpr" && !done {print $10; done = 1}')
  [[ $fpr == "$CADDY_KEY_FPR" ]] \
    || die "Caddy 软件源公钥的主钥指纹不符（得到 ${fpr:-空}，应为 $CADDY_KEY_FPR），没有写入任何软件源"
  gpg --batch --no-options --homedir "$WORK/gnupg" --dearmor -o "$WORK/caddy.gpg" "$WORK/caddy.key"
  [[ -e $CADDY_KEYRING ]] || new_keyring=1
  install -m 0644 "$WORK/caddy.gpg" "$CADDY_KEYRING"
  [[ -e $CADDY_LIST ]] || new_list=1
  printf 'deb [signed-by=%s] %s any-version main\n' "$CADDY_KEYRING" "$CADDY_DEB_URL" >"$WORK/caddy.list"
  install -m 0644 "$WORK/caddy.list" "$CADDY_LIST"

  STEP="apt-get update"
  if ! apt-get -o DPkg::Lock::Timeout=120 update; then
    if (( new_list )); then rm -f -- "$CADDY_LIST"; fi
    if (( new_keyring )); then rm -f -- "$CADDY_KEYRING"; fi
    die "apt-get update 失败，已撤掉本次新加的软件源"
  fi
  policy=$(apt-cache policy caddy 2>/dev/null || true)
  [[ $policy == *Candidate:* && $policy != *'Candidate: (none)'* ]] || die "软件源里找不到 caddy 包"

  STEP="安装 Caddy"
  [[ ! -e $POLICY_RC ]] || die "$POLICY_RC 已存在，为免影响别的服务，不继续"
  printf '#!/bin/sh\nexit 101\n' >"$WORK/policy-rc.d"
  install -m 0755 "$WORK/policy-rc.d" "$POLICY_RC"
  POLICY_CREATED=1
  CADDY_TOUCHED=1
  DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l NEEDRESTART_SUSPEND=1 \
    apt-get -o DPkg::Lock::Timeout=120 install -y --no-install-recommends caddy
  rm -f -- "$POLICY_RC"
  POLICY_CREATED=0
  ver=$(caddy version 2>/dev/null | awk '{print $1}')
  ver=${ver#v}
  qb_version_ge "$ver" "$CADDY_MIN_VERSION" || die "Caddy 版本 ${ver:-未知} 低于 $CADDY_MIN_VERSION"
  id caddy >/dev/null 2>&1 || die "装完 Caddy 后没有 caddy 用户"
  say "Caddy $ver 已安装。"

  STEP="写配置"
  install -d -m 0755 "$STATE_DIR"
  install -m 0644 "$template" "$STATE_DIR/Caddyfile.template"
  printf '%s\n' "$host" >"$WORK/host"
  install -m 0644 "$WORK/host" "$STATE_DIR/host"
  if [[ -f $CADDYFILE && ! -e $STATE_DIR/Caddyfile.dist ]]; then
    install -m 0644 "$CADDYFILE" "$STATE_DIR/Caddyfile.dist"
  fi
  python3 - "$STATE_DIR/Caddyfile.template" "$STATE_DIR/host" "$CADDYFILE.new" <<'PY'
import sys

template, host_file, out = sys.argv[1:4]
with open(host_file, encoding="ascii") as fh:
    host = fh.read().strip()
with open(template, encoding="utf-8") as fh:
    text = fh.read().replace("__QB_PUBLIC_HOST__", host)
if "__QB_" in text or "\r" in text:
    sys.exit("渲染后仍有占位符或 CR")
with open(out, "w", encoding="utf-8", newline="\n") as fh:
    fh.write(text)
PY
  chown root:caddy "$CADDYFILE.new"
  chmod 0640 "$CADDYFILE.new"
  install -d -o caddy -g caddy -m 0750 "$LOG_DIR"
  if [[ -e $ACCESS_LOG ]]; then
    chown caddy:caddy "$ACCESS_LOG"
    chmod 0640 "$ACCESS_LOG"
  else
    install -o caddy -g caddy -m 0640 /dev/null "$ACCESS_LOG"
  fi

  STEP="校验配置"
  # 以 caddy 用户校验：同时证明它读得到 0640 的配置、写得了访问日志
  if ! runuser -u caddy -- env HOME=/var/lib/caddy caddy validate --config "$CADDYFILE.new" --adapter caddyfile; then
    rm -f -- "$CADDYFILE.new"
    die "Caddy 配置校验没通过"
  fi
  mv -f -- "$CADDYFILE.new" "$CADDYFILE"
  rm -f -- "$AUTOSAVE"
  install -d -m 0755 "$DROPIN_DIR"
  printf '[Service]\nCPUQuota=50%%\nMemoryMax=256M\n' >"$WORK/dropin.conf"
  install -m 0644 "$WORK/dropin.conf" "$DROPIN"
  systemctl daemon-reload

  STEP="放行 80/443"
  ufw_state=
  if command -v ufw >/dev/null 2>&1; then
    ufw_state=$(ufw status 2>/dev/null || true)
  fi
  if [[ $ufw_state == 'Status: active'* ]]; then
    ufw allow 80/tcp comment quantbox-public >/dev/null
    ufw allow 443/tcp comment quantbox-public >/dev/null
    say "ufw 已放行 TCP 80、443（注释 quantbox-public）。"
  else
    warn "ufw 没有启用，不改防火墙。"
  fi

  STEP="启动 Caddy"
  systemctl enable caddy >/dev/null 2>&1
  systemctl restart caddy

  STEP="等证书"
  say "等 Let's Encrypt 签发证书（最多 ${CERT_WAIT_S} 秒）..."
  while (( waited < CERT_WAIT_S )); do
    code=$(http_code --resolve "$host:443:127.0.0.1" "https://$host/?qbcheck=$NONCE")
    [[ $code == 200 ]] && break
    sleep 5
    waited=$((waited + 5))
  done
  if [[ $code != 200 ]]; then
    journalctl -u caddy -n 30 --no-pager >&2 || true
    die "等了 ${CERT_WAIT_S} 秒还拿不到证书（最后一次 $code）。请确认 $host 指向本机、雨云安全组放行了 TCP 80 和 443。"
  fi

  STEP=自检
  self_check "$host"
  (( SELF_FAILS == 0 )) || die "自检有 $SELF_FAILS 项没通过"
  CADDY_OK=1

  say ""
  say "公网只读页已开通：https://$host/"
  say "- 不要密码，拿到链接的人都能看模拟交易页；看不到其它页面，也不能触发任何任务。"
  say "- 检查：双击 check_public_entrance.bat；关闭：双击 disable_public_entrance.bat。"
  say "- Caddy 来自官方源，不在 Ubuntu 自动安全更新里。升级：sudo apt-get update && sudo apt-get install --only-upgrade caddy，再 sudo systemctl restart caddy。"
  say "- 配置改动后用 restart，不能用 reload（Caddy 的管理接口已关闭）。"
}

disable_cmd() {
  [[ $EUID -eq 0 ]] || die "disable 要用 root 运行：sudo /bin/bash $0 disable"
  systemctl disable --now caddy >/dev/null 2>&1 || true
  if systemctl is-active --quiet caddy; then
    die "Caddy 还在运行，没能停用"
  fi
  say "公网只读页已关闭：Caddy 已停用，开机也不会启动。要重新打开，双击 install_public_entrance.bat。"
  say "ufw 里放行 80/443 的规则还在（没有程序监听，不影响安全）；要删就运行 sudo ufw delete allow 80/tcp 和 sudo ufw delete allow 443/tcp。"
}

main() {
  local cmd=${1-}
  case $cmd in
    preflight)
      shift
      (( $# == 3 )) || usage
      preflight "$@"
      ;;
    install)
      shift
      (( $# == 3 )) || usage
      trap 'on_err $LINENO' ERR
      trap on_exit EXIT
      install_cmd "$@"
      ;;
    disable)
      shift
      (( $# == 0 )) || usage
      disable_cmd
      ;;
    *)
      usage
      ;;
  esac
}

if [[ ${QB_LIB_ONLY:-} == 1 ]]; then
  return 0 2>/dev/null || exit 0
fi
main "$@"
