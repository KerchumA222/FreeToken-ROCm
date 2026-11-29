#!/bin/bash
# Weekend watchdog for the attempts run (every 5 min):
# - RX 6800 (bench host): if /v1/models has not answered for 15 min, restart the live server with the attempts config
#   (fn-lan-serve.sh stop/start); after 3 failed restarts it gives up and logs it.
#   /v1/models also answers while the GPU is gone or generation is stuck, so it checks two more things:
#   * the host's kernel log says "device lost from bus": hold-rx6800 (the runner takes no new attempts there) and no
#     restart, since only a hypervisor reboot brings the card back. Remove the file after that reboot;
#   * a running attempt has had no Pi event for 6 min: it asks for 1 token (a long tool call leaves the server idle, so
#     it answers at once). Two failed probes in a row: hold-rx6800 and the server counts as down, so it is restarted
#     after 15 min as above. A later probe that succeeds removes that hold.
# - RX 7900 XTX (this WSL machine): never restarted automatically. A wedged /dev/dxg needs `wsl --shutdown`, so the
#   runner's rx7900 worker just waits while the server is down.
# - Disk: the WSL disk image lives on C: and is not sparse, so it grows with image churn even when / has room. Under
#   60 GB free on / (or 100 GB on C:) it removes swerebenchv2/* images no att-* container uses (never other images).
#   Still under 25 GB on / or 60 GB on C: after that, it touches $BASE/STOP so the runner drains and exits, leaving
#   Windows room. Logs the 6800 host's free space and warns
#   under 15 GB (nothing of ours grows there; it never deletes anything on that host).
# - Writes the status summary, with a disk line, to $BASE/status.txt.
BASE=${1:-$HOME/attempts}; HERE=$(cd "$(dirname "$0")" && pwd); LOG=$BASE/watchdog.log
URL=${RX6800_URL:-http://192.168.1.61:8000}; HOLD=$BASE/hold-rx6800; probe_fails=0
BUS_CHECK=${BUS_CHECK:-"timeout 40 ssh -o ConnectTimeout=10 -o BatchMode=yes 192.168.1.61 'sudo -n dmesg | grep -c \"device lost from bus\"'"}
hold() { [ -e "$HOLD" ] || { echo "$(date '+%m-%d %H:%M') watchdog: $1" > "$HOLD"; echo "$(date) rx6800 on hold: $1" >> $LOG; }; }
gpu_lost() { local n; n=$(eval "$BUS_CHECK" 2>/dev/null | tr -dc 0-9); [ -n "$n" ] && [ "$n" -gt 0 ]; }
stalled() {  # an attempt is running on the rx6800 and Pi has seen nothing for 6 min (or a probe failed before)
  local ev; ev=$(find "$BASE/runs" -maxdepth 3 -path '*/rx6800-*/pi-events.jsonl' -mmin -120 2>/dev/null)  # older: left by an interrupted attempt
  [ -n "$ev" ] && [ -z "$(find $ev -mmin -6 2>/dev/null)" ]
}
generates() {
  curl -sf -m ${PROBE_SECS:-240} "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"qwen3.8-flash-next","max_tokens":1,"reasoning_effort":"medium","messages":[{"role":"user","content":"Hi"}]}' | grep -q '"completion_tokens"'
}
healthy() {
  curl -s -m 20 $URL/v1/models > /dev/null || return 1
  if [ $probe_fails -gt 0 ] || stalled; then
    if generates; then
      probe_fails=0
      if grep -q 'watchdog: no generation' "$HOLD" 2>/dev/null; then rm -f "$HOLD"; echo "$(date) rx6800 generates again: hold removed" >> $LOG; fi
    else
      probe_fails=$((probe_fails+1)); echo "$(date) rx6800 answers /v1/models but not a 1-token request ($probe_fails)" >> $LOG
      [ $probe_fails -ge 2 ] && { hold "no generation ($probe_fails probes failed)"; return 1; }
    fi
  fi
  return 0
}
down_since=0; restarts=0
while [ ! -e "$BASE/STOP_WATCHDOG" ]; do
  if gpu_lost; then hold "GPU lost from the PCIe bus (hypervisor reboot needed)"; down_since=0
  elif healthy; then down_since=0
  else
    [ $down_since = 0 ] && down_since=$(date +%s)
    if [ $(( $(date +%s) - down_since )) -gt 900 ] && [ $restarts -lt 3 ]; then
      restarts=$((restarts+1)); echo "$(date) rx6800 down 15 min: restart $restarts" >> $LOG
      ssh -o ConnectTimeout=20 192.168.1.61 '~/fn-lan-serve.sh stop >/dev/null 2>&1; sleep 5; SKIP=0.1 nohup ~/fn-lan-serve.sh start > ~/fn-start.out 2>&1; tail -2 ~/fn-start.out' >> $LOG 2>&1
      down_since=0
    fi
  fi
  root_gb=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); c_gb=$(df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9)
  if [ "$root_gb" -lt 60 ] || [ "$c_gb" -lt 100 ]; then  # only task images (swerebenchv2/*) that no att-* container uses
    echo "$(date) disk /:${root_gb}G C:${c_gb}G free: removing idle task images" >> $LOG
    inuse=$(podman ps -a --filter name=att- --format '{{.ImageID}}' | sort -u)
    podman images --format '{{.ID}} {{.Repository}}' | awk '$2 ~ /swerebenchv2\// {print $1}' | sort -u | while read id; do
      echo "$inuse" | grep -q "^${id:0:12}" || podman rmi -f "$id" >> $LOG 2>&1; done
    root_gb=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); c_gb=$(df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9)
    if { [ "$root_gb" -lt 25 ] || [ "$c_gb" -lt 60 ]; } && [ ! -e "$BASE/STOP" ]; then
      echo "$(date) disk /:${root_gb}G C:${c_gb}G free after cleanup: touching STOP" >> $LOG; touch "$BASE/STOP"; fi
  fi
  host_gb=$(ssh -o ConnectTimeout=10 -o BatchMode=yes 192.168.1.61 "df -BG --output=avail / | tail -1" 2>/dev/null | tr -dc 0-9)
  [ -n "$host_gb" ] && [ "$host_gb" -lt 15 ] && echo "$(date) rx6800 host only ${host_gb}G free" >> $LOG
  { python3 $HERE/status.py $BASE; echo; echo "disk free: / ${root_gb}G, C: ${c_gb}G (WSL disk image $(( $(stat -c %s /mnt/c/Users/kerch/AppData/Local/wsl/*/ext4.vhdx 2>/dev/null | head -1) / 1073741824 ))G), rx6800 host ${host_gb:-?}G, runs/ $(du -sh $BASE/runs | cut -f1)"; } > $BASE/status.txt.tmp 2>&1
  mv $BASE/status.txt.tmp $BASE/status.txt
  if [ -e "$HOLD" ]; then sed 's/^/HOLD rx6800: /' "$HOLD" >> $BASE/status.txt; fi
  sleep ${LOOP_SECS:-300}
done
