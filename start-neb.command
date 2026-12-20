#!/bin/zsh
# Start the Suprnova adapter and open its live dashboard in macOS Terminal.
set -eu
umask 077
sky_args=()
trace_args=()
thermal_args=()
kepler_bitmap=0
pair_env=()
trial_log=''
trial_args=()
duration=86400
explicit_pools=()
pool_strategy=LowestTCPLatency
strategy_explicit=0
while (( $# )); do
  case "$1" in
    --pool|--pool-strategy)
      (( $# >= 2 )) || { print -u2 "Missing value for $1"; exit 1; }
      if [[ "$1" == --pool ]]; then
        explicit_pools+=("$2")
      else
        pool_strategy=$2
        strategy_explicit=1
      fi
      shift 2 ;;
    --trial-30m)
      duration=1800
      shift
      if (( $# )) && [[ "$1" != --* ]]; then
        trial_log=${1:A}
        shift
      fi ;;
    --combined-triples)
      pair_env=(/usr/bin/env NEB_COMBINED_PAIRS=1 NEB_CACHE_EXPERIMENT=triples)
      shift ;;
    --kepler-bitmap)
      kepler_bitmap=1
      shift ;;
    --thermal-helpers)
      thermal_args=(--thermal-helpers)
      shift ;;
    --combined-pairs)
      pair_env=(/usr/bin/env NEB_COMBINED_PAIRS=1)
      shift ;;
    --trace-tess-shares)
      trace_args=(--trace-tess-shares)
      shift ;;
    --sky|--sky-threads|--sky-address|--sky-device)
      (( $# >= 2 )) || { print -u2 "Missing value for $1"; exit 1; }
      sky_args+=("$1" "$2")
      shift 2 ;;
    -h|--help)
      print 'start-neb.command [--pool URL ...] [--pool-strategy LowestTCPLatency|LowestStratumLatency|LeastBusy]'
      print '                  [--trace-tess-shares] [--combined-pairs|--combined-triples] [--trial-30m [BASELINE_EVENTS]]'
      print 'Default: neb.suprnova.cc:7804. Use --pool-strategy for regional selection or --pool to override.'
      print 'A 30-minute trial enables triples. Supply the active miner’s log to pause and resume it.'
      print 'Add --thermal-helpers to triples or a trial to reduce CPU assistance under GPU thermal control.'
      print 'Add --kepler-bitmap to triples or a trial to recover extra tickets on qualifying Kepler models.'
      print 'If no miner or supervisor is running, the trial ignores the log and runs standalone.'
      print '                  [--sky http://HOST:PORT [--sky-threads N] [--sky-address ADDRESS] [--sky-device TEXT]]'
      exit 0 ;;
    *) print -u2 "Unknown option: $1"; exit 1 ;;
  esac
done
if (( duration == 1800 )); then
  pair_env=(/usr/bin/env NEB_COMBINED_PAIRS=1 NEB_CACHE_EXPERIMENT=triples)
fi
if (( ${#thermal_args} )) && [[ "${pair_env[-1]:-}" != NEB_CACHE_EXPERIMENT=triples ]]; then
  print -u2 -- '--thermal-helpers requires --combined-triples or --trial-30m'
  exit 1
fi
if (( kepler_bitmap )); then
  if [[ "${pair_env[-1]:-}" != NEB_CACHE_EXPERIMENT=triples ]]; then
    print -u2 -- '--kepler-bitmap requires --combined-triples or --trial-30m'
    exit 1
  fi
  # Terminal starts a separate shell. Pass the opt-in directly to the supervisor.
  pair_env+=(NEB_METAL_KEPLER_BITMAP=1)
fi
root=${0:A:h}
cd "$root"
python=/Library/Frameworks/Python.framework/Versions/3.11/bin/python3
[[ -x "$python" ]] || python=$(command -v python3)
pool_config="$root/tools/metal_launch_config.py"
action=configure
if (( strategy_explicit )); then action=configure-regional; fi
resolved=$("$python" "$pool_config" "$action" "$pool_strategy" "${explicit_pools[@]}")
pool_urls=("${(@f)resolved}")
legacy_pool=${pool_urls[1]}
pool_urls[1]=()
[[ -s .neb-payout-address && -s build/neb-datasets.bin && -x node/target/release/neb-miner-metal ]] || {
  print -u2 'Missing local payout address, dataset, or release miner.'
  exit 1
}
worker=neb-miner-metal
mkdir -p build
zmodload zsh/system
: >> build/metal-launch.lock
zsystem flock -t 15 build/metal-launch.lock || { print -u2 'Another launch is in progress.'; exit 1; }

# A supervisor in another checkout may be reconnecting, with no GPU child yet.
if (( duration == 1800 )); then
  if /usr/bin/pgrep -U "$EUID" -f '[/ ]test_metal_stratum[.]py[[:space:]]|(^|[/ ])neb-miner-metal([[:space:]]|$)' >/dev/null; then
    if [[ ! -f "$trial_log" || ! -s "$trial_log" ]]; then
      print -u2 'A miner or supervisor is active. Pass its events.jsonl to --trial-30m to pause and resume it.'
      exit 1
    fi
    trial_args=(--trial-baseline-log "$trial_log")
  elif (( $? != 1 )); then
    print -u2 'Could not check for another worker. Trial canceled.'
    exit 1
  elif [[ -n "$trial_log" ]]; then
    print 'No active miner or supervisor. Ignoring the baseline log and starting a standalone trial.'
  fi
fi

terminal() {
  /usr/bin/osascript - "$@" <<'APPLESCRIPT' >/dev/null
on run argv
    set windowTitle to item 1 of argv
    set cmd to "exec"
    repeat with arg in items 2 thru -1 of argv
        set cmd to cmd & " " & quoted form of (contents of arg)
    end repeat
    tell application "Terminal"
        set newTab to do script cmd
        set custom title of newTab to windowTitle
        activate
    end tell
end run
APPLESCRIPT
}

# An existing supervisor owns the writable log even while its GPU child reconnects.
# Only attach to this checkout and the configured pool.
log=''
stats_context=1
for pid in ${(f)"$(/usr/bin/pgrep -U "$EUID" -f '[/ ]test_metal_stratum[.]py[[:space:]]' || true)"}; do
  [[ -n "$pid" ]] || continue
  active=$(/usr/sbin/lsof -nP -a -p "$pid" -Ffan 2>/dev/null | /usr/bin/awk -v dir="$root/build/" '
    /^f/ {w=0} /^a/ {w=($0=="aw" || $0=="au")}
    /^n/ && w && index(substr($0,2),dir)==1 && /[.]jsonl$/ {print substr($0,2); exit}')
  [[ -n "$active" ]] || continue
  cmd=$(/bin/ps -ww -p "$pid" -o command=)
  if (( ${#pair_env} )); then
    print -u2 'A worker is already running. Stop it before starting combined pair lookups.'
    exit 1
  fi
  if (( ${#sky_args} )); then
    print -u2 'A worker is already running. Stop it before launching with sky options, or omit the options to open its dashboard.'
    exit 1
  fi
  actual=$("$python" "$pool_config" running "$active" "$cmd" "$pool_strategy" "$strategy_explicit" \
    "$legacy_pool" "$worker" "${#trace_args}" "${pool_urls[@]}")
  pool_urls=("${(@f)actual}")
  stats_context=${pool_urls[1]}
  pool_urls[1]=()
  # Only reuse the default payout file for a worker launched from this checkout.
  if [[ " $cmd " != *" $root/tools/test_metal_stratum.py "* || " $cmd " != *" --worker $worker "* ||
        " $cmd " == *--address-file* ]]; then
    stats_context=0
  fi
  log=$active
  break
done

if [[ -z "$log" ]]; then
  dir=$(/usr/bin/mktemp -d "$root/build/pool-XXXXXXXX")
  log="$dir/events.jsonl"
  pool_args=()
  for endpoint in "${pool_urls[@]}"; do pool_args+=(--pool "$endpoint"); done
  terminal "NEB · Pool worker" /usr/bin/caffeinate -i "${pair_env[@]}" "$python" -u "$root/tools/test_metal_stratum.py" \
    "${pool_args[@]}" --pool-strategy "$pool_strategy" --worker "$worker" --selective --tess-ahead --duration "$duration" "${trial_args[@]}" \
    --pause-file "$dir/PAUSE" --log "$log" "${trace_args[@]}" "${thermal_args[@]}" "${sky_args[@]}"
  for attempt in {1..100}; do
    [[ -s "$log" ]] && break
    sleep 0.1
  done
  [[ -s "$log" ]] || { print -u2 'The miner did not create its log. Check the miner window.'; exit 1; }
fi
stats_args=()
if (( stats_context )) && "$python" "$pool_config" official "${pool_urls[@]}"; then
  stats_args=(--suprnova-stats "${pool_urls[1]}")
fi
terminal "NEB · Kepler and TESS" "$python" "$root/tools/metal_tui.py" "$log" "${stats_args[@]}"
