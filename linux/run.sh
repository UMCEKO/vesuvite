#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
SCRIPT_PATH="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
# shellcheck source=/dev/null
source "$SCRIPT_DIR/common.sh"

REPO_ROOT="$(larp_repo_root)"
larp_load_config "$REPO_ROOT"

USE_WINE=0
DRY_RUN=0
RUN_SETUP=0
NO_TAIL=0
PRINT_ENV=0
PROFILE="release"
GAME_ARG=""
PASS_ARGS=()

usage() {
  cat <<'EOF'
Usage: linux/run.sh [options] [game_exe_or_dir] [-- extra larp args...]

Launch an Xbox Series title via native Linux larp (Vulkan 1.4, default) or Proton/Wine (--wine).

Options:
  --wine, --proton         Run Windows larp.exe inside Proton (umu-run) instead of native Linux
  --dry-run                Prepare without passing --execute to larp
  --setup                  Run linux/setup.sh before launching (--wine mode)
  --profile <name>         Binary profile: release (default), diag, or tracy
  --gpu <auto|nvidia|amd>  Override GPU vendor detection
  --no-tail                Do not stream play.log to stdout while running (--wine mode)
  --print-env              Print resolved environment and command, then exit
  -h, --help               Show this help message
EOF
}

ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --wine|--proton)
      USE_WINE=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --setup)
      RUN_SETUP=1
      shift
      ;;
    --profile)
      if [[ $# -lt 2 ]]; then
        printf 'error: --profile requires an argument.\n' >&2
        exit 1
      fi
      PROFILE="$2"
      shift 2
      ;;
    --gpu)
      if [[ $# -lt 2 ]]; then
        printf 'error: --gpu requires auto, nvidia, or amd.\n' >&2
        exit 1
      fi
      export LARP_LINUX_GPU="$2"
      shift 2
      ;;
    --no-tail)
      NO_TAIL=1
      shift
      ;;
    --print-env)
      PRINT_ENV=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      PASS_ARGS+=("$@")
      break
      ;;
    -*)
      PASS_ARGS+=("$1")
      shift
      ;;
    *)
      if [[ -z "$GAME_ARG" ]]; then
        GAME_ARG="$1"
      else
        PASS_ARGS+=("$1")
      fi
      shift
      ;;
  esac
done

case "$PROFILE" in
  release|diag|tracy) ;;
  *)
    printf 'error: invalid profile "%s" (expected release, diag, or tracy).\n' "$PROFILE" >&2
    exit 1
    ;;
esac

GAME_INPUT="${GAME_ARG:-${LARP_GAME_EXE:-}}"
if [[ -z "$GAME_INPUT" ]]; then
  printf 'error: no game executable specified.\n' >&2
  printf 'Pass /path/to/game_scarlett_master.exe or set LARP_GAME_EXE in ~/.config/larp/linux.env.\n' >&2
  exit 1
fi

if [[ -d "$GAME_INPUT" ]]; then
  if [[ -f "$GAME_INPUT/game_scarlett_master.exe" ]]; then
    GAME_EXE="$GAME_INPUT/game_scarlett_master.exe"
  elif [[ -f "$GAME_INPUT/game/game_scarlett_master.exe" ]]; then
    GAME_EXE="$GAME_INPUT/game/game_scarlett_master.exe"
  else
    printf 'error: could not find game_scarlett_master.exe inside directory "%s".\n' "$GAME_INPUT" >&2
    exit 1
  fi
else
  GAME_EXE="$GAME_INPUT"
fi

if [[ ! -f "$GAME_EXE" ]]; then
  printf 'error: game executable not found: %s\n' "$GAME_EXE" >&2
  exit 1
fi
GAME_EXE="$(larp_abspath "$GAME_EXE")"
GAME_DIR="$(dirname "$GAME_EXE")"

if [[ -n "${LARP_RESOLUTION:-}" ]]; then
  printf 'warning: LARP_RESOLUTION=%s is set; Xbox Series X builds allocate a fixed 64 MiB 4K backbuffer arena and can assert on lower resolutions.\n' "$LARP_RESOLUTION" >&2
fi

GPU_VENDOR="$(larp_detect_gpu)"
CPUS="$(nproc 2>/dev/null || echo 8)"
PRELOAD_DEFAULT="$(( (CPUS * 3) / 4 ))"
[[ "$PRELOAD_DEFAULT" -lt 4 ]] && PRELOAD_DEFAULT=4
[[ "$PRELOAD_DEFAULT" -gt 18 ]] && PRELOAD_DEFAULT=18

DSTORAGE_DEFAULT="$(( (CPUS * 2) / 3 ))"
[[ "$DSTORAGE_DEFAULT" -lt 4 ]] && DSTORAGE_DEFAULT=4
[[ "$DSTORAGE_DEFAULT" -gt 16 ]] && DSTORAGE_DEFAULT=16

export LARP_FRAME_RATE="${LARP_FRAME_RATE:-60}"
export LARP_PRELOAD_THREADS="${LARP_PRELOAD_THREADS:-$PRELOAD_DEFAULT}"
export LARP_DSTORAGE_WORKERS="${LARP_DSTORAGE_WORKERS:-$DSTORAGE_DEFAULT}"
export LARP_DSTORAGE_STAGING_MB="${LARP_DSTORAGE_STAGING_MB:-128}"
export LARP_DSTORAGE_CACHE_GB="${LARP_DSTORAGE_CACHE_GB:-64}"

if [[ "$USE_WINE" -eq 0 ]]; then
  LARP_BIN="$REPO_ROOT/target/$PROFILE/larp"
  if [[ ! -x "$LARP_BIN" ]]; then
    printf 'error: native larp binary not found at %s\n' "$LARP_BIN" >&2
    printf 'Build it first with: %s/build.sh%s\n' "$SCRIPT_DIR" "$([[ "$PROFILE" == "release" ]] || printf ' --%s' "$PROFILE")" >&2
    exit 1
  fi

  export LARP_CACHE_DIR="${LARP_CACHE_DIR:-$LARP_LINUX_CACHE}"
  export LARP_DATA_DIR="${LARP_DATA_DIR:-$LARP_LINUX_DATA/data}"

  SHADER_REPLACE_DIR="$REPO_ROOT/target/shader-replace-spv"
  if [[ "$PROFILE" == "diag" && -d "$REPO_ROOT/target/shader-replace-spv-diag" ]]; then
    SHADER_REPLACE_DIR="$REPO_ROOT/target/shader-replace-spv-diag"
  fi
  if [[ -d "$SHADER_REPLACE_DIR" && -z "${LARP_SHADER_REPLACE:-}" ]]; then
    export LARP_SHADER_REPLACE="$SHADER_REPLACE_DIR"
  fi

  case "$GPU_VENDOR" in
    nvidia)
      export __GL_SHADER_DISK_CACHE="${__GL_SHADER_DISK_CACHE:-1}"
      export __GL_SHADER_DISK_CACHE_SKIP_CLEANUP="${__GL_SHADER_DISK_CACHE_SKIP_CLEANUP:-1}"
      export __GL_SHADER_DISK_CACHE_SIZE="${__GL_SHADER_DISK_CACHE_SIZE:-3758096384}"
      export __GL_SHADER_DISK_CACHE_PATH="${__GL_SHADER_DISK_CACHE_PATH:-$LARP_CACHE_DIR/gl-shader-cache}"
      ;;
    amd)
      export AMD_VULKAN_ICD="${AMD_VULKAN_ICD:-RADV}"
      ;;
  esac

  RUN_ARGS=("run")
  if [[ "$DRY_RUN" -eq 0 ]]; then
    RUN_ARGS+=("--execute")
  fi
  RUN_ARGS+=("$GAME_EXE" "${PASS_ARGS[@]}")

  if [[ "$PRINT_ENV" -eq 1 ]]; then
    cat <<EOF
Mode:                         native
GPU vendor:                   $GPU_VENDOR
LARP_BIN:                     $LARP_BIN
GAME_EXE:                     $GAME_EXE
LARP_CACHE_DIR:               $LARP_CACHE_DIR
LARP_DATA_DIR:                $LARP_DATA_DIR
LARP_SHADER_REPLACE:          ${LARP_SHADER_REPLACE:-}
LARP_PRELOAD_THREADS:         $LARP_PRELOAD_THREADS
LARP_DSTORAGE_WORKERS:        $LARP_DSTORAGE_WORKERS
Command:                      $LARP_BIN ${RUN_ARGS[*]}
EOF
    exit 0
  fi

  mkdir -p "$LARP_DATA_DIR" "$LARP_CACHE_DIR"
  if [[ -n "${__GL_SHADER_DISK_CACHE_PATH:-}" ]]; then
    mkdir -p "$__GL_SHADER_DISK_CACHE_PATH"
  fi

  exec "$LARP_BIN" "${RUN_ARGS[@]}"
fi

if [[ "$RUN_SETUP" -eq 1 && "$PRINT_ENV" -eq 0 ]]; then
  "$SCRIPT_DIR/setup.sh"
fi

if [[ "$PRINT_ENV" -eq 0 ]] && ! command -v umu-run >/dev/null 2>&1; then
  larp_reexec_in_nix "$REPO_ROOT" "$SCRIPT_PATH" "${ORIG_ARGS[@]}" || true
  printf 'error: umu-run is required to launch larp under Proton.\n' >&2
  printf 'Install umu-launcher or run: nix develop "path:%s"\n' "$REPO_ROOT" >&2
  exit 1
fi

LARP_EXE="$REPO_ROOT/target/x86_64-pc-windows-msvc/$PROFILE/larp.exe"
if [[ ! -f "$LARP_EXE" ]]; then
  printf 'error: larp.exe not found at %s\n' "$LARP_EXE" >&2
  printf 'Build it first with: %s/build.sh --windows%s\n' "$SCRIPT_DIR" "$([[ "$PROFILE" == "release" ]] || printf ' --%s' "$PROFILE")" >&2
  exit 1
fi

PROTON_DIR="$(larp_find_proton || true)"
if [[ -z "$PROTON_DIR" ]]; then
  printf 'error: no Steam Proton installation found. Set PROTONPATH=/path/to/proton.\n' >&2
  exit 1
fi

if [[ ! -f "$WINEPREFIX/pfx/system.reg" ]]; then
  printf 'warning: Proton prefix %s is not initialized yet; run %s/setup.sh first for best results.\n' "$WINEPREFIX" "$SCRIPT_DIR" >&2
elif ! larp_has_native_d3dcompiler; then
  printf 'warning: native d3dcompiler_47.dll is not installed in %s/pfx; host ray tracing will stay disabled until %s/setup.sh runs.\n' "$WINEPREFIX" "$SCRIPT_DIR" >&2
fi

export GAMEID="${GAMEID:-umu-default}"
export PROTONPATH="$PROTON_DIR"
export VKD3D_CONFIG="${VKD3D_CONFIG:-pipeline_library_app_cache}"

export LARP_CACHE_DIR="${LARP_CACHE_DIR:-$(larp_to_wine_path "$LARP_LINUX_CACHE")}"
export LARP_DATA_DIR="${LARP_DATA_DIR:-$(larp_to_wine_path "$LARP_LINUX_DATA/data")}"

SHADER_REPLACE_DIR="$REPO_ROOT/target/shader-replace"
if [[ "$PROFILE" == "diag" && -d "$REPO_ROOT/target/shader-replace-diag" ]]; then
  SHADER_REPLACE_DIR="$REPO_ROOT/target/shader-replace-diag"
fi
if [[ -d "$SHADER_REPLACE_DIR" && -z "${LARP_SHADER_REPLACE:-}" ]]; then
  export LARP_SHADER_REPLACE
  LARP_SHADER_REPLACE="$(larp_to_wine_path "$SHADER_REPLACE_DIR")"
fi

dlss_symlinks=()
case "$GPU_VENDOR" in
  nvidia)
    export PROTON_FORCE_NVAPI="${PROTON_FORCE_NVAPI:-1}"
    export VKD3D_FILTER_DEVICE_NAME="${VKD3D_FILTER_DEVICE_NAME:-NVIDIA}"
    export DXVK_FILTER_DEVICE_NAME="${DXVK_FILTER_DEVICE_NAME:-NVIDIA}"
    export __GL_SHADER_DISK_CACHE="${__GL_SHADER_DISK_CACHE:-1}"
    export __GL_SHADER_DISK_CACHE_SKIP_CLEANUP="${__GL_SHADER_DISK_CACHE_SKIP_CLEANUP:-1}"
    export __GL_SHADER_DISK_CACHE_SIZE="${__GL_SHADER_DISK_CACHE_SIZE:-3758096384}"
    export __GL_SHADER_DISK_CACHE_PATH="${__GL_SHADER_DISK_CACHE_PATH:-$LARP_LINUX_CACHE/gl-shader-cache}"

    if [[ -e "$LARP_LINUX_DLSS_DIR/nvngx_dlss.dll" ]]; then
      export LARP_DLSS_PATH="${LARP_DLSS_PATH:-$(larp_to_wine_path "$LARP_LINUX_DLSS_DIR")}"
      export LARP_UPSCALER="${LARP_UPSCALER:-dlss}"
      export LARP_UPSCALER_SCALE="${LARP_UPSCALER_SCALE:-balanced}"
      export LARP_REFLEX="${LARP_REFLEX:-boost}"
      dlss_symlinks+=("$LARP_LINUX_DLSS_DIR/nvngx_dlss.dll")
      if [[ -e "$LARP_LINUX_DLSS_DIR/nvngx_dlssg.dll" ]]; then
        export LARP_FRAME_GENERATION="${LARP_FRAME_GENERATION:-2x}"
        export LARP_FRAME_GENERATOR="${LARP_FRAME_GENERATOR:-dlss}"
        dlss_symlinks+=("$LARP_LINUX_DLSS_DIR/nvngx_dlssg.dll")
      fi
      if [[ -e "$LARP_LINUX_DLSS_DIR/nvngx_dlssd.dll" ]]; then
        dlss_symlinks+=("$LARP_LINUX_DLSS_DIR/nvngx_dlssd.dll")
      fi
    fi
    ;;
  amd)
    export AMD_VULKAN_ICD="${AMD_VULKAN_ICD:-RADV}"
    if [[ -n "${LARP_FSR_PATH:-}" ]]; then
      export LARP_UPSCALER="${LARP_UPSCALER:-fsr}"
      export LARP_UPSCALER_SCALE="${LARP_UPSCALER_SCALE:-balanced}"
    fi
    ;;
esac

PV_RW="$(larp_collect_pv_paths \
  "$REPO_ROOT" \
  "$GAME_DIR" \
  "$LARP_LINUX_DATA" \
  "$LARP_LINUX_CACHE" \
  "$WINEPREFIX" \
  "$LARP_LINUX_DLSS_DIR" \
  "${dlss_symlinks[@]}")"
if [[ -n "$PV_RW" ]]; then
  export PRESSURE_VESSEL_FILESYSTEMS_RW="$PV_RW"
fi

LARP_EXE_WIN="$(larp_to_wine_path "$LARP_EXE")"
GAME_EXE_WIN="$(larp_to_wine_path "$GAME_EXE")"
LOG_WIN="$(larp_to_wine_path "$LARP_LINUX_LOG")"

RUN_ARGS=("run" "$GAME_EXE_WIN")
if [[ "$DRY_RUN" -eq 0 ]]; then
  RUN_ARGS+=("--execute")
fi
RUN_ARGS+=("${PASS_ARGS[@]}")

if [[ "$PRINT_ENV" -eq 1 ]]; then
  cat <<EOF
GPU vendor:                   $GPU_VENDOR
PROTONPATH:                   $PROTONPATH
WINEPREFIX:                   $WINEPREFIX
LARP_LINUX_DATA:              $LARP_LINUX_DATA
LARP_LINUX_CACHE:             $LARP_LINUX_CACHE
PRESSURE_VESSEL_FILESYSTEMS_RW=${PRESSURE_VESSEL_FILESYSTEMS_RW:-}
LARP_CACHE_DIR:               $LARP_CACHE_DIR
LARP_DATA_DIR:                $LARP_DATA_DIR
LARP_SHADER_REPLACE:          ${LARP_SHADER_REPLACE:-}
LARP_DLSS_PATH:               ${LARP_DLSS_PATH:-}
LARP_UPSCALER:                ${LARP_UPSCALER:-}
LARP_UPSCALER_SCALE:          ${LARP_UPSCALER_SCALE:-}
LARP_FRAME_GENERATION:        ${LARP_FRAME_GENERATION:-}
LARP_FRAME_GENERATOR:         ${LARP_FRAME_GENERATOR:-}
LARP_REFLEX:                  ${LARP_REFLEX:-}
LARP_DISPLAY_MODE:            ${LARP_DISPLAY_MODE:-}
LARP_PRELOAD_THREADS:         $LARP_PRELOAD_THREADS
LARP_DSTORAGE_WORKERS:        $LARP_DSTORAGE_WORKERS
LARP_EXE_WIN:                 $LARP_EXE_WIN
GAME_EXE_WIN:                 $GAME_EXE_WIN
LOG_WIN:                      $LOG_WIN
EOF
  exit 0
fi

mkdir -p "$(dirname "$LARP_LINUX_LOG")" "$LARP_LINUX_DATA/data" "$LARP_LINUX_CACHE/gl-shader-cache"
: > "$LARP_LINUX_LOG"

BATCH_ARGS=()
for arg in "${RUN_ARGS[@]}"; do
  # Quote any argument that contains spaces for cmd.exe.
  if [[ "$arg" == *[[:space:]]* ]]; then
    BATCH_ARGS+=("\"$arg\"")
  else
    BATCH_ARGS+=("$arg")
  fi
done

BATCH_FILE="$(mktemp -p "$LARP_LINUX_CACHE" larp-launch.XXXXXX.cmd)"
BATCH_WIN="$(larp_to_wine_path "$BATCH_FILE")"

cat > "$BATCH_FILE" <<EOF
@echo off
"$LARP_EXE_WIN" ${BATCH_ARGS[*]} > "$LOG_WIN" 2>&1
set LARP_RC=%ERRORLEVEL%
echo [larp exited with code %LARP_RC%] >> "$LOG_WIN"
exit /b %LARP_RC%
EOF

TAIL_PID=""
cleanup() {
  if [[ -n "$TAIL_PID" ]]; then
    kill "$TAIL_PID" 2>/dev/null || true
    wait "$TAIL_PID" 2>/dev/null || true
  fi
  rm -f "$BATCH_FILE"
}
trap cleanup EXIT

if [[ "$NO_TAIL" -eq 0 ]]; then
  tail -n +1 -f "$LARP_LINUX_LOG" &
  TAIL_PID=$!
fi

set +e
umu-run cmd /c "$BATCH_WIN"
UMU_RC=$?
set -e

sleep 0.2
LARP_RC="$(sed -n 's/^\[larp exited with code \([0-9-]*\)\].*/\1/p' "$LARP_LINUX_LOG" | tail -n 1 | tr -d '\r')"

if [[ "$UMU_RC" -ne 0 ]]; then
  exit "$UMU_RC"
fi
if [[ -n "$LARP_RC" && "$LARP_RC" -ne 0 ]]; then
  exit "$LARP_RC"
fi
