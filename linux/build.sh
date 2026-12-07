#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
SCRIPT_PATH="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
# shellcheck source=/dev/null
source "$SCRIPT_DIR/common.sh"

REPO_ROOT="$(larp_repo_root)"
TOOLCHAIN_DEFAULT="$(larp_toolchain_channel "$REPO_ROOT")"

PROFILE="release"
TARGET_MODE="native"
FEATURES=()
INSTALL_TOOLCHAIN=0
CHECK_DEPS=0
CARGO_ARGS=()

usage() {
  cat <<'EOF'
Usage: linux/build.sh [options] [-- cargo-args...]

Build native Linux larp (Vulkan 1.4, default) or cross-compile larp.exe for Windows/Wine.

Options:
  --windows, --wine    Cross-compile larp.exe (x86_64-pc-windows-msvc) for Wine/Proton
  --diag               Build with profile 'diag' and '--features diagnostics'
  --tracy              Build with profile 'tracy' and '--features tracy'
  --install-toolchain  Install missing rustup toolchain (and MSVC target with --windows)
  --check-deps         Verify required build tools and libraries, then exit
  -h, --help           Show this help message
EOF
}

has_dxc() {
  if [[ -n "${DXC:-}" && -x "$DXC" ]]; then
    return 0
  fi
  command -v dxc >/dev/null 2>&1 || [[ -x /usr/bin/dxc ]]
}

has_native_lib() {
  local pkg="$1"
  local soname="$2"
  if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists "$pkg" 2>/dev/null; then
    return 0
  fi
  local ldcfg=""
  if command -v ldconfig >/dev/null 2>&1; then
    ldcfg="ldconfig"
  elif [[ -x /sbin/ldconfig ]]; then
    ldcfg="/sbin/ldconfig"
  fi
  if [[ -n "$ldcfg" ]] && "$ldcfg" -p 2>/dev/null | grep -Fq "$soname"; then
    return 0
  fi
  local dir
  for dir in /usr/lib /usr/lib64 /usr/lib/x86_64-linux-gnu /usr/local/lib /run/opengl-driver/lib; do
    if compgen -G "$dir/${soname}*" >/dev/null 2>&1; then
      return 0
    fi
  done
  return 1
}

ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --windows|--wine)
      TARGET_MODE="windows"
      shift
      ;;
    --diag)
      PROFILE="diag"
      FEATURES+=(diagnostics)
      shift
      ;;
    --tracy)
      PROFILE="tracy"
      FEATURES+=(tracy)
      shift
      ;;
    --install-toolchain)
      INSTALL_TOOLCHAIN=1
      shift
      ;;
    --check-deps)
      CHECK_DEPS=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      CARGO_ARGS+=("$@")
      break
      ;;
    *)
      CARGO_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ "$TARGET_MODE" == "native" ]]; then
  missing_deps=()
  if ! command -v cargo >/dev/null 2>&1; then
    missing_deps+=(cargo)
  fi
  if ! has_dxc; then
    missing_deps+=(dxc)
  fi
  if ! has_native_lib sdl3 libSDL3.so; then
    missing_deps+=(sdl3)
  fi
  if ! has_native_lib vulkan libvulkan.so; then
    missing_deps+=(vulkan-loader)
  fi

  if [[ "$CHECK_DEPS" -eq 1 ]]; then
    if [[ "${#missing_deps[@]}" -gt 0 ]]; then
      printf 'error: missing native Linux build dependency(s): %s\n\n' "${missing_deps[*]}" >&2
      cat >&2 <<EOF
Install them or enter the Nix development shell:
  NixOS / Nix:   nix develop "path:$REPO_ROOT"
  Arch Linux:    pacman -S rustup directx-shader-compiler sdl3 vulkan-icd-loader
  Fedora:        dnf install rust cargo directx-shader-compiler SDL3-devel vulkan-loader-devel
  Debian/Ubuntu: apt install libsdl3-dev libvulkan-dev   # plus rustup and DXC release binary
EOF
      exit 1
    fi
    printf 'OK: cargo, dxc, SDL3, and Vulkan loader are ready for native Linux build.\n'
    exit 0
  fi

  if ! command -v cargo >/dev/null 2>&1; then
    larp_reexec_in_nix "$REPO_ROOT" "$SCRIPT_PATH" "${ORIG_ARGS[@]}" || true
    printf 'error: cargo not found in PATH.\n' >&2
    exit 1
  fi

  if ! has_dxc; then
    printf 'warning: dxc not found; SPIR-V replacement shaders will not be built.\n' >&2
  fi

  if [[ "$INSTALL_TOOLCHAIN" -eq 1 ]] && command -v rustup >/dev/null 2>&1; then
    export RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN:-$TOOLCHAIN_DEFAULT}"
    if ! rustup toolchain list 2>/dev/null | grep -qE "^${RUSTUP_TOOLCHAIN}(-| |$)"; then
      printf 'Installing Rust toolchain %s...\n' "$RUSTUP_TOOLCHAIN"
      rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal
    fi
  fi

  if [[ "$(uname -m)" == "x86_64" ]]; then
    export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=x86-64-v3}"
  fi

  build_cmd=(
    cargo build
    --profile "$PROFILE"
    -p larp
  )
  if [[ "${#FEATURES[@]}" -gt 0 ]]; then
    feature_csv="$(IFS=,; printf '%s' "${FEATURES[*]}")"
    build_cmd+=(--features "$feature_csv")
  fi
  build_cmd+=("${CARGO_ARGS[@]}")

  cd "$REPO_ROOT"
  "${build_cmd[@]}"

  bin_path="$REPO_ROOT/target/$PROFILE/larp"
  spv_subdir="shader-replace-spv"
  if [[ "$PROFILE" == "diag" ]]; then
    spv_subdir="shader-replace-spv-diag"
  fi
  spv_dir="$REPO_ROOT/target/$spv_subdir"
  spv_count="$(find "$spv_dir" -maxdepth 1 -type f -name '*.spv' 2>/dev/null | wc -l)"

  if [[ ! -f "$bin_path" ]]; then
    printf 'error: build finished but %s was not produced.\n' "$bin_path" >&2
    exit 1
  fi

  printf 'Built: %s (%s compiled SPIR-V replacement shaders in target/%s)\n' "$bin_path" "$spv_count" "$spv_subdir"
  exit 0
fi

missing_tools=()
for cmd in cargo-xwin clang-cl lld-link dxc; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    missing_tools+=("$cmd")
  fi
done

if [[ "${#missing_tools[@]}" -gt 0 ]]; then
  if [[ "$CHECK_DEPS" -eq 0 ]]; then
    larp_reexec_in_nix "$REPO_ROOT" "$SCRIPT_PATH" "${ORIG_ARGS[@]}" || true
  fi
  printf 'error: missing required build tool(s): %s\n\n' "${missing_tools[*]}" >&2
  cat >&2 <<EOF
Install them or enter the Nix development shell:
  NixOS / Nix:   nix develop "path:$REPO_ROOT"
  Arch Linux:    pacman -S clang lld llvm cargo-xwin directx-shader-compiler
  Fedora:        dnf install clang lld llvm cargo-xwin directx-shader-compiler
  Debian/Ubuntu: apt install clang lld llvm   # plus cargo install cargo-xwin and DXC release binary
EOF
  exit 1
fi

export RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN:-$TOOLCHAIN_DEFAULT}"
export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=x86-64-v3}"

if ! command -v rustup >/dev/null 2>&1; then
  printf 'error: rustup is required to manage the %s Windows MSVC target.\n' "$RUSTUP_TOOLCHAIN" >&2
  exit 1
fi

need_toolchain_install=0
if ! rustup toolchain list 2>/dev/null | grep -qE "^${RUSTUP_TOOLCHAIN}(-| |$)"; then
  need_toolchain_install=1
elif ! rustup target list --installed --toolchain "$RUSTUP_TOOLCHAIN" 2>/dev/null | grep -qx 'x86_64-pc-windows-msvc'; then
  need_toolchain_install=1
fi

if [[ "$need_toolchain_install" -eq 1 ]]; then
  if [[ "$INSTALL_TOOLCHAIN" -eq 1 ]]; then
    printf 'Installing Rust toolchain %s with target x86_64-pc-windows-msvc...\n' "$RUSTUP_TOOLCHAIN"
    rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal --target x86_64-pc-windows-msvc
  else
    printf 'error: Rust toolchain %s with target x86_64-pc-windows-msvc is not installed.\n' "$RUSTUP_TOOLCHAIN" >&2
    printf 'Run: rustup toolchain install %s --profile minimal --target x86_64-pc-windows-msvc\n' "$RUSTUP_TOOLCHAIN" >&2
    printf 'Or re-run with: %s --windows --install-toolchain\n' "$SCRIPT_PATH" >&2
    exit 1
  fi
fi

if [[ "$CHECK_DEPS" -eq 1 ]]; then
  printf 'OK: cargo-xwin, clang-cl, lld-link, dxc, and Rust %s (x86_64-pc-windows-msvc) are ready.\n' "$RUSTUP_TOOLCHAIN"
  exit 0
fi

build_cmd=(
  cargo xwin build
  --profile "$PROFILE"
  -p larp
  --target x86_64-pc-windows-msvc
  --xwin-arch x86_64
)

if [[ "${#FEATURES[@]}" -gt 0 ]]; then
  feature_csv="$(IFS=,; printf '%s' "${FEATURES[*]}")"
  build_cmd+=(--features "$feature_csv")
fi

build_cmd+=("${CARGO_ARGS[@]}")

cd "$REPO_ROOT"
"${build_cmd[@]}"

profile_dir="$PROFILE"
exe_path="$REPO_ROOT/target/x86_64-pc-windows-msvc/$profile_dir/larp.exe"
dxil_subdir="shader-replace"
if [[ "$PROFILE" == "diag" ]]; then
  dxil_subdir="shader-replace-diag"
fi
dxil_count="$(find "$REPO_ROOT/target/$dxil_subdir" -maxdepth 1 -type f -name '*.dxil' 2>/dev/null | wc -l)"

if [[ ! -f "$exe_path" ]]; then
  printf 'error: build finished but %s was not produced.\n' "$exe_path" >&2
  exit 1
fi

printf 'Built: %s (%s compiled replacement shaders in target/%s)\n' "$exe_path" "$dxil_count" "$dxil_subdir"
