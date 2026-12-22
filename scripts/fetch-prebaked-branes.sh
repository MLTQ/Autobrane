#!/usr/bin/env bash
# Download and verify prebaked 10K · 256D Xenobrane & Autobrane packs from GitHub Releases
# into Autobrane's default data directory (~/.local/share/autobrane) and install bundled FHK probes.
set -euo pipefail

REPO="${AUTOBRANE_REPO:-MLTQ/Autobrane}"
TAG="${AUTOBRANE_RELEASE_TAG:-v0.1.0}"
DATA_DIR="${AUTOBRANE_DATA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/autobrane}"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"

FETCH_XENO=1
FETCH_AUTO=1
MODELS_FILTER=""
VERIFY_SHA=1

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Downloads prebaked 10,000-concept 256D Xenobrane & Autobrane packs from
https://github.com/${REPO}/releases/tag/${TAG}
into ${DATA_DIR}.

Options:
  --all               Download the 10K 256D Xenobrane + all Autobrane packs (default)
  --xenobrane-only    Download only frontier_xenobrane_10k_256d.xbrn2 (353 MB)
  --autobranes-only   Download only per-model Autobrane packs
  --models LIST       Comma-separated subset of models: qwen4,cascade,nemochonk,deepseek,muse,braid
  --dir PATH          Target Autobrane data directory (default: ~/.local/share/autobrane)
  --tag TAG           Release tag to fetch from (default: ${TAG})
  --no-verify         Skip SHA-256 checksum verification
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --all) FETCH_XENO=1; FETCH_AUTO=1; shift ;;
    --xenobrane-only) FETCH_XENO=1; FETCH_AUTO=0; shift ;;
    --autobranes-only) FETCH_XENO=0; FETCH_AUTO=1; shift ;;
    --models) MODELS_FILTER="$2"; shift 2 ;;
    --dir) DATA_DIR="$2"; shift 2 ;;
    --tag) TAG="$2"; BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"; shift 2 ;;
    --no-verify) VERIFY_SHA=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

command -v curl >/dev/null 2>&1 || { echo "Error: curl is required." >&2; exit 1; }

XENO_DIR="${DATA_DIR}/xenobrane"
AUTO_DIR="${XENO_DIR}/autobrane_packs"
PROBE_DIR="${DATA_DIR}/probes"
mkdir -p "${XENO_DIR}" "${AUTO_DIR}" "${PROBE_DIR}"

# 1. Install bundled 10K / 1K FHK label sets if running from a repo checkout or system package
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for src_dir in "${SCRIPT_DIR}/../data/probes" "/usr/share/autobrane/probes"; do
  if [[ -d "${src_dir}" ]]; then
    for pf in "${src_dir}"/full_human_knowledge_*.json; do
      if [[ -f "${pf}" && ! -f "${PROBE_DIR}/$(basename "${pf}")" ]]; then
        cp -v "${pf}" "${PROBE_DIR}/"
      fi
    done
  fi
done

# Optional auth header for private repo testing
CURL_AUTH=()
TOKEN="${GH_TOKEN:-${GITHUB_TOKEN:-}}"
if [[ -n "${TOKEN}" ]]; then
  CURL_AUTH=(-H "Authorization: Bearer ${TOKEN}")
fi

# 2. Fetch SHA256SUMS.txt for integrity checking
SUMS_FILE="$(mktemp)"
trap 'rm -f "${SUMS_FILE}"' EXIT
if [[ "${VERIFY_SHA}" -eq 1 ]]; then
  echo "Fetching SHA256SUMS.txt from ${REPO}@${TAG}..."
  if ! curl -fsSL "${CURL_AUTH[@]}" "${BASE_URL}/SHA256SUMS.txt" -o "${SUMS_FILE}"; then
    echo "Warning: could not fetch SHA256SUMS.txt; continuing without checksum verification." >&2
    VERIFY_SHA=0
  fi
fi

expected_sha() {
  local fname="$1"
  [[ "${VERIFY_SHA}" -eq 1 && -s "${SUMS_FILE}" ]] || return 1
  awk -v f="${fname}" '$2 == f || $2 == ("*" f) { print $1; exit }' "${SUMS_FILE}"
}

download_asset() {
  local fname="$1"
  local dest="$2"
  local want_sha=""
  want_sha="$(expected_sha "${fname}" || true)"

  if [[ -f "${dest}" && -n "${want_sha}" ]]; then
    local have_sha
    have_sha="$(sha256sum "${dest}" | awk '{print $1}')"
    if [[ "${have_sha}" == "${want_sha}" ]]; then
      echo "[ok] ${fname} already installed and verified."
      return 0
    fi
    echo "[re-fetch] ${fname} checksum mismatch; re-downloading..."
  elif [[ -f "${dest}" && "${VERIFY_SHA}" -eq 0 ]]; then
    echo "[ok] ${fname} already present."
    return 0
  fi

  local tmp="${dest}.part"
  echo "[fetch] ${fname} -> ${dest}"
  curl -fL --progress-bar --retry 3 --retry-delay 2 "${CURL_AUTH[@]}" \
    "${BASE_URL}/${fname}" -o "${tmp}"

  if [[ -n "${want_sha}" ]]; then
    local got_sha
    got_sha="$(sha256sum "${tmp}" | awk '{print $1}')"
    if [[ "${got_sha}" != "${want_sha}" ]]; then
      rm -f "${tmp}"
      echo "ERROR: SHA-256 mismatch for ${fname} (expected ${want_sha}, got ${got_sha})" >&2
      exit 1
    fi
    echo "[verified] ${fname} (${got_sha:0:12}...)"
  fi
  mv -f "${tmp}" "${dest}"
}

want_model() {
  local m="$1"
  [[ -z "${MODELS_FILTER}" ]] && return 0
  [[ ",${MODELS_FILTER}," == *",${m},"* ]]
}

if [[ "${FETCH_XENO}" -eq 1 ]]; then
  download_asset "frontier_xenobrane_10k_256d.xbrn2" "${XENO_DIR}/frontier_xenobrane_10k_256d.xbrn2"
fi

if [[ "${FETCH_AUTO}" -eq 1 ]]; then
  for pair in \
    "qwen4:qwen4-frontier_xenobrane_10k_256d-autobrane.bin" \
    "cascade:cascade-frontier_xenobrane_10k_256d-autobrane.bin" \
    "nemochonk:nemochonk-frontier_xenobrane_10k_256d-autobrane.bin" \
    "deepseek:deepseek-frontier_xenobrane_10k_256d-autobrane.bin" \
    "muse:muse-frontier_xenobrane_10k_256d-autobrane.bin" \
    "braid:braid-fhk-10k-autobrane.bin"
  do
    mid="${pair%%:*}"
    fname="${pair#*:}"
    if want_model "${mid}"; then
      download_asset "${fname}" "${AUTO_DIR}/${fname}"
    fi
  done
fi

echo ""
echo "Done! Prebaked 10K · 256D branes installed under ${DATA_DIR}."
echo "Start autobrane-serve and Autobrane Studio will auto-discover them immediately."
