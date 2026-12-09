#!/usr/bin/env bash
# Get the Apptainer/Singularity images that the ABCFold Nextflow pipeline uses,
# and (optionally) download the model weights once.
#
# This is a separate step: run it once before `nextflow run`. The pipeline
# never builds or pulls an image; it stops if one is missing.
#
# Each image is put at <image-dir>/abcfold-<name>.sif, the path that
# nextflow.config expects (params.image_dir). Ways to get an image:
#
#   --mode pull    (default) download the image that GitHub Actions built and
#                  published to GHCR (.github/workflows/containers.yml), and
#                  convert it to a .sif file
#   --mode build   build it here from containers/abcfold.def (apptainer --fakeroot, no Docker)
#   --mode link    use an image you already have: --link boltz=/path/to/boltz.sif
#   --mode verify  only check the images that are already in --image-dir
#
# Each new image is checked: abcfold starts, and the backend env is in the
# image and answers `--help` (no GPU, no weights, no internet needed).
#
# Examples:
#   scripts/setup_containers.sh --backends boltz,chai1 --image-dir /shared/abcfold/images
#   scripts/setup_containers.sh --backends all --tag sha-1a2b3c4
#   scripts/setup_containers.sh --mode build --backends core,boltz
#   scripts/setup_containers.sh --mode link  --link protenix=/data/sif/protenix.sif
#   scripts/setup_containers.sh --mode verify --backends all
#   scripts/setup_containers.sh --weights-dir /shared/abcfold/weights --backends boltz --warmup
#
# Compute nodes on a cluster often have no internet. Run this script on a
# node that has internet (and a GPU for --warmup) before the first real run.

set -euo pipefail

ALL_BACKENDS=(boltz chai1 protenix openfold3 rosettafold3 intellifold opendde esmfold2)
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODE="pull"
MODE_GIVEN=0
BACKENDS="core"
IMAGE_DIR="${REPO_DIR}/containers/images"
REGISTRY="ghcr.io/rigdenlab"
# Default tag: the ABCFold version of this checkout. GitHub Actions publishes
# it from main and from releases (other tags: sha-<commit>, <branch>, latest).
TAG="$(grep -m1 '^version' "${REPO_DIR}/pyproject.toml" 2>/dev/null | cut -d'"' -f2)"
TAG="${TAG:-latest}"
ENGINE=""
WEIGHTS_DIR=""
WARMUP=0
FORCE=0
VERIFY=1
LINKS=()

usage() {
    sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'
    cat <<EOF

Options:
  --mode pull|build|link|verify   How to get the images (default: pull)
  --backends LIST          Comma list, or "all". Names: core ${ALL_BACKENDS[*]}
                           (default: core). "core" (PREPARE/REPORT) is always added.
  --image-dir DIR          Where the .sif files go (default: ${IMAGE_DIR})
  --registry REG           Registry for --mode pull (default: ${REGISTRY})
  --tag TAG                Image tag for --mode pull (default: ${TAG}, the
                           version of this checkout). Also: sha-<commit>,
                           <branch name>, latest
  --link NAME=PATH         For --mode link; repeat for more images
  --engine apptainer|singularity   (default: whichever is on PATH)
  --force                  Replace images that already exist
  --no-verify              Do not check the new images
  --weights-dir DIR        Download model weights into DIR (use the same
                           folder as the pipeline's --weights_dir)
  --warmup                 With --weights-dir: also run one small prediction
                           per backend (GPU), which downloads the weights that
                           some backends only fetch on first use (Boltz, Chai-1)
EOF
}

die() { echo "ERROR: $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)        MODE="$2"; MODE_GIVEN=1; shift 2 ;;
        --backends)    BACKENDS="$2"; shift 2 ;;
        --image-dir)   IMAGE_DIR="$2"; shift 2 ;;
        --registry)    REGISTRY="$2"; shift 2 ;;
        --tag)         TAG="$2"; shift 2 ;;
        --link)        LINKS+=("$2"); shift 2 ;;
        --engine)      ENGINE="$2"; shift 2 ;;
        --force)       FORCE=1; shift ;;
        --no-verify)   VERIFY=0; shift ;;
        --weights-dir) WEIGHTS_DIR="$2"; shift 2 ;;
        --warmup)      WARMUP=1; shift ;;
        -h|--help)     usage; exit 0 ;;
        *)             usage; die "Unknown option: $1" ;;
    esac
done

if [[ -z "$ENGINE" ]]; then
    if command -v apptainer >/dev/null; then ENGINE=apptainer
    elif command -v singularity >/dev/null; then ENGINE=singularity
    else die "Neither apptainer nor singularity is on PATH"; fi
fi

# ----- which images -----
if [[ "$BACKENDS" == "all" ]]; then
    NAMES=(core "${ALL_BACKENDS[@]}")
else
    IFS=',' read -r -a NAMES <<< "core,${BACKENDS}"
fi
# drop duplicates, check names
declare -A SEEN=()
SELECTED=()
for n in "${NAMES[@]}"; do
    n="${n// /}"
    [[ -z "$n" || -n "${SEEN[$n]:-}" ]] && continue
    SEEN[$n]=1
    if [[ "$n" == "alphafold3" ]]; then
        echo "NOTE: no ABCFold image for AlphaFold3 (licensed weights). Use --link alphafold3=<your.sif>" \
             "(it must contain abcfold), or leave it out and AF3 runs on the host." >&2
        continue
    fi
    [[ "$n" == "core" || " ${ALL_BACKENDS[*]} " == *" $n "* ]] || die "Unknown backend: $n"
    SELECTED+=("$n")
done

mkdir -p "$IMAGE_DIR"
IMAGE_DIR="$(cd "$IMAGE_DIR" && pwd)"
sif_of() { echo "${IMAGE_DIR}/abcfold-$1.sif"; }

need_image() {
    local sif; sif="$(sif_of "$1")"
    if [[ -e "$sif" && $FORCE -eq 0 ]]; then
        echo "[$1] $sif exists (use --force to replace)"
        return 1
    fi
    rm -f "$sif"
}

# Check one image: abcfold starts and (for a backend) its env is in the image.
# dry_run --env_only finds the env and runs the backend's --help; it installs
# nothing (the image is read-only, so a missing env fails here). --contain:
# an empty HOME and /tmp, so nothing from the host is read or written (a host
# TMPDIR is not mounted there: micromamba needs TMPDIR to exist).
verify_image() {
    local n="$1" sif; sif="$(sif_of "$n")"
    local run=("$ENGINE" exec --contain --pwd /tmp --env TMPDIR=/tmp "$sif")
    [[ -e "$sif" ]] || { echo "[$n] FAIL: no image at $sif" >&2; return 1; }
    if [[ "$n" == "core" ]]; then
        "${run[@]}" abcfold --help >/dev/null 2>&1 \
            || { echo "[$n] FAIL: 'abcfold --help' does not run in $sif" >&2; return 1; }
    else
        "${run[@]}" python -m abcfold.dry_run --env_only "--${n}" >/dev/null 2>&1 \
            || { echo "[$n] FAIL: the ${n} env in $sif does not work" \
                      "(run: ${run[*]} python -m abcfold.dry_run --env_only --${n})" >&2; return 1; }
    fi
    echo "[$n] OK: $sif"
}

PULL_TMP=""
do_pull() {
    local n="$1" sif; sif="$(sif_of "$n")"
    need_image "$n" || return 0
    # The layers (several GB per backend) are unpacked in APPTAINER_TMPDIR and
    # kept in APPTAINER_CACHEDIR; default both next to the images, not in
    # /tmp or $HOME (often small on a cluster)
    if [[ -z "$PULL_TMP" ]]; then
        PULL_TMP="$(mktemp -d "${IMAGE_DIR}/.pull-tmp.XXXXXX")"
        trap 'rm -rf "$PULL_TMP"' EXIT
        export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${PULL_TMP}}"
        export SINGULARITY_TMPDIR="${SINGULARITY_TMPDIR:-${PULL_TMP}}"
        export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${IMAGE_DIR}/.cache}"
        export SINGULARITY_CACHEDIR="${SINGULARITY_CACHEDIR:-${IMAGE_DIR}/.cache}"
    fi
    local src="docker://${REGISTRY}/abcfold-${n}:${TAG}"
    echo "[$n] downloading ${src} and converting it to ${sif}"
    "$ENGINE" pull "$sif" "$src" || die "[$n] could not get ${src}. Is the tag published?" \
        "See the packages of the repository on GitHub, or give another --tag" \
        "(sha-<commit>, <branch name>, latest), or use --mode build."
}

BUILD_CTX=""
BUILD_TMP=""
build_context() {
    # A clean copy of the repository: no .git, test data, images or run files
    [[ -n "$BUILD_CTX" ]] && return
    BUILD_TMP="$(mktemp -d "${TMPDIR:-/tmp}/abcfold-build.XXXXXX")"
    trap 'rm -rf "$BUILD_TMP"' EXIT
    # A rootless (--fakeroot) build cannot copy inherited default ACLs into
    # the image ("unpriv.lsetxattr: invalid argument"): remove them here.
    command -v setfacl >/dev/null && setfacl -b -k "$BUILD_TMP" 2>/dev/null || true
    export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${BUILD_TMP}}"
    export SINGULARITY_TMPDIR="${SINGULARITY_TMPDIR:-${BUILD_TMP}}"
    BUILD_CTX="${BUILD_TMP}/ctx"
    mkdir -p "$BUILD_CTX"
    tar -C "$REPO_DIR" --exclude-vcs \
        --exclude=./tests/test_data --exclude=./containers/images \
        --exclude=./work --exclude='./.nextflow*' --exclude='./results*' \
        --exclude='*.sif' -cf - . | tar -C "$BUILD_CTX" -xf -
}

do_build() {
    local n="$1" sif backend="" base_arg=()
    sif="$(sif_of "$n")"
    need_image "$n" || return 0
    if [[ "$n" == "core" ]]; then
        base_arg=(--build-arg "BASE_IMAGE=ubuntu:22.04")   # no CUDA needed
    else
        backend="$n"
    fi
    build_context
    echo "[$n] building $sif from containers/abcfold.def (this can take 10-40 min)"
    (cd "$BUILD_CTX" && "$ENGINE" build --fakeroot \
        --build-arg "BACKEND=${backend}" "${base_arg[@]}" "$sif" containers/abcfold.def)
}

do_link() {
    local spec name path
    [[ ${#LINKS[@]} -gt 0 ]] || die "--mode link needs --link NAME=PATH"
    for spec in "${LINKS[@]}"; do
        name="${spec%%=*}"; path="${spec#*=}"
        [[ -f "$path" ]] || die "[$name] not a file: $path"
        path="$(cd "$(dirname "$path")" && pwd)/$(basename "$path")"
        ln -sfn "$path" "$(sif_of "$name")"
        echo "[$name] $(sif_of "$name") -> $path"
        # A linked image must have abcfold on PATH
        "$ENGINE" exec "$path" abcfold --help >/dev/null 2>&1 \
            || echo "[$name] WARNING: 'abcfold --help' failed in $path. The image needs abcfold" \
                    "plus the backend (micromamba env, or on PATH with --runtime native)." >&2
    done
}

# --weights-dir alone (no --mode): only the weights step
if [[ -n "$WEIGHTS_DIR" && $MODE_GIVEN -eq 0 ]]; then
    MODE=""
fi

case "$MODE" in
    pull)   for n in "${SELECTED[@]}"; do do_pull "$n"; done ;;
    build)  for n in "${SELECTED[@]}"; do do_build "$n"; done ;;
    link)   do_link ;;
    verify) VERIFY=1 ;;
    "")     ;;
    *)      die "Unknown --mode: $MODE (pull, build, link or verify)" ;;
esac

if [[ -n "$MODE" && "$MODE" != "link" && $VERIFY -eq 1 ]]; then
    failed=()
    for n in "${SELECTED[@]}"; do verify_image "$n" || failed+=("$n"); done
    [[ ${#failed[@]} -eq 0 ]] || die "Image check failed: ${failed[*]}"
fi

# ----- weights -----
if [[ -n "$WEIGHTS_DIR" ]]; then
    mkdir -p "$WEIGHTS_DIR"
    WEIGHTS_DIR="$(cd "$WEIGHTS_DIR" && pwd)"
    WORK="$(mktemp -d "${TMPDIR:-/tmp}/abcfold-warmup.XXXXXX")"
    for n in "${SELECTED[@]}"; do
        [[ "$n" == "core" ]] && continue
        sif="$(sif_of "$n")"
        [[ -e "$sif" ]] || die "[$n] no image at $sif; get the images first"
        echo "[$n] downloading weights into $WEIGHTS_DIR"
        "$ENGINE" exec --nv -B "$WEIGHTS_DIR" --env "HOME=${WEIGHTS_DIR}" "$sif" \
            python -m abcfold.dry_run "--${n}"
        if [[ $WARMUP -eq 1 ]]; then
            echo "[$n] warm-up prediction (ubiquitin, 1 model)"
            "$ENGINE" exec --nv -B "$WEIGHTS_DIR" -B "$WORK" --env "HOME=${WEIGHTS_DIR}" "$sif" \
                abcfold "${REPO_DIR}/nextflow/assets/test_ubiquitin.json" "$WORK/$n" \
                "--${n}" --mmseqs2 --number_of_models 1 --num_recycles 1 \
                --no_visuals --override
        fi
    done
    rm -rf "$WORK"
fi

cat <<EOF

Images in ${IMAGE_DIR}:
$(ls -l "${IMAGE_DIR}"/abcfold-*.sif 2>/dev/null || echo "  (none)")

Use them with:
  nextflow run main.nf --image_dir ${IMAGE_DIR}${WEIGHTS_DIR:+ --weights_dir ${WEIGHTS_DIR}} --input <json> --backends <list>
EOF
