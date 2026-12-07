#!/usr/bin/env bash
# Get the Apptainer/Singularity images that the ABCFold Nextflow pipeline uses,
# and (optionally) download the model weights once.
#
# Each image is put at <image-dir>/abcfold-<name>.sif, the path that
# nextflow.config expects (params.image_dir). Three ways to get an image:
#
#   --mode pull   pull the published image from a registry (default: GHCR)
#   --mode build  build it here from containers/abcfold.def (apptainer --fakeroot, no Docker)
#   --mode link   use an image you already have: --link boltz=/path/to/boltz.sif
#
# Examples:
#   scripts/setup_containers.sh --mode pull  --backends boltz,chai1 --image-dir /shared/abcfold/images
#   scripts/setup_containers.sh --mode build --backends core,boltz
#   scripts/setup_containers.sh --mode link  --link protenix=/data/sif/protenix.sif
#   scripts/setup_containers.sh --weights-dir /shared/abcfold/weights --backends boltz --warmup
#
# Compute nodes on a cluster often have no internet. Run the weights step on a
# node that has internet (and a GPU for --warmup) before the first real run.

set -euo pipefail

ALL_BACKENDS=(boltz chai1 protenix openfold3 rosettafold3 intellifold opendde esmfold2)
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODE=""
BACKENDS="core"
IMAGE_DIR="${REPO_DIR}/containers/images"
REGISTRY="ghcr.io/rigdenlab"
TAG="latest"
ENGINE=""
WEIGHTS_DIR=""
WARMUP=0
FORCE=0
LINKS=()

usage() {
    sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
    cat <<EOF

Options:
  --mode pull|build|link   How to get the images (omit with --weights-dir only)
  --backends LIST          Comma list, or "all". Names: core ${ALL_BACKENDS[*]}
                           (default: core). "core" (PREPARE/REPORT) is always added.
  --image-dir DIR          Where the .sif files go (default: ${IMAGE_DIR})
  --registry REG           Registry for --mode pull (default: ${REGISTRY})
  --tag TAG                Image tag for --mode pull (default: ${TAG})
  --link NAME=PATH         For --mode link; repeat for more images
  --engine apptainer|singularity   (default: whichever is on PATH)
  --force                  Replace images that already exist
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
        --mode)        MODE="$2"; shift 2 ;;
        --backends)    BACKENDS="$2"; shift 2 ;;
        --image-dir)   IMAGE_DIR="$2"; shift 2 ;;
        --registry)    REGISTRY="$2"; shift 2 ;;
        --tag)         TAG="$2"; shift 2 ;;
        --link)        LINKS+=("$2"); shift 2 ;;
        --engine)      ENGINE="$2"; shift 2 ;;
        --force)       FORCE=1; shift ;;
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

do_pull() {
    local n="$1" sif; sif="$(sif_of "$n")"
    need_image "$n" || return 0
    echo "[$n] pulling ${REGISTRY}/abcfold-${n}:${TAG}"
    "$ENGINE" pull "$sif" "docker://${REGISTRY}/abcfold-${n}:${TAG}"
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

case "$MODE" in
    pull)  for n in "${SELECTED[@]}"; do do_pull "$n"; done ;;
    build) for n in "${SELECTED[@]}"; do do_build "$n"; done ;;
    link)  do_link ;;
    "")    [[ -n "$WEIGHTS_DIR" ]] || { usage; die "Give --mode and/or --weights-dir"; } ;;
    *)     die "Unknown --mode: $MODE (pull, build or link)" ;;
esac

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
