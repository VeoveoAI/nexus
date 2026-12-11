#!/bin/sh
set -eu

cd "$(dirname "$0")/../../.."
gallery_destination=${1:-dist/nexus-gallery}
gallery_profile=${2:-shared}
gallery_target=${CARGO_TARGET_DIR:-target}
gallery_web=crates/bevy_nexus3d/web
source_revision=bevy-0.20.1
if git_root=$(git rev-parse --show-toplevel 2>/dev/null) &&
    [ "$(CDPATH= cd "$git_root" && pwd -P)" = "$(pwd -P)" ] &&
    source_commit=$(git rev-parse --verify 'HEAD^{commit}' 2>/dev/null); then
    source_revision=$source_commit
fi
source_root="https://github.com/VeoveoAI/nexus/blob/$source_revision"

scenes_2d='pyramid-50-2d pyramid-100-2d pyramid-200-2d box-rain-1k box-rain-5k
box-rain-90k joint-lattice-100k joint-lattice-262k wrecking-ball-40k
wrecking-ball-4k dynamic-insertion-2d dam-break joint-lattice compound-colliders-2d polyline
cantilever-beam-2d sand-2d sand-emitter-2d elasticity elastic-cut-2d cohesion-sweep snowballs hourglass
balls-2d boxes-2d boxes-and-balls-2d pyramid-2d primitives-2d
spherical-joints-2d prismatic-joints-2d fixed-joints-2d'
scenes_3d='brick-ring-28k brick-ring-110k brick-walls-27k pyramids-500k
box-pile-32k jointed-drop box-columns-100k
ragdolls-on-cloth dynamic-insertion joints multibody-pendulum prismatic-joints sand-emitter box-pile
urdf mujoco-menagerie
compound-colliders pyramid trimesh cantilever-beam sand heightfield elastic-cut erosion snow jelly-drop
balls boxes boxes-and-balls primitives many-pyramids many-pyramids-batched
keva-tower spherical-joints fixed-joints revolute-joints revolute-joints-batched'

case "$gallery_profile" in
    standalone|shared) ;;
    *) printf 'Unknown gallery profile %s. Use standalone or shared.\n' "$gallery_profile" >&2; exit 2 ;;
esac

# Accept a directory alias at the root. Stage and lock the resolved output.
if [ -d "$gallery_destination" ]; then
    gallery_destination=$(CDPATH= cd "$gallery_destination" && pwd -P)
else
    if [ -e "$gallery_destination" ] || [ -L "$gallery_destination" ]; then
        printf 'Gallery destination is not a directory: %s\n' "$gallery_destination" >&2
        exit 1
    fi
    gallery_name=$(basename "$gallery_destination")
    gallery_parent=$(dirname "$gallery_destination")
    mkdir -p "$gallery_parent"
    gallery_parent=$(CDPATH= cd "$gallery_parent" && pwd -P)
    gallery_destination="$gallery_parent/$gallery_name"
fi

gallery_parent=$(dirname "$gallery_destination")
gallery_stage=$(mktemp -d "$gallery_parent/.nexus-gallery.XXXXXXXX")
gallery_lock="$gallery_parent/.$(basename "$gallery_destination").nexus-gallery.lock"
gallery_lock_owned=false
cleanup_gallery() {
    if [ "$gallery_lock_owned" = true ]; then
        rmdir "$gallery_lock"
    fi
    rm -rf "$gallery_stage"
}
trap cleanup_gallery 0
trap 'exit 1' 1 2 15

lock_publication() {
    remaining=60
    while ! mkdir "$gallery_lock" 2>/dev/null; do
        if [ "$remaining" -eq 0 ] || [ -L "$gallery_lock" ] || { [ -e "$gallery_lock" ] && [ ! -d "$gallery_lock" ]; }; then
            printf 'Could not acquire gallery publication lock: %s\n' "$gallery_lock" >&2
            exit 1
        fi
        remaining=$((remaining - 1))
        sleep 1
    done
    gallery_lock_owned=true
}

gallery_assets='nexus_gallery.js nexus_gallery_bg.wasm'
navigation_assets='gallery.css gallery-nav.mjs'

scene_source_url() {
    # Batched and single-world layouts share the substantive authoring recipes.
    case "$2" in
        many-pyramids-batched|revolute-joints-batched) source_scene=${2%-batched} ;;
        *) source_scene=$2 ;;
    esac
    module=$(printf '%s' "$source_scene" | tr '-' '_')
    printf '%s/crates/bevy_nexus%s/examples/scenes/%s.rs' "$source_root" "$1" "$module"
}

scene_source_link() {
    source_label=$(printf '%s' "${2%-$1}" | tr '-' ' ')
    source_dimension=$(printf '%s' "$1" | tr 'd' 'D')
    printf '<a class="source-link" href="%s" target="_blank" rel="noopener" aria-label="Rust source for %s, %s (opens in a new tab)">Rust source <span aria-hidden="true">↗</span></a>' \
        "$(scene_source_url "$1" "$2")" "$source_label" "$source_dimension"
}

robot_files() {
    case "$1" in
        urdf) model=openarm/openarm_v10.urdf; format=URDF ;;
        mujoco-menagerie) model=unitree_a1/a1.xml; format=MJCF ;;
        *) return ;;
    esac
    crate="$source_root/crates/bevy_nexus3d"
    printf '<p class="controls"><a href="%s/assets/robots/%s" target="_blank" rel="noopener">%s model ↗</a> · <a href="%s/examples/robot/mod.rs" target="_blank" rel="noopener">Bevy setup ↗</a> · <a href="%s/src/robots/loader.rs" target="_blank" rel="noopener">Asset loader ↗</a></p>' \
        "$crate" "$model" "$format" "$crate" "$crate"
}

write_source_slots() {
    slot_dimension=$1
    shift
    for slot_slug in "$@"; do
        printf 's|<!-- scene-source %s -->|%s|\n' "$slot_slug" "$(scene_source_link "$slot_dimension" "$slot_slug")"
    done
}

stage_catalog() {
    source_slots="$gallery_stage/.source-slots.sed"
    catalog="$gallery_stage/index.html"
    write_source_slots 2d $scenes_2d >"$source_slots"
    write_source_slots 3d $scenes_3d >>"$source_slots"
    sed -f "$source_slots" "$gallery_web/gallery-index.html" >"$catalog"
    if [ "$(grep -Fc 'class="source-link"' "$catalog" || :)" -ne "$(wc -l <"$source_slots")" ] ||
        grep -Fq '<!-- scene-source ' "$catalog"; then
        printf 'Catalog source slots must match the gallery scene routes.\n' >&2
        exit 1
    fi
}

stage_navigation() {
    mkdir -p "$gallery_stage/previews"
    for asset in $navigation_assets; do
        cp "$gallery_web/$asset" "$gallery_stage/$asset"
    done
    for slug in "$@"; do
        cp "$gallery_web/previews/$slug.webp" "$gallery_stage/previews/$slug.webp"
    done
    stage_catalog
}

bind_gallery() {
    wasm-bindgen --target web --no-typescript --out-name nexus_gallery --out-dir "$2" \
        "$gallery_target/wasm32-unknown-unknown/release/examples/$1.wasm"
}

stage_dimension() {
    dimension=$1
    shift
    if [ "$gallery_profile" = shared ]; then
        cargo build --locked --release --target wasm32-unknown-unknown \
            -p "bevy_nexus$dimension" --features shared-gallery --example "gallery-$dimension"
        bind_gallery "gallery-$dimension" "$gallery_stage/_wasm/$dimension"
    else
        features=gallery
        if [ "$dimension" = 3d ]; then features=gallery,robots; fi
        cargo build --locked --release --target wasm32-unknown-unknown \
            -p "bevy_nexus$dimension" --features "$features" --examples
    fi
    for example in "$@"; do
        page="$gallery_stage/$example"
        source_link=$(scene_source_link "$dimension" "$example")
        mkdir -p "$page"
        bundle_attribute=
        if [ "$gallery_profile" = shared ]; then
            bundle_attribute=" data-bundle=\"../_wasm/$dimension/nexus_gallery.js\""
        else
            bind_gallery "$example" "$page"
        fi
        sed \
            -e "s|<html lang=\"en\">|<html lang=\"en\" data-scene=\"$example\"$bundle_attribute>|" \
            -e 's|<!-- packaged-navigation -->|<link rel="stylesheet" href="../gallery.css"><script type="module" src="../gallery-nav.mjs"></script>|' \
            -e 's|id="player-navigation" hidden|id="player-navigation"|' \
            -e "s|<!-- scene-source -->|$source_link|" \
            -e "s|<!-- robot-files -->|$(robot_files "$example")|" \
            -e "s|<!-- scene-preview -->|<img id=\"scene-poster\" class=\"scene-poster\" src=\"../previews/$example.webp\" alt=\"\" fetchpriority=\"high\">|" \
            "$gallery_web/gallery.html" >"$page/index.html"
    done
}

# Bevy resolves the default assets directory relative to the player URL.
# Keep model dependencies beside their page in both packaging profiles.
stage_robot_assets() {
    mkdir -p "$gallery_stage/$1/assets/robots"
    cp -R "crates/bevy_nexus3d/assets/robots/$2" "$gallery_stage/$1/assets/robots/"
}

check_robot_assets() (
    cd "$gallery_stage"
    find urdf/assets mujoco-menagerie/assets -print | while IFS= read -r path; do
        if [ -L "$path" ]; then
            printf 'Unexpected link in robot assets: %s\n' "$path" >&2
            exit 1
        elif [ -d "$path" ]; then
            check_destination "$gallery_destination/$path" -d directory
        else
            check_files "$path"
        fi
    done
)

check_destination() {
    if [ -L "$1" ] || { [ -e "$1" ] && ! test "$2" "$1"; }; then
        printf 'Cannot publish gallery to %s: expected a regular %s\n' "$1" "$3" >&2
        exit 1
    fi
}

check_files() {
    for generated in "$@"; do
        if [ ! -f "$gallery_stage/$generated" ]; then
            printf 'Missing staged gallery file %s\n' "$generated" >&2
            exit 1
        fi
        check_destination "$gallery_destination/$generated" -f file
    done
}

check_dimension() {
    check_dimension_name=$1
    shift
    if [ "$gallery_profile" = shared ]; then
        check_destination "$gallery_destination/_wasm" -d directory
        check_destination "$gallery_destination/_wasm/$check_dimension_name" -d directory
        for check_asset in $gallery_assets; do
            check_files "_wasm/$check_dimension_name/$check_asset"
        done
    fi
    for check_example in "$@"; do
        check_destination "$gallery_destination/$check_example" -d directory
        check_files "$check_example/index.html"
        if [ "$gallery_profile" = standalone ]; then
            for check_asset in $gallery_assets; do
                check_files "$check_example/$check_asset"
            done
        fi
    done
}

check_navigation() {
    check_destination "$gallery_destination/previews" -d directory
    check_files index.html $navigation_assets
    for slug in "$@"; do
        check_files "previews/$slug.webp"
    done
}

publish_navigation() {
    mkdir -p "$gallery_destination/previews"
    for asset in $navigation_assets; do
        mv -f "$gallery_stage/$asset" "$gallery_destination/$asset"
    done
    for slug in "$@"; do
        mv -f "$gallery_stage/previews/$slug.webp" "$gallery_destination/previews/$slug.webp"
    done
}

publish_bundle() (
    mkdir -p "$gallery_destination/$1"
    for asset in $gallery_assets; do
        mv -f "$gallery_stage/$1/$asset" "$gallery_destination/$1/$asset"
    done
)

retire_bundle() (
    if [ -L "$1" ]; then
        exit 0
    fi
    for asset in $gallery_assets; do
        if [ -f "$1/$asset" ] && [ ! -L "$1/$asset" ]; then
            rm -f "$1/$asset"
        fi
    done
)

publish_dimension() {
    dimension=$1
    shift
    prior_shared=false
    if [ "$gallery_profile" = shared ]; then
        publish_bundle "_wasm/$dimension"
    fi
    for example in "$@"; do
        page="$gallery_destination/$example"
        prior_standalone=false
        if [ -f "$page/index.html" ] &&
            grep -Fq 'window.nexusGallery = { status:' "$page/index.html"; then
            if grep -Fq "data-bundle=\"../_wasm/$dimension/nexus_gallery.js\"" "$page/index.html"; then
                prior_shared=true
            elif ! grep -Fq 'data-bundle=' "$page/index.html"; then
                prior_standalone=true
            fi
        fi
        if [ "$gallery_profile" = standalone ]; then
            publish_bundle "$example"
        else
            mkdir -p "$page"
        fi
        mv -f "$gallery_stage/$example/index.html" "$page/index.html"
        if [ "$gallery_profile" = shared ] && [ "$prior_standalone" = true ]; then
            retire_bundle "$page"
        fi
    done
    if [ "$gallery_profile" = standalone ] && [ "$prior_shared" = true ] &&
        [ ! -L "$gallery_destination/_wasm" ]; then
        retire_bundle "$gallery_destination/_wasm/$dimension"
    fi
}

stage_navigation $scenes_2d $scenes_3d
stage_dimension 2d $scenes_2d
stage_dimension 3d $scenes_3d
stage_robot_assets urdf openarm
stage_robot_assets mujoco-menagerie unitree_a1

lock_publication
check_destination "$gallery_destination" -d directory
check_navigation $scenes_2d $scenes_3d
check_dimension 2d $scenes_2d
check_dimension 3d $scenes_3d
check_robot_assets

mkdir -p "$gallery_destination"
publish_navigation $scenes_2d $scenes_3d
for example in urdf mujoco-menagerie; do
    mkdir -p "$gallery_destination/$example"
    cp -R "$gallery_stage/$example/assets" "$gallery_destination/$example/"
done
publish_dimension 2d $scenes_2d
publish_dimension 3d $scenes_3d
mv -f "$gallery_stage/index.html" "$gallery_destination/index.html"
