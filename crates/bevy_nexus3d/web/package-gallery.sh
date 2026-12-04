#!/bin/sh
set -eu

cd "$(dirname "$0")/../../.."
gallery_destination=${1:-dist/nexus-gallery}
gallery_profile=${2:-standalone}
gallery_target=${CARGO_TARGET_DIR:-target}
gallery_web=crates/bevy_nexus3d/web
scenes_2d='dynamic-insertion-2d dam-break joint-lattice compound-colliders-2d polyline
cantilever-beam-2d sand-2d sand-emitter-2d elasticity elastic-cut-2d cohesion-sweep snowballs hourglass'
scenes_3d='dynamic-insertion joints multibody-pendulum prismatic-joints sand-emitter box-pile
compound-colliders pyramid trimesh cantilever-beam sand heightfield elastic-cut erosion snow jelly-drop'

case "$gallery_profile" in
    standalone|shared) ;;
    *) printf 'Unknown gallery profile %s. Use standalone or shared.\n' "$gallery_profile" >&2; exit 2 ;;
esac

bind_gallery() {
    wasm-bindgen --target web --no-typescript --out-name nexus_gallery --out-dir "$2" \
        "$gallery_target/wasm32-unknown-unknown/release/examples/$1.wasm"
}

package_dimension() {
    dimension=$1
    shift
    if [ "$gallery_profile" = shared ]; then
        cargo build --locked --release --target wasm32-unknown-unknown \
            -p "bevy_nexus$dimension" --features shared-gallery --example "gallery-$dimension"
        bind_gallery "gallery-$dimension" "$gallery_destination/_wasm/$dimension"
    else
        cargo build --locked --release --target wasm32-unknown-unknown \
            -p "bevy_nexus$dimension" --features gallery --examples
    fi
    for example in "$@"; do
        page="$gallery_destination/$example"
        mkdir -p "$page"
        if [ "$gallery_profile" = shared ]; then
            sed "s|<html lang=\"en\">|<html lang=\"en\" data-bundle=\"../_wasm/$dimension/nexus_gallery.js\">|" \
                "$gallery_web/gallery.html" >"$page/index.html"
        else
            bind_gallery "$example" "$page"
            cp "$gallery_web/gallery.html" "$page/index.html"
        fi
    done
}

mkdir -p "$gallery_destination"
package_dimension 2d $scenes_2d
package_dimension 3d $scenes_3d
cp "$gallery_web/gallery-index.html" "$gallery_destination/index.html"
