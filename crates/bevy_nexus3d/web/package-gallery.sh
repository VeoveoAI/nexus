#!/bin/sh
set -eu

cd "$(dirname "$0")/../../.."
gallery_destination=${1:-dist/nexus-gallery}
gallery_target=${CARGO_TARGET_DIR:-target}
gallery_web=crates/bevy_nexus3d/web

for gallery_package in bevy_nexus3d bevy_nexus2d; do
    cargo build --locked --release --target wasm32-unknown-unknown \
        -p "$gallery_package" --features gallery --examples
done

mkdir -p "$gallery_destination"
for gallery_example in dynamic-insertion dynamic-insertion-2d joints \
    multibody-pendulum prismatic-joints dam-break sand-emitter box-pile \
    joint-lattice compound-colliders compound-colliders-2d pyramid trimesh polyline; do
    gallery_page="$gallery_destination/$gallery_example"
    wasm-bindgen --target web --no-typescript --out-name nexus_gallery \
        --out-dir "$gallery_page" \
        "$gallery_target/wasm32-unknown-unknown/release/examples/$gallery_example.wasm"
    cp "$gallery_web/gallery.html" "$gallery_page/index.html"
done
cp "$gallery_web/gallery-index.html" "$gallery_destination/index.html"
