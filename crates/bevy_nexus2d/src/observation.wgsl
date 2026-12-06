struct Health {
    ticks: u32,
    peak_pairs: u32,
    capacity: u32,
    peak_unsolved: u32,
    first_pair_limit: u32,
    first_unconverged: u32,
    first_unsolved: u32,
}
@group(0) @binding(0) var<storage, read> pairs: array<u32>;
@group(0) @binding(1) var<storage, read> converged: array<u32>;
@group(0) @binding(2) var<storage, read_write> health: Health;
@group(0) @binding(5) var<storage, read> color_buckets: array<u32>;

fn pairs_tick() {
    health.ticks += 1u;
    health.peak_pairs = max(health.peak_pairs, pairs[0]);
    if health.first_pair_limit == 0u && pairs[0] >= health.capacity {
        health.first_pair_limit = health.ticks;
    }
}

@compute @workgroup_size(1)
fn record() {
    pairs_tick();
    if health.first_unconverged == 0u && converged[0] == 0u {
        health.first_unconverged = health.ticks;
    }
    let tail = arrayLength(&color_buckets) - 1u;
    let unsolved = color_buckets[tail] - color_buckets[tail - 1u];
    health.peak_unsolved = max(health.peak_unsolved, unsolved);
    if health.first_unsolved == 0u && unsolved != 0u {
        health.first_unsolved = health.ticks;
    }
}

@compute @workgroup_size(1)
fn inert() {
    pairs_tick();
}

@compute @workgroup_size(1)
fn empty() {
    health.ticks += 1u;
}

@group(0) @binding(3) var<storage, read> positions: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> histogram: array<atomic<u32>>;

fn ordered(value: f32) -> u32 {
    let bits = bitcast<u32>(value);
    return bits ^ select(0x80000000u, 0xffffffffu, (bits & 0x80000000u) != 0u);
}

@compute @workgroup_size(64)
fn surge(@builtin(global_invocation_id) thread: vec3<u32>) {
    if thread.x >= atomicLoad(&histogram[0]) {
        return;
    }
    let point = positions[thread.x];
    let exponent_mask = vec2<u32>(0x7f800000u);
    if any((bitcast<vec2<u32>>(point) & exponent_mask) == exponent_mask) {
        atomicAdd(&histogram[5], 1u);
        return;
    }
    let x = ordered(point.x);
    atomicMin(&histogram[3], x);
    atomicMax(&histogram[4], x);
    let low = bitcast<f32>(atomicLoad(&histogram[1]));
    let width = bitcast<f32>(atomicLoad(&histogram[2]));
    let bin = floor((point.x - low) / width);
    if bin < 0.0 {
        atomicAdd(&histogram[6], 1u);
    } else if bin >= f32(arrayLength(&histogram) - 8u) {
        atomicAdd(&histogram[7], 1u);
    } else {
        atomicAdd(&histogram[8u + u32(bin)], 1u);
    }
}
