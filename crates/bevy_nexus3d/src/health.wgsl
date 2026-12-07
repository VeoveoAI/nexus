struct Health {
    pair_capacity: u32,
    coloring_inert: u32,
    ticks: u32,
    last_pairs: u32,
    max_pairs: u32,
    first_invalid_tick: u32,
    invalid_code: u32,
}

@group(0) @binding(0) var<storage, read> collision_pairs: array<u32>;
@group(0) @binding(1) var<storage, read> coloring_converged: array<u32>;
@group(0) @binding(2) var<storage, read_write> health: Health;

struct MultibodyHealth {
    capacity: u32,
    peak_demand: u32,
    first_overflow_tick: u32,
}

@group(0) @binding(3) var<storage, read> multibody_demand: array<u32>;
@group(0) @binding(4) var<storage, read_write> multibody_health: MultibodyHealth;

struct BatchHealth {
    environments: u32,
    bucket_end: u32,
    peak_unsolved: u32,
    first_unsolved_tick: u32,
}

@group(0) @binding(5) var<storage, read> color_buckets: array<u32>;
@group(0) @binding(6) var<storage, read_write> batch_health: BatchHealth;

fn record_pairs() {
    health.ticks += 1u;
    health.last_pairs = collision_pairs[0];
    health.max_pairs = max(health.max_pairs, health.last_pairs);
    if (health.first_invalid_tick == 0u && health.last_pairs >= health.pair_capacity) {
        health.first_invalid_tick = health.ticks;
        health.invalid_code = 1u;
    }
}

fn check_coloring() {
    if (health.first_invalid_tick == 0u && health.coloring_inert == 0u && coloring_converged[0] == 0u) {
        health.first_invalid_tick = health.ticks;
        health.invalid_code = 2u;
    }
}

@compute @workgroup_size(1)
fn audit_tick() {
    record_pairs();
    check_coloring();
}

@compute @workgroup_size(1)
fn audit_pairs_only() {
    record_pairs();
}

fn check_multibody_capacity() {
    let demand = multibody_demand[0];
    multibody_health.peak_demand = max(multibody_health.peak_demand, demand);
    if (demand > multibody_health.capacity && multibody_health.first_overflow_tick == 0u) {
        multibody_health.first_overflow_tick = health.ticks;
        if (health.first_invalid_tick == 0u) {
            health.first_invalid_tick = health.ticks;
            health.invalid_code = 3u;
        }
    }
}

fn check_unsolved_contacts() {
    if (health.coloring_inert != 0u) {
        return;
    }
    // The last color groups the unsolved active constraints for every
    // environment. This includes neither gap slots nor multibody-owned contacts.
    let end = batch_health.bucket_end;
    let unsolved = color_buckets[end] - color_buckets[end - batch_health.environments];
    batch_health.peak_unsolved = max(batch_health.peak_unsolved, unsolved);
    if (unsolved != 0u && batch_health.first_unsolved_tick == 0u) {
        batch_health.first_unsolved_tick = health.ticks;
        if (health.first_invalid_tick == 0u) {
            health.first_invalid_tick = health.ticks;
            health.invalid_code = 4u;
        }
    }
}

@compute @workgroup_size(1)
fn audit_multibody_tick() {
    record_pairs();
    check_coloring();
    check_multibody_capacity();
}

@compute @workgroup_size(1)
fn audit_batch_tick() {
    record_pairs();
    check_coloring();
    check_unsolved_contacts();
}

@compute @workgroup_size(1)
fn audit_unsolved_and_multibody_tick() {
    record_pairs();
    check_coloring();
    check_multibody_capacity();
    check_unsolved_contacts();
}

@compute @workgroup_size(1)
fn audit_empty_tick() {
    health.ticks += 1u;
    health.last_pairs = 0u;
}
