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

@compute @workgroup_size(1)
fn audit_tick() {
    health.ticks += 1u;
    health.last_pairs = collision_pairs[0];
    health.max_pairs = max(health.max_pairs, health.last_pairs);
    if (health.first_invalid_tick == 0u) {
        if (health.last_pairs >= health.pair_capacity) {
            health.first_invalid_tick = health.ticks;
            health.invalid_code = 1u;
        } else if (health.coloring_inert == 0u && coloring_converged[0] == 0u) {
            health.first_invalid_tick = health.ticks;
            health.invalid_code = 2u;
        }
    }
}

@compute @workgroup_size(1)
fn audit_pairs_only() {
    health.ticks += 1u;
    health.last_pairs = collision_pairs[0];
    health.max_pairs = max(health.max_pairs, health.last_pairs);
    if (health.first_invalid_tick == 0u && health.last_pairs >= health.pair_capacity) {
        health.first_invalid_tick = health.ticks;
        health.invalid_code = 1u;
    }
}

@compute @workgroup_size(1)
fn audit_empty_tick() {
    health.ticks += 1u;
    health.last_pairs = 0u;
}
