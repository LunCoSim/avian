//! With a [`SolveOrder`], the result does not depend on how entities are numbered.

use super::*;
use crate::dynamics::solver::SolveOrder;

/// Joint chains that fall onto the ground and each other, next to loose boxes. Returns the
/// bits of every pose, in the order in which the scene names its bodies.
fn run(seed: Option<u32>, ordered: bool) -> Vec<u64> {
    let mut app = create_app();
    if let Some(mut random) = seed {
        // Free entity numbers in a shuffled order. New entities take them.
        let mut spawned: Vec<Entity> = (0..4096)
            .map(|_| app.world_mut().spawn_empty().id())
            .collect();
        for last in (1..spawned.len()).rev() {
            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            spawned.swap(last, (random >> 8) as usize % (last + 1));
        }
        for entity in spawned {
            app.world_mut().despawn(entity);
        }
    }
    let mut rank = 0;
    let mut order = move || {
        rank += 1;
        SolveOrder(rank)
    };
    let world = app.world_mut();
    let mut place = |bundle: (RigidBody, Collider, Transform)| {
        let mut entity = world.spawn(bundle);
        entity.insert(ColliderDensity(1.0));
        if ordered {
            entity.insert(order());
        }
        entity.id()
    };
    place((
        RigidBody::Static,
        Collider::cuboid(40.0, 1.0, 40.0),
        Transform::from_xyz(0.0, -0.5, 0.0),
    ));
    let mut bodies = Vec::new();
    for column in 0..4 {
        for row in 0..5 {
            let (x, y) = (
                column as f32 * 0.9 + row as f32 * 0.2,
                0.6 + row as f32 * 1.05,
            );
            bodies.push(place((
                RigidBody::Dynamic,
                Collider::cuboid(1.0, 1.0, 1.0),
                Transform::from_xyz(x, y, row as f32 * 0.1),
            )));
        }
    }
    for (index, pair) in bodies.windows(2).enumerate() {
        if index % 5 < 2 {
            let mut joint = world.spawn(
                RevoluteJoint::new(pair[0], pair[1])
                    .with_local_anchor1(Vector::new(0.1, 0.52, 0.0))
                    .with_local_anchor2(Vector::new(-0.1, -0.52, 0.0)),
            );
            if ordered {
                joint.insert(SolveOrder(1000 + index as u32));
            }
        }
    }
    for _ in 0..120 {
        app.update();
    }
    let mut bits = Vec::new();
    for body in bodies {
        let position = app.world().get::<Position>(body).unwrap().0;
        let rotation = app.world().get::<Rotation>(body).unwrap().0;
        bits.extend(position.to_array().map(|value| (value as f64).to_bits()));
        bits.extend(rotation.to_array().map(|value| (value as f64).to_bits()));
    }
    bits
}

#[test]
fn entity_numbers_do_not_reach_an_ordered_scene() {
    let expected = run(None, true);
    for seed in [1, 2, 3] {
        assert_eq!(run(Some(seed), true), expected, "seed {seed}");
    }
    // The scene is one that the numbers do reach.
    assert_ne!(run(Some(1), false), run(None, false));
}
