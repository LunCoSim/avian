//! Position drives of hinges and sliders, judged against exact statics.
//!
//! Gravity acts along -Y and every hinge turns about Z, so the mechanisms stay in a
//! plane. A mechanism at rest carries exactly its gravity moment at each hinge, and
//! a spring drive carries `stiffness * angle`. Their ratio is the softness that the
//! solver adds to the drive: 1 is exact.

use core::time::Duration;

use bevy::{
    ecs::schedule::{LogLevel, ScheduleBuildSettings},
    mesh::MeshPlugin,
    prelude::*,
    time::TimeUpdateStrategy,
};

use crate::prelude::*;

const HZ: f64 = 60.0;
const G: f64 = 1.62;
const HALF: f64 = 0.125;

fn app(substeps: u32) -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        PhysicsPlugins::default(),
        TransformPlugin,
        AssetPlugin::default(),
        bevy::diagnostic::DiagnosticsPlugin,
        MeshPlugin,
    ));
    let step = Duration::from_secs_f64(1.0 / HZ);
    app.insert_resource(SubstepCount(substeps))
        .insert_resource(Gravity(Vec3::NEG_Y * G as f32))
        .insert_resource(Time::<Fixed>::from_duration(step))
        .insert_resource(TimeUpdateStrategy::ManualDuration(step));
    app.edit_schedule(SubstepSchedule, |schedule| {
        schedule.set_build_settings(ScheduleBuildSettings {
            ambiguity_detection: LogLevel::Error,
            ..default()
        });
    });
    app.finish();
    app
}

fn body(app: &mut App, mass: f32, inertia: f32, at: RVector) -> Entity {
    app.world_mut()
        .spawn((
            RigidBody::Dynamic,
            Position(at),
            Mass(mass),
            AngularInertia::new(Vec3::splat(inertia)),
            CenterOfMass(Vec3::ZERO),
            SleepingDisabled,
        ))
        .id()
}

fn anchor(app: &mut App, at: RVector) -> Entity {
    app.world_mut()
        .spawn((RigidBody::Static, Position(at)))
        .id()
}

fn spring(stiffness: f64, damping: f64) -> AngularMotor {
    AngularMotor::new(MotorModel::ForceBased {
        stiffness: stiffness as f32,
        damping: damping as f32,
    })
}

struct Chain {
    links: Vec<Entity>,
    joints: Vec<Entity>,
    stiffness: Vec<f64>,
}

/// The chains of LunCoSim's `pendulum_reference`: horizontal links of 0.25 m and
/// 1 kg. Stiffness and damping grow with the square of the number of carried links.
fn chain(
    app: &mut App,
    count: usize,
    edit: impl Fn(usize, RevoluteJoint) -> RevoluteJoint,
) -> Chain {
    let mut previous = anchor(app, RVector::ZERO);
    let (mut links, mut joints, mut stiffness) = (vec![], vec![], vec![]);
    for index in 0..count {
        let link = body(app, 1.0, 0.01, RVector::X * (HALF * (2 * index + 1) as f64));
        let carried = ((count - index) * (count - index)) as f64;
        let k = (0.125 * carried).to_degrees();
        let c = (0.02 * carried).to_degrees();
        let first = if index == 0 { 0.0 } else { HALF as f32 };
        let joint = RevoluteJoint::new(previous, link)
            .with_local_anchor1(Vec3::X * first)
            .with_local_anchor2(Vec3::NEG_X * HALF as f32)
            .with_motor(spring(k, c));
        joints.push(
            app.world_mut()
                .spawn((edit(index, joint), JointForces::new()))
                .id(),
        );
        links.push(link);
        stiffness.push(k);
        previous = link;
    }
    Chain {
        links,
        joints,
        stiffness,
    }
}

fn pitch(app: &App, body: Entity) -> f64 {
    let along = app.world().get::<Rotation>(body).unwrap().0 * Vec3::X;
    f64::from(along.y).atan2(f64::from(along.x))
}

struct Sample {
    /// Joint angles.
    angles: Vec<f64>,
    /// Gravity moment at each hinge, from the body poses alone.
    moments: Vec<f64>,
    /// Reported drive torque.
    torques: Vec<f64>,
    /// Spring law at the measured angle, over the gravity moment.
    softness: Vec<f64>,
    speed: f64,
}

fn sample(app: &App, chain: &Chain) -> Sample {
    let pitches: Vec<f64> = chain.links.iter().map(|link| pitch(app, *link)).collect();
    let positions: Vec<f64> = chain
        .links
        .iter()
        .map(|link| app.world().get::<Position>(*link).unwrap().0.x)
        .collect();
    let count = pitches.len();
    let angles: Vec<f64> = (0..count)
        .map(|i| pitches[i] - if i == 0 { 0.0 } else { pitches[i - 1] })
        .collect();
    let moments: Vec<f64> = (0..count)
        .map(|i| {
            let hinge = positions[i] - HALF * pitches[i].cos();
            (i..count).map(|j| G * (positions[j] - hinge)).sum()
        })
        .collect();
    Sample {
        torques: chain
            .joints
            .iter()
            .map(|joint| {
                f64::from(
                    app.world()
                        .get::<JointForces>(*joint)
                        .unwrap()
                        .motor_force(),
                )
            })
            .collect(),
        softness: (0..count)
            .map(|i| -chain.stiffness[i] * angles[i] / moments[i])
            .collect(),
        speed: chain
            .links
            .iter()
            .map(|link| f64::from(app.world().get::<LinearVelocity>(*link).unwrap().0.length()))
            .fold(0.0, f64::max),
        angles,
        moments,
    }
}

/// Joint angles at which every spring carries its gravity moment exactly.
fn exact_sag(stiffness: &[f64]) -> Vec<f64> {
    let count = stiffness.len();
    let mut angles = vec![0.0; count];
    for _ in 0..200 {
        let mut pitch = 0.0;
        let mut hinge = 0.0;
        let (mut hinges, mut centres) = (vec![], vec![]);
        for angle in &angles {
            pitch += angle;
            hinges.push(hinge);
            centres.push(hinge + HALF * f64::cos(pitch));
            hinge += 2.0 * HALF * f64::cos(pitch);
        }
        for i in 0..count {
            let moment: f64 = (i..count).map(|j| G * (centres[j] - hinges[i])).sum();
            angles[i] = -moment / stiffness[i];
        }
    }
    angles
}

fn run(app: &mut App, seconds: f64) {
    for _ in 0..(seconds * HZ).round() as usize {
        app.update();
    }
}

/// Every hinge of a chain at rest holds its gravity moment at the authored stiffness,
/// whatever the substep count and however many links it carries.
#[test]
fn chains_hold_their_load_at_the_authored_stiffness() {
    for count in [1, 2, 7] {
        for substeps in [8, 64] {
            let mut app = app(substeps);
            let chain = chain(&mut app, count, |_, joint| joint);
            run(&mut app, 30.0);
            let s = sample(&app, &chain);
            let exact = exact_sag(&chain.stiffness);
            let softness = s.softness.iter().copied().fold(0.0, f64::max);
            let torque = (0..count)
                .map(|i| (s.torques[i] - s.moments[i]).abs() / s.moments[i])
                .fold(0.0, f64::max);
            println!(
                "SERVO links={count} substeps={substeps} root={:.3} mrad exact={:.3} mrad softness root={:.4} max={softness:.4} torque_err={torque:.5} speed={:.1e}",
                -s.angles[0] * 1e3,
                -exact[0] * 1e3,
                s.softness[0],
                s.speed,
            );
            assert!(s.speed < 1e-4, "{count} links do not rest: {}", s.speed);
            for i in 0..count {
                assert!(-exact[i] > 0.02, "the load must bend the drive");
                assert!(
                    (s.angles[i] - exact[i]).abs() < 1e-4,
                    "joint {i} of {count}"
                );
                assert!((s.softness[i] - 1.0).abs() < 0.01, "joint {i} of {count}");
            }
            assert!(
                torque < 0.01,
                "{count} links: reported torque is {torque} off"
            );
        }
    }
}

/// Gains per unit of inertia scale with the two bodies of the joint, not with the load.
/// An armature stores momentum and carries no static load.
#[test]
fn normalized_drives_and_armatures_hold_their_load() {
    let inverse_inertia = 100.0;
    for (model, stiffness) in [
        (
            MotorModel::AccelerationBased {
                stiffness: 1500.0,
                damping: 60.0,
            },
            1500.0 / inverse_inertia,
        ),
        (
            MotorModel::SpringDamper {
                frequency: 5.0,
                damping_ratio: 1.0,
            },
            (core::f64::consts::TAU * 5.0).powi(2) / inverse_inertia,
        ),
    ] {
        for armature in [0.0, 0.1] {
            let mut app = app(8);
            let mut chain = chain(&mut app, 1, |_, joint| {
                joint
                    .with_motor(AngularMotor::new(model))
                    .with_armature(armature)
            });
            chain.stiffness = vec![stiffness];
            run(&mut app, 20.0);
            let s = sample(&app, &chain);
            assert!(s.angles[0] < -5e-3);
            assert!(
                (s.softness[0] - 1.0).abs() < 0.01,
                "{model:?}: {}",
                s.softness[0]
            );
            assert!((s.torques[0] / s.moments[0] - 1.0).abs() < 0.01);
        }
    }
}

/// The torque limit bounds what a drive holds. A drive with a zero limit does nothing,
/// also when another drive of the mechanism works.
#[test]
fn torque_limits_bound_a_drive_in_a_chain() {
    let fall = |cap: Option<f32>| {
        let mut app = app(8);
        let chain = chain(&mut app, 3, |index, joint| match (index, cap) {
            (0, Some(cap)) => {
                let motor = joint.motor.with_max_torque(cap);
                joint.with_motor(motor)
            }
            (0, None) => {
                let mut motor = joint.motor;
                motor.set_enabled(false);
                joint.with_motor(motor)
            }
            _ => joint,
        });
        let mut most: f64 = 0.0;
        for _ in 0..30 {
            app.update();
            most = most.max(sample(&app, &chain).torques[0]);
        }
        (pitch(&app, chain.links[0]), most)
    };
    let (free, _) = fall(None);
    let (zero, none) = fall(Some(0.0));
    let (limited, most) = fall(Some(0.5));
    let (held, full) = fall(Some(100.0));
    assert!(free < -0.3, "an undriven chain falls: {free}");
    assert!(
        (zero - free).abs() < 1e-4 && none == 0.0,
        "{zero} {free} {none}"
    );
    assert!(limited < -0.1 && limited > free, "{limited}");
    assert!(most > 0.499 && most < 0.5 + 1e-5, "{most}");
    assert!(held > -0.1 && full > 1.5, "{held} {full}");
}

/// Drive a body in free space about its own centre with a spring, and compare the
/// motion with the damped oscillator.
fn oscillator_error(substeps: u32, stiffness: f64, damping: f64) -> f64 {
    let mut app = app(substeps);
    app.insert_resource(Gravity(Vec3::ZERO));
    let base = anchor(&mut app, RVector::ZERO);
    // A pendulum: the inertia about the hinge is 0.01 + 1 * 0.125^2.
    let link = body(&mut app, 1.0, 0.01, RVector::X * HALF);
    app.world_mut().spawn(
        RevoluteJoint::new(base, link)
            .with_local_anchor2(Vec3::NEG_X * HALF as f32)
            .with_motor(spring(stiffness, damping).with_target_position(0.1)),
    );
    let inertia = 0.01 + HALF * HALF;
    let decay = damping / (2.0 * inertia);
    let frequency = (stiffness / inertia - decay * decay).sqrt();
    let start = 1.0 / HZ;
    app.update();
    let first = pitch(&app, link);
    let mut worst: f64 = 0.0;
    // The first update may or may not step, so align the clock with the first motion.
    let mut time = if first == 0.0 { 0.0 } else { start };
    for _ in 0..60 {
        app.update();
        time += start;
        let exact = 0.1
            * (1.0
                - (-decay * time).exp()
                    * ((frequency * time).cos() + decay / frequency * (frequency * time).sin()));
        worst = worst.max((pitch(&app, link) - exact).abs() / 0.1);
    }
    worst
}

/// The authored damping and stiffness set the motion: the error is that of the implicit
/// substep, and shrinks with it.
#[test]
fn a_driven_pendulum_follows_the_damped_oscillator() {
    for (stiffness, damping, limit) in [(4.0, 0.1, 0.05), (4.0, 0.4, 0.02), (40.0, 1.0, 0.05)] {
        let [coarse, fine] = [8, 64].map(|substeps| oscillator_error(substeps, stiffness, damping));
        println!("OSCILLATOR k={stiffness} c={damping} 8: {coarse:.4} 64: {fine:.4}");
        assert!(coarse < limit, "{coarse}");
        assert!(fine < 0.2 * coarse, "{coarse} {fine}");
    }
}

/// A spring that presses a link against its hinge limit rests on it.
#[test]
fn a_drive_rests_on_the_limit_it_presses() {
    for (stiffness, damping) in [(50.0, 5.0), (1000.0, 20.0)] {
        let mut app = app(8);
        let base = anchor(&mut app, RVector::ZERO);
        let link = body(&mut app, 1.0, 0.01, RVector::X * HALF);
        app.world_mut().spawn(
            RevoluteJoint::new(base, link)
                .with_local_anchor2(Vec3::NEG_X * HALF as f32)
                .with_angle_limits(-0.2, 0.2)
                .with_motor(spring(stiffness, damping).with_target_position(1.0)),
        );
        run(&mut app, 3.0);
        let mut speed: f32 = 0.0;
        let mut angle: f64 = 0.0;
        for _ in 0..60 {
            app.update();
            speed = speed.max(app.world().get::<AngularVelocity>(link).unwrap().0.length());
            angle = angle.max(pitch(&app, link));
        }
        println!("LIMIT k={stiffness} c={damping} angle={angle:.5} speed={speed:.2e}");
        assert!((angle - 0.2).abs() < 1e-3, "{angle}");
        assert!(speed < 1e-3, "{speed}");
    }
}

/// A four-bar parallelogram held by one spring at a ground hinge. Exact: the moment of
/// all three bars about the drive angle, `k q = G (m a + m a + m 2a) cos q`.
fn four_bar_softness(substeps: u32, floating: bool) -> f64 {
    let mut app = app(substeps);
    let bar = 2.0 * HALF;
    let ground = anchor(&mut app, RVector::ZERO);
    // A floating frame closes the loop between bodies that all can move.
    let frame = if floating {
        let frame = body(&mut app, 5.0, 0.2, RVector::ZERO);
        app.world_mut().spawn(FixedJoint::new(ground, frame));
        frame
    } else {
        ground
    };
    let lower = body(&mut app, 1.0, 0.01, RVector::X * HALF);
    let upper = body(&mut app, 1.0, 0.01, RVector::new(HALF, bar, 0.0));
    let coupler = body(&mut app, 1.0, 0.01, RVector::new(bar, HALF, 0.0));
    let (k, c) = (28.0, 4.0);
    let half = HALF as f32;
    app.world_mut().spawn(
        RevoluteJoint::new(frame, lower)
            .with_local_anchor2(Vec3::NEG_X * half)
            .with_motor(spring(k, c)),
    );
    app.world_mut().spawn(
        RevoluteJoint::new(frame, upper)
            .with_local_anchor1(Vec3::Y * bar as f32)
            .with_local_anchor2(Vec3::NEG_X * half),
    );
    for (link, side) in [(lower, -half), (upper, half)] {
        app.world_mut().spawn(
            RevoluteJoint::new(link, coupler)
                .with_local_anchor1(Vec3::X * half)
                .with_local_anchor2(Vec3::Y * side),
        );
    }
    run(&mut app, 30.0);
    let q = -pitch(&app, lower);
    k * q / (G * (HALF + HALF + bar) * q.cos())
}

/// The joint that closes a loop is left to the passes after the solve. It carries no
/// load the others cannot, so the drive still holds at its stiffness.
#[test]
fn a_drive_holds_a_closed_loop() {
    for floating in [false, true] {
        for substeps in [8, 64] {
            let softness = four_bar_softness(substeps, floating);
            println!("FOURBAR floating={floating} substeps={substeps} softness={softness:.4}");
            assert!((softness - 1.0).abs() < 0.01, "{softness}");
        }
    }
}

/// A 200 kg hull on four trailing arms, each held by a spring and standing on a ball
/// foot of 5 kg.
fn trailing_arms(app: &mut App, friction: f32, tilt: f32) -> (Entity, Vec<Entity>) {
    app.world_mut().spawn((
        RigidBody::Static,
        Position(RVector::NEG_Y),
        Collider::cuboid(400.0, 2.0, 400.0),
        Friction::new(friction),
    ));
    app.insert_resource(Gravity(
        Quat::from_rotation_z(tilt) * (Vec3::NEG_Y * G as f32),
    ));
    let hull = body(app, 200.0, 40.0, RVector::Y * 0.2);
    let mut arms = vec![];
    for (x, z) in [(0.8, 0.6), (0.8, -0.6), (-0.8, 0.6), (-0.8, -0.6)] {
        // Arms point outward, so that horizontal friction cancels between the ends.
        let out = f64::signum(x);
        let arm = body(app, 2.0, 0.05, RVector::new(x + 0.2 * out, 0.2, z));
        let foot = body(app, 5.0, 0.08, RVector::new(x + 0.4 * out, 0.2, z));
        app.world_mut()
            .entity_mut(foot)
            .insert((Collider::sphere(0.2), Friction::new(friction)));
        app.world_mut().spawn(
            RevoluteJoint::new(hull, arm)
                .with_local_anchor1(Vec3::new(x as f32, 0.0, z as f32))
                .with_local_anchor2(Vec3::X * (-0.2 * out) as f32)
                .with_motor(spring(800.0, 60.0)),
        );
        app.world_mut()
            .spawn(FixedJoint::new(arm, foot).with_local_anchor1(Vec3::X * (0.2 * out) as f32));
        arms.push(arm);
    }
    (hull, arms)
}

/// Contacts carry through the drives: without friction each spring holds its share of
/// the hull at its stiffness.
#[test]
fn sprung_arms_carry_a_hull_at_the_authored_stiffness() {
    let mut app = app(8);
    let (_, arms) = trailing_arms(&mut app, 0.0, 0.0);
    run(&mut app, 20.0);
    for arm in arms {
        let q = pitch(&app, arm).abs();
        // The foot's contact is 0.4 m out; the arm and the foot hang on it.
        let hull = 200.0 / 4.0 * G * 0.4 * q.cos();
        let moment = hull + 2.0 * G * 0.2 * q.cos();
        println!("ARM q={q:.5} softness={:.4}", 800.0 * q / moment);
        assert!((800.0 * q / moment - 1.0).abs() < 0.01, "{q}");
    }
}

/// Friction still bounds the same contacts: the hull holds a slope inside the cone and
/// slides outside it.
#[test]
fn sprung_arms_hold_a_slope_inside_the_friction_cone() {
    let slide = |friction: f32| {
        let mut app = app(8);
        let (hull, _) = trailing_arms(&mut app, friction, 0.2);
        run(&mut app, 3.0);
        let start = app.world().get::<Position>(hull).unwrap().0.x;
        run(&mut app, 5.0);
        (app.world().get::<Position>(hull).unwrap().0.x - start).abs()
    };
    let (held, sliding) = (slide(0.8), slide(0.1));
    println!("SLOPE held={held:.6} sliding={sliding:.3}");
    assert!(held < 2e-3, "{held}");
    // The feet cannot roll: a = g (sin - mu cos).
    let a = G * (0.2f64.sin() - 0.1 * 0.2f64.cos());
    let expected = a * (8.0f64.powi(2) - 3.0f64.powi(2)) / 2.0;
    assert!(
        (sliding / expected - 1.0).abs() < 0.1,
        "{sliding} {expected}"
    );
}

/// A slider that rests on its stop carries an arm like the ground does.
#[test]
fn a_drive_holds_its_load_from_a_slider_on_its_stop() {
    let mut app = app(8);
    let base = anchor(&mut app, RVector::ZERO);
    let carriage = body(&mut app, 2.0, 0.05, RVector::ZERO);
    let link = body(&mut app, 1.0, 0.01, RVector::X * HALF);
    app.world_mut().spawn(
        PrismaticJoint::new(base, carriage)
            .with_slider_axis(Vec3::Y)
            .with_limits(0.0, 0.5),
    );
    app.world_mut().spawn(
        RevoluteJoint::new(carriage, link)
            .with_local_anchor2(Vec3::NEG_X * HALF as f32)
            .with_motor(spring(8.0, 1.0)),
    );
    run(&mut app, 20.0);
    let q = -pitch(&app, link);
    let softness = 8.0 * q / (G * HALF * q.cos());
    println!("STOP softness={softness:.4}");
    assert!((softness - 1.0).abs() < 0.01, "{softness}");
}

/// Undamped springs may lose energy to the implicit substep, but never gain any.
#[test]
fn undamped_springs_add_no_energy() {
    let mut app = app(8);
    let chain = chain(&mut app, 7, |index, joint| {
        let carried = ((7 - index) * (7 - index)) as f64;
        joint.with_motor(spring((0.125 * carried).to_degrees(), 0.0))
    });
    let energy = |app: &App| -> f64 {
        let angles = sample(app, &chain).angles;
        let springs: f64 = (0..7)
            .map(|i| 0.5 * chain.stiffness[i] * angles[i] * angles[i])
            .sum();
        let bodies: f64 = chain
            .links
            .iter()
            .map(|link| {
                let entity = app.world().entity(*link);
                let v = f64::from(entity.get::<LinearVelocity>().unwrap().0.length());
                let w = f64::from(entity.get::<AngularVelocity>().unwrap().0.length());
                G * entity.get::<Position>().unwrap().0.y + 0.5 * v * v + 0.5 * 0.01 * w * w
            })
            .sum();
        springs + bodies
    };
    let (mut most, mut moved) = (f64::MIN, 0.0f64);
    for _ in 0..1200 {
        app.update();
        most = most.max(energy(&app));
        moved = moved.max(-pitch(&app, chain.links[6]));
    }
    println!(
        "ENERGY most={most:.2e} moved={moved:.3} end={:.3}",
        energy(&app)
    );
    assert!(moved > 0.1, "{moved}");
    assert!(most < 2e-3, "{most}");
}

/// Links of half a kilogram hold a load two hundred times heavier.
#[test]
fn light_links_hold_a_heavy_load() {
    let mut app = app(8);
    let chain = chain(&mut app, 3, |_, joint| {
        joint.with_motor(spring(20_000.0, 2_000.0))
    });
    for link in &chain.links[..2] {
        app.world_mut()
            .entity_mut(*link)
            .insert((Mass(0.5), AngularInertia::new(Vec3::splat(0.003))));
    }
    app.world_mut()
        .entity_mut(chain.links[2])
        .insert((Mass(100.0), AngularInertia::new(Vec3::splat(2.0))));
    run(&mut app, 20.0);
    let q = -pitch(&app, chain.links[0]);
    let load = 100.0 * G * 5.0 * HALF + 0.5 * G * (3.0 + 1.0) * HALF;
    println!("HEAVY softness={:.4}", 20_000.0 * q / load);
    assert!((20_000.0 * q / load - 1.0).abs() < 0.01, "{q}");
}

fn linear_spring(stiffness: f64, damping: f64) -> LinearMotor {
    LinearMotor::new(MotorModel::ForceBased {
        stiffness: stiffness as f32,
        damping: damping as f32,
    })
}

/// Lateral distance from each carriage to the slider that carries it.
const OFFSET: f64 = 0.3;

struct Lift {
    carriages: Vec<Entity>,
    joints: Vec<Entity>,
}

/// Carriages of 2 kg that slide along Y, each on a spring from the one before it and
/// `OFFSET` to its side.
fn lift(
    app: &mut App,
    stiffness: &[f64],
    edit: impl Fn(usize, LinearMotor) -> LinearMotor,
) -> Lift {
    let mut previous = anchor(app, RVector::ZERO);
    let (mut carriages, mut joints) = (vec![], vec![]);
    for (index, stiffness) in stiffness.iter().enumerate() {
        let at = RVector::X * (OFFSET * (index + 1) as f64);
        let carriage = body(app, 2.0, 0.05, at);
        let motor = linear_spring(*stiffness, 0.13 * stiffness);
        joints.push(
            app.world_mut()
                .spawn((
                    PrismaticJoint::new(previous, carriage)
                        .with_slider_axis(Vec3::Y)
                        .with_local_anchor2(Vec3::NEG_X * OFFSET as f32)
                        .with_motor(edit(index, motor)),
                    JointForces::new(),
                ))
                .id(),
        );
        carriages.push(carriage);
        previous = carriage;
    }
    Lift { carriages, joints }
}

fn height(app: &App, body: Entity) -> f64 {
    app.world().get::<Position>(body).unwrap().0.y
}

fn speed(app: &App, body: Entity) -> f64 {
    f64::from(app.world().get::<LinearVelocity>(body).unwrap().0.length())
}

fn reaction(app: &App, joint: Entity) -> &JointForces {
    app.world().get::<JointForces>(joint).unwrap()
}

/// Every slider of a stack at rest carries the weight above it at the authored
/// stiffness. Exact: `stiffness * sag = mass above * g`.
#[test]
fn sliders_hold_their_load_at_the_authored_stiffness() {
    for count in [1, 3] {
        for substeps in [8, 64] {
            let mut app = app(substeps);
            let stiffness: Vec<f64> = (0..count).map(|i| 150.0 * (count - i) as f64).collect();
            let lift = lift(&mut app, &stiffness, |_, motor| motor);
            run(&mut app, 30.0);
            let mut below = 0.0;
            for i in 0..count {
                let at = height(&app, lift.carriages[i]);
                let load = 2.0 * G * (count - i) as f64;
                let softness = stiffness[i] * (below - at) / load;
                let force = f64::from(reaction(&app, lift.joints[i]).motor_force()) / load;
                println!(
                    "SLIDER count={count} substeps={substeps} joint={i} softness={softness:.4} force={force:.5}"
                );
                assert!(speed(&app, lift.carriages[i]) < 1e-4);
                assert!((softness - 1.0).abs() < 0.01, "slider {i}: {softness}");
                assert!((force - 1.0).abs() < 0.01, "slider {i}: {force}");
                below = at;
            }
        }
    }
}

/// Gains per unit of mass scale with the mobility of the slider's two bodies at its
/// axis, `1 / m + offset^2 / I`.
#[test]
fn normalized_slider_drives_hold_their_load() {
    let mobility = 1.0 / 2.0 + OFFSET * OFFSET / 0.05;
    for (model, gain) in [
        (
            MotorModel::AccelerationBased {
                stiffness: 400.0,
                damping: 40.0,
            },
            400.0,
        ),
        (
            MotorModel::SpringDamper {
                frequency: 3.0,
                damping_ratio: 1.0,
            },
            (core::f64::consts::TAU * 3.0).powi(2),
        ),
    ] {
        let mut app = app(8);
        let lift = lift(&mut app, &[1.0], |_, motor| motor.with_motor_model(model));
        run(&mut app, 20.0);
        let softness = -gain / mobility * height(&app, lift.carriages[0]) / (2.0 * G);
        println!("SLIDER {model:?} softness={softness:.4}");
        assert!((softness - 1.0).abs() < 0.01, "{model:?}: {softness}");
    }
}

/// An arm on a sprung carriage. Exact: the slider carries both weights, and the hinge
/// the moment of the arm alone, whatever the carriage does.
#[test]
fn a_hinge_drive_rides_on_a_sprung_slider() {
    for substeps in [8, 64] {
        let mut app = app(substeps);
        let lift = lift(&mut app, &[300.0], |_, motor| motor);
        let link = body(&mut app, 1.0, 0.01, RVector::X * (OFFSET + HALF));
        app.world_mut().spawn(
            RevoluteJoint::new(lift.carriages[0], link)
                .with_local_anchor2(Vec3::NEG_X * HALF as f32)
                .with_motor(spring(8.0, 1.0)),
        );
        run(&mut app, 30.0);
        let q = -pitch(&app, link);
        let slider = -300.0 * height(&app, lift.carriages[0]) / (3.0 * G);
        let hinge = 8.0 * q / (G * HALF * q.cos());
        println!("RIDER substeps={substeps} slider={slider:.4} hinge={hinge:.4}");
        assert!((slider - 1.0).abs() < 0.01, "{slider}");
        assert!((hinge - 1.0).abs() < 0.01, "{hinge}");
    }
}

/// A sprung carriage at the tip of a sprung arm, sliding across the arm. Exact, for an
/// arm at `q`: the slider carries `m g cos q`, and the hinge the moment of both weights.
#[test]
fn a_slider_drive_rides_on_a_sprung_hinge() {
    for substeps in [8, 64] {
        let mut app = app(substeps);
        let base = anchor(&mut app, RVector::ZERO);
        let link = body(&mut app, 1.0, 0.01, RVector::X * HALF);
        let carriage = body(&mut app, 1.0, 0.02, RVector::X * (2.0 * HALF + 0.2));
        app.world_mut().spawn(
            RevoluteJoint::new(base, link)
                .with_local_anchor2(Vec3::NEG_X * HALF as f32)
                .with_motor(spring(16.0, 2.0)),
        );
        app.world_mut().spawn(
            PrismaticJoint::new(link, carriage)
                .with_slider_axis(Vec3::Y)
                .with_local_anchor1(Vec3::X * HALF as f32)
                .with_local_anchor2(Vec3::NEG_X * 0.2)
                .with_motor(linear_spring(100.0, 12.0)),
        );
        run(&mut app, 30.0);
        let q = pitch(&app, link);
        let [arm, load] = [link, carriage].map(|b| app.world().get::<Position>(b).unwrap().0);
        let between = load - arm;
        let slide = between.y * q.cos() - between.x * q.sin();
        let slider = -100.0 * slide / (G * q.cos());
        let hinge = -16.0 * q / (G * (arm.x + load.x));
        println!("CARRIED substeps={substeps} slider={slider:.4} hinge={hinge:.4}");
        assert!((slider - 1.0).abs() < 0.01, "{slider}");
        assert!((hinge - 1.0).abs() < 0.01, "{hinge}");
    }
}

/// The force limit bounds what a drive holds. The drive asks for far more throughout, so
/// the centre of mass of what hangs on it falls at `g - cap / mass`.
#[test]
fn force_limits_bound_a_slider_drive() {
    let fall = |cap: Option<f32>| {
        let mut app = app(8);
        let lift = lift(&mut app, &[300.0, 150.0], |index, motor| {
            match (index, cap) {
                (0, Some(cap)) => motor.with_target_position(1.0).with_max_force(cap),
                (0, None) => {
                    let mut motor = motor;
                    motor.set_enabled(false);
                    motor
                }
                _ => motor,
            }
        });
        run(&mut app, 0.5);
        let centre = (height(&app, lift.carriages[0]) + height(&app, lift.carriages[1])) / 2.0;
        (
            centre,
            f64::from(reaction(&app, lift.joints[0]).motor_force()),
        )
    };
    let (free, _) = fall(None);
    let (zero, none) = fall(Some(0.0));
    let (limited, force) = fall(Some(1.0));
    println!("FORCE LIMIT free={free:.5} zero={zero:.5} limited={limited:.5} force={force:.6}");
    assert!(free < -0.15, "an undriven stack falls: {free}");
    assert!((zero - free).abs() < 1e-4 && none == 0.0, "{zero} {none}");
    let weight = 4.0 * G;
    let expected = (weight - 1.0) / weight;
    assert!(
        (limited / free - expected).abs() < 2e-3,
        "{}",
        limited / free
    );
    assert!((force - 1.0).abs() < 1e-3, "{force}");
}

/// A slider on its stop rests there. The drive holds what its law gives at the stop, and
/// the stop the rest: together they carry the weight.
#[test]
fn a_slider_drive_rests_on_the_stop_it_presses() {
    // The first drive presses the upper stop. The second is too weak for the load,
    // which presses the lower one.
    for (stiffness, target, rest) in [(1000.0, 0.1, 0.02), (50.0, 0.0, -0.02)] {
        let mut app = app(8);
        let lift = lift(&mut app, &[stiffness], |_, motor| {
            motor.with_target_position(target as f32)
        });
        let joint = lift.joints[0];
        app.world_mut()
            .get_mut::<PrismaticJoint>(joint)
            .unwrap()
            .limits = Some(DistanceLimit::new(-0.02, 0.02));
        run(&mut app, 5.0);
        let mut fastest: f64 = 0.0;
        for _ in 0..60 {
            app.update();
            fastest = fastest.max(speed(&app, lift.carriages[0]));
            let at = height(&app, lift.carriages[0]);
            assert!((at - rest).abs() < 1e-5, "{at}");
        }
        let forces = reaction(&app, joint);
        let drive = f64::from(forces.motor_force());
        let total = f64::from(forces.force().y);
        println!(
            "SLIDER LIMIT k={stiffness} drive={drive:.4} total={total:.4} speed={fastest:.1e}"
        );
        assert!(fastest < 1e-3, "{fastest}");
        assert!(
            (drive - stiffness * (target - rest)).abs() < 0.01,
            "{drive}"
        );
        assert!((total - 2.0 * G).abs() < 0.01, "{total}");
    }
}

/// A 200 kg hull on four sprung struts, each on a 5 kg foot with its own contact.
fn strutted_hull(
    app: &mut App,
    at: RVector,
    limits: Option<DistanceLimit>,
) -> (Entity, Vec<Entity>) {
    let hull = body(app, 200.0, 40.0, at + RVector::Y * 0.6);
    let mut feet = vec![];
    for (x, z) in [(0.8, 0.6), (0.8, -0.6), (-0.8, 0.6), (-0.8, -0.6)] {
        let foot = body(app, 5.0, 0.08, at + RVector::new(x, 0.2, z));
        app.world_mut()
            .entity_mut(foot)
            .insert((Collider::sphere(0.2), Friction::new(0.8)));
        let mut joint = PrismaticJoint::new(hull, foot)
            .with_slider_axis(Vec3::Y)
            .with_local_anchor1(Vec3::new(x as f32, -0.4, z as f32))
            .with_motor(linear_spring(2000.0, 300.0));
        joint.limits = limits;
        app.world_mut().spawn((joint, JointForces::new()));
        feet.push(foot);
    }
    (hull, feet)
}

/// Contacts carry through the struts: each spring holds a quarter of the hull.
#[test]
fn sprung_struts_carry_a_hull_at_the_authored_stiffness() {
    for substeps in [8, 64] {
        let mut app = app(substeps);
        floor(&mut app);
        let (hull, feet) = strutted_hull(&mut app, RVector::ZERO, None);
        run(&mut app, 20.0);
        for foot in feet {
            let stroke = height(&app, foot) - height(&app, hull) + 0.4;
            let softness = 2000.0 * stroke / (50.0 * G);
            println!("STRUT substeps={substeps} softness={softness:.4}");
            assert!((softness - 1.0).abs() < 0.01, "{softness}");
        }
    }
}

/// Struts whose springs cannot hold the hull rest on their stops, and do not chatter.
#[test]
fn struts_on_their_stops_carry_a_hull() {
    let mut app = app(8);
    floor(&mut app);
    let limits = Some(DistanceLimit::new(-0.05, 0.02));
    let (hull, feet) = strutted_hull(&mut app, RVector::ZERO, limits);
    run(&mut app, 10.0);
    let mut fastest: f64 = 0.0;
    for _ in 0..60 {
        app.update();
        fastest = fastest.max(speed(&app, hull));
    }
    for foot in feet {
        let stroke = height(&app, foot) - height(&app, hull) + 0.4;
        println!("STRUT STOP stroke={stroke:.6} speed={fastest:.1e}");
        assert!((stroke - 0.02).abs() < 1e-4, "{stroke}");
    }
    assert!(fastest < 1e-3, "{fastest}");
}

/// What a landing leg of the lander below is made of.
#[derive(Clone, Copy, Debug)]
struct Leg {
    name: &'static str,
    limits: (f32, f32),
    cap: f32,
}

const LEG_STIFFNESS: f64 = 85_000.0;

struct Landing {
    app: App,
    hull: Entity,
    legs: Vec<Entity>,
    cap: f64,
}

impl Landing {
    /// A 4000 kg hull comes down on four 180 kg sprung legs, 20 mm above the ground.
    fn new(leg: Leg, speed: f32, substeps: u32) -> Self {
        let mut app = app(substeps);
        floor(&mut app);
        let hull = body(&mut app, 4000.0, 6000.0, RVector::Y * 2.0);
        let mut legs = vec![];
        for (x, z) in [(2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0)] {
            let foot = body(&mut app, 180.0, 60.0, RVector::new(x, 0.12, z));
            app.world_mut()
                .entity_mut(foot)
                .insert((Collider::cylinder(0.4, 0.2), Friction::new(0.8)));
            app.world_mut().spawn(
                PrismaticJoint::new(hull, foot)
                    .with_slider_axis(Vec3::Y)
                    .with_local_anchor1(Vec3::new(x as f32, -1.88, z as f32))
                    .with_limits(leg.limits.0, leg.limits.1)
                    .with_motor(linear_spring(LEG_STIFFNESS, 19_000.0).with_max_force(leg.cap)),
            );
            legs.push(foot);
        }
        for body in legs.iter().chain([&hull]) {
            app.world_mut().entity_mut(*body).insert((
                LinearVelocity(Vec3::NEG_Y * speed),
                SpeculativeCcd::new(1.0),
            ));
        }
        Self {
            app,
            hull,
            legs,
            cap: f64::from(leg.cap),
        }
    }

    fn stroke(&self, leg: Entity) -> f64 {
        let along = self.app.world().get::<Rotation>(self.hull).unwrap().0 * Vec3::Y;
        let [hull, foot] =
            [self.hull, leg].map(|body| self.app.world().get::<Position>(body).unwrap().0);
        (foot - hull).dot(along.as_dvec3()) + 1.88
    }

    /// Energy that the springs hold.
    fn stored(&self) -> f64 {
        let stored = |leg: &Entity| {
            // Beyond the force limit a spring holds `cap` for every metre.
            let stroke = self.stroke(*leg).abs();
            let linear = stroke.min(self.cap / LEG_STIFFNESS);
            0.5 * LEG_STIFFNESS * linear * linear + self.cap * (stroke - linear).max(0.0)
        };
        self.legs.iter().map(stored).sum()
    }

    /// Kinetic energy, weight and what the springs hold.
    fn energy(&self) -> f64 {
        let hull = core::iter::once((self.hull, 4000.0, 6000.0));
        let legs = self.legs.iter().map(|leg| (*leg, 180.0, 60.0));
        let motion = |(body, mass, inertia): (Entity, f64, f64)| {
            let entity = self.app.world().entity(body);
            let v = entity.get::<LinearVelocity>().unwrap().0.as_dvec3();
            let w = entity.get::<AngularVelocity>().unwrap().0.as_dvec3();
            0.5 * mass * v.length_squared()
                + 0.5 * inertia * w.length_squared()
                + mass * G * height(&self.app, body)
        };
        hull.chain(legs).map(motion).sum::<f64>() + self.stored()
    }
}

/// Springs, dampers, stops and contacts only take energy out of a landing. The hull leaves
/// the ground with no more than its springs held, and a symmetric landing stays in place.
#[test]
fn landings_on_sprung_legs_gain_no_energy() {
    let leg = |name, limits, cap| Leg { name, limits, cap };
    for leg in [
        leg("free stroke", (-0.5, 1.5), f32::MAX),
        leg("stop", (-0.05, 0.02), f32::MAX),
        leg("force limit", (-0.05, 1.5), 40_000.0),
        leg("force limit and stop", (-0.05, 0.02), 12_000.0),
    ] {
        for (substeps, speed) in [8, 64]
            .into_iter()
            .flat_map(|substeps| [1.5, 3.7, 7.4].map(|speed| (substeps, speed)))
        {
            let mut landing = Landing::new(leg, speed, substeps);
            let start = landing.energy();
            let (mut lowest, mut rise) = (start, 0.0f64);
            let (mut stored, mut rebound, mut stroke, mut aside) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for _ in 0..300 {
                landing.app.update();
                let energy = landing.energy();
                rise = rise.max(energy - lowest);
                lowest = lowest.min(energy);
                stored = stored.max(landing.stored());
                for leg in &landing.legs {
                    stroke = stroke.max(landing.stroke(*leg));
                }
                let hull = landing.app.world().entity(landing.hull);
                let up = f64::from(hull.get::<LinearVelocity>().unwrap().y.max(0.0));
                rebound = rebound.max(0.5 * 4000.0 * up * up);
                let at = hull.get::<Position>().unwrap().0;
                aside = aside.max(at.x.hypot(at.z));
            }
            println!(
                "LANDING {} substeps={substeps} speed={speed} start={start:.0} J rise={rise:.3} J stored={stored:.0} J rebound={rebound:.1} J stroke={stroke:.3} aside={:.2} mm",
                leg.name,
                aside * 1e3,
            );
            assert!(rise < 1e-5 * start);
            assert!(rebound <= stored);
            assert!(stroke < f64::from(leg.limits.1) + 1e-3);
            // One rigid hull with these feet slides half a metre.
            assert!(aside < 0.015);
        }
    }
}

/// A slider without a drive falls freely along its axis, and a driven mechanism beside
/// it changes no bit of its motion.
#[test]
fn undriven_sliders_are_left_alone() {
    let run_once = |beside: bool| {
        let mut app = app(8);
        let lift = lift(&mut app, &[1.0], |_, mut motor| {
            motor.set_enabled(false);
            motor
        });
        if beside {
            strutted_hull(&mut app, RVector::X * 50.0, None);
        }
        run(&mut app, 1.0);
        let entity = app.world().entity(lift.carriages[0]);
        (
            entity.get::<Position>().unwrap().0,
            entity.get::<Rotation>().unwrap().0,
            entity.get::<LinearVelocity>().unwrap().0,
        )
    };
    let (position, rotation, velocity) = run_once(false);
    let bits = |(p, r, v): (RVector, Quat, Vec3)| {
        (
            p.to_array().map(f64::to_bits),
            r.to_array().map(f32::to_bits),
            v.to_array().map(f32::to_bits),
        )
    };
    println!("UNDRIVEN {:x?}", bits((position, rotation, velocity)));
    // Semi-implicit Euler: after n substeps v = g h n and y = g h^2 n (n + 1) / 2.
    let h = 1.0 / (HZ * 8.0);
    let fallen = f64::from(-velocity.y);
    let n = (fallen / (G * h)).round();
    assert!(
        n > 400.0 && (fallen / (G * h * n) - 1.0).abs() < 1e-4,
        "{fallen}"
    );
    let exact = G * h * h * n * (n + 1.0) / 2.0;
    assert!(
        (-position.y / exact - 1.0).abs() < 1e-3,
        "{position} {exact}"
    );
    assert_eq!(bits(run_once(true)), bits((position, rotation, velocity)));
}

/// The same mechanism gives the same bits, run after run and however the joints are
/// packed in memory.
#[test]
fn driven_mechanisms_repeat_bit_for_bit() {
    #[derive(Component)]
    struct Marker;
    let run_once = |repack: bool| {
        let mut app = app(8);
        let (hull, arms) = trailing_arms(&mut app, 0.5, 0.1);
        let chain = chain(&mut app, 7, |index, joint| {
            let motor = joint
                .motor
                .with_max_torque(if index == 2 { 1.0 } else { 50.0 });
            joint.with_motor(motor)
        });
        let lift = lift(&mut app, &[450.0, 300.0, 150.0], |index, motor| {
            motor.with_max_force(if index == 1 { 2.0 } else { 50.0 })
        });
        let limits = Some(DistanceLimit::new(-0.05, 0.02));
        let (strutted, feet) = strutted_hull(&mut app, RVector::Z * 5.0, limits);
        if repack {
            for joint in [
                chain.joints[4],
                chain.joints[1],
                lift.joints[2],
                lift.joints[0],
            ] {
                app.world_mut().entity_mut(joint).insert(Marker);
                app.world_mut().entity_mut(joint).remove::<Marker>();
            }
        }
        run(&mut app, 3.0);
        arms.into_iter()
            .chain([hull, strutted])
            .chain(chain.links)
            .chain(lift.carriages)
            .chain(feet)
            .map(|body| {
                let entity = app.world().entity(body);
                (
                    entity
                        .get::<Position>()
                        .unwrap()
                        .0
                        .to_array()
                        .map(f64::to_bits),
                    entity
                        .get::<Rotation>()
                        .unwrap()
                        .0
                        .to_array()
                        .map(f32::to_bits),
                    entity
                        .get::<LinearVelocity>()
                        .unwrap()
                        .0
                        .to_array()
                        .map(f32::to_bits),
                )
            })
            .collect::<Vec<_>>()
    };
    let first = run_once(false);
    assert_eq!(run_once(false), first);
    assert_eq!(run_once(true), first);
}

/// A 300 kg chassis on four driven wheels, each on a steered 5 kg knuckle: 9 bodies,
/// 8 joints and 4 contacts.
struct Rover {
    chassis: Entity,
    knuckles: Vec<Entity>,
    wheels: Vec<Entity>,
}

fn rover(app: &mut App, at: RVector, steer: f32, speed: f32) -> Rover {
    let chassis = body(app, 300.0, 60.0, at + RVector::Y * 0.6);
    let (mut knuckles, mut wheels) = (vec![], vec![]);
    for (x, z) in [(0.8, 0.6), (0.8, -0.6), (-0.8, 0.6), (-0.8, -0.6)] {
        let place = RVector::new(x, 0.3, z);
        let knuckle = body(app, 5.0, 0.05, at + place);
        let wheel = body(app, 15.0, 0.5, at + place);
        app.world_mut()
            .entity_mut(wheel)
            .insert((Collider::sphere(0.3), Friction::new(0.8)));
        app.world_mut().spawn((
            RevoluteJoint::new(chassis, knuckle)
                .with_hinge_axis(Vec3::Y)
                .with_local_anchor1(Vec3::new(x as f32, -0.3, z as f32))
                .with_motor(
                    spring(4000.0, 200.0)
                        .with_target_position(if x > 0.0 { steer } else { 0.0 })
                        .with_max_torque(400.0),
                ),
            JointForces::new(),
        ));
        app.world_mut().spawn((
            RevoluteJoint::new(knuckle, wheel)
                .with_hinge_axis(Vec3::Z)
                .with_motor(
                    spring(0.0, 60.0)
                        .with_target_velocity(-speed / 0.3)
                        .with_max_torque(80.0),
                ),
            JointForces::new(),
        ));
        knuckles.push(knuckle);
        wheels.push(wheel);
    }
    Rover {
        chassis,
        knuckles,
        wheels,
    }
}

fn floor(app: &mut App) {
    app.world_mut().spawn((
        RigidBody::Static,
        Position(RVector::NEG_Y),
        Collider::cuboid(400.0, 2.0, 400.0),
        Friction::new(0.8),
    ));
}

fn yaw(app: &App, body: Entity) -> f64 {
    let along = app.world().get::<Rotation>(body).unwrap().0 * Vec3::X;
    f64::from(-along.z).atan2(f64::from(along.x))
}

/// Steered wheels keep their angle and the rover its speed while it drives a circle.
#[test]
fn a_steered_rover_drives_a_circle() {
    let mut app = app(8);
    floor(&mut app);
    let rover = rover(&mut app, RVector::ZERO, 0.3, 1.0);
    run(&mut app, 6.0);
    let world = app.world();
    let steer = yaw(&app, rover.knuckles[0]) - yaw(&app, rover.chassis);
    println!(
        "ROVER speed={:.4} yaw_rate={:.4} height={:.5} steer={:.5} wheel_height={:.5}",
        world
            .get::<LinearVelocity>(rover.chassis)
            .unwrap()
            .0
            .length(),
        world.get::<AngularVelocity>(rover.chassis).unwrap().0.y,
        world.get::<Position>(rover.chassis).unwrap().0.y,
        steer,
        world.get::<Position>(rover.wheels[0]).unwrap().0.y,
    );
    assert!((steer - 0.3).abs() < 0.005, "{steer}");
    let rate = world.get::<AngularVelocity>(rover.chassis).unwrap().0.y;
    assert!(rate > 0.1 && rate < 0.25, "{rate}");
    let height = world.get::<Position>(rover.wheels[0]).unwrap().0.y;
    assert!((height - 0.3).abs() < 1e-3, "{height}");
}

/// A rover of 1156 kg with held brakes on a slope of eight degrees, which falls along -X.
/// It heads along -Z, turned by `heading` about the normal of the slope.
/// Each wheel hangs on a sprung slider, the front ones on steered knuckles.
struct Parked {
    app: App,
    hull: Entity,
    bodies: Vec<Entity>,
}

/// A brake is a drive towards rest with the largest damping there is, up to its torque.
fn brake(torque: f32) -> AngularMotor {
    AngularMotor::new(MotorModel::AccelerationBased {
        stiffness: 0.0,
        damping: f32::MAX,
    })
    .with_max_torque(torque)
}

impl Parked {
    fn new(substeps: u32, heading: f32, torque: f32) -> Self {
        let mut app = app(substeps);
        let slope = Quat::from_rotation_z(8f32.to_radians());
        let frame = slope * Quat::from_rotation_y(heading);
        let at =
            |x: f64, y: f64, z: f64| (frame * Vec3::new(x as f32, y as f32, z as f32)).as_dvec3();
        app.world_mut().spawn((
            RigidBody::Static,
            Position(at(0.0, -1.0, 0.0)),
            Rotation(slope),
            Collider::cuboid(400.0, 2.0, 400.0),
            Friction::new(1.0),
        ));
        let mut bodies = vec![];
        let mut part = |app: &mut App, mass: f32, inertia: Vec3, at: RVector| {
            let part = app
                .world_mut()
                .spawn((
                    RigidBody::Dynamic,
                    Position(at),
                    Rotation(frame),
                    Mass(mass),
                    AngularInertia::new(inertia),
                    CenterOfMass(Vec3::ZERO),
                ))
                .id();
            bodies.push(part);
            part
        };
        let hull = part(
            &mut app,
            1000.0,
            Vec3::new(1030.0, 1350.0, 340.0),
            at(0.0, 1.05, 0.0),
        );
        for (x, z) in [(-1.0, -1.225), (1.0, -1.225), (-1.0, 1.225), (1.0, 1.225)] {
            let place = at(x, 0.4, z);
            let mount = Vec3::new(x as f32, -0.65, z as f32);
            let (carrier, anchor) = if z < 0.0 {
                let knuckle = part(&mut app, 18.0, Vec3::splat(0.35), place);
                app.world_mut().spawn(
                    RevoluteJoint::new(hull, knuckle)
                        .with_hinge_axis(Vec3::Y)
                        .with_local_anchor1(mount)
                        .with_angle_limits(-0.52, 0.52)
                        .with_motor(AngularMotor::new(MotorModel::DEFAULT)),
                );
                (knuckle, Vec3::ZERO)
            } else {
                (hull, mount)
            };
            let slide = part(&mut app, 5.0, Vec3::splat(0.5), place);
            app.world_mut().spawn(
                PrismaticJoint::new(carrier, slide)
                    .with_slider_axis(Vec3::Y)
                    .with_local_anchor1(anchor)
                    .with_limits(-0.7, 0.35)
                    .with_motor(
                        LinearMotor::new(MotorModel::ForceBased {
                            stiffness: 15_000.0,
                            damping: 3_000.0,
                        })
                        .with_max_force(12_000.0),
                    ),
            );
            let wheel = part(&mut app, 25.0, Vec3::new(6.8, 1.2, 1.2), place);
            app.world_mut().entity_mut(wheel).insert(Friction::new(1.0));
            app.world_mut().spawn((
                ChildOf(wheel),
                Collider::cylinder(0.4, 0.3),
                ColliderDensity(0.0),
                Transform::from_rotation(Quat::from_rotation_z(-core::f32::consts::FRAC_PI_2)),
            ));
            app.world_mut().spawn(
                RevoluteJoint::new(slide, wheel)
                    .with_hinge_axis(Vec3::X)
                    .with_motor(brake(torque)),
            );
        }
        Self { app, hull, bodies }
    }

    /// The fastest linear and angular speed of any body.
    fn speeds(&self) -> [f32; 2] {
        let speeds = self.bodies.iter().map(|body| {
            let body = self.app.world().entity(*body);
            let v = body.get::<LinearVelocity>().unwrap().0.length();
            [v, body.get::<AngularVelocity>().unwrap().0.length()]
        });
        speeds.fold([0.0; 2], |a, b| [a[0].max(b[0]), a[1].max(b[1])])
    }
}

/// A rover with held brakes comes to rest on a slope and sleeps where it stands. Kept
/// awake, it stays there as well.
#[test]
fn a_braked_rover_rests_on_a_slope() {
    let across = [8, 64].map(|substeps| (substeps, 0.0));
    let along = [8, 64].map(|substeps| (substeps, core::f32::consts::FRAC_PI_2));
    let cases = across.into_iter().chain(along);
    for (substeps, heading, awake) in
        cases.flat_map(|(substeps, heading)| [false, true].map(|awake| (substeps, heading, awake)))
    {
        let mut parked = Parked::new(substeps, heading, 1500.0);
        if awake {
            let hull = parked.hull;
            parked
                .app
                .world_mut()
                .entity_mut(hull)
                .insert(SleepingDisabled);
        }
        let mut asleep = None;
        let (mut start, mut drift) = (RVector::ZERO, 0.0f64);
        let [mut linear, mut angular] = [0.0f32; 2];
        for tick in 0..1200 {
            parked.app.update();
            let hull = parked.app.world().entity(parked.hull);
            if asleep.is_none() && hull.contains::<Sleeping>() {
                asleep = Some(tick);
            }
            let at = hull.get::<Position>().unwrap().0;
            if tick == 600 {
                start = at;
            } else if tick > 600 {
                drift = drift.max((at - start).length());
                let [v, w] = parked.speeds();
                linear = linear.max(v);
                angular = angular.max(w);
            }
        }
        println!(
            "PARKED substeps={substeps} heading={heading:.1} awake={awake} asleep={asleep:?} drift={:.5} mm v={linear:.1e} w={angular:.1e}",
            drift * 1e3,
        );
        assert_eq!(asleep.is_some_and(|tick| tick < 300), !awake);
        assert!(drift < 2e-3);
        assert!(!awake || linear < 1e-3 && angular < 1e-3);
    }
}

/// A brake that is too weak for the slope takes its full torque from the fall and no more.
#[test]
fn a_weak_brake_lets_a_rover_roll() {
    for substeps in [8, 64] {
        let mut parked = Parked::new(substeps, core::f32::consts::FRAC_PI_2, 10.0);
        let speed = |parked: &Parked| {
            let hull = parked.app.world().entity(parked.hull);
            f64::from(hull.get::<LinearVelocity>().unwrap().0.length())
        };
        run(&mut parked.app, 4.0);
        let start = speed(&parked);
        run(&mut parked.app, 4.0);
        let measured = (speed(&parked) - start) / 4.0;
        let (mass, radius) = (1156.0, 0.4);
        let push = mass * G * 8f64.to_radians().sin() - 4.0 * 10.0 / radius;
        let exact = push / (mass + 4.0 * 6.8 / (radius * radius));
        println!("ROLLING substeps={substeps} measured={measured:.5} exact={exact:.5}");
        assert!((measured / exact - 1.0).abs() < 0.02);
    }
}

/// Run with `--ignored --nocapture --test-threads=1` on an idle computer.
#[test]
#[ignore = "a measurement, not a verdict"]
fn cost_table() {
    use std::time::Instant;
    for (name, rovers, arms, hulls) in [
        ("empty", 0, 0, 0),
        ("rovers", 20, 0, 0),
        ("arms", 0, 20, 0),
        ("struts", 0, 0, 20),
    ] {
        let mut app = app(8);
        floor(&mut app);
        for index in 0..rovers {
            rover(&mut app, RVector::Z * (4.0 * index as f64), 0.2, 1.0);
        }
        for _ in 0..arms {
            chain(&mut app, 7, |_, joint| joint);
        }
        for index in 0..hulls {
            strutted_hull(&mut app, RVector::Z * (4.0 * index as f64), None);
        }
        run(&mut app, 1.0);
        let mut times: Vec<f64> = (0..300)
            .map(|_| {
                let start = Instant::now();
                app.update();
                start.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!(
            "COST {name}: median {:.0} us, p10 {:.0} us",
            times[150], times[30]
        );
    }
}
