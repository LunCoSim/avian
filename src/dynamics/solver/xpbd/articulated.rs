//! Contact response through hard joints.
//!
//! A contact on a light jointed body must move everything that body is attached
//! to. Solving the contact against the body alone and letting the joints pass the
//! rest along converges at a rate set by the mass ratio, so a wheel carrying a
//! heavy chassis keeps being pushed into an obstacle.
//!
//! Here the bilateral joint rows of each mechanism that touches something are
//! factored once per physics step. The factor gives the velocity change of every
//! body for an impulse at a contact body, `W - W Jᵀ (J W Jᵀ)⁺ J W`. Contact rows
//! keep their iterative cone-clamped solve, with normal and friction sharing this
//! response. A mechanism with a slider position drive gets the same response by eliminating
//! its joints one by one, as its own solve does. Like the contact anchors, the response
//! is held fixed over the step.
//!
//! A hinge drive below its torque limit, such as a brake or a servo, is a compliant row
//! of the response, and so is the position drive of a slider. Its impulses count against
//! the drive's budget for the substep, and the joint pass that follows every contact pass
//! enforces the limit.
//!
//! A slider stop is a row of the response while the slider closes on it or rests
//! against it, so a leg that has bottomed out carries its hull into the contact.
//! A slider moving away from its stop is free: each contact pass picks the
//! response for the stops engaged at its start, and every set of engaged stops
//! is factored once per step when first used. The stop's own pass closes the
//! remaining gap and keeps it one-sided. A stop takes the place of the slider's drive,
//! which shares its row.
//!
//! A slider drive and its stop together answer to what the ground carries: a strut that
//! rests on its stop would lift off it if its drive were solved without the ground. The
//! drives of a mechanism with a slider position drive are therefore solved after contacts
//! are warm started. The warm start then acts on the touched bodies alone, and the
//! drives' solve passes it on.
//! From then on the response has the stops and drives in the states of that solve, and
//! the mechanism and its contacts are solved in turn until both agree.
//!
//! Mechanisms and contacts that share a body form an assembly. Assemblies share none, so
//! the threads of a [`Crew`] solve them at the same time, and each one moves exactly as it
//! would alone. An open contact that carries no impulse is left out of a pass while its
//! bodies are too slow to close it, and relaxation ends when a pass changes nothing but
//! rounding.
//!
//! Slider drives towards a speed alone, hinge limits, compliant rows, and spherical and
//! distance joints are not part of the response. Their existing passes still own them.

use super::crew::Crew;
use super::driven_trees::{DrivenTree, DrivenTrees, MechanismJoint, Response, ResponseJoint};
use super::joints::VelocityRowCache;
use super::joints::*;
use crate::{
    dynamics::{
        joints::EntityConstraint,
        solver::{
            SolverConfig,
            constraint_graph::ConstraintGraph,
            contact::ContactConstraint,
            plugin::{solve_contacts, solve_restitution, warm_start},
            schedule::{SolverSystems, SubstepSolverSystems},
            solver_body::{
                BodyStates, DisjointBodies, SolverBodies, SolverBody, SolverBodyFlags,
                SolverBodyIndex, SolverBodyInertia,
            },
        },
    },
    prelude::*,
};
use bevy::prelude::*;

/// Pivots below this fraction of their original diagonal are redundant rows.
/// Joint gradients are `f32`, so redundant rows agree only to about `1e-7`.
pub(super) const REDUNDANT_PIVOT: f64 = 1e-6;

/// Contact rows whose mobility through the joints is below this fraction of the
/// mobility of the two bodies alone are locked by the joints. What remains is the
/// rounding error of the `f32` response, and its reciprocal is not a mass.
const LOCKED_CONTACT: f32 = 1e-5;

/// Most joint stops one mechanism can reach in one step.
const MAX_STOPS: usize = 16;

/// Most times that sprung mechanisms and their contacts are solved again after a pass.
const SETTLE_PASSES: usize = 32;

/// Velocity change, in metres per second, below which a pass has settled its contacts.
const SETTLED_CONTACT: f32 = 1e-4;

/// Relaxation of an assembly ends early when a pass changes no velocity by more than this,
/// in length units per second. It is the resolution of a velocity of 10 units per second,
/// so the passes left out would change little but the rounding.
const RELAXED_CONTACT: f32 = 1e-6;

/// Relative speed, in metres per second, below which a slider moving away from
/// its stop is still resting on it. It covers the rounding of `f32` velocities.
const STOP_REST_SPEED: f64 = 1e-4;

const NONE: usize = usize::MAX;

/// A linear and an angular world-space vector.
type Spatial = [Vec3; 2];

/// A map from a spatial impulse to a spatial velocity, in 3x3 blocks.
#[derive(Clone, Copy, Debug, Default)]
struct SpatialMap([[Mat3; 2]; 2]);

impl SpatialMap {
    const ZERO: Self = Self([[Mat3::ZERO; 2]; 2]);

    fn mass(inertia: &SolverBodyInertia) -> Self {
        Self([
            [
                Mat3::from_diagonal(inertia.effective_inv_mass()),
                Mat3::ZERO,
            ],
            [
                Mat3::ZERO,
                Mat3::from(inertia.effective_inv_angular_inertia()),
            ],
        ])
    }

    #[inline(always)]
    fn apply(&self, p: Spatial) -> Spatial {
        let m = &self.0;
        [
            m[0][0] * p[0] + m[0][1] * p[1],
            m[1][0] * p[0] + m[1][1] * p[1],
        ]
    }

    /// The map whose entry for `row` and `column` is `values[row][column]`.
    fn of_block(values: &[[f64; 6]; 6]) -> Self {
        Self(core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                Mat3::from_cols_array_2d(&core::array::from_fn(|column| {
                    core::array::from_fn(|row| values[3 * i + row][3 * j + column] as f32)
                }))
            })
        }))
    }

    fn to_block(self) -> [[f64; 6]; 6] {
        core::array::from_fn(|row| {
            core::array::from_fn(|column| {
                f64::from(self.0[row / 3][column / 3].col(column % 3)[row % 3])
            })
        })
    }

    fn add_column(&mut self, column: usize, velocity: Spatial) {
        for (row, part) in velocity.into_iter().enumerate() {
            *self.0[row][column / 3].col_mut(column % 3) += part;
        }
    }
}

fn unit_impulse(column: usize) -> Spatial {
    let mut unit = [Vec3::ZERO; 2];
    unit[column / 3][column % 3] = 1.0;
    unit
}

#[inline(always)]
fn add_velocity(body: &mut SolverBody, velocity: Spatial) {
    body.linear_velocity += velocity[0];
    body.angular_velocity += velocity[1];
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum JointKind {
    Fixed,
    Prismatic,
    Revolute,
}

impl JointKind {
    /// The row of the joint's free axis.
    pub(super) fn axis_row(self) -> usize {
        if self == Self::Prismatic { 2 } else { 5 }
    }
}

/// What a contact finds on the free axis of a joint in a sprung mechanism.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) enum AxisState {
    /// The drive, if any, follows its law.
    #[default]
    Open,
    /// The drive is at its limit and gives no more.
    Limited,
    /// The axis is held at its stop.
    Stopped,
}

/// The state that a mechanism's solve found an axis in, and the sign of the impulse that a
/// stop or a drive at its limit gave.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct HeldAxis {
    pub(super) state: AxisState,
    pub(super) sign: f64,
}

/// What a sprung mechanism's solve and contact passes tell each other about an axis.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SprungAxis {
    pub(super) state: AxisState,
    /// Impulses of contact passes on the drive and rotor, and on the stop, that the
    /// solve has not counted yet.
    pub(super) drive: f32,
    pub(super) stop: f32,
}

/// The hard rows of one joint at the start of the step.
#[derive(Clone, Copy, Debug)]
struct JointRows {
    entity: Entity,
    kind: JointKind,
    bodies: [SolverBodyIndex; 2],
    /// Index of this joint's drive in [`ArticulatedContacts::drive_impulses`].
    slot: usize,
    /// Softness of the free-axis row from a drive below its limit and an
    /// armature, acting in parallel.
    drive: Option<f64>,
    /// Softness of the free-axis row once its drive is at its limit.
    limited: Option<f64>,
    /// The state in which the last step found the free axis.
    axis: AxisState,
    /// Whether a slider position drive acts on the joint's mechanism.
    sprung: bool,
    /// Gradients as `[linear1, linear2, angular1, angular2]`.
    gradients: [[Vec3; 4]; 6],
    /// A stop this step may reach: its row and the sign its impulse must have.
    stop: Option<(usize, f64)>,
    /// Impulse applied by the articulated response this step, without the stop's.
    impulse: [f32; 6],
    /// Impulse of the stop in the articulated response this step.
    stop_impulse: f32,
}

impl JointRows {
    fn gradient(&self, row: usize, side: usize) -> Spatial {
        [self.gradients[row][side], self.gradients[row][side + 2]]
    }
}

/// One set of movable bodies connected by hard joints, with at least one contact.
#[derive(Clone, Debug, Default)]
struct Mechanism {
    /// Solver body indices. The first `contact_bodies` are touched by a contact.
    bodies: Vec<SolverBodyIndex>,
    contact_bodies: usize,
    joints: Vec<JointRows>,
    /// Whether a slider position drive acts on it, so that its drives are solved after
    /// contacts are warm started.
    sprung: bool,
    /// The state of each joint's free axis, if the mechanism is sprung.
    axes: Vec<AxisState>,
    /// Joints with a stop row, by stop bit.
    stops: Vec<usize>,
    /// Inverse mass of each body.
    mass: Vec<SpatialMap>,
    /// Responses for the sets of engaged stops used so far this step.
    solves: Vec<MechanismSolve>,
    /// The solve contact passes currently use.
    current: usize,
    /// Impulses not yet passed on to bodies without contacts.
    pending: Vec<Spatial>,
}

/// The response of a mechanism with one set of engaged stops.
#[derive(Clone, Debug, Default)]
struct MechanismSolve {
    /// The state of each joint's free axis in a sprung mechanism.
    axes: Vec<AxisState>,
    /// Bit `k` set when the stop of `Mechanism::stops[k]` is a row.
    engaged: u32,
    /// `(joint, row)` of each factored row, with the drive rows last.
    rows: Vec<(usize, usize)>,
    /// Number of hard rows. Their factor is the leading block of `factor`.
    hard_rows: usize,
    /// Row-major lower factor of `J W Jᵀ`. A zero pivot marks a redundant row. Empty for a
    /// sprung mechanism.
    factor: Vec<f64>,
    /// Response of body `b` to an impulse at contact body `c`, at `b * contact_bodies + c`.
    response: Vec<SpatialMap>,
    /// Multiplier of factored row `r` per unit impulse at `c`, at `r * contact_bodies + c`.
    multipliers: Vec<Spatial>,
}

impl Mechanism {
    /// Collect masses and stops. Responses are factored when first used.
    fn prepare(&mut self, solver_bodies: &impl BodyStates) {
        self.mass = self
            .bodies
            .iter()
            .map(|body| {
                solver_bodies
                    .get_inertia(*body)
                    .map_or(SpatialMap::ZERO, SpatialMap::mass)
            })
            .collect();
        self.stops.clear();
        self.stops.extend(
            self.joints
                .iter()
                .enumerate()
                .filter(|(_, joint)| joint.stop.is_some())
                .map(|(index, _)| index),
        );
        assert!(
            self.stops.len() <= MAX_STOPS,
            "a mechanism may reach at most {MAX_STOPS} joint stops in one step"
        );
        if self.sprung {
            // A mechanism at rest will be solved for the same states again.
            self.axes.clear();
            self.axes.extend(self.joints.iter().map(|joint| joint.axis));
        }
        self.pending.clear();
        self.pending.resize(self.contact_bodies, [Vec3::ZERO; 2]);
        self.solves.clear();
        let loads = vec![[Vec3::ZERO; 2]; self.contact_bodies];
        let engaged = self.choose_stops(&loads, solver_bodies);
        self.current = self.solve_index(engaged);
    }

    /// Stops the slider is not moving away from, and those it closes on.
    fn approach(&self, solver_bodies: &impl BodyStates) -> (u32, u32) {
        let (mut staying, mut closing) = (0, 0);
        for (bit, joint) in self
            .stops
            .iter()
            .map(|index| &self.joints[*index])
            .enumerate()
        {
            let (row, sign) = joint.stop.expect("stops list only joints with a stop");
            let speed: f64 = (0..2)
                .filter_map(|side| {
                    let body = solver_bodies.get(joint.bodies[side])?;
                    Some(dot(
                        joint.gradient(row, side),
                        [body.linear_velocity, body.angular_velocity],
                    ))
                })
                .sum();
            let approach = -sign * speed;
            if approach >= -STOP_REST_SPEED {
                staying |= 1 << bit;
            }
            if approach > STOP_REST_SPEED {
                closing |= 1 << bit;
            }
        }
        (staying, closing)
    }

    /// Choose the stops contact impulses pass through. A stop the slider moves away
    /// from is free. Of the others, a stop takes part if the contact loads already
    /// carried in this substep press it, or if the slider closes on it and those
    /// loads do not pull it away.
    fn choose_stops(&mut self, loads: &[Spatial], solver_bodies: &impl BodyStates) -> u32 {
        let (staying, closing) = self.approach(solver_bodies);
        let solve = self.solve_index(staying);
        let solve = &self.solves[solve];
        let contacts = self.contact_bodies;
        let mut engaged = 0;
        for (bit, joint) in self.stops.iter().enumerate() {
            if staying & (1 << bit) == 0 {
                continue;
            }
            let (row, sign) = self.joints[*joint]
                .stop
                .expect("stops list only joints with a stop");
            let Some(factored) = solve.rows.iter().position(|entry| *entry == (*joint, row)) else {
                continue;
            };
            let impulse: f32 = loads
                .iter()
                .enumerate()
                .map(|(contact, load)| {
                    let multiplier = solve.multipliers[factored * contacts + contact];
                    multiplier[0].dot(load[0]) + multiplier[1].dot(load[1])
                })
                .sum();
            let pressed = sign * f64::from(impulse);
            if pressed > 0.0 || (closing & (1 << bit) != 0 && pressed >= 0.0) {
                engaged |= 1 << bit;
            }
        }
        engaged
    }

    /// The index of the solve with these engaged stops, factoring it if needed.
    fn solve_index(&mut self, engaged: u32) -> usize {
        if let Some(index) = self
            .solves
            .iter()
            .position(|solve| solve.engaged == engaged && solve.axes == self.axes)
        {
            return index;
        }
        let solve = if self.sprung {
            self.factor_tree(engaged)
        } else {
            self.factor(engaged)
        };
        self.solves.push(solve);
        self.solves.len() - 1
    }

    /// Switch contact passes to these engaged stops. Impulses already passed
    /// through the previous response are delivered first.
    fn engage(
        &mut self,
        engaged: u32,
        solver_bodies: &mut DisjointBodies,
        drive_impulses: &mut [f32],
        sprung_axes: &mut [SprungAxis],
    ) {
        if self.solves[self.current].engaged != engaged {
            self.flush(solver_bodies, drive_impulses, sprung_axes);
            self.current = self.solve_index(engaged);
        }
    }

    /// Switch contact passes to the axis states that a sprung mechanism was solved for.
    fn adopt(&mut self, axes: &[SprungAxis]) {
        for (state, joint) in self.axes.iter_mut().zip(&self.joints) {
            *state = axes[joint.slot].state;
        }
        self.current = self.solve_index(0);
    }

    /// Softness of the row of a joint's free axis, if it is a soft row.
    fn axis_softness(&self, joint: usize) -> Option<f64> {
        match self.axes.get(joint) {
            Some(AxisState::Limited) => self.joints[joint].limited,
            Some(AxisState::Stopped) => None,
            Some(AxisState::Open) | None => self.joints[joint].drive,
        }
    }

    /// Whether `row` of the joint is a stop, and is engaged.
    fn stop_state(&self, engaged: u32, joint: usize, row: usize) -> Option<bool> {
        self.joints[joint].stop.filter(|(stop, _)| *stop == row)?;
        let bit = self.stops.iter().position(|index| *index == joint);
        Some(bit.is_some_and(|bit| engaged & (1 << bit) != 0))
    }

    /// [`Self::factor`] for a sprung mechanism. Its rows are never solved on their own, so
    /// the joints are eliminated one by one: the cost grows with their number, not with its
    /// cube.
    fn factor_tree(&self, engaged: u32) -> MechanismSolve {
        let mut solve = MechanismSolve {
            engaged,
            axes: self.axes.clone(),
            ..Default::default()
        };
        let joints: Vec<_> = self
            .joints
            .iter()
            .enumerate()
            .map(|(index, joint)| ResponseJoint {
                entity: joint.entity,
                kind: joint.kind,
                solver_bodies: joint.bodies,
                bodies: joint
                    .bodies
                    .map(|body| self.bodies.iter().position(|known| *known == body)),
                gradients: &joint.gradients,
                axis: match self.axes[index] {
                    AxisState::Stopped => Some(0.0),
                    _ => self.axis_softness(index),
                },
            })
            .collect();
        for drives in [false, true] {
            for (index, joint) in joints.iter().enumerate() {
                for row in 0..6 {
                    let free = joint.kind != JointKind::Fixed && row == joint.kind.axis_row();
                    let driven = free && self.axes[index] != AxisState::Stopped;
                    if driven == drives && (!free || joint.axis.is_some()) {
                        solve.rows.push((index, row));
                    }
                }
            }
            if !drives {
                solve.hard_rows = solve.rows.len();
            }
        }

        let contacts = self.contact_bodies;
        solve
            .response
            .resize(self.bodies.len() * contacts, SpatialMap::ZERO);
        solve
            .multipliers
            .resize(solve.rows.len() * contacts, [Vec3::ZERO; 2]);
        let masses = self.mass.iter().map(|mass| mass.to_block());
        let bodies = self.bodies.iter().copied().zip(masses);
        let tree = DrivenTree::for_response(bodies, &joints);
        let mut response = Response::default();
        for contact in 0..contacts {
            tree.respond(contact, &mut response);
            for (body, velocity) in response.velocities.iter().enumerate() {
                solve.response[body * contacts + contact] = SpatialMap::of_block(velocity);
            }
            for (index, (joint, row)) in solve.rows.iter().enumerate() {
                let impulse = response.impulses[*joint][*row].map(|value| value as f32);
                solve.multipliers[index * contacts + contact] = [
                    Vec3::from_slice(&impulse[..3]),
                    Vec3::from_slice(&impulse[3..]),
                ];
            }
        }
        solve
    }

    /// Factor the joint rows and compute the response of every body.
    fn factor(&self, engaged: u32) -> MechanismSolve {
        let mass = &self.mass;
        let mut solve = MechanismSolve {
            engaged,
            axes: self.axes.clone(),
            ..Default::default()
        };
        // Each row's `W Jᵀ`, with the local index of the body on each side.
        let mut sides: Vec<[Option<(usize, Spatial, Spatial)>; 2]> = Vec::new();
        for drives in [false, true] {
            for (joint_index, joint) in self.joints.iter().enumerate() {
                let local = joint
                    .bodies
                    .map(|body| self.bodies.iter().position(|known| *known == body));
                for row in 0..6 {
                    let stop = self.stop_state(engaged, joint_index, row);
                    // An engaged stop holds the axis against its drive.
                    let driven = row == joint.kind.axis_row()
                        && self.axis_softness(joint_index).is_some()
                        && stop != Some(true);
                    if driven != drives || (stop == Some(false) && !driven) {
                        continue;
                    }
                    let side = |side: usize| {
                        let gradient = joint.gradient(row, side);
                        let body = local[side].filter(|_| gradient != [Vec3::ZERO; 2])?;
                        Some((body, gradient, mass[body].apply(gradient)))
                    };
                    let pair = [side(0), side(1)];
                    if pair.iter().any(Option::is_some) {
                        solve.rows.push((joint_index, row));
                        sides.push(pair);
                    }
                }
            }
            if !drives {
                solve.hard_rows = solve.rows.len();
            }
        }

        let count = solve.rows.len();
        solve.factor.resize(count * count, 0.0);
        for i in 0..count {
            for j in 0..=i {
                let mut value = 0.0;
                for (body, gradient, _) in sides[i].iter().flatten() {
                    for (other, _, response) in sides[j].iter().flatten() {
                        if body == other {
                            value += dot(*gradient, *response);
                        }
                    }
                }
                solve.factor[i * count + j] = value;
            }
            if i >= solve.hard_rows {
                let softness = self.axis_softness(solve.rows[i].0).unwrap_or_default();
                solve.factor[i * count + i] += softness;
            }
        }
        factorize(&mut solve.factor, count);

        let contacts = self.contact_bodies;
        solve
            .response
            .resize(self.bodies.len() * contacts, SpatialMap::ZERO);
        solve.multipliers.resize(count * contacts, [Vec3::ZERO; 2]);
        for contact in 0..contacts {
            solve.response[contact * contacts + contact] = mass[contact];
        }
        // One column for each direction of the impulse on each contact body.
        let columns = 6 * contacts;
        if count == 0 || columns == 0 {
            return solve;
        }
        let mut solution = vec![0.0; count * columns];
        for (values, pair) in solution.chunks_exact_mut(columns).zip(&sides) {
            for (body, gradient, _) in pair.iter().flatten().filter(|(b, ..)| *b < contacts) {
                for column in 0..6 {
                    let velocity = mass[*body].apply(unit_impulse(column));
                    values[body * 6 + column] -= dot(*gradient, velocity);
                }
            }
        }
        substitute_columns(&solve.factor, count, columns, &mut solution);
        for (row, (values, pair)) in solution.chunks_exact(columns).zip(&sides).enumerate() {
            for (index, value) in values.iter().enumerate() {
                let (contact, column) = (index / 6, index % 6);
                let value = *value as f32;
                solve.multipliers[row * contacts + contact][column / 3][column % 3] = value;
                for (body, _, response) in pair.iter().flatten() {
                    solve.response[body * contacts + contact]
                        .add_column(column, response.map(|part| part * value));
                }
            }
        }
        solve
    }

    /// Remove velocities that violate the hard joint rows. Drives are left alone,
    /// and so are stops: their own pass lets a slider close the remaining gap.
    fn project(&mut self, solver_bodies: &mut DisjointBodies, solution: &mut Vec<f64>) {
        let free = self.solve_index(0);
        let solve = &self.solves[free];
        let hard = &solve.rows[..solve.hard_rows];
        solution.clear();
        solution.extend(hard.iter().map(|(joint, row)| {
            let joint = &self.joints[*joint];
            -(0..2)
                .filter_map(|side| {
                    let body = solver_bodies.get(joint.bodies[side])?;
                    Some(dot(
                        joint.gradient(*row, side),
                        [body.linear_velocity, body.angular_velocity],
                    ))
                })
                .sum::<f64>()
        }));
        substitute(&solve.factor, solve.rows.len(), solution);
        for ((joint, row), value) in hard.iter().zip(solution.iter()) {
            let joint = &mut self.joints[*joint];
            let value = *value as f32;
            joint.impulse[*row] += value;
            for side in 0..2 {
                let index = joint.bodies[side];
                let gradient = joint.gradient(*row, side);
                if !is_movable(solver_bodies, index) {
                    continue;
                }
                let Some(inertia) = solver_bodies.get_inertia(index) else {
                    continue;
                };
                let velocity = [
                    inertia.effective_inv_mass() * gradient[0] * value,
                    inertia.effective_inv_angular_inertia() * gradient[1] * value,
                ];
                if let Some(body) = solver_bodies.get_mut(index) {
                    add_velocity(body, velocity);
                }
            }
        }
    }

    /// Pass the impulses of a contact pass on to the joints and remaining bodies.
    fn flush(
        &mut self,
        solver_bodies: &mut DisjointBodies,
        drive_impulses: &mut [f32],
        sprung_axes: &mut [SprungAxis],
    ) {
        let contacts = self.contact_bodies;
        if self.pending.iter().all(|p| *p == [Vec3::ZERO; 2]) {
            return;
        }
        let solve = &self.solves[self.current];
        for (local, index) in self.bodies.iter().enumerate().skip(contacts) {
            if let Some(body) = solver_bodies.get_mut(*index) {
                for (contact, impulse) in self.pending.iter().enumerate() {
                    add_velocity(
                        body,
                        solve.response[local * contacts + contact].apply(*impulse),
                    );
                }
            }
        }
        for (row, (joint, joint_row)) in solve.rows.iter().enumerate() {
            let impulse = self
                .pending
                .iter()
                .enumerate()
                .map(|(contact, impulse)| {
                    let multiplier = solve.multipliers[row * contacts + contact];
                    multiplier[0].dot(impulse[0]) + multiplier[1].dot(impulse[1])
                })
                .sum::<f32>();
            let joint = &mut self.joints[*joint];
            if row >= solve.hard_rows {
                joint.impulse[*joint_row] += impulse;
                if self.sprung {
                    sprung_axes[joint.slot].drive += impulse;
                } else {
                    drive_impulses[joint.slot] += impulse;
                }
            } else if joint.kind != JointKind::Fixed && *joint_row == joint.kind.axis_row() {
                joint.stop_impulse += impulse;
                sprung_axes[joint.slot].stop += impulse;
            } else {
                joint.impulse[*joint_row] += impulse;
            }
        }
        self.pending.fill([Vec3::ZERO; 2]);
    }

    /// Response of body slot `body` to an impulse at contact body slot `contact`.
    fn response(&self, body: usize, contact: usize) -> &SpatialMap {
        &self.solves[self.current].response[body * self.contact_bodies + contact]
    }
}

fn dot(a: Spatial, b: Spatial) -> f64 {
    f64::from(a[0].dot(b[0])) + f64::from(a[1].dot(b[1]))
}

/// Cholesky factorization of the lower half of a positive semidefinite matrix. Redundant
/// rows get a zero pivot and carry no impulse.
pub(super) fn factorize(matrix: &mut [f64], count: usize) {
    // Row `k` holds column `k` of the factor, so that a column is worked out for all rows
    // at once.
    let mut columns = vec![0.0; count * count];
    let mut sums = vec![0.0; count];
    for j in 0..count {
        let (done, current) = columns.split_at_mut(j * count);
        let sums = &mut sums[j..];
        sums.fill(0.0);
        for column in done.chunks_exact(count) {
            let factor = column[j];
            if factor != 0.0 {
                for (sum, value) in sums.iter_mut().zip(&column[j..]) {
                    *sum += factor * value;
                }
            }
        }
        let diagonal = matrix[j * count + j];
        let pivot = diagonal - sums[0];
        if pivot > REDUNDANT_PIVOT * diagonal {
            let pivot = pivot.sqrt();
            current[j] = pivot;
            for (offset, sum) in sums.iter().enumerate().skip(1) {
                current[j + offset] = (matrix[(j + offset) * count + j] - sum) / pivot;
            }
        }
    }
    for i in 0..count {
        for j in 0..=i {
            matrix[i * count + j] = columns[j * count + i];
        }
    }
}

/// Solve with the leading block of a factor with `stride` columns.
pub(super) fn substitute(factor: &[f64], stride: usize, value: &mut [f64]) {
    for i in 0..value.len() {
        let row = &factor[i * stride..i * stride + i + 1];
        let sum: f64 = row[..i].iter().zip(&value[..i]).map(|(a, b)| a * b).sum();
        value[i] = if row[i] > 0.0 {
            (value[i] - sum) / row[i]
        } else {
            0.0
        };
    }
    for i in (0..value.len()).rev() {
        let row = &factor[i * stride..i * stride + i + 1];
        value[i] = if row[i] > 0.0 { value[i] / row[i] } else { 0.0 };
        let solved = value[i];
        for (value, factor) in value[..i].iter_mut().zip(row) {
            *value -= factor * solved;
        }
    }
}

/// [`substitute`] for `columns` right-hand sides, stored side by side in each row.
fn substitute_columns(factor: &[f64], count: usize, columns: usize, values: &mut [f64]) {
    let mut sums = vec![0.0; columns];
    for i in 0..count {
        let (solved, current) = values.split_at_mut(i * columns);
        let row = &factor[i * count..i * count + i + 1];
        let current = &mut current[..columns];
        if row[i] <= 0.0 {
            current.fill(0.0);
            continue;
        }
        sums.fill(0.0);
        for (factor, solved) in row.iter().zip(solved.chunks_exact(columns)) {
            if *factor != 0.0 {
                for (sum, value) in sums.iter_mut().zip(solved) {
                    *sum += factor * value;
                }
            }
        }
        for (value, sum) in current.iter_mut().zip(&sums) {
            *value = (*value - sum) / row[i];
        }
    }
    for i in (0..count).rev() {
        let (above, current) = values.split_at_mut(i * columns);
        let row = &factor[i * count..i * count + i + 1];
        let current = &mut current[..columns];
        if row[i] <= 0.0 {
            current.fill(0.0);
            continue;
        }
        for value in current.iter_mut() {
            *value /= row[i];
        }
        for (factor, values) in row.iter().zip(above.chunks_exact_mut(columns)) {
            if *factor != 0.0 {
                for (value, solved) in values.iter_mut().zip(&*current) {
                    *value -= factor * solved;
                }
            }
        }
    }
}

/// How the two bodies of one articulated contact constraint respond to it.
#[derive(Clone, Debug)]
struct ContactResponse {
    /// The mechanism and contact-body slot of each side.
    slots: [Option<(usize, usize)>; 2],
    /// Response of each responding body without its joints.
    free: [SpatialMap; 2],
    /// The solve of each side's mechanism that the row masses were prepared with.
    prepared: [Option<usize>; 2],
    /// How far the contact is from acting, at the poses of the current stage.
    clearance: Option<Clearance>,
}

/// What it takes to close a contact that carries no impulse.
#[derive(Clone, Copy, Debug)]
struct Clearance {
    /// Speed that would close the smallest gap within the substep. Negative in contact.
    speed: f32,
    /// Largest distance of an anchor from each body's center of mass.
    reach: [f32; 2],
}

impl Clearance {
    fn new(constraint: &ContactConstraint, bodies: [&SolverBody; 2], dt: f32) -> Self {
        let mut clearance = Self {
            speed: f32::INFINITY,
            reach: [0.0; 2],
        };
        for point in &constraint.points {
            let separation = constraint.separation(point, bodies[0], bodies[1]);
            clearance.speed = clearance.speed.min(separation / dt);
            for (reach, anchor) in clearance
                .reach
                .iter_mut()
                .zip([point.anchor1, point.anchor2])
            {
                *reach = reach.max(anchor.length());
            }
        }
        clearance
    }

    /// Whether no point of the contact can close within the substep at the bodies' current
    /// velocities. A solve would then find that the contact needs no impulse.
    fn holds(&self, bodies: [&SolverBody; 2]) -> bool {
        let fastest: f32 = bodies
            .iter()
            .zip(self.reach)
            .map(|(body, reach)| {
                body.linear_velocity.length() + reach * body.angular_velocity.length()
            })
            .sum();
        // The margin covers the rounding of both sides.
        fastest * 1.001 < self.speed
    }
}

/// Velocity of each side of a contact for an impulse on each side, at `[side][source]`.
/// The maps stay where they are: a contact is visited many times per step, and each map
/// is larger than all else that a visit reads. `None` is no response.
type ResponseMaps<'a> = [[Option<&'a SpatialMap>; 2]; 2];

/// Equal and opposite impulses at the two contact anchors.
#[inline(always)]
fn contact_impulse(impulse: Vec3, r1: Vec3, r2: Vec3) -> [Spatial; 2] {
    [[-impulse, -r1.cross(impulse)], [impulse, r2.cross(impulse)]]
}

impl ContactResponse {
    /// The current solve of each side's mechanism.
    fn solves(&self, mechanisms: &[Mechanism]) -> [Option<usize>; 2] {
        self.slots
            .map(|slot| slot.map(|(mechanism, _)| mechanisms[mechanism].current))
    }

    /// Velocity of side `i` for an impulse on side `j`.
    fn response<'a>(&'a self, mechanisms: &'a [Mechanism]) -> ResponseMaps<'a> {
        core::array::from_fn(|side| {
            core::array::from_fn(|source| match (self.slots[side], self.slots[source]) {
                (Some((mechanism, slot)), Some((other, from))) if mechanism == other => {
                    Some(mechanisms[mechanism].response(slot, from))
                }
                (None, None) if side == source => Some(&self.free[side]),
                _ => None,
            })
        })
    }

    /// Use the response of the mechanism as the mass each contact row sees.
    ///
    /// A row that the joints lock cannot be changed by any impulse, so it carries none.
    fn prepare_masses(&self, constraint: &mut ContactConstraint, response: &ResponseMaps) {
        let free = &self.free;
        let normal = constraint.normal;
        let tangents = constraint.tangent_directions();
        for point in &mut constraint.points {
            let (r1, r2) = (point.anchor1, point.anchor2);
            let mobility = |along: Vec3, impulse: Vec3| {
                let p = contact_impulse(impulse, r1, r2);
                let velocity = |side: usize, anchor: Vec3| {
                    let mut velocity = [Vec3::ZERO; 2];
                    for (map, p) in response[side].iter().zip(p) {
                        if let Some(map) = map {
                            let part = map.apply(p);
                            velocity[0] += part[0];
                            velocity[1] += part[1];
                        }
                    }
                    velocity[0] + velocity[1].cross(anchor)
                };
                along.dot(velocity(1, r2) - velocity(0, r1))
            };
            let floor = |along: Vec3| {
                let p = contact_impulse(along, r1, r2);
                LOCKED_CONTACT
                    * (dot(p[0], free[0].apply(p[0])) + dot(p[1], free[1].apply(p[1]))) as f32
            };
            let normal_mobility = mobility(normal, normal);
            if normal_mobility > floor(normal) {
                point.normal_part.effective_mass = normal_mobility.recip_or_zero();
            } else {
                point.normal_part.effective_mass = 0.0;
                point.normal_part.impulse = 0.0;
            }
            if let Some(part) = &mut point.tangent_part {
                // Friction is bounded by its cone, so a floor is enough. It keeps the
                // mass positive in a locked direction and only damps the others.
                part.effective_inverse_mass = [
                    mobility(tangents[0], tangents[0]).max(0.0) + floor(tangents[0]),
                    mobility(tangents[1], tangents[1]).max(0.0) + floor(tangents[1]),
                    mobility(tangents[0], tangents[1]) + mobility(tangents[1], tangents[0]),
                ];
                if point.normal_part.effective_mass == 0.0 {
                    part.impulse = Default::default();
                }
            }
        }
    }
}

/// The contact operation of one pass over the articulated contacts.
#[derive(Clone, Copy, Debug)]
enum ContactPass {
    WarmStart { coefficient: f32 },
    Biased { dt: f32, overlap_speed: f32 },
    Relaxed { dt: f32, overlap_speed: f32 },
    Restitution { threshold: f32, iterations: usize },
}

/// The mechanisms and contacts that act on each other within a step. Nothing in one
/// assembly touches a body of another, so assemblies are solved on several threads, and
/// each one moves exactly as it would alone.
#[derive(Default)]
struct Assembly {
    mechanisms: Vec<Mechanism>,
    /// The contacts in the order in which they are solved, by collider pair and manifold.
    /// Rows of one mechanism interact, so the order must not depend on when each contact
    /// entered the graph.
    contacts: Vec<ContactResponse>,
    /// The place of each contact's constraint among the articulated constraints.
    constraints: Vec<usize>,
    /// The mechanisms with a slider position drive.
    trees: Vec<DrivenTree>,
    /// Impulse of each joint's drive that its solver data has not counted yet.
    drive_impulses: Vec<f32>,
    /// The free axis of each joint, for the solve of sprung mechanisms.
    sprung_axes: Vec<SprungAxis>,
    solution: Vec<f64>,
    /// Contact impulse on each contact body of each mechanism, for choosing stops.
    loads: Vec<Vec<Spatial>>,
    /// Whether joint and contact passes outside the assembly also move its bodies.
    shared: bool,
    /// The largest velocity change of the last contact pass.
    change: Change,
}

/// The largest velocity change that a contact pass gave a contact's bodies.
#[derive(Clone, Copy, Debug, Default)]
struct Change {
    /// Over the contacts of sprung mechanisms.
    sprung: f32,
    /// Over all other contacts.
    other: f32,
}

/// The assemblies of this step.
///
/// The constraints themselves are generated into
/// [`GraphColor::articulated_constraints`](crate::dynamics::solver::constraint_graph::GraphColor)
/// and stay there.
#[derive(Resource, Default)]
pub struct ArticulatedContacts {
    assemblies: Vec<Assembly>,
    /// The assembly of each solver body, or [`NONE`].
    assembly_of: Vec<usize>,
    /// Joint rows of every mechanism, collected before contacts are generated.
    joints: Vec<JointRows>,
    /// The assembly of each joint and its slot there.
    places: Vec<Option<(usize, usize)>>,
    /// Mechanism root of each solver body.
    parents: Vec<u32>,
    /// Every joint that velocities are relaxed for, with its bodies.
    relaxed: Vec<(Entity, [SolverBodyIndex; 2])>,
    /// The threads that solve the assemblies.
    crew: Crew,
}

/// An assembly with its constraints, for as long as those are borrowed.
struct BoundAssembly<'a> {
    assembly: &'a mut Assembly,
    constraints: Vec<&'a mut ContactConstraint>,
}

/// Every assembly with its constraints.
pub(crate) struct BoundAssemblies<'a> {
    bound: Vec<BoundAssembly<'a>>,
    places: &'a [Option<(usize, usize)>],
    pub(super) crew: &'a mut Crew,
}

/// The number of contacts that is worth handing to another thread.
const PARALLEL_CONTACTS: usize = 8;

impl Assembly {
    /// Whether its solve is worth handing to another thread.
    fn is_large(&self) -> bool {
        self.contacts.len() >= PARALLEL_CONTACTS || !self.trees.is_empty()
    }
}

/// Work on each assembly. Large ones are spread over threads.
fn for_each_assembly<'a, 'b: 'a>(
    crew: &mut Crew,
    bound: impl Iterator<Item = &'a mut BoundAssembly<'b>>,
    work: impl Fn(&mut Assembly, &mut [&mut ContactConstraint]) + Sync,
) {
    let work = |bound: &mut BoundAssembly| work(bound.assembly, &mut bound.constraints);
    let (mut large, small): (Vec<_>, Vec<_>) = bound.partition(|bound| bound.assembly.is_large());
    crew.for_each(&mut large, |bound| work(bound));
    small.into_iter().for_each(work);
}

/// Solve each assembly with its own bodies.
fn solve_each<'a, 'b: 'a>(
    crew: &mut Crew,
    bound: impl Iterator<Item = &'a mut BoundAssembly<'b>>,
    solver_bodies: &mut SolverBodies,
    solve: impl Fn(&mut Assembly, &mut [&mut ContactConstraint], &mut DisjointBodies) + Sync,
) {
    let access = solver_bodies.access();
    for_each_assembly(crew, bound, |assembly, constraints| {
        // SAFETY: The bodies are borrowed exclusively, and no two assemblies share a body.
        let mut bodies = unsafe { DisjointBodies::new(&access) };
        solve(assembly, constraints, &mut bodies);
    });
}

impl ArticulatedContacts {
    /// The assembly of a solver body, if it is in one.
    pub(super) fn assembly_of(&self, body: SolverBodyIndex) -> Option<usize> {
        let assembly = self.assembly_of.get(body.0 as usize).copied();
        assembly.filter(|assembly| *assembly != NONE)
    }

    pub(super) fn crew(&mut self) -> &mut Crew {
        &mut self.crew
    }

    /// Give each assembly its constraints, from all articulated ones in color order.
    pub(crate) fn bind<'a>(
        &'a mut self,
        constraints: impl IntoIterator<Item = &'a mut ContactConstraint>,
    ) -> BoundAssemblies<'a> {
        let mut constraints: Vec<_> = constraints.into_iter().map(Some).collect();
        let bound = self
            .assemblies
            .iter_mut()
            .map(|assembly| BoundAssembly {
                constraints: assembly
                    .constraints
                    .iter()
                    .filter_map(|index| constraints[*index].take())
                    .collect(),
                assembly,
            })
            .collect();
        BoundAssemblies {
            bound,
            places: &self.places,
            crew: &mut self.crew,
        }
    }

    /// Solve the sprung mechanisms of every assembly for the impulses of the warm start.
    pub(super) fn solve_trees(
        &mut self,
        solver_bodies: &mut SolverBodies,
        solve: impl Fn(&mut DrivenTree, &mut DisjointBodies) + Sync,
    ) {
        let sprung = self.assemblies.iter_mut().filter(|a| !a.trees.is_empty());
        let mut sprung: Vec<_> = sprung
            .map(|assembly| BoundAssembly {
                assembly,
                constraints: Vec::new(),
            })
            .collect();
        solve_each(
            &mut self.crew,
            sprung.iter_mut(),
            solver_bodies,
            |assembly, _, bodies| {
                for tree in &mut assembly.trees {
                    solve(tree, bodies);
                }
                assembly.publish_axes();
            },
        );
    }

    /// Solve the sprung mechanisms of every assembly at the poses that the substep reached.
    /// An assembly that nothing else moves is then relaxed to the end, with `passes` passes
    /// over its contacts.
    pub(super) fn relax_trees<'a>(
        &'a mut self,
        solver_bodies: &mut SolverBodies,
        constraints: impl IntoIterator<Item = &'a mut ContactConstraint>,
        passes: usize,
        dt: f32,
        overlap_speed: f32,
        solve: impl Fn(&mut DrivenTree, &mut DisjointBodies) + Sync,
    ) {
        let pass = ContactPass::Relaxed { dt, overlap_speed };
        let BoundAssemblies { bound, crew, .. } = &mut self.bind(constraints);
        solve_each(
            crew,
            bound
                .iter_mut()
                .filter(|bound| !bound.assembly.trees.is_empty()),
            solver_bodies,
            |assembly, constraints, bodies| {
                for tree in &mut assembly.trees {
                    tree.absorb(bodies, &mut assembly.sprung_axes);
                    solve(tree, bodies);
                }
                assembly.publish_axes();
                if assembly.shared {
                    return;
                }
                assembly.begin_stage();
                for _ in 0..passes {
                    assembly.change = assembly.run(bodies, constraints, pass);
                    let resettled = assembly.resettle(bodies, dt);
                    let change = assembly.change.sprung.max(assembly.change.other);
                    if !resettled && change <= RELAXED_CONTACT {
                        break;
                    }
                }
                assembly.settle_sprung(bodies, constraints, pass, dt);
            },
        );
    }

    pub(super) fn sprung_trees(&self) -> impl Iterator<Item = &DrivenTree> {
        self.assemblies.iter().flat_map(|assembly| &assembly.trees)
    }
}

impl BoundAssemblies<'_> {
    /// Count drive impulses applied by contact passes against the drives' budgets.
    pub(crate) fn settle_drives<'a>(
        &mut self,
        accounts: impl Iterator<Item = (&'a mut VelocityRowCache, Option<usize>)>,
    ) {
        for (cache, slot) in accounts {
            if let Some((assembly, slot)) = slot.and_then(|slot| *self.places.get(slot)?) {
                let impulse = &mut self.bound[assembly].assembly.drive_impulses[slot];
                cache.add_axis_impulse(core::mem::take(impulse));
            }
        }
    }

    /// Relax once the assemblies that other passes move too.
    pub(crate) fn relax_shared(
        &mut self,
        solver_bodies: &mut SolverBodies,
        dt: f32,
        overlap_speed: f32,
    ) {
        let pass = ContactPass::Relaxed { dt, overlap_speed };
        solve_each(
            self.crew,
            self.bound.iter_mut().filter(|bound| bound.assembly.shared),
            solver_bodies,
            |assembly, constraints, bodies| {
                assembly.begin_stage();
                assembly.change = assembly.run(bodies, constraints, pass);
                assembly.resettle(bodies, dt);
            },
        );
    }

    /// Solve sprung mechanisms and their contacts for the velocities that the passes of
    /// [`Self::relax_shared`] and the other passes left them.
    pub(crate) fn settle_shared(
        &mut self,
        solver_bodies: &mut SolverBodies,
        dt: f32,
        overlap_speed: f32,
    ) {
        let pass = ContactPass::Relaxed { dt, overlap_speed };
        solve_each(
            self.crew,
            self.bound.iter_mut().filter(|bound| bound.assembly.shared),
            solver_bodies,
            |assembly, constraints, bodies| {
                assembly.begin_stage();
                assembly.settle_sprung(bodies, constraints, pass, dt);
            },
        );
    }

    /// Make one pass over the contacts of every assembly.
    fn run(&mut self, solver_bodies: &mut SolverBodies, pass: ContactPass) {
        solve_each(
            self.crew,
            self.bound.iter_mut(),
            solver_bodies,
            |assembly, constraints, bodies| {
                assembly.begin_stage();
                assembly.run(bodies, constraints, pass);
            },
        );
    }
}

impl Assembly {
    /// Poses may have changed since the last pass.
    fn begin_stage(&mut self) {
        for contact in &mut self.contacts {
            contact.clearance = None;
        }
    }

    /// Solve again the sprung mechanisms in which the contact impulses of a pass moved a
    /// drive off its law or a joint past its stop, or pulled on a stop. Returns whether
    /// there were any.
    fn resettle(&mut self, solver_bodies: &mut DisjointBodies, dt: f32) -> bool {
        let mut changed = false;
        for tree in &mut self.trees {
            tree.absorb(solver_bodies, &mut self.sprung_axes);
            if !tree.is_settled(dt) {
                tree.settle(solver_bodies, dt);
                changed = true;
            }
        }
        if changed {
            self.publish_axes();
        }
        changed
    }

    /// Switch contact passes to the axis states that sprung mechanisms were solved for.
    fn publish_axes(&mut self) {
        for tree in &self.trees {
            tree.publish(&mut self.sprung_axes);
        }
        for mechanism in self.mechanisms.iter_mut().filter(|m| m.sprung) {
            mechanism.adopt(&self.sprung_axes);
        }
    }

    /// Solve sprung mechanisms and their contacts in turn until neither changes the other.
    ///
    /// A contact pass answers for the axis states it started from, and visits each contact
    /// once. An impact ends those states and loads all legs of a mechanism together.
    fn settle_sprung(
        &mut self,
        solver_bodies: &mut DisjointBodies,
        constraints: &mut [&mut ContactConstraint],
        pass: ContactPass,
        dt: f32,
    ) {
        for _ in 0..SETTLE_PASSES {
            let resettled = self.resettle(solver_bodies, dt);
            if !resettled && self.change.sprung <= SETTLED_CONTACT {
                return;
            }
            self.change = self.visit(solver_bodies, constraints, pass, true);
            if self.change.sprung <= SETTLED_CONTACT {
                break;
            }
        }
        for tree in &mut self.trees {
            tree.absorb(solver_bodies, &mut self.sprung_axes);
        }
    }

    /// Choose each mechanism's engaged stops for one pass, from the velocities and
    /// the contact impulses at its start. The choice does not depend on the order
    /// in which the pass visits the contacts.
    fn engage_stops(
        &mut self,
        solver_bodies: &mut DisjointBodies,
        constraints: &[&mut ContactConstraint],
    ) {
        if self
            .mechanisms
            .iter()
            .all(|mechanism| mechanism.stops.is_empty())
        {
            return;
        }
        let loads = &mut self.loads;
        loads.resize_with(self.mechanisms.len(), Vec::new);
        for (load, mechanism) in loads.iter_mut().zip(&self.mechanisms) {
            load.clear();
            load.resize(mechanism.contact_bodies, [Vec3::ZERO; 2]);
        }
        for (contact, constraint) in self.contacts.iter().zip(constraints) {
            if contact
                .slots
                .iter()
                .flatten()
                .all(|(mechanism, _)| self.mechanisms[*mechanism].stops.is_empty())
            {
                continue;
            }
            let tangents = constraint.tangent_directions();
            for point in &constraint.points {
                let tangent = point
                    .tangent_part
                    .as_ref()
                    .map_or(default(), |part| part.impulse);
                let impulse = point.normal_part.impulse * constraint.normal
                    + tangent.x * tangents[0]
                    + tangent.y * tangents[1];
                let sides = contact_impulse(impulse, point.anchor1, point.anchor2);
                for (slot, side) in contact.slots.iter().zip(sides) {
                    if let Some((mechanism, slot)) = slot {
                        let load = &mut loads[*mechanism][*slot];
                        load[0] += side[0];
                        load[1] += side[1];
                    }
                }
            }
        }
        for (mechanism, load) in self.mechanisms.iter_mut().zip(loads.iter()) {
            if !mechanism.stops.is_empty() {
                let engaged = mechanism.choose_stops(load, solver_bodies);
                mechanism.engage(
                    engaged,
                    solver_bodies,
                    &mut self.drive_impulses,
                    &mut self.sprung_axes,
                );
            }
        }
    }

    fn run(
        &mut self,
        solver_bodies: &mut DisjointBodies,
        constraints: &mut [&mut ContactConstraint],
        pass: ContactPass,
    ) -> Change {
        debug_assert_eq!(self.contacts.len(), constraints.len());
        if constraints.is_empty() {
            return Change::default();
        }
        self.engage_stops(solver_bodies, constraints);
        self.visit(solver_bodies, constraints, pass, false)
    }

    /// Visit the contacts once, or only those of sprung mechanisms.
    fn visit(
        &mut self,
        solver_bodies: &mut DisjointBodies,
        constraints: &mut [&mut ContactConstraint],
        pass: ContactPass,
        only_sprung: bool,
    ) -> Change {
        let mut change = Change::default();
        for (index, constraint) in constraints.iter_mut().enumerate() {
            if !constraint.is_loaded() {
                match pass {
                    ContactPass::WarmStart { .. } | ContactPass::Restitution { .. } => continue,
                    ContactPass::Biased { dt, .. } | ContactPass::Relaxed { dt, .. } => {
                        let bodies = [constraint.body_index1, constraint.body_index2]
                            .map(|body| solver_bodies.get(body).unwrap_or(&SolverBody::DUMMY));
                        let clearance = self.contacts[index]
                            .clearance
                            .get_or_insert_with(|| Clearance::new(constraint, bodies, dt));
                        if clearance.holds(bodies) {
                            continue;
                        }
                    }
                }
            }
            let slots = self.contacts[index].slots;
            let sprung = slots
                .iter()
                .flatten()
                .any(|(mechanism, _)| self.mechanisms[*mechanism].sprung);
            if only_sprung && !sprung {
                continue;
            }
            let constraint = &mut **constraint;
            let solves = self.contacts[index].solves(&self.mechanisms);
            if self.contacts[index].prepared != solves {
                let contact = &self.contacts[index];
                contact.prepare_masses(constraint, &contact.response(&self.mechanisms));
                self.contacts[index].prepared = solves;
            }
            let contact = &self.contacts[index];
            let mut response = contact.response(&self.mechanisms);
            // The drives' solve that follows the warm start passes these impulses on.
            let alone = contact.slots.map(|slot| {
                matches!(pass, ContactPass::WarmStart { .. })
                    && slot.is_some_and(|(mechanism, _)| self.mechanisms[mechanism].sprung)
            });
            for (side, alone) in alone.into_iter().enumerate() {
                if alone {
                    response[side] = [None; 2];
                    response[side][side] = Some(&contact.free[side]);
                }
            }
            let mut total = [[Vec3::ZERO; 2]; 2];
            let response = &response;
            let respond = |body1: &mut SolverBody,
                           body2: &mut SolverBody,
                           impulse: Vec3,
                           r1: Vec3,
                           r2: Vec3| {
                let p = contact_impulse(impulse, r1, r2);
                for (body, maps) in [body1, body2].into_iter().zip(response) {
                    for (map, p) in maps.iter().zip(p) {
                        if let Some(map) = map {
                            add_velocity(body, map.apply(p));
                        }
                    }
                }
                for (total, p) in total.iter_mut().zip(p) {
                    total[0] += p[0];
                    total[1] += p[1];
                }
            };
            let indices = [constraint.body_index1, constraint.body_index2];
            {
                let mut dummy1 = SolverBody::DUMMY;
                let mut dummy2 = SolverBody::DUMMY;
                let [b1, b2] = solver_bodies.get_pair_mut(indices[0], indices[1]);
                let body1 = b1.unwrap_or(&mut dummy1);
                let body2 = b2.unwrap_or(&mut dummy2);
                match pass {
                    ContactPass::WarmStart { coefficient } => {
                        constraint.warm_start_with(body1, body2, coefficient, respond);
                    }
                    ContactPass::Biased { dt, overlap_speed } => {
                        constraint.solve_with::<true>(body1, body2, dt, overlap_speed, respond)
                    }
                    ContactPass::Relaxed { dt, overlap_speed } => {
                        constraint.solve_with::<false>(body1, body2, dt, overlap_speed, respond)
                    }
                    ContactPass::Restitution {
                        threshold,
                        iterations,
                    } => {
                        if constraint.restitution != 0.0 {
                            let many = constraint.points.len() > 1;
                            let mut respond = respond;
                            for _ in 0..if many { iterations } else { 1 } {
                                constraint.apply_restitution_with(
                                    body1,
                                    body2,
                                    threshold,
                                    &mut respond,
                                );
                            }
                        }
                    }
                }
            }
            if total == [[Vec3::ZERO; 2]; 2] {
                continue;
            }
            // The two touched bodies already moved. Move the other contact bodies.
            let largest = if sprung {
                &mut change.sprung
            } else {
                &mut change.other
            };
            for (side, [linear, angular]) in total.into_iter().enumerate() {
                if let Some(map) =
                    response[side][side].filter(|_| !sprung || contact.slots[side].is_some())
                {
                    let [v, w] = map.apply([linear, angular]);
                    let arm = constraint
                        .points
                        .first()
                        .map_or(0.0, |point| [point.anchor1, point.anchor2][side].length());
                    *largest = largest.max(v.length() + arm * w.length());
                }
            }
            for (side, impulse) in total.into_iter().enumerate() {
                let Some((mechanism, slot)) = contact.slots[side].filter(|_| !alone[side]) else {
                    continue;
                };
                let mechanism = &mut self.mechanisms[mechanism];
                mechanism.pending[slot][0] += impulse[0];
                mechanism.pending[slot][1] += impulse[1];
                let contacts = mechanism.contact_bodies;
                for (local, index) in mechanism.bodies[..contacts].iter().enumerate() {
                    if !indices.contains(index)
                        && let Some(body) = solver_bodies.get_mut(*index)
                    {
                        add_velocity(body, mechanism.response(local, slot).apply(impulse));
                    }
                }
            }
        }
        for mechanism in &mut self.mechanisms {
            mechanism.flush(
                solver_bodies,
                &mut self.drive_impulses,
                &mut self.sprung_axes,
            );
        }
        change
    }
}

pub(super) fn install(app: &mut App) {
    app.init_resource::<ArticulatedContacts>();
    app.add_systems(
        PhysicsSchedule,
        (
            prepare_mechanisms
                .after(SolverSystems::PrepareJoints)
                .before(SolverSystems::PrepareContactConstraints),
            prepare_contact_responses.in_set(SolverSystems::PreSubstep),
            finish_articulated
                .in_set(SolverSystems::Restitution)
                .after(solve_restitution),
        ),
    );
    // Articulated contacts are contacts: each pass belongs to the native stage, so a
    // system ordered against a stage is ordered against both kinds.
    app.add_systems(
        SubstepSchedule,
        (
            warm_start_articulated
                .in_set(SubstepSolverSystems::WarmStart)
                .after(warm_start),
            solve_articulated
                .in_set(SubstepSolverSystems::SolveConstraints)
                .after(solve_contacts::<true>),
            relax_articulated
                .in_set(SubstepSolverSystems::Relax)
                .after(solve_contacts::<false>),
        ),
    );
}

type JointQuery<'w, 's, J, D> = Query<
    'w,
    's,
    (Entity, &'static mut J, &'static mut D),
    (Without<RigidBody>, Without<JointDisabled>),
>;

fn is_movable(solver_bodies: &impl BodyStates, index: SolverBodyIndex) -> bool {
    solver_bodies
        .get(index)
        .is_some_and(|body| body.flags.is_dynamic())
}

/// Collect a joint type's hard rows at the start-of-step configuration.
fn collect_rows<J>(
    joints: &mut Query<
        (Entity, &mut J, &mut J::SolverData),
        (Without<RigidBody>, Without<JointDisabled>),
    >,
    kind: JointKind,
    body_indices: &Query<Option<&SolverBodyIndex>, (With<RigidBody>, Without<RigidBodyDisabled>)>,
    solver_bodies: &SolverBodies,
    substep: f32,
    step: f32,
    cache: impl Fn(&mut J::SolverData) -> &mut VelocityRowCache,
    output: &mut Vec<JointRows>,
    relaxed: &mut Vec<(Entity, [SolverBodyIndex; 2])>,
) where
    J: Component<Mutability = bevy::ecs::component::Mutable>
        + EntityConstraint<2>
        + super::XpbdConstraint<2>,
    J::SolverData: Component<Mutability = bevy::ecs::component::Mutable>,
{
    let start = output.len();
    for (entity, mut joint, mut data) in joints.iter_mut() {
        let Ok(pair) = body_indices.get_many(joint.entities()) else {
            continue;
        };
        let bodies = pair.map(|index| index.copied().unwrap_or(SolverBodyIndex::INVALID));
        if bodies[0] == bodies[1] {
            continue;
        }
        relaxed.push((entity, bodies));
        let movable = bodies.map(|index| is_movable(solver_bodies, index));
        let state = bodies.map(|index| solver_bodies.get(index).unwrap_or(&SolverBody::DUMMY));
        let inertia = bodies.map(|index| {
            solver_bodies
                .get_inertia(index)
                .unwrap_or(&SolverBodyInertia::DUMMY)
        });
        // A joint between movable bodies of unequal dominance is one-way. Its own
        // pass handles that.
        if movable == [false; 2]
            || (movable == [true; 2] && inertia[0].dominance() != inertia[1].dominance())
        {
            continue;
        }
        let saturated = cache(&mut data).motor_is_saturated();
        // The response is held for the whole step: include every stop reached in it.
        cache(&mut data).stop_horizon = step;
        joint.prepare_velocity_projection(state, inertia, &mut data, substep);
        let mut gradients = cache(&mut data).gradients;
        let drive = cache(&mut data).axis_softness(saturated);
        let stop = cache(&mut data).stop();
        if kind != JointKind::Fixed && drive.is_none() && stop.is_none() {
            // The free axis is free, or only a drive at its limit acts on it,
            // applying a constant effort.
            gradients[kind.axis_row()] = [Vec3::ZERO; 4];
        }
        if gradients.iter().flatten().any(|part| *part != Vec3::ZERO) {
            output.push(JointRows {
                entity,
                kind,
                bodies,
                slot: output.len(),
                drive,
                limited: None,
                axis: AxisState::default(),
                sprung: false,
                gradients,
                stop,
                impulse: [0.0; 6],
                stop_impulse: 0.0,
            });
        }
    }
    output[start..].sort_unstable_by_key(|joint| joint.entity.index());
}

/// Tell each joint where contact passes accumulate its drive impulse.
fn articulated_slots(
    sliders: &mut JointQuery<PrismaticJoint, PrismaticJointSolverData>,
    hinges: &mut JointQuery<RevoluteJoint, RevoluteJointSolverData>,
    joints: &[JointRows],
) {
    for (_, _, mut data) in sliders.iter_mut() {
        data.drive.slot = None;
    }
    for (_, _, mut data) in hinges.iter_mut() {
        data.drive.slot = None;
    }
    for joint in joints.iter().filter(|joint| joint.drive.is_some()) {
        let slot = Some(joint.slot);
        if joint.kind == JointKind::Prismatic {
            if let Ok((_, _, mut data)) = sliders.get_mut(joint.entity) {
                data.drive.slot = slot;
            }
        } else if let Ok((_, _, mut data)) = hinges.get_mut(joint.entity) {
            data.drive.slot = slot;
        }
    }
}

pub(super) fn find(parents: &mut [u32], mut body: u32) -> u32 {
    while parents[body as usize] != body {
        parents[body as usize] = parents[parents[body as usize] as usize];
        body = parents[body as usize];
    }
    body
}

/// Find the mechanisms of this step, before contacts are generated, so that each
/// contact constraint can be generated for the solver that owns it.
#[allow(clippy::too_many_arguments)]
fn prepare_mechanisms(
    mut articulated: ResMut<ArticulatedContacts>,
    mut solver_bodies: ResMut<SolverBodies>,
    body_indices: Query<Option<&SolverBodyIndex>, (With<RigidBody>, Without<RigidBodyDisabled>)>,
    mut fixed: JointQuery<FixedJoint, FixedJointSolverData>,
    mut sliders: JointQuery<PrismaticJoint, PrismaticJointSolverData>,
    mut hinges: JointQuery<RevoluteJoint, RevoluteJointSolverData>,
    mut driven: ResMut<DrivenTrees>,
    time: Res<Time>,
    substeps: Res<SubstepCount>,
) {
    let ArticulatedContacts {
        joints,
        parents,
        relaxed,
        ..
    } = &mut *articulated;
    joints.clear();
    relaxed.clear();
    let substep = time.delta_secs() / substeps.0 as f32;
    for (_, slider, mut data) in sliders.iter_mut() {
        data.drive.assign(slider.has_position_drive());
    }
    for (_, hinge, mut data) in hinges.iter_mut() {
        data.drive.assign(hinge.has_position_drive());
    }
    collect_rows(
        &mut fixed,
        JointKind::Fixed,
        &body_indices,
        &solver_bodies,
        substep,
        time.delta_secs(),
        |data| &mut data.velocity_cache,
        joints,
        relaxed,
    );
    collect_rows(
        &mut sliders,
        JointKind::Prismatic,
        &body_indices,
        &solver_bodies,
        substep,
        time.delta_secs(),
        |data| &mut data.velocity_cache,
        joints,
        relaxed,
    );
    collect_rows(
        &mut hinges,
        JointKind::Revolute,
        &body_indices,
        &solver_bodies,
        substep,
        time.delta_secs(),
        |data| &mut data.velocity_cache,
        joints,
        relaxed,
    );

    // Connect movable bodies. A joint to a fixed body constrains without connecting.
    parents.clear();
    parents.extend(0..solver_bodies.len() as u32);
    for body in solver_bodies.bodies_mut() {
        body.flags.remove(SolverBodyFlags::ARTICULATED);
    }
    for joint in joints.iter() {
        let movable = joint
            .bodies
            .map(|body| is_movable(&*solver_bodies, body).then_some(body));
        for body in movable.into_iter().flatten() {
            if let Some(body) = solver_bodies.get_mut(body) {
                body.flags.insert(SolverBodyFlags::ARTICULATED);
            }
        }
        if let [Some(a), Some(b)] = movable {
            let (a, b) = (find(parents, a.0), find(parents, b.0));
            parents[a.max(b) as usize] = a.min(b);
        }
    }

    for (slot, joint) in joints.iter_mut().enumerate() {
        joint.slot = slot;
    }
    build_driven_trees(
        &mut driven,
        joints,
        parents,
        &mut sliders,
        &mut hinges,
        &solver_bodies,
        substep,
    );
    articulated_slots(&mut sliders, &mut hinges, joints);
}

/// Find the mechanisms that a position drive acts on, and tell their hinges and sliders
/// that the mechanism's solve owns their drives. In a sprung mechanism every hinge and
/// slider also gives contacts its free axis, for whatever state the solve finds it in.
fn build_driven_trees(
    driven: &mut DrivenTrees,
    joints: &mut [JointRows],
    parents: &mut [u32],
    sliders: &mut JointQuery<PrismaticJoint, PrismaticJointSolverData>,
    hinges: &mut JointQuery<RevoluteJoint, RevoluteJointSolverData>,
    solver_bodies: &SolverBodies,
    substep: f32,
) {
    let mechanism_joints: Vec<MechanismJoint> = joints
        .iter()
        .map(|joint| {
            let movable = joint.bodies.map(|body| is_movable(solver_bodies, body));
            let slider_drive = joint.kind == JointKind::Prismatic
                && sliders
                    .get(joint.entity)
                    .is_ok_and(|(_, slider, _)| slider.has_position_drive());
            let hinge_drive = joint.kind == JointKind::Revolute
                && hinges
                    .get(joint.entity)
                    .is_ok_and(|(_, hinge, _)| hinge.has_position_drive());
            let held = match joint.kind {
                JointKind::Fixed => None,
                JointKind::Prismatic => sliders.get(joint.entity).ok().map(|s| s.2.drive.held),
                JointKind::Revolute => hinges.get(joint.entity).ok().map(|h| h.2.drive.held),
            };
            MechanismJoint {
                held: held.unwrap_or_default(),
                entity: joint.entity,
                slot: joint.slot,
                kind: joint.kind,
                bodies: joint.bodies,
                movable,
                root: find(parents, joint.bodies[usize::from(!movable[0])].0),
                position_drive: slider_drive || hinge_drive,
            }
        })
        .collect();
    driven.build(&mechanism_joints, solver_bodies.len());
    for (_, _, mut data) in sliders.iter_mut() {
        data.drive.assign(false);
    }
    for (_, _, mut data) in hinges.iter_mut() {
        data.drive.assign(false);
    }
    for (slot, sprung) in driven.joints() {
        let joint = &mut joints[slot];
        joint.sprung = sprung;
        let state = joint
            .bodies
            .map(|index| solver_bodies.get(index).unwrap_or(&SolverBody::DUMMY));
        let inertias = joint.bodies.map(|index| {
            solver_bodies
                .get_inertia(index)
                .unwrap_or(&SolverBodyInertia::DUMMY)
        });
        let (gradient, drive, rotor, axis) = match joint.kind {
            JointKind::Fixed => continue,
            JointKind::Prismatic => {
                let Ok((_, slider, mut data)) = sliders.get_mut(joint.entity) else {
                    continue;
                };
                data.drive.assign(true);
                let drive = slider.axis_drive(state, inertias, &data, substep);
                (data.slide(state).0, drive, None, data.drive.held.state)
            }
            JointKind::Revolute => {
                let Ok((_, hinge, mut data)) = hinges.get_mut(joint.entity) else {
                    continue;
                };
                data.drive.assign(true);
                let drive = hinge.axis_drive(state, &data, substep);
                let rotor = data.velocity_cache.rotor().map(|(softness, _)| softness);
                (
                    data.axis_gradient(state),
                    drive,
                    rotor,
                    data.drive.held.state,
                )
            }
        };
        if sprung {
            joint.gradients[joint.kind.axis_row()] = gradient;
            joint.drive = series_softness(drive.map(|drive| drive.softness), rotor);
            joint.limited = rotor;
            joint.axis = axis;
            joint.stop = None;
        }
    }
}

/// Collect the assemblies of this step, and compute the response of every mechanism that
/// has a contact.
fn prepare_contact_responses(
    mut articulated: ResMut<ArticulatedContacts>,
    mut driven: ResMut<DrivenTrees>,
    solver_bodies: Res<SolverBodies>,
    contact_graph: Res<ContactGraph>,
    mut graph: ResMut<ConstraintGraph>,
) {
    let ArticulatedContacts {
        assemblies,
        assembly_of,
        joints,
        places,
        parents,
        relaxed,
        crew,
    } = &mut *articulated;
    assemblies.clear();
    assembly_of.clear();
    places.clear();
    let trees = driven.take_sprung();
    let mut constraints = Vec::new();
    // Bodies that joint and contact passes outside the assemblies move too.
    let mut outside: Vec<_> = relaxed
        .iter()
        .filter(|(joint, _)| !driven.relaxes(*joint))
        .flat_map(|(_, bodies)| *bodies)
        .collect();
    for color in &mut graph.colors {
        let contacts = color.contact_constraints.iter();
        outside.extend(contacts.flat_map(|contact| [contact.body_index1, contact.body_index2]));
        constraints.extend(&mut color.articulated_constraints);
    }
    if constraints.is_empty() && trees.is_empty() {
        return;
    }

    // Everything that shares a body belongs together, also a body that nothing can move.
    let mut links = parents.clone();
    let mut link = |[a, b]: [SolverBodyIndex; 2]| {
        if a.is_valid() && b.is_valid() {
            let (a, b) = (find(&mut links, a.0), find(&mut links, b.0));
            links[a.max(b) as usize] = a.min(b);
        }
    };
    for joint in joints.iter() {
        link(joint.bodies);
    }
    for constraint in &constraints {
        link([constraint.body_index1, constraint.body_index2]);
    }
    let mut assembly_of_root = vec![NONE; solver_bodies.len()];
    let mut assembly_at = |bodies: [SolverBodyIndex; 2], assemblies: &mut Vec<Assembly>| {
        let body = bodies[usize::from(!bodies[0].is_valid())];
        let assembly = &mut assembly_of_root[find(&mut links, body.0) as usize];
        if *assembly == NONE {
            *assembly = assemblies.len();
            assemblies.push(Assembly::default());
        }
        *assembly
    };

    // Neither the order of solving nor that of the sums over a mechanism's bodies may
    // depend on when each contact entered the graph.
    let mut order: Vec<_> = (0..constraints.len()).collect();
    order.sort_by_cached_key(|index| {
        let constraint = &constraints[*index];
        let colliders = contact_graph
            .get_by_id(constraint.contact_id)
            .map(|(_, pair)| {
                let [a, b] = [pair.collider1, pair.collider2].map(Entity::index);
                (a.min(b), a.max(b))
            });
        (colliders, constraint.manifold_index)
    });
    let mut mechanism_of_root = vec![NONE; solver_bodies.len()];
    for index in order {
        let constraint = &constraints[index];
        let bodies = [constraint.body_index1, constraint.body_index2];
        let assembly = assembly_at(bodies, assemblies);
        let Assembly {
            mechanisms,
            contacts,
            constraints,
            ..
        } = &mut assemblies[assembly];
        let responds = responding_sides(constraint);
        let slots = core::array::from_fn(|side| {
            let body = bodies[side];
            let articulated = solver_bodies
                .get(body)
                .is_some_and(|body| body.flags.contains(SolverBodyFlags::ARTICULATED));
            if !responds[side] || !articulated {
                return None;
            }
            let mechanism = &mut mechanism_of_root[find(parents, body.0) as usize];
            if *mechanism == NONE {
                *mechanism = mechanisms.len();
                mechanisms.push(Mechanism::default());
            }
            let known = &mut mechanisms[*mechanism].bodies;
            let slot = known.iter().position(|known| *known == body);
            Some((
                *mechanism,
                slot.unwrap_or_else(|| {
                    known.push(body);
                    known.len() - 1
                }),
            ))
        });
        let free = core::array::from_fn(|side| {
            if !responds[side] {
                return SpatialMap::ZERO;
            }
            solver_bodies
                .get_inertia(bodies[side])
                .map_or(SpatialMap::ZERO, SpatialMap::mass)
        });
        constraints.push(index);
        contacts.push(ContactResponse {
            slots,
            free,
            prepared: [None; 2],
            clearance: None,
        });
    }
    for tree in trees {
        let assembly = assembly_at([tree.first_body(); 2], assemblies);
        assemblies[assembly].trees.push(tree);
    }
    assembly_of.extend(
        (0..solver_bodies.len() as u32)
            .map(|body| assembly_of_root[find(&mut links, body) as usize]),
    );

    for body in outside {
        let assembly = assembly_of.get(body.0 as usize);
        if let Some(assembly) = assembly.and_then(|assembly| assemblies.get_mut(*assembly)) {
            assembly.shared = true;
        }
    }

    for assembly in assemblies.iter_mut() {
        for mechanism in &mut assembly.mechanisms {
            mechanism.contact_bodies = mechanism.bodies.len();
        }
    }
    for joint in joints.iter() {
        let movable = joint
            .bodies
            .into_iter()
            .filter(|body| is_movable(&*solver_bodies, *body));
        let root = movable.clone().next();
        let place = root.and_then(|root| {
            let assembly = assembly_of[root.0 as usize];
            let impulses = &mut assemblies.get_mut(assembly)?.drive_impulses;
            impulses.push(0.0);
            Some((assembly, impulses.len() - 1))
        });
        places.push(place);
        let (Some(root), Some((assembly, slot))) = (root, place) else {
            continue;
        };
        let mechanism = mechanism_of_root[find(parents, root.0) as usize];
        if mechanism == NONE {
            continue;
        }
        let mechanism = &mut assemblies[assembly].mechanisms[mechanism];
        for body in movable {
            if !mechanism.bodies.contains(&body) {
                mechanism.bodies.push(body);
            }
        }
        mechanism.sprung |= joint.sprung;
        mechanism.joints.push(JointRows { slot, ..*joint });
    }

    for assembly in assemblies.iter_mut() {
        let axes = SprungAxis::default();
        assembly
            .sprung_axes
            .resize(assembly.drive_impulses.len(), axes);
        for tree in &mut assembly.trees {
            tree.renumber(|slot| places[slot].map_or(NONE, |(_, slot)| slot));
        }
    }

    crew.hire(assemblies.iter().filter(|a| a.is_large()).count());
    let BoundAssemblies { bound, crew, .. } = &mut articulated.bind(constraints);
    for_each_assembly(crew, bound.iter_mut(), |assembly, constraints| {
        for mechanism in &mut assembly.mechanisms {
            mechanism.prepare(&*solver_bodies);
        }
        for (contact, constraint) in assembly.contacts.iter_mut().zip(constraints) {
            contact.prepare_masses(constraint, &contact.response(&assembly.mechanisms));
            contact.prepared = contact.solves(&assembly.mechanisms);
        }
    });
}

/// The articulated constraints in color order.
pub(super) fn articulated_constraints(
    graph: &mut ConstraintGraph,
) -> impl Iterator<Item = &mut ContactConstraint> {
    graph
        .colors
        .iter_mut()
        .flat_map(|color| &mut color.articulated_constraints)
}

/// The sides that a contact moves. A dominant body acts as if it had infinite mass.
fn responding_sides(constraint: &ContactConstraint) -> [bool; 2] {
    [
        constraint.relative_dominance <= 0,
        constraint.relative_dominance >= 0,
    ]
}

pub(super) fn warm_start_articulated(
    mut articulated: ResMut<ArticulatedContacts>,
    mut solver_bodies: ResMut<SolverBodies>,
    mut graph: ResMut<ConstraintGraph>,
    config: Res<SolverConfig>,
) {
    let coefficient = config.warm_start_coefficient;
    articulated
        .bind(articulated_constraints(&mut graph))
        .run(&mut solver_bodies, ContactPass::WarmStart { coefficient });
}

/// Couple joints and contacts before positions move. Otherwise a wheel stops at an
/// obstacle while its chassis advances, and the position solve pulls the wheel in.
pub(super) fn solve_articulated(
    mut articulated: ResMut<ArticulatedContacts>,
    mut solver_bodies: ResMut<SolverBodies>,
    mut graph: ResMut<ConstraintGraph>,
    config: Res<SolverConfig>,
    length_unit: Res<PhysicsLengthUnit>,
    time: Res<Time>,
) {
    let dt = time.delta_secs();
    let pass = ContactPass::Biased {
        dt,
        overlap_speed: config.max_overlap_solve_speed * length_unit.0,
    };
    let mut assemblies = articulated.bind(articulated_constraints(&mut graph));
    solve_each(
        assemblies.crew,
        assemblies.bound.iter_mut(),
        &mut solver_bodies,
        |assembly, constraints, bodies| {
            // The solve of sprung mechanisms has left no velocities to project.
            for mechanism in assembly.mechanisms.iter_mut().filter(|m| !m.sprung) {
                mechanism.project(bodies, &mut assembly.solution);
            }
            assembly.begin_stage();
            assembly.change = assembly.run(bodies, constraints, pass);
            assembly.settle_sprung(bodies, constraints, pass, dt);
        },
    );
}

fn relax_articulated(
    mut articulated: ResMut<ArticulatedContacts>,
    mut solver_bodies: ResMut<SolverBodies>,
    mut graph: ResMut<ConstraintGraph>,
    config: Res<SolverConfig>,
    length_unit: Res<PhysicsLengthUnit>,
    time: Res<Time>,
) {
    let pass = ContactPass::Relaxed {
        dt: time.delta_secs(),
        overlap_speed: config.max_overlap_solve_speed * length_unit.0,
    };
    articulated
        .bind(articulated_constraints(&mut graph))
        .run(&mut solver_bodies, pass);
}

/// Apply restitution and report the joint reactions.
#[allow(clippy::too_many_arguments)]
fn finish_articulated(
    mut articulated: ResMut<ArticulatedContacts>,
    mut solver_bodies: ResMut<SolverBodies>,
    mut graph: ResMut<ConstraintGraph>,
    mut fixed: Query<&mut FixedJointSolverData>,
    mut sliders: Query<&mut PrismaticJointSolverData>,
    mut hinges: Query<&mut RevoluteJointSolverData>,
    config: Res<SolverConfig>,
    length_unit: Res<PhysicsLengthUnit>,
    time: Res<Time>,
    substeps: Res<SubstepCount>,
) {
    let pass = ContactPass::Restitution {
        threshold: config.restitution_threshold * length_unit.0,
        iterations: config.restitution_iterations,
    };
    articulated
        .bind(articulated_constraints(&mut graph))
        .run(&mut solver_bodies, pass);
    let substep = time.delta_secs() / substeps.0 as f32;
    let mechanisms = articulated
        .assemblies
        .iter_mut()
        .flat_map(|assembly| assembly.mechanisms.drain(..));
    for joint in mechanisms.flat_map(|mechanism| mechanism.joints) {
        match joint.kind {
            JointKind::Fixed => {
                if let Ok(mut data) = fixed.get_mut(joint.entity) {
                    data.record_velocity_impulse(joint.impulse, substep);
                }
            }
            JointKind::Prismatic => {
                if let Ok(mut data) = sliders.get_mut(joint.entity) {
                    data.record_velocity_impulse(&joint.gradients, joint.impulse, substep);
                    if joint.sprung || data.drive.opened.is_some() {
                        data.record_stop_impulse(&joint.gradients[2], joint.stop_impulse, substep);
                    }
                }
            }
            JointKind::Revolute => {
                if let Ok(mut data) = hinges.get_mut(joint.entity) {
                    data.record_velocity_impulse(&joint.gradients, joint.impulse, substep);
                    if joint.sprung {
                        data.record_stop_impulse(&joint.gradients[5], joint.stop_impulse, substep);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic source of test values in `0.0..1.0`.
    struct Values(u64);

    impl Values {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 40) as f32 / (1_u64 << 24) as f32
        }

        fn below(&mut self, count: usize) -> usize {
            (self.next() * count as f32) as usize
        }

        fn point(&mut self) -> Vec3 {
            Vec3::new(self.next(), self.next(), self.next()) * 3.0
        }

        fn rotation(&mut self) -> Mat3 {
            let [x, y, z] = self.point().to_array();
            Mat3::from_quat(Quat::from_euler(EulerRot::XYZ, x, y, z))
        }
    }

    /// A sprung mechanism with `loops` joints more than it needs to hang together, and
    /// `grounded` joints to a body that nothing can move. Each body hangs on any of the
    /// first `hubs`, or of those before it.
    fn mechanism(
        values: &mut Values,
        body_count: usize,
        hubs: usize,
        loops: usize,
        grounded: usize,
    ) -> Mechanism {
        let index = |body: usize| SolverBodyIndex(body as u32);
        let mut mechanism = Mechanism {
            bodies: (0..body_count).map(index).collect(),
            contact_bodies: 4,
            sprung: true,
            ..Default::default()
        };
        let centers: Vec<_> = (0..body_count).map(|_| values.point()).collect();
        for _ in 0..body_count {
            let turn = values.rotation();
            let size = 0.1 + values.next();
            let angular =
                turn * Mat3::from_diagonal(Vec3::new(1.0, 1.3, 0.7) * size) * turn.transpose();
            mechanism.mass.push(SpatialMap([
                [
                    Mat3::from_diagonal(Vec3::splat(0.02 + values.next())),
                    Mat3::ZERO,
                ],
                [Mat3::ZERO, (angular + angular.transpose()) * 0.5],
            ]));
        }
        // The first bodies are the outer ones, like wheels.
        let mut ends = Vec::new();
        for body in 1..body_count {
            let on = values.below(body.min(hubs));
            ends.push((body_count - 1 - on, Some(body_count - 1 - body)));
        }
        for _ in 0..loops {
            let body = values.below(body_count);
            ends.push((body, Some((body + 2) % body_count)));
        }
        for _ in 0..grounded {
            ends.push((values.below(body_count), None));
        }
        for (slot, (a, b)) in ends.into_iter().enumerate() {
            let pin = values.point();
            let directions = values.rotation();
            let arms = [pin - centers[a], b.map_or(Vec3::ZERO, |b| pin - centers[b])];
            let kind =
                [JointKind::Fixed, JointKind::Revolute, JointKind::Prismatic][values.below(3)];
            let mut gradients = [[Vec3::ZERO; 4]; 6];
            for axis in 0..3 {
                let along = directions.col(axis);
                gradients[axis] = [-along, along, -arms[0].cross(along), arms[1].cross(along)];
                gradients[axis + 3] = [Vec3::ZERO, Vec3::ZERO, -along, along];
            }
            let moves = kind != JointKind::Fixed;
            let drive = (moves && values.next() < 0.7)
                .then(|| 10_f64.powf(f64::from(values.next()) * 6.0 - 5.0));
            let axis = if moves && values.next() < 0.2 {
                AxisState::Stopped
            } else {
                AxisState::Open
            };
            mechanism.axes.push(axis);
            mechanism.joints.push(JointRows {
                entity: Entity::PLACEHOLDER,
                kind,
                bodies: [index(a), b.map_or(SolverBodyIndex::INVALID, index)],
                slot,
                drive,
                limited: None,
                axis,
                sprung: true,
                gradients,
                stop: None,
                impulse: [0.0; 6],
                stop_impulse: 0.0,
            });
        }
        mechanism
    }

    /// The same mechanism as one without a slider drive sees it, with its stops engaged.
    fn with_engaged_stops(mut mechanism: Mechanism) -> (Mechanism, u32) {
        mechanism.sprung = false;
        for (index, state) in core::mem::take(&mut mechanism.axes).iter().enumerate() {
            let joint = &mut mechanism.joints[index];
            let row = joint.kind.axis_row();
            if *state == AxisState::Stopped {
                joint.stop = Some((row, 1.0));
                mechanism.stops.push(index);
            } else if joint.kind != JointKind::Fixed && joint.drive.is_none() {
                joint.gradients[row] = [Vec3::ZERO; 4];
            }
        }
        let engaged = (1 << mechanism.stops.len()) - 1;
        (mechanism, engaged)
    }

    fn largest<'a>(maps: impl IntoIterator<Item = &'a SpatialMap>) -> f64 {
        maps.into_iter()
            .flat_map(|map| map.0.as_flattened())
            .flat_map(|block| block.to_cols_array())
            .fold(0.0, |largest, value| value.abs().max(largest as f32) as f64)
    }

    /// The largest velocity that a response leaves on a row, and the largest difference
    /// between the velocity of a body and what the impulses on it give.
    fn errors(mechanism: &Mechanism, solve: &MechanismSolve) -> [f64; 2] {
        let contacts = mechanism.contact_bodies;
        let (mut row_error, mut body_error) = (0.0_f64, 0.0_f64);
        for contact in 0..contacts {
            for column in 0..6 {
                let velocity = |body: usize| {
                    solve.response[body * contacts + contact].apply(unit_impulse(column))
                };
                let mut impulses = vec![[Vec3::ZERO; 2]; mechanism.bodies.len()];
                impulses[contact] = unit_impulse(column);
                for (index, (joint, row)) in solve.rows.iter().enumerate() {
                    let multiplier = solve.multipliers[index * contacts + contact];
                    let multiplier = multiplier[column / 3][column % 3];
                    let mut speed = 0.0;
                    for side in 0..2 {
                        let body = mechanism.joints[*joint].bodies[side];
                        if body.is_valid() {
                            let body = body.0 as usize;
                            let gradient = mechanism.joints[*joint].gradient(*row, side);
                            speed += dot(gradient, velocity(body));
                            impulses[body][0] += gradient[0] * multiplier;
                            impulses[body][1] += gradient[1] * multiplier;
                        }
                    }
                    if index >= solve.hard_rows {
                        let softness = mechanism.axis_softness(*joint).unwrap();
                        speed += softness * f64::from(multiplier);
                    }
                    row_error = row_error.max(speed.abs());
                }
                for (body, impulse) in impulses.into_iter().enumerate() {
                    let given = mechanism.mass[body].apply(impulse);
                    let found = velocity(body);
                    for (given, found) in given.into_iter().zip(found) {
                        body_error = body_error.max((given - found).abs().max_element().into());
                    }
                }
            }
        }
        [row_error, body_error]
    }

    #[test]
    fn a_sprung_mechanism_answers_to_contacts_through_all_its_joints() {
        let mut values = Values(7);
        for (body_count, hubs, loops, grounded) in [
            (19, 2, 0, 0),
            (12, 12, 0, 0),
            (8, 8, 0, 1),
            (12, 2, 2, 0),
            (10, 2, 1, 2),
        ] {
            for round in 0..40 {
                let mechanism = mechanism(&mut values, body_count, hubs, loops, grounded);
                let case = format!("{body_count} bodies, {loops} loops, round {round}");
                let free = largest(&mechanism.mass);
                let solve = mechanism.factor_tree(0);
                let [row_error, body_error] = errors(&mechanism, &solve);
                assert!(
                    row_error < 1e-4 * free,
                    "{case}: a row moves by {row_error}"
                );
                assert!(
                    body_error < 1e-4 * free,
                    "{case}: {body_error} is unaccounted for"
                );

                // The two ways to work out a response agree.
                let (mechanism, engaged) = with_engaged_stops(mechanism);
                let other = mechanism.factor(engaged);
                let apart: Vec<_> = solve
                    .response
                    .iter()
                    .zip(&other.response)
                    .map(|(a, b)| {
                        SpatialMap(core::array::from_fn(|i| {
                            core::array::from_fn(|j| a.0[i][j] - b.0[i][j])
                        }))
                    })
                    .collect();
                let apart = largest(&apart);
                assert!(
                    apart < 1e-2 * free,
                    "{case}: the responses differ by {apart}"
                );
            }
        }
    }
}
