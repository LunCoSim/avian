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
//! response. Like the contact anchors, the response is held fixed over the step.
//!
//! A velocity drive below its torque limit, such as a brake, is a compliant row of
//! the response. Its impulses count against the drive's budget for the substep, and
//! the joint pass that follows every contact pass enforces the limit.
//!
//! A slider stop the bodies are pressed against at the start of the step is a hard
//! row of the response, so a leg that has bottomed out carries its hull into the
//! contact. The stop's own pass keeps it one-sided.
//!
//! Position drives, hinge limits, compliant rows, and spherical and distance joints
//! are not part of the response. Their existing passes still own them.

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
                SolverBodies, SolverBody, SolverBodyFlags, SolverBodyIndex, SolverBodyInertia,
            },
        },
    },
    prelude::*,
};
use bevy::prelude::*;

/// Pivots below this fraction of their original diagonal are redundant rows.
/// Joint gradients are `f32`, so redundant rows agree only to about `1e-7`.
const REDUNDANT_PIVOT: f64 = 1e-6;

/// Contact rows whose mobility through the joints is below this fraction of the
/// mobility of the two bodies alone are locked by the joints. What remains is the
/// rounding error of the `f32` response, and its reciprocal is not a mass.
const LOCKED_CONTACT: f32 = 1e-5;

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
enum JointKind {
    Fixed,
    Prismatic,
    Revolute,
}

/// The hard rows of one joint at the start of the step.
#[derive(Clone, Copy, Debug)]
struct JointRows {
    entity: Entity,
    kind: JointKind,
    bodies: [SolverBodyIndex; 2],
    /// Index of this joint's drive in [`ArticulatedContacts::drive_impulses`].
    slot: usize,
    /// Softness of a velocity drive on row 5 that is below its torque limit.
    drive: Option<f64>,
    /// Gradients as `[linear1, linear2, angular1, angular2]`.
    gradients: [[Vec3; 4]; 6],
    /// Impulse applied by the articulated response this step.
    impulse: [f32; 6],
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
    /// `(joint, row)` of each factored row, with the drive rows last.
    rows: Vec<(usize, usize)>,
    /// Number of hard rows. Their factor is the leading block of `factor`.
    hard_rows: usize,
    /// Row-major lower factor of `J W Jᵀ`. A zero pivot marks a redundant row.
    factor: Vec<f64>,
    /// Response of body `b` to an impulse at contact body `c`, at `b * contact_bodies + c`.
    response: Vec<SpatialMap>,
    /// Multiplier of factored row `r` per unit impulse at `c`, at `r * contact_bodies + c`.
    multipliers: Vec<Spatial>,
    /// Impulses not yet passed on to bodies without contacts.
    pending: Vec<Spatial>,
}

impl Mechanism {
    /// Factor the joint rows and compute the response of every body.
    fn prepare(&mut self, solver_bodies: &SolverBodies) {
        let mass: Vec<SpatialMap> = self
            .bodies
            .iter()
            .map(|body| {
                solver_bodies
                    .get_inertia(*body)
                    .map_or(SpatialMap::ZERO, SpatialMap::mass)
            })
            .collect();
        self.rows.clear();
        // Each row's `W Jᵀ`, with the local index of the body on each side.
        let mut sides: Vec<[Option<(usize, Spatial, Spatial)>; 2]> = Vec::new();
        for drives in [false, true] {
            for (joint_index, joint) in self.joints.iter().enumerate() {
                let local = joint
                    .bodies
                    .map(|body| self.bodies.iter().position(|known| *known == body));
                for row in 0..6 {
                    if (row == 5 && joint.drive.is_some()) != drives {
                        continue;
                    }
                    let side = |side: usize| {
                        let gradient = joint.gradient(row, side);
                        let body = local[side].filter(|_| gradient != [Vec3::ZERO; 2])?;
                        Some((body, gradient, mass[body].apply(gradient)))
                    };
                    let pair = [side(0), side(1)];
                    if pair.iter().any(Option::is_some) {
                        self.rows.push((joint_index, row));
                        sides.push(pair);
                    }
                }
            }
            if !drives {
                self.hard_rows = self.rows.len();
            }
        }

        let count = self.rows.len();
        self.factor.clear();
        self.factor.resize(count * count, 0.0);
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
                self.factor[i * count + j] = value;
            }
            if i >= self.hard_rows {
                let softness = self.joints[self.rows[i].0].drive.unwrap_or_default();
                self.factor[i * count + i] += softness;
            }
        }
        factorize(&mut self.factor, count);

        let contacts = self.contact_bodies;
        self.pending.clear();
        self.pending.resize(contacts, [Vec3::ZERO; 2]);
        self.response.clear();
        self.response
            .resize(self.bodies.len() * contacts, SpatialMap::ZERO);
        self.multipliers.clear();
        self.multipliers.resize(count * contacts, [Vec3::ZERO; 2]);
        let mut solution = vec![0.0; count];
        for contact in 0..contacts {
            self.response[contact * contacts + contact] = mass[contact];
            for column in 0..6 {
                let velocity = mass[contact].apply(unit_impulse(column));
                for (value, pair) in solution.iter_mut().zip(&sides) {
                    *value = -pair
                        .iter()
                        .flatten()
                        .filter(|(body, ..)| *body == contact)
                        .map(|(_, gradient, _)| dot(*gradient, velocity))
                        .sum::<f64>();
                }
                substitute(&self.factor, count, &mut solution);
                for (row, (value, pair)) in solution.iter().zip(&sides).enumerate() {
                    let value = *value as f32;
                    self.multipliers[row * contacts + contact][column / 3][column % 3] = value;
                    for (body, _, response) in pair.iter().flatten() {
                        self.response[body * contacts + contact]
                            .add_column(column, response.map(|part| part * value));
                    }
                }
            }
        }
    }

    /// Remove velocities that violate the hard joint rows. Drives are left alone.
    fn project(&mut self, solver_bodies: &mut SolverBodies, solution: &mut Vec<f64>) {
        let hard = &self.rows[..self.hard_rows];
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
        substitute(&self.factor, self.rows.len(), solution);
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
    fn flush(&mut self, solver_bodies: &mut SolverBodies, drive_impulses: &mut [f32]) {
        let contacts = self.contact_bodies;
        if self.pending.iter().all(|p| *p == [Vec3::ZERO; 2]) {
            return;
        }
        for (local, index) in self.bodies.iter().enumerate().skip(contacts) {
            if let Some(body) = solver_bodies.get_mut(*index) {
                for (contact, impulse) in self.pending.iter().enumerate() {
                    add_velocity(
                        body,
                        self.response[local * contacts + contact].apply(*impulse),
                    );
                }
            }
        }
        for (row, (joint, joint_row)) in self.rows.iter().enumerate() {
            let impulse = self
                .pending
                .iter()
                .enumerate()
                .map(|(contact, impulse)| {
                    let multiplier = self.multipliers[row * contacts + contact];
                    multiplier[0].dot(impulse[0]) + multiplier[1].dot(impulse[1])
                })
                .sum::<f32>();
            let joint = &mut self.joints[*joint];
            joint.impulse[*joint_row] += impulse;
            if row >= self.hard_rows {
                drive_impulses[joint.slot] += impulse;
            }
        }
        self.pending.fill([Vec3::ZERO; 2]);
    }
}

fn dot(a: Spatial, b: Spatial) -> f64 {
    f64::from(a[0].dot(b[0])) + f64::from(a[1].dot(b[1]))
}

/// Cholesky factorization of a positive semidefinite matrix. Redundant rows get a
/// zero pivot and carry no impulse.
fn factorize(matrix: &mut [f64], count: usize) {
    for i in 0..count {
        let (above, current) = matrix.split_at_mut(i * count);
        let diagonal = current[i];
        for j in 0..i {
            let row = &above[j * count..j * count + j + 1];
            let sum: f64 = row[..j].iter().zip(&current[..j]).map(|(a, b)| a * b).sum();
            current[j] = if row[j] > 0.0 {
                (current[j] - sum) / row[j]
            } else {
                0.0
            };
        }
        let pivot = diagonal - current[..i].iter().map(|x| x * x).sum::<f64>();
        current[i] = if pivot > REDUNDANT_PIVOT * diagonal {
            pivot.sqrt()
        } else {
            0.0
        };
    }
}

/// Solve with the leading block of a factor with `stride` columns.
fn substitute(factor: &[f64], stride: usize, value: &mut [f64]) {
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

/// How the two bodies of one articulated contact constraint respond to it.
#[derive(Clone, Debug)]
struct ContactResponse {
    /// The mechanism and contact-body slot of each side.
    slots: [Option<(usize, usize)>; 2],
    /// Velocity of side `i` for an impulse on side `j`.
    response: [[SpatialMap; 2]; 2],
}

/// Equal and opposite impulses at the two contact anchors.
#[inline(always)]
fn contact_impulse(impulse: Vec3, r1: Vec3, r2: Vec3) -> [Spatial; 2] {
    [[-impulse, -r1.cross(impulse)], [impulse, r2.cross(impulse)]]
}

impl ContactResponse {
    /// Use the response of the mechanism as the mass each contact row sees.
    ///
    /// `free` is the response of each body without its joints. A row that the joints
    /// lock cannot be changed by any impulse, so it carries none.
    fn prepare_masses(&self, constraint: &mut ContactConstraint, free: [SpatialMap; 2]) {
        let response = self.response;
        let normal = constraint.normal;
        let tangents = constraint.tangent_directions();
        for point in &mut constraint.points {
            let (r1, r2) = (point.anchor1, point.anchor2);
            let mobility = |along: Vec3, impulse: Vec3| {
                let p = contact_impulse(impulse, r1, r2);
                let velocity = |side: usize, anchor: Vec3| {
                    let a = response[side][0].apply(p[0]);
                    let b = response[side][1].apply(p[1]);
                    a[0] + b[0] + (a[1] + b[1]).cross(anchor)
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

/// The mechanisms in contact and the response of each articulated contact.
///
/// The constraints themselves are generated into
/// [`GraphColor::articulated_constraints`](crate::dynamics::solver::constraint_graph::GraphColor)
/// and stay there. `contacts` follows their order.
#[derive(Resource, Default)]
pub(crate) struct ArticulatedContacts {
    mechanisms: Vec<Mechanism>,
    contacts: Vec<ContactResponse>,
    /// Solve order by collider pair and manifold. Rows of one mechanism interact, so
    /// the order must not depend on when each contact entered the graph.
    order: Vec<usize>,
    /// Joint rows of every mechanism, collected before contacts are generated.
    joints: Vec<JointRows>,
    /// Impulse of each joint's drive that its solver data has not counted yet.
    drive_impulses: Vec<f32>,
    /// Mechanism root of each solver body.
    parents: Vec<u32>,
    solution: Vec<f64>,
}

impl ArticulatedContacts {
    /// Count drive impulses applied by contact passes against the drives' budgets.
    pub(crate) fn settle_drives<'a>(
        &mut self,
        hinges: impl Iterator<Item = &'a mut RevoluteJointSolverData>,
    ) {
        for data in hinges {
            if let Some(impulse) = data
                .drive_slot
                .and_then(|slot| self.drive_impulses.get_mut(slot))
            {
                data.velocity_cache
                    .add_motor_impulse(core::mem::take(impulse));
            }
        }
    }

    pub(crate) fn relax(
        &mut self,
        solver_bodies: &mut SolverBodies,
        constraints: &mut [&mut ContactConstraint],
        config: &SolverConfig,
        length_unit: f32,
        dt: f32,
    ) {
        let overlap_speed = config.max_overlap_solve_speed * length_unit;
        self.run(
            solver_bodies,
            constraints,
            ContactPass::Relaxed { dt, overlap_speed },
        );
    }

    fn run(
        &mut self,
        solver_bodies: &mut SolverBodies,
        constraints: &mut [&mut ContactConstraint],
        pass: ContactPass,
    ) {
        debug_assert_eq!(self.contacts.len(), constraints.len());
        if constraints.is_empty() {
            return;
        }
        for index in self.order.iter().copied() {
            let contact = &self.contacts[index];
            let constraint = &mut *constraints[index];
            let mut total = [[Vec3::ZERO; 2]; 2];
            let response = &contact.response;
            let respond = |body1: &mut SolverBody,
                           body2: &mut SolverBody,
                           impulse: Vec3,
                           r1: Vec3,
                           r2: Vec3| {
                let p = contact_impulse(impulse, r1, r2);
                add_velocity(body1, response[0][0].apply(p[0]));
                add_velocity(body1, response[0][1].apply(p[1]));
                add_velocity(body2, response[1][0].apply(p[0]));
                add_velocity(body2, response[1][1].apply(p[1]));
                for (total, p) in total.iter_mut().zip(p) {
                    total[0] += p[0];
                    total[1] += p[1];
                }
            };
            let indices = [constraint.body_index1, constraint.body_index2];
            {
                let mut dummy1 = SolverBody::DUMMY;
                let mut dummy2 = SolverBody::DUMMY;
                let access = solver_bodies.access();
                // SAFETY: A contact joins two distinct bodies, and contacts are solved serially.
                let (b1, b2) = unsafe { access.get_pair_unchecked_mut(indices[0], indices[1]) };
                let body1 = b1.map_or(&mut dummy1, |(body, _)| body);
                let body2 = b2.map_or(&mut dummy2, |(body, _)| body);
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
            for (side, impulse) in total.into_iter().enumerate() {
                let Some((mechanism, slot)) = contact.slots[side] else {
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
                        add_velocity(
                            body,
                            mechanism.response[local * contacts + slot].apply(impulse),
                        );
                    }
                }
            }
        }
        for mechanism in &mut self.mechanisms {
            mechanism.flush(solver_bodies, &mut self.drive_impulses);
        }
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

fn is_movable(solver_bodies: &SolverBodies, index: SolverBodyIndex) -> bool {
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
    cache: impl Fn(&mut J::SolverData) -> &mut VelocityRowCache,
    output: &mut Vec<JointRows>,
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
        joint.prepare_velocity_projection(state, inertia, &mut data, substep);
        let mut gradients = cache(&mut data).gradients;
        let drive = cache(&mut data).motor_softness().filter(|_| !saturated);
        if kind == JointKind::Revolute && drive.is_none() {
            // The free axis is free, or its drive applies a constant torque.
            gradients[5] = [Vec3::ZERO; 4];
        }
        if gradients.iter().flatten().any(|part| *part != Vec3::ZERO) {
            output.push(JointRows {
                entity,
                kind,
                bodies,
                slot: output.len(),
                drive,
                gradients,
                impulse: [0.0; 6],
            });
        }
    }
    output[start..].sort_unstable_by_key(|joint| joint.entity.index());
}

/// Tell each hinge where contact passes accumulate its drive impulse.
fn articulated_slots(
    hinges: &mut JointQuery<RevoluteJoint, RevoluteJointSolverData>,
    joints: &[JointRows],
) {
    for (_, _, mut data) in hinges.iter_mut() {
        data.drive_slot = None;
    }
    for joint in joints.iter().filter(|joint| joint.drive.is_some()) {
        if let Ok((_, _, mut data)) = hinges.get_mut(joint.entity) {
            data.drive_slot = Some(joint.slot);
        }
    }
}

fn find(parents: &mut [u32], mut body: u32) -> u32 {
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
    time: Res<Time>,
    substeps: Res<SubstepCount>,
) {
    let ArticulatedContacts {
        joints,
        drive_impulses,
        parents,
        ..
    } = &mut *articulated;
    joints.clear();
    let substep = time.delta_secs() / substeps.0 as f32;
    collect_rows(
        &mut fixed,
        JointKind::Fixed,
        &body_indices,
        &solver_bodies,
        substep,
        |data| &mut data.velocity_cache,
        joints,
    );
    collect_rows(
        &mut sliders,
        JointKind::Prismatic,
        &body_indices,
        &solver_bodies,
        substep,
        |data| &mut data.velocity_cache,
        joints,
    );
    collect_rows(
        &mut hinges,
        JointKind::Revolute,
        &body_indices,
        &solver_bodies,
        substep,
        |data| &mut data.velocity_cache,
        joints,
    );

    articulated_slots(&mut hinges, joints);
    drive_impulses.clear();
    drive_impulses.resize(joints.len(), 0.0);

    // Connect movable bodies. A joint to a fixed body constrains without connecting.
    parents.clear();
    parents.extend(0..solver_bodies.len() as u32);
    for body in solver_bodies.bodies_mut() {
        body.flags.remove(SolverBodyFlags::ARTICULATED);
    }
    for joint in joints.iter() {
        let movable = joint
            .bodies
            .map(|body| is_movable(&solver_bodies, body).then_some(body));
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
}

/// Compute the response of every mechanism that has a contact.
fn prepare_contact_responses(
    mut articulated: ResMut<ArticulatedContacts>,
    solver_bodies: Res<SolverBodies>,
    contact_graph: Res<ContactGraph>,
    mut graph: ResMut<ConstraintGraph>,
) {
    const NONE: usize = usize::MAX;
    let ArticulatedContacts {
        mechanisms,
        contacts,
        order,
        joints,
        parents,
        ..
    } = &mut *articulated;
    mechanisms.clear();
    contacts.clear();
    order.clear();
    let mut constraints = articulated_constraints(&mut graph);
    if constraints.is_empty() {
        return;
    }

    order.extend(0..constraints.len());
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
    for constraint in &constraints {
        let bodies = [constraint.body_index1, constraint.body_index2];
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
        contacts.push(ContactResponse {
            slots,
            response: [[SpatialMap::ZERO; 2]; 2],
        });
    }

    for mechanism in mechanisms.iter_mut() {
        mechanism.contact_bodies = mechanism.bodies.len();
    }
    for joint in joints.iter() {
        let movable = joint
            .bodies
            .into_iter()
            .filter(|body| is_movable(&solver_bodies, *body));
        let Some(root) = movable.clone().next() else {
            continue;
        };
        let mechanism = mechanism_of_root[find(parents, root.0) as usize];
        if mechanism == NONE {
            continue;
        }
        let mechanism = &mut mechanisms[mechanism];
        for body in movable {
            if !mechanism.bodies.contains(&body) {
                mechanism.bodies.push(body);
            }
        }
        mechanism.joints.push(*joint);
    }
    for mechanism in mechanisms.iter_mut() {
        mechanism.prepare(&solver_bodies);
    }

    for (contact, constraint) in contacts.iter_mut().zip(&mut constraints) {
        let bodies = [constraint.body_index1, constraint.body_index2];
        let responds = responding_sides(constraint);
        for side in 0..2 {
            for source in 0..2 {
                contact.response[side][source] = match (contact.slots[side], contact.slots[source])
                {
                    (Some((mechanism, slot)), Some((other, from))) if mechanism == other => {
                        let mechanism = &mechanisms[mechanism];
                        mechanism.response[slot * mechanism.contact_bodies + from]
                    }
                    (None, None) if side == source && responds[side] => solver_bodies
                        .get_inertia(bodies[side])
                        .map_or(SpatialMap::ZERO, SpatialMap::mass),
                    _ => SpatialMap::ZERO,
                };
            }
        }
        let free = core::array::from_fn(|side| {
            if !responds[side] {
                return SpatialMap::ZERO;
            }
            solver_bodies
                .get_inertia(bodies[side])
                .map_or(SpatialMap::ZERO, SpatialMap::mass)
        });
        contact.prepare_masses(constraint, free);
    }
}

/// The articulated constraints in color order.
fn articulated_constraints(graph: &mut ConstraintGraph) -> Vec<&mut ContactConstraint> {
    graph
        .colors
        .iter_mut()
        .flat_map(|color| &mut color.articulated_constraints)
        .collect()
}

/// The sides that a contact moves. A dominant body acts as if it had infinite mass.
fn responding_sides(constraint: &ContactConstraint) -> [bool; 2] {
    [
        constraint.relative_dominance <= 0,
        constraint.relative_dominance >= 0,
    ]
}

fn warm_start_articulated(
    mut articulated: ResMut<ArticulatedContacts>,
    mut solver_bodies: ResMut<SolverBodies>,
    mut graph: ResMut<ConstraintGraph>,
    config: Res<SolverConfig>,
) {
    let coefficient = config.warm_start_coefficient;
    articulated.run(
        &mut solver_bodies,
        &mut articulated_constraints(&mut graph),
        ContactPass::WarmStart { coefficient },
    );
}

/// Couple joints and contacts before positions move. Otherwise a wheel stops at an
/// obstacle while its chassis advances, and the position solve pulls the wheel in.
fn solve_articulated(
    mut articulated: ResMut<ArticulatedContacts>,
    mut solver_bodies: ResMut<SolverBodies>,
    mut graph: ResMut<ConstraintGraph>,
    config: Res<SolverConfig>,
    length_unit: Res<PhysicsLengthUnit>,
    time: Res<Time>,
) {
    let ArticulatedContacts {
        mechanisms,
        solution,
        ..
    } = &mut *articulated;
    for mechanism in mechanisms {
        mechanism.project(&mut solver_bodies, solution);
    }
    let pass = ContactPass::Biased {
        dt: time.delta_secs(),
        overlap_speed: config.max_overlap_solve_speed * length_unit.0,
    };
    articulated.run(
        &mut solver_bodies,
        &mut articulated_constraints(&mut graph),
        pass,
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
    articulated.relax(
        &mut solver_bodies,
        &mut articulated_constraints(&mut graph),
        &config,
        length_unit.0,
        time.delta_secs(),
    );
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
    articulated.run(
        &mut solver_bodies,
        &mut articulated_constraints(&mut graph),
        pass,
    );
    let substep = time.delta_secs() / substeps.0 as f32;
    for joint in articulated.mechanisms.drain(..).flat_map(|m| m.joints) {
        match joint.kind {
            JointKind::Fixed => {
                if let Ok(mut data) = fixed.get_mut(joint.entity) {
                    data.record_velocity_impulse(joint.impulse, substep);
                }
            }
            JointKind::Prismatic => {
                if let Ok(mut data) = sliders.get_mut(joint.entity) {
                    data.record_velocity_impulse(&joint.gradients, joint.impulse, substep);
                }
            }
            JointKind::Revolute => {
                if let Ok(mut data) = hinges.get_mut(joint.entity) {
                    data.record_velocity_impulse(&joint.gradients, joint.impulse, substep);
                }
            }
        }
    }
}
