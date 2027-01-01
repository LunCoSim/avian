//! Position drives of hinges and sliders, solved together with the joints they act through.
//!
//! An implicit spring-damper answers to the inertia that its effort moves. That is not
//! the inertia of the two bodies of its joint: the joint pins one to the other, and
//! every joint further out hangs its load on them. A drive that is sized from its two
//! bodies alone divides its effort by a resistance that nothing produces, so it holds a
//! static load like a softer spring. The error grows with damping, with the substep and
//! with the length of the chain.
//!
//! Here every mechanism with a position drive is solved as one system before positions
//! are integrated: the hard rows of its joints, and each drive as a compliant row that
//! carries the drive's own law over the substep,
//!
//! ```text
//! impulse = h * (stiffness * (error - h * w) + damping * (target_velocity - w))
//! ```
//!
//! with `w` the velocity of the joint's free axis at the end of the substep. At rest `w`
//! is zero and the drive holds exactly `stiffness * error`, whatever it carries.
//!
//! Joints are eliminated from the leaves of the mechanism to its root. Each elimination
//! folds the joint and everything beyond it into the response of the parent body, so the
//! cost is linear in the number of joints and no iteration is involved. A joint that
//! closes a loop is left out of the elimination. The response of the opened loop to its
//! rows then gives its impulse exactly.
//!
//! Two things depend on the solution. A drive that exceeds its limit is replaced
//! by its limit, and a joint that would pass a hard stop is held at the stop. The
//! mechanism is then solved again.
//!
//! The solve starts from the stops and limits that the last one found, and searches for
//! them only when they no longer fit.
//!
//! A mechanism with a slider position drive is solved after contacts are warm started,
//! with their impulses on the touched bodies. Whether a strut rests on its stop depends
//! on what the ground carries. Every other mechanism is solved before.
//!
//! The contacts of such a mechanism answer for the drives and stops as its solve found
//! them: an engaged stop is a hard row of the response, and a drive at its limit gives
//! nothing more. An impulse that the solve passed on through a stop can then only be taken
//! back through that stop. A contact pass that ends one of these states is followed by
//! another solve and another pass, until neither changes the other. The same happens at the
//! poses that the substep reached, instead of passes over the joints, because a stop that
//! closes during the substep stops its load there.
//!
//! Soft limits, and spherical and distance joints are not part of this solve. The
//! position projection and velocity relaxation that follow own them.
//!
//! The impulses found here open the drive's budget of the substep. Velocity relaxation only
//! resists further changes of the axis velocity with the drive's compliance.

use super::{
    articulated::{
        self, ArticulatedContacts, AxisState, HeldAxis, JointKind, SprungAxis,
        articulated_constraints, factorize, solve_articulated, substitute, warm_start_articulated,
    },
    joints::*,
    plugin::JointVelocitySolverConfig,
};
use crate::{
    dynamics::{
        integrator::IntegrationSystems,
        solver::{
            SolverConfig,
            constraint_graph::ConstraintGraph,
            schedule::SubstepSolverSystems,
            solver_body::{
                BodyStates, DisjointBodies, SolverBodies, SolverBody, SolverBodyIndex,
                SolverBodyInertia,
            },
        },
    },
    prelude::*,
};
use bevy::prelude::*;

/// Pivots below this fraction of the mobility of the two free bodies are redundant
/// rows. Gradients are `f32`, so what a redundant row leaves is about `1e-14`.
const REDUNDANT_PIVOT: f64 = 1e-10;

/// Velocity, in metres or radians per second, by which a drive may miss its law and a
/// joint its stop before the mechanism is solved again. It covers `f32` velocities.
const SETTLED: f64 = 1e-4;

/// A linear and an angular part.
type Spatial = [f64; 6];
type Block = [Spatial; 6];

const NONE: usize = usize::MAX;

#[inline(always)]
fn dot(a: &Spatial, b: &Spatial) -> f64 {
    let mut sum = 0.0;
    for i in 0..6 {
        sum += a[i] * b[i];
    }
    sum
}

/// `block * vector`.
#[inline(always)]
fn apply(block: &Block, vector: &Spatial) -> Spatial {
    core::array::from_fn(|row| dot(&block[row], vector))
}

/// `block * vector` for a symmetric block, with one row of the sum for each column of the
/// block. The sums are the same as those of [`apply`], and six of them are made at once.
#[inline(always)]
fn apply_symmetric(block: &Block, vector: &Spatial) -> Spatial {
    let mut result = [0.0; 6];
    for column in 0..6 {
        for row in 0..6 {
            result[row] += block[column][row] * vector[column];
        }
    }
    result
}

/// `mass * vector` for the inverse mass of one body, whose linear and angular parts do not
/// act on each other.
#[inline(always)]
fn apply_mass(mass: &Block, vector: &Spatial) -> Spatial {
    let mut result = [0.0; 6];
    for i in 0..3 {
        result[i] += mass[i][i] * vector[i];
    }
    for column in 3..6 {
        for row in 3..6 {
            result[row] += mass[column][row] * vector[column];
        }
    }
    result
}

/// `target += blockᵀ * vector`.
#[inline(always)]
fn add_transposed(target: &mut Spatial, block: &Block, vector: &Spatial) {
    for row in 0..6 {
        for column in 0..6 {
            target[column] += block[row][column] * vector[row];
        }
    }
}

/// `target += a * b`.
#[inline(always)]
fn add_product(target: &mut Block, a: &Block, b: &Block) {
    for row in 0..6 {
        for inner in 0..6 {
            for column in 0..6 {
                target[row][column] += a[row][inner] * b[inner][column];
            }
        }
    }
}

/// `target += aᵀ * b`.
#[inline(always)]
fn add_transposed_product(target: &mut Block, a: &Block, b: &Block) {
    for inner in 0..6 {
        for row in 0..6 {
            for column in 0..6 {
                target[row][column] += a[inner][row] * b[inner][column];
            }
        }
    }
}

/// [`apply_mass`] for each column of `b`.
#[inline(always)]
fn add_mass_product(target: &mut Block, mass: &Block, b: &Block) {
    for row in 0..3 {
        for column in 0..6 {
            target[row][column] += mass[row][row] * b[row][column];
        }
    }
    for row in 3..6 {
        for inner in 3..6 {
            for column in 0..6 {
                target[row][column] += mass[row][inner] * b[inner][column];
            }
        }
    }
}

fn spatial(linear: Vec3, angular: Vec3) -> Spatial {
    [
        linear.x.into(),
        linear.y.into(),
        linear.z.into(),
        angular.x.into(),
        angular.y.into(),
        angular.z.into(),
    ]
}

fn inverse_mass(inertia: &SolverBodyInertia) -> Block {
    let mass = inertia.effective_inv_mass();
    let angular = Mat3::from(inertia.effective_inv_angular_inertia());
    let mut block = [[0.0; 6]; 6];
    for i in 0..3 {
        block[i][i] = mass[i].into();
        for j in 0..3 {
            block[i + 3][j + 3] = angular.col(j)[i].into();
        }
    }
    block
}

/// Lower Cholesky factor of a joint's block, with reciprocal pivots on its diagonal. A
/// zero pivot marks a row that carries no impulse.
#[derive(Clone, Copy, Debug, Default)]
struct Factor(Block);

impl Factor {
    /// `mobility` is each row's diagonal before any other joint is taken into account.
    fn new(mut matrix: Block, mobility: &Spatial) -> Self {
        for i in 0..6 {
            for j in 0..i {
                let mut value = matrix[i][j];
                for k in 0..j {
                    value -= matrix[i][k] * matrix[j][k];
                }
                matrix[i][j] = value * matrix[j][j];
            }
            let mut pivot = matrix[i][i];
            for k in 0..i {
                pivot -= matrix[i][k] * matrix[i][k];
            }
            matrix[i][i] = if pivot > REDUNDANT_PIVOT * mobility[i] {
                1.0 / pivot.sqrt()
            } else {
                0.0
            };
        }
        Self(matrix)
    }

    /// The first half of [`Self::solve`]. The squared length of its result is what the
    /// rows resist.
    #[inline(always)]
    fn reduce(&self, mut value: Spatial) -> Spatial {
        let lower = &self.0;
        for i in 0..6 {
            for j in 0..i {
                value[i] -= lower[i][j] * value[j];
            }
            value[i] *= lower[i][i];
        }
        value
    }

    /// [`Self::reduce`] for each column of `rows`.
    #[inline(always)]
    fn reduce_columns(&self, mut rows: Block) -> Block {
        let lower = &self.0;
        for i in 0..6 {
            let mut current = rows[i];
            for j in 0..i {
                for column in 0..6 {
                    current[column] -= lower[i][j] * rows[j][column];
                }
            }
            rows[i] = current.map(|value| value * lower[i][i]);
        }
        rows
    }

    /// [`Self::solve`] for each column of `rows`.
    #[inline(always)]
    fn solve_columns(&self, rows: Block) -> Block {
        let lower = &self.0;
        let mut rows = self.reduce_columns(rows);
        for i in (0..6).rev() {
            let mut current = rows[i];
            for j in i + 1..6 {
                for column in 0..6 {
                    current[column] -= lower[j][i] * rows[j][column];
                }
            }
            rows[i] = current.map(|value| value * lower[i][i]);
        }
        rows
    }

    #[inline(always)]
    fn solve(&self, value: Spatial) -> Spatial {
        let lower = &self.0;
        let mut value = self.reduce(value);
        for i in (0..6).rev() {
            for j in i + 1..6 {
                value[i] -= lower[j][i] * value[j];
            }
            value[i] *= lower[i][i];
        }
        value
    }
}

impl JointStops {
    /// The speeds down and up the axis that reach each stop within the substep.
    fn speeds(&self, dt: f32) -> [f64; 2] {
        let h = f64::from(dt);
        [self.lower, self.upper].map(|gap| f64::from(gap).max(0.0) / h)
    }
}

/// How far a hard stop takes part in the current solve.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum StopState {
    #[default]
    Free,
    /// The axis moves at this velocity and the impulse of the stop has this sign.
    Engaged { velocity: f64, sign: f64 },
    /// The stop would have pulled. It stays free for the rest of the substep's solve.
    Released,
}

/// What acts on the free axis of a joint during one substep.
#[derive(Clone, Copy, Debug, Default)]
struct Axis {
    drive: Option<AxisDrive>,
    /// Softness and momentum of the armature.
    rotor: Option<(f64, f64)>,
    /// The drive's impulse once it is held at its limit.
    clamped: Option<f64>,
    stops: Option<JointStops>,
    stop: StopState,
    /// Impulse that the drive has given so far in this substep.
    driven: f64,
    /// Impulse that the stop has given so far in this substep.
    stopped: f64,
}

impl Axis {
    /// Impulse of the drive over the substep.
    fn drive_impulse(&self, velocity: f64) -> f64 {
        self.clamped
            .unwrap_or_else(|| self.drive.map_or(0.0, |drive| drive.impulse(velocity)))
    }

    /// Impulse that the drive's law asks for over the substep, after a solve gave the axis
    /// row `solved`.
    ///
    /// A brake is so stiff that it misses its target by less than the axis velocity
    /// resolves. The velocity then says nothing about its impulse, but the row does.
    fn demand(&self, drive: &AxisDrive, solved: f64) -> f64 {
        let (stiffness, momentum) = self.rotor.map_or((0.0, 0.0), |(softness, momentum)| {
            (1.0 / softness, momentum)
        });
        (self.driven + solved + stiffness * drive.target - momentum)
            / (1.0 + drive.softness * stiffness)
    }

    /// The state in which a contact finds the axis.
    fn state(&self) -> AxisState {
        if matches!(self.stop, StopState::Engaged { .. }) {
            AxisState::Stopped
        } else if self.clamped.is_some() {
            AxisState::Limited
        } else {
            AxisState::Open
        }
    }

    fn held(&self) -> HeldAxis {
        let sign = match (self.stop, self.clamped) {
            (StopState::Engaged { sign, .. }, _) => sign,
            (_, Some(clamped)) => clamped,
            _ => 0.0,
        };
        HeldAxis {
            state: self.state(),
            sign,
        }
    }

    /// The axis with its stop released and its drive below its limit, or in the state that
    /// `held` describes, as far as it still has that stop or drive.
    fn assume(self, held: HeldAxis, dt: f32) -> Self {
        let mut axis = Self {
            clamped: None,
            stop: StopState::Free,
            ..self
        };
        match (held.state, axis.stops, axis.drive) {
            (AxisState::Stopped, Some(stops), _) => {
                let sign = 1.0f64.copysign(held.sign);
                let [lower, upper] = stops.speeds(dt);
                let velocity = if sign > 0.0 { -lower } else { upper };
                axis.stop = StopState::Engaged { velocity, sign };
            }
            (AxisState::Limited, _, Some(drive)) => {
                axis.clamped = Some(drive.cap.copysign(held.sign));
            }
            _ => {}
        }
        axis
    }

    /// Let a drive that is not at its limit resist changes from the axis velocity.
    fn hold(&mut self, velocity: f64) {
        if let Some(drive) = &mut self.drive
            && !is_saturated(self.driven, drive.cap)
        {
            drive.target = velocity + drive.softness * self.driven;
        }
    }

    fn rotor_impulse(&self, velocity: f64) -> f64 {
        self.rotor
            .map_or(0.0, |(softness, momentum)| momentum - velocity / softness)
    }
}

/// The equation of the axis row: `velocity + softness * impulse = bias`.
#[derive(Clone, Copy, Debug, Default)]
struct AxisRow {
    softness: f64,
    bias: f64,
    /// Impulse of the drive and the rotor that does not depend on the solution.
    known: f64,
    /// What a stop that is no longer engaged takes back.
    released: f64,
    active: bool,
}

impl Axis {
    fn row(&self) -> AxisRow {
        if let StopState::Engaged { velocity, .. } = self.stop {
            return AxisRow {
                softness: 0.0,
                bias: velocity,
                known: self.drive_impulse(velocity) - self.driven + self.rotor_impulse(velocity),
                released: 0.0,
                active: true,
            };
        }
        let drive = self.drive.filter(|_| self.clamped.is_none());
        let (mut stiffness, mut impulse) = (0.0, 0.0);
        if let Some(drive) = drive {
            stiffness += 1.0 / drive.softness;
            impulse += drive.target / drive.softness - self.driven;
        }
        if let Some((softness, momentum)) = self.rotor {
            stiffness += 1.0 / softness;
            impulse += momentum;
        }
        let known = self.clamped.map_or(0.0, |clamped| clamped - self.driven);
        let released = -self.stopped;
        if stiffness > 0.0 {
            AxisRow {
                softness: 1.0 / stiffness,
                bias: impulse / stiffness,
                known,
                released,
                active: true,
            }
        } else {
            AxisRow {
                known,
                released,
                ..Default::default()
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TreeJoint {
    entity: Entity,
    slot: usize,
    kind: JointKind,
    /// The body this joint is eliminated into and the body it hangs on it. The latter is
    /// absent for a joint to a body that nothing can move.
    parent: usize,
    child: Option<usize>,
    /// Which of the joint's two sides is the parent.
    parent_side: usize,
    /// The joint's two bodies, in its own order.
    solver_bodies: [SolverBodyIndex; 2],
    gradients: [[Vec3; 4]; 6],
    parent_rows: Block,
    child_rows: Block,
    /// Each row's response of the parent before this joint is folded into it.
    coupling: Block,
    factor: Factor,
    /// What the response of the parent loses to this joint and everything beyond it.
    resisted: Block,
    axis: Axis,
    row: AxisRow,
    impulse: Spatial,
    /// The state in which the last solve found the free axis.
    held: HeldAxis,
    /// Velocity of the free axis after the last solve or contact pass.
    velocity: f64,
    /// Impulse of the substep so far, and the part of the stop, for the joint's report.
    report: [f32; 6],
    stop_report: f32,
}

#[derive(Clone, Copy, Debug)]
struct TreeBody {
    index: SolverBodyIndex,
    mass: Block,
    /// Response of the body with every joint eliminated so far.
    response: Block,
    /// Velocity before the solved rows act.
    start: Spatial,
    /// Velocity with every joint eliminated so far.
    velocity: Spatial,
    /// Impulse of the solved rows on the body.
    impulse: Spatial,
    /// Impulse on the body of limited drives, of rotors at a stop and of closing joints.
    known: Spatial,
}

/// One set of movable bodies that joints connect, with at least one position drive.
#[derive(Clone, Debug, Default)]
pub(super) struct DrivenTree {
    bodies: Vec<TreeBody>,
    /// The joints of the spanning tree in elimination order, leaves first, and then the
    /// joints that close a loop.
    joints: Vec<TreeJoint>,
    /// Whether a slider position drive acts on it.
    sprung: bool,
    /// Number of joints in the spanning tree.
    spanning: usize,
    /// Row-major factor of the closing joints' rows, seen through the spanning tree.
    closing: Vec<f64>,
}

impl DrivenTree {
    /// Eliminate the joints of the spanning tree from `first` on. Those before it must not
    /// have changed since the last call.
    fn factor(&mut self, first: usize) {
        for body in &mut self.bodies {
            body.response = body.mass;
        }
        for (index, joint) in self.joints[..self.spanning].iter_mut().enumerate() {
            if index < first {
                self.bodies[joint.parent].resist(&joint.resisted);
                continue;
            }
            let axis = joint.axis_index();
            let mut matrix = [[0.0; 6]; 6];
            let mut mobility = [0.0; 6];
            if let Some(child) = joint.child {
                let child = &self.bodies[child];
                for row in 0..6 {
                    let response = apply_symmetric(&child.response, &joint.child_rows[row]);
                    for column in 0..=row {
                        matrix[row][column] += dot(&response, &joint.child_rows[column]);
                    }
                    mobility[row] += child.free_mobility(&joint.child_rows[row]);
                }
            }
            let parent = &mut self.bodies[joint.parent];
            for row in 0..6 {
                joint.coupling[row] = apply_symmetric(&parent.response, &joint.parent_rows[row]);
                for column in 0..=row {
                    matrix[row][column] += dot(&joint.coupling[row], &joint.parent_rows[column]);
                }
                mobility[row] += parent.free_mobility(&joint.parent_rows[row]);
            }
            matrix[axis][axis] += joint.row.softness;
            joint.factor = Factor::new(matrix, &mobility);
            let reduced = joint.factor.reduce_columns(joint.coupling);
            joint.resisted = [[0.0; 6]; 6];
            for part in &reduced {
                for row in 0..6 {
                    for column in 0..6 {
                        joint.resisted[row][column] += part[row] * part[column];
                    }
                }
            }
            parent.resist(&joint.resisted);
        }
    }

    /// Factor the rows of the closing joints. Column `k` of their mobility is the
    /// velocity that a unit impulse of row `k` gives through the spanning tree.
    fn factor_closing(&mut self) {
        let count = 6 * (self.joints.len() - self.spanning);
        if count == 0 {
            return;
        }
        self.closing.clear();
        self.closing.resize(count * count, 0.0);
        for column in 0..count {
            let source = self.joints[self.spanning + column / 6];
            for body in &mut self.bodies {
                body.start = [0.0; 6];
            }
            let mut free = 0.0;
            for (body, rows) in source.sides() {
                let body = &mut self.bodies[body];
                body.start = apply_mass(&body.mass, &rows[column % 6]);
                free += dot(&body.start, &rows[column % 6]);
            }
            self.sweep(None);
            for row in column..count {
                let joint = &self.joints[self.spanning + row / 6];
                let value: f64 = joint
                    .sides()
                    .map(|(body, rows)| dot(&self.bodies[body].solved(), &rows[row % 6]))
                    .sum();
                self.closing[row * count + column] = value;
            }
            let diagonal = &mut self.closing[column * count + column];
            if column % 6 == source.axis_index() {
                *diagonal += source.row.softness;
            }
            // The spanning tree already enforces this row.
            if *diagonal <= articulated::REDUNDANT_PIVOT * free {
                *diagonal = 0.0;
            }
        }
        factorize(&mut self.closing, count);
    }

    /// Solve every row for the bodies' velocities, with known impulses already applied.
    fn solve(&mut self, solver_bodies: &DisjointBodies) {
        for body in &mut self.bodies {
            body.known = [0.0; 6];
        }
        for joint in &self.joints {
            let known = joint.row.known + joint.row.released;
            if known != 0.0 {
                // The rows are zero on an axis that is free but for the known impulse.
                let row = joint.axis_index();
                for (body, side) in joint.ends() {
                    self.bodies[body].push(&joint.gradient(row, side), known);
                }
            }
        }
        for body in &mut self.bodies {
            body.start = body_velocity(solver_bodies, body.index);
            let pushed = apply_mass(&body.mass, &body.known);
            for i in 0..6 {
                body.start[i] += pushed[i];
            }
        }
        self.sweep(Some(solver_bodies));
        if self.joints.len() == self.spanning {
            return;
        }

        // The closing joints act on the opened loops as known impulses.
        let count = 6 * (self.joints.len() - self.spanning);
        let mut impulses = Vec::with_capacity(count);
        for joint in &self.joints[self.spanning..] {
            for row in 0..6 {
                let velocity: f64 = joint
                    .sides()
                    .map(|(body, rows)| dot(&self.bodies[body].solved(), &rows[row]))
                    .sum();
                let bias = if row == joint.axis_index() {
                    joint.row.bias
                } else {
                    0.0
                };
                impulses.push(bias - velocity);
            }
        }
        substitute(&self.closing, count, &mut impulses);
        for (joint, impulse) in self.joints[self.spanning..]
            .iter_mut()
            .zip(impulses.chunks_exact(6))
        {
            joint.impulse.copy_from_slice(impulse);
            for (body, rows) in joint.sides() {
                let mut change = [0.0; 6];
                add_transposed(&mut change, rows, &joint.impulse);
                let body = &mut self.bodies[body];
                let velocity = apply_mass(&body.mass, &change);
                for i in 0..6 {
                    body.known[i] += change[i];
                    body.start[i] += velocity[i];
                }
            }
        }
        self.sweep(Some(solver_bodies));
    }

    /// Solve the rows of the spanning tree for the bodies' starting velocities. Without
    /// `solver_bodies` every row asks for rest, which gives the response to an impulse.
    fn sweep(&mut self, solver_bodies: Option<&DisjointBodies>) {
        for body in &mut self.bodies {
            body.velocity = body.start;
            body.impulse = [0.0; 6];
        }
        for joint in &mut self.joints[..self.spanning] {
            let mut error = apply(&joint.parent_rows, &self.bodies[joint.parent].velocity);
            let other = match (joint.child, solver_bodies) {
                (Some(child), _) => self.bodies[child].velocity,
                (None, Some(bodies)) => {
                    body_velocity(bodies, joint.solver_bodies[1 - joint.parent_side])
                }
                (None, None) => [0.0; 6],
            };
            let other = apply(&joint.child_rows, &other);
            for row in 0..6 {
                error[row] = -error[row] - other[row];
            }
            if solver_bodies.is_some() {
                error[joint.axis_index()] += joint.row.bias;
            }
            joint.impulse = joint.factor.solve(error);
            add_transposed(
                &mut self.bodies[joint.parent].velocity,
                &joint.coupling,
                &joint.impulse,
            );
        }
        for joint in self.joints[..self.spanning].iter_mut().rev() {
            let parent = &mut self.bodies[joint.parent];
            let change = joint.factor.solve(apply(&joint.coupling, &parent.impulse));
            for row in 0..6 {
                joint.impulse[row] -= change[row];
            }
            add_transposed(&mut parent.impulse, &joint.parent_rows, &joint.impulse);
            if let Some(child) = joint.child {
                let child = &mut self.bodies[child];
                add_transposed(&mut child.impulse, &joint.child_rows, &joint.impulse);
            }
        }
    }

    /// Hold drives at the limits they exceed and joints at the stops they would pass, and
    /// release stops that pull. A joint engages and releases its stop at most once, and
    /// meets its drive's limit at most once before and once after, so the solve ends.
    /// Returns the first joint that changed.
    fn update_limits(&mut self, solver_bodies: &DisjointBodies, dt: f32) -> Option<usize> {
        let mut changed = None;
        for (index, joint) in self.joints.iter_mut().enumerate() {
            let mut axis = joint.axis;
            match axis.stop {
                StopState::Engaged { sign, .. } => {
                    if (axis.stopped + joint.impulse[joint.axis_index()]) * sign < 0.0 {
                        axis.stop = StopState::Released;
                    }
                }
                StopState::Free | StopState::Released => {
                    let velocity = joint.axis_velocity(&self.bodies, solver_bodies);
                    if let Some(drive) = axis.drive.filter(|_| axis.clamped.is_none()) {
                        let demand = axis.demand(&drive, joint.impulse[joint.axis_index()]);
                        if demand.abs() > drive.cap {
                            axis.clamped = Some(drive.cap.copysign(demand));
                        }
                    }
                    if let Some(stops) = axis.stops.filter(|_| axis.stop == StopState::Free) {
                        let [lower, upper] = stops.speeds(dt);
                        let engaged = if velocity < -lower {
                            Some((-lower, 1.0))
                        } else if velocity > upper {
                            Some((upper, -1.0))
                        } else {
                            None
                        };
                        if let Some((velocity, sign)) = engaged {
                            axis.stop = StopState::Engaged { velocity, sign };
                            // At the stop the drive's law decides again what it asks for.
                            axis.clamped = None;
                        }
                    }
                }
            }
            if axis.clamped != joint.axis.clamped || axis.stop != joint.axis.stop {
                joint.set_axis(axis);
                changed.get_or_insert(index);
            }
        }
        changed
    }

    /// Whether every axis is in the state that the solution calls for: stops only push, no
    /// joint passes a stop, and drives are at their limits when their laws ask for more.
    /// No other choice of states meets these conditions with other velocities.
    fn is_consistent(&self, solver_bodies: &DisjointBodies, dt: f32) -> bool {
        self.joints.iter().all(|joint| {
            let axis = &joint.axis;
            let impulse = joint.impulse[joint.axis_index()];
            if let StopState::Engaged { sign, .. } = axis.stop {
                return (axis.stopped + impulse) * sign >= 0.0;
            }
            let velocity = joint.axis_velocity(&self.bodies, solver_bodies);
            let within_limit = axis.drive.is_none_or(|drive| match axis.clamped {
                Some(clamped) => {
                    (drive.target - velocity) / drive.softness * clamped.signum() >= drive.cap
                }
                None => axis.demand(&drive, impulse).abs() <= drive.cap,
            });
            let within_stops = axis.stops.is_none_or(|stops| {
                let [lower, upper] = stops.speeds(dt);
                velocity >= -lower && velocity <= upper
            });
            within_limit && within_stops
        })
    }

    /// Put every axis in the state it was last found in, or in none.
    fn assume(&mut self, held: bool, dt: f32) {
        for joint in &mut self.joints {
            if joint.kind != JointKind::Fixed {
                let held = if held {
                    joint.held
                } else {
                    HeldAxis::default()
                };
                joint.set_axis(joint.axis.assume(held, dt));
            }
        }
    }

    /// Solve all rows with the axes in their present states. Joints before `first` have not
    /// changed since the last solve.
    fn solve_from(&mut self, first: usize, solver_bodies: &DisjointBodies) {
        self.factor(first);
        self.factor_closing();
        self.solve(solver_bodies);
    }

    /// Solve the mechanism from its bodies' current velocities. What the joints gave
    /// earlier in the substep counts, so the solution does not depend on how often, or
    /// from which contact impulses, the mechanism was solved before.
    pub(super) fn settle(&mut self, solver_bodies: &mut DisjointBodies, dt: f32) {
        // A mechanism at rest stays at the same stops, so one solve is usually enough.
        self.assume(true, dt);
        self.solve_from(0, solver_bodies);
        if !self.is_consistent(solver_bodies, dt) {
            self.assume(false, dt);
            let mut changed = Some(0);
            while let Some(first) = changed {
                self.solve_from(first, solver_bodies);
                changed = self.update_limits(solver_bodies, dt);
            }
        }
        for joint in &mut self.joints {
            joint.held = joint.axis.held();
        }
        for index in 0..self.joints.len() {
            let joint = &self.joints[index];
            let velocity = joint.axis_velocity(&self.bodies, solver_bodies);
            let joint = &mut self.joints[index];
            joint.velocity = velocity;
            let mut impulse = joint.impulse.map(|value| value as f32);
            if joint.kind != JointKind::Fixed {
                let row = joint.axis_index();
                let mut stop = joint.row.released;
                let engaged = matches!(joint.axis.stop, StopState::Engaged { .. });
                joint.axis.driven = match (joint.axis.drive, joint.axis.clamped) {
                    (Some(drive), None) if !engaged => {
                        joint.axis.demand(&drive, joint.impulse[row])
                    }
                    _ => joint.axis.drive_impulse(velocity),
                };
                if engaged {
                    stop = joint.impulse[row];
                    impulse[row] = 0.0;
                }
                impulse[row] += joint.row.known as f32;
                joint.stop_report += stop as f32;
                joint.axis.stopped += stop;
                if let Some((softness, momentum)) = &mut joint.axis.rotor {
                    // The rotor is geared rigidly to the joint: it turns with the axis.
                    *momentum = velocity / *softness;
                }
            }
            for (total, impulse) in joint.report.iter_mut().zip(impulse) {
                *total += impulse;
            }
        }
        for body in &self.bodies {
            let [x, y, z, rx, ry, rz] = body.velocity_change().map(|value| value as f32);
            if let Some(state) = solver_bodies.get_mut(body.index) {
                state.linear_velocity += Vec3::new(x, y, z);
                state.angular_velocity += Vec3::new(rx, ry, rz);
            }
        }
    }

    /// Count the impulses of a contact pass on the drives, rotors and stops.
    pub(super) fn absorb(&mut self, solver_bodies: &DisjointBodies, axes: &mut [SprungAxis]) {
        for joint in &mut self.joints {
            let contact = &mut axes[joint.slot];
            let impulse = f64::from(core::mem::take(&mut contact.drive));
            joint.axis.stopped += f64::from(core::mem::take(&mut contact.stop));
            joint.velocity = joint.current_velocity(solver_bodies);
            let mut stiffness = 0.0;
            if let Some((softness, momentum)) = &mut joint.axis.rotor {
                stiffness = 1.0 / *softness;
                *momentum = joint.velocity / *softness;
            }
            if let Some(drive) = joint.axis.drive
                && contact.state == AxisState::Open
            {
                joint.axis.driven += impulse / (1.0 + drive.softness * stiffness);
            }
        }
    }

    /// Whether every drive follows its law and every stop only pushes after the contact
    /// pass that was last counted.
    pub(super) fn is_settled(&self, dt: f32) -> bool {
        self.joints
            .iter()
            .filter(|joint| joint.kind != JointKind::Fixed)
            .all(|joint| {
                let axis = &joint.axis;
                let velocity = joint.velocity;
                let on_law = axis.drive.is_none_or(|drive| {
                    (drive.impulse(velocity) - axis.driven).abs() * drive.softness <= SETTLED
                });
                let within = axis.stops.is_none_or(|stops| {
                    let [lower, upper] = stops.speeds(dt);
                    velocity >= -lower - SETTLED && velocity <= upper + SETTLED
                });
                let pushes = match axis.stop {
                    StopState::Engaged { sign, .. } => {
                        let row = joint.axis_index();
                        let mobility: f64 = joint
                            .ends()
                            .map(|(body, side)| {
                                self.bodies[body].free_mobility(&joint.gradient(row, side))
                            })
                            .sum();
                        axis.stopped * sign * mobility >= -SETTLED
                    }
                    StopState::Free | StopState::Released => true,
                };
                on_law && within && pushes
            })
    }
}

impl DrivenTree {
    /// Tell contact passes in which state they find the axes.
    pub(super) fn publish(&self, axes: &mut [SprungAxis]) {
        for joint in &self.joints {
            axes[joint.slot] = SprungAxis {
                state: joint.axis.state(),
                ..Default::default()
            };
        }
    }

    /// Give the joints the slots that `slot` returns for their present ones.
    pub(super) fn renumber(&mut self, slot: impl Fn(usize) -> usize) {
        for joint in &mut self.joints {
            joint.slot = slot(joint.slot);
        }
    }

    /// A body of the mechanism.
    pub(super) fn first_body(&self) -> SolverBodyIndex {
        self.bodies[0].index
    }
}

impl TreeJoint {
    /// The row of the joint's free axis.
    fn axis_index(&self) -> usize {
        self.kind.axis_row()
    }

    /// The axis for a stage of the substep, from what acts on it at the current poses.
    fn at_stage(&self, stage: Stage, axis: Axis) -> Axis {
        match stage {
            Stage::Drive => axis,
            Stage::Relax => Axis {
                stops: axis.stops,
                ..self.axis
            },
        }
    }

    /// Take over the joint's hard rows and what acts on its free axis.
    fn prepare(&mut self, gradients: &[[Vec3; 4]; 6], axis: Axis) {
        self.report = [0.0; 6];
        self.stop_report = 0.0;
        let mut gradients = *gradients;
        if let Some(stops) = axis.stops {
            gradients[self.axis_index()] = stops.gradient;
        }
        self.set_gradients(gradients);
        if self.kind != JointKind::Fixed {
            self.set_axis(axis);
        }
    }

    fn set_gradients(&mut self, gradients: [[Vec3; 4]; 6]) {
        self.gradients = gradients;
        self.parent_rows = core::array::from_fn(|row| self.gradient(row, self.parent_side));
        self.child_rows = core::array::from_fn(|row| self.gradient(row, 1 - self.parent_side));
    }

    fn set_axis(&mut self, axis: Axis) {
        self.axis = axis;
        self.set_row(axis.row());
    }

    /// Prepare the axis row. An axis that nothing resists is free.
    fn set_row(&mut self, axis_row: AxisRow) {
        self.row = axis_row;
        let row = self.axis_index();
        let part = |side| {
            if self.row.active {
                self.gradient(row, side)
            } else {
                [0.0; 6]
            }
        };
        let (parent, child) = (part(self.parent_side), part(1 - self.parent_side));
        self.parent_rows[row] = parent;
        self.child_rows[row] = child;
    }

    /// The movable bodies of the joint and which of its sides each one is.
    fn ends(&self) -> impl Iterator<Item = (usize, usize)> + use<> {
        let child = self.child.map(|child| (child, 1 - self.parent_side));
        core::iter::once((self.parent, self.parent_side)).chain(child)
    }

    /// The movable bodies of the joint and its rows on each.
    fn sides(&self) -> impl Iterator<Item = (usize, &Block)> {
        let child = self.child.map(|child| (child, &self.child_rows));
        core::iter::once((self.parent, &self.parent_rows)).chain(child)
    }

    fn gradient(&self, row: usize, side: usize) -> Spatial {
        let gradient = &self.gradients[row];
        spatial(gradient[side], gradient[side + 2])
    }

    /// Velocity of the free axis at the bodies' current velocities.
    fn current_velocity(&self, solver_bodies: &DisjointBodies) -> f64 {
        let row = self.axis_index();
        (0..2)
            .map(|side| {
                let velocity = body_velocity(solver_bodies, self.solver_bodies[side]);
                dot(&self.gradient(row, side), &velocity)
            })
            .sum()
    }

    /// Velocity of the free axis at the solution.
    fn axis_velocity(&self, bodies: &[TreeBody], solver_bodies: &DisjointBodies) -> f64 {
        if self.row.active {
            return self.row.bias - self.row.softness * self.impulse[self.axis_index()];
        }
        let row = self.axis_index();
        let side = |side: usize| {
            let velocity = if side == self.parent_side {
                bodies[self.parent].solved()
            } else if let Some(child) = self.child {
                bodies[child].solved()
            } else {
                body_velocity(solver_bodies, self.solver_bodies[side])
            };
            dot(&self.gradient(row, side), &velocity)
        };
        side(0) + side(1)
    }
}

fn body_velocity(solver_bodies: &DisjointBodies, body: SolverBodyIndex) -> Spatial {
    let body = solver_bodies.get(body).unwrap_or(&SolverBody::DUMMY);
    spatial(body.linear_velocity, body.angular_velocity)
}

/// A joint in the order of elimination.
#[derive(Clone, Copy, Debug)]
struct Link {
    joint: usize,
    /// The body the joint is eliminated into and the body it hangs on it. The latter is
    /// absent for a joint to a body that nothing can move.
    parent: usize,
    child: Option<usize>,
    /// Which of the joint's two sides is the parent.
    parent_side: usize,
}

/// Order the joints of a mechanism for elimination, leaves first, from the movable bodies
/// on their two sides. The joints that span the mechanism come first, and their number is
/// returned too. Those after them close a loop.
///
/// The order follows the arguments alone.
fn elimination_order(body_count: usize, joints: &[[Option<usize>; 2]]) -> (Vec<Link>, usize) {
    let mut links = Vec::with_capacity(joints.len());
    let mut around: Vec<Vec<usize>> = vec![Vec::new(); body_count];
    for (joint, bodies) in joints.iter().enumerate() {
        match *bodies {
            [Some(a), Some(b)] => {
                around[a].push(joint);
                around[b].push(joint);
            }
            // It only stiffens its one body, so it can be eliminated first.
            [Some(parent), None] | [None, Some(parent)] => links.push(Link {
                joint,
                parent,
                child: None,
                parent_side: usize::from(bodies[0].is_none()),
            }),
            [None, None] => {}
        }
    }

    // Hang the tree from the body with most joints, breadth first, and eliminate backwards.
    let grounded = links.len();
    let mut roots: Vec<_> = (0..body_count).collect();
    roots.sort_by_key(|body| core::cmp::Reverse(around[*body].len()));
    let mut spans = vec![false; joints.len()];
    let mut reached = vec![false; body_count];
    let mut queue = Vec::with_capacity(body_count);
    for root in roots {
        if reached[root] {
            continue;
        }
        reached[root] = true;
        let mut next = queue.len();
        queue.push(root);
        while let Some(parent) = queue.get(next).copied() {
            next += 1;
            for &joint in &around[parent] {
                let parent_side = usize::from(joints[joint][0] != Some(parent));
                let child = joints[joint][1 - parent_side];
                if let Some(body) = child.filter(|body| !reached[*body]) {
                    reached[body] = true;
                    spans[joint] = true;
                    queue.push(body);
                    links.push(Link {
                        joint,
                        parent,
                        child,
                        parent_side,
                    });
                }
            }
        }
    }
    links[grounded..].reverse();
    let spanning = links.len();
    for (joint, bodies) in joints.iter().enumerate() {
        if let [Some(parent), child @ Some(_)] = *bodies
            && !spans[joint]
        {
            links.push(Link {
                joint,
                parent,
                child,
                parent_side: 0,
            });
        }
    }
    (links, spanning)
}

/// A joint of a mechanism whose response to impulses is asked for.
#[derive(Clone, Copy, Debug)]
pub(super) struct ResponseJoint<'a> {
    pub entity: Entity,
    pub kind: JointKind,
    pub solver_bodies: [SolverBodyIndex; 2],
    /// The bodies by their place in the mechanism, without those that nothing can move.
    pub bodies: [Option<usize>; 2],
    pub gradients: &'a [[Vec3; 4]; 6],
    /// Softness of the free axis, or `None` if nothing resists it.
    pub axis: Option<f64>,
}

/// The velocities and joint impulses that follow from a unit impulse on one body.
#[derive(Clone, Debug, Default)]
pub(super) struct Response {
    /// Velocity of each body, with a column for each direction of the impulse.
    pub velocities: Vec<Block>,
    /// Impulse of each row of each joint.
    pub impulses: Vec<Block>,
    /// Velocities before the joints act.
    start: Vec<Block>,
    /// Impulse of the joints on each body.
    pushed: Vec<Block>,
    /// Which bodies move before the joints act, or through the joints eliminated so far.
    moved: Vec<bool>,
}

impl DrivenTree {
    /// The factored tree of a mechanism, to ask for its response. Its bodies are given by
    /// index and inverse mass.
    pub(super) fn for_response(
        bodies: impl Iterator<Item = (SolverBodyIndex, Block)>,
        joints: &[ResponseJoint],
    ) -> Self {
        let bodies: Vec<_> = bodies
            .map(|(index, mass)| TreeBody {
                mass,
                ..TreeBody::new(index)
            })
            .collect();
        let ends: Vec<_> = joints.iter().map(|joint| joint.bodies).collect();
        let (links, spanning) = elimination_order(bodies.len(), &ends);
        let joints = links
            .into_iter()
            .map(|link| {
                let rows = &joints[link.joint];
                let mut joint =
                    TreeJoint::new(rows.entity, link.joint, rows.kind, rows.solver_bodies, link);
                joint.set_gradients(*rows.gradients);
                if rows.kind != JointKind::Fixed {
                    joint.set_row(AxisRow {
                        softness: rows.axis.unwrap_or_default(),
                        active: rows.axis.is_some(),
                        ..Default::default()
                    });
                }
                joint
            })
            .collect();
        let mut tree = Self {
            bodies,
            joints,
            spanning,
            ..Default::default()
        };
        tree.factor(0);
        tree.factor_closing();
        tree
    }

    /// Solve the mechanism for a unit impulse on `body` in each direction.
    pub(super) fn respond(&self, body: usize, response: &mut Response) {
        response.start.clear();
        response.start.resize(self.bodies.len(), [[0.0; 6]; 6]);
        response.moved.clear();
        response.moved.resize(self.bodies.len(), false);
        response.start[body] = self.bodies[body].mass;
        response.moved[body] = true;
        response.impulses.resize(self.joints.len(), [[0.0; 6]; 6]);
        self.sweep_columns(response);
        let closing = &self.joints[self.spanning..];
        if closing.is_empty() {
            return;
        }
        let count = 6 * closing.len();
        let mut columns = vec![0.0; count];
        let mut impulses = vec![[[0.0; 6]; 6]; closing.len()];
        for column in 0..6 {
            for (joint, values) in closing.iter().zip(columns.chunks_exact_mut(6)) {
                for (row, value) in values.iter_mut().enumerate() {
                    *value = -joint
                        .sides()
                        .map(|(body, rows)| {
                            let velocity = &response.velocities[body];
                            dot(&rows[row], &velocity.map(|velocity| velocity[column]))
                        })
                        .sum::<f64>();
                }
            }
            substitute(&self.closing, count, &mut columns);
            for (impulse, values) in impulses.iter_mut().zip(columns.chunks_exact(6)) {
                for row in 0..6 {
                    impulse[row][column] = values[row];
                }
            }
        }
        // The closing joints act on the opened loops as known impulses.
        response.moved.fill(false);
        response.moved[body] = true;
        for (joint, impulse) in closing.iter().zip(&impulses) {
            for (body, rows) in joint.sides() {
                let mut change = [[0.0; 6]; 6];
                add_transposed_product(&mut change, rows, impulse);
                add_mass_product(&mut response.start[body], &self.bodies[body].mass, &change);
                response.moved[body] = true;
            }
        }
        self.sweep_columns(response);
        for (joint, impulse) in closing.iter().zip(impulses) {
            response.impulses[joint.slot] = impulse;
        }
    }

    /// [`Self::sweep`] for six columns at once. Joints that the impulse has not reached
    /// are skipped on the way to the root.
    fn sweep_columns(&self, response: &mut Response) {
        let Response {
            velocities,
            impulses,
            start,
            pushed,
            moved,
        } = response;
        velocities.clone_from(start);
        pushed.clear();
        pushed.resize(self.bodies.len(), [[0.0; 6]; 6]);
        let joints = &self.joints[..self.spanning];
        for joint in joints {
            let mut error = [[0.0; 6]; 6];
            let mut reached = false;
            for (body, rows) in joint.sides() {
                if moved[body] {
                    add_product(&mut error, rows, &velocities[body]);
                    reached = true;
                }
            }
            let impulse = &mut impulses[joint.slot];
            if !reached {
                *impulse = [[0.0; 6]; 6];
                continue;
            }
            *impulse = joint
                .factor
                .solve_columns(error.map(|row| row.map(|value| -value)));
            add_transposed_product(&mut velocities[joint.parent], &joint.coupling, impulse);
            moved[joint.parent] = true;
        }
        for joint in joints.iter().rev() {
            let impulse = &mut impulses[joint.slot];
            let mut change = [[0.0; 6]; 6];
            add_product(&mut change, &joint.coupling, &pushed[joint.parent]);
            let change = joint.factor.solve_columns(change);
            for row in 0..6 {
                for column in 0..6 {
                    impulse[row][column] -= change[row][column];
                }
            }
            for (body, rows) in joint.sides() {
                add_transposed_product(&mut pushed[body], rows, impulse);
            }
        }
        velocities.clone_from(start);
        for (body, (velocity, pushed)) in self.bodies.iter().zip(velocities.iter_mut().zip(pushed))
        {
            add_mass_product(velocity, &body.mass, pushed);
        }
    }
}

/// The mechanisms of this step that a position drive acts on.
#[derive(Resource, Default)]
pub(crate) struct DrivenTrees {
    trees: Vec<DrivenTree>,
    /// The joints of sprung mechanisms, sorted.
    relaxed: Vec<Entity>,
}

pub(super) fn install(app: &mut App) {
    app.init_resource::<DrivenTrees>();
    app.add_systems(
        SubstepSchedule,
        (
            solve_driven_trees
                .after(IntegrationSystems::Velocity)
                .before(SubstepSolverSystems::WarmStart),
            solve_sprung_trees
                .in_set(SubstepSolverSystems::WarmStart)
                .after(warm_start_articulated),
            report_sprung_trees
                .in_set(SubstepSolverSystems::SolveConstraints)
                .after(solve_articulated),
        ),
    );
}

/// A joint of a mechanism, as [`DrivenTrees::build`] sees it.
#[derive(Clone, Copy, Debug)]
pub(super) struct MechanismJoint {
    pub entity: Entity,
    /// Index of the joint among those of the step.
    pub slot: usize,
    pub kind: JointKind,
    pub bodies: [SolverBodyIndex; 2],
    /// Which bodies an impulse can move.
    pub movable: [bool; 2],
    /// The mechanism the joint belongs to.
    pub root: u32,
    pub position_drive: bool,
    /// The state in which the last step found the free axis.
    pub held: HeldAxis,
}

impl DrivenTrees {
    /// Order the joints of every mechanism that has a position drive for elimination.
    ///
    /// The order follows `joints` alone, so it repeats whenever the joints do.
    pub(super) fn build(&mut self, joints: &[MechanismJoint], body_count: usize) {
        self.trees.clear();
        self.relaxed.clear();
        if !joints.iter().any(|joint| joint.position_drive) {
            return;
        }
        let mut tree_of_root = vec![NONE; body_count];
        for joint in joints.iter().filter(|joint| joint.position_drive) {
            let tree = &mut tree_of_root[joint.root as usize];
            if *tree == NONE {
                *tree = self.trees.len();
                self.trees.push(DrivenTree::default());
            }
            self.trees[*tree].sprung |= joint.kind == JointKind::Prismatic;
        }

        // Number the bodies of each tree and collect its joints.
        let mut slots = vec![NONE; body_count];
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); self.trees.len()];
        let mut ends: Vec<Vec<[Option<usize>; 2]>> = vec![Vec::new(); self.trees.len()];
        for (index, joint) in joints.iter().enumerate() {
            let tree = tree_of_root[joint.root as usize];
            if tree == NONE {
                continue;
            }
            let bodies = &mut self.trees[tree].bodies;
            members[tree].push(index);
            ends[tree].push(core::array::from_fn(|side| {
                let body = joint.bodies[side];
                joint.movable[side].then(|| {
                    let slot = &mut slots[body.0 as usize];
                    if *slot == NONE {
                        *slot = bodies.len();
                        bodies.push(TreeBody::new(body));
                    }
                    *slot
                })
            }));
        }
        for ((tree, members), ends) in self.trees.iter_mut().zip(members).zip(ends) {
            let (links, spanning) = elimination_order(tree.bodies.len(), &ends);
            tree.spanning = spanning;
            tree.joints.extend(links.into_iter().map(|link| {
                let joint = &joints[members[link.joint]];
                TreeJoint {
                    held: joint.held,
                    ..TreeJoint::new(joint.entity, joint.slot, joint.kind, joint.bodies, link)
                }
            }));
        }
        let sprung = self.trees.iter().filter(|tree| tree.sprung);
        self.relaxed = sprung
            .flat_map(|tree| tree.joints.iter().map(|joint| joint.entity))
            .collect();
        self.relaxed.sort_unstable();
    }

    /// The slots of the joints of every driven mechanism, and whether a slider position
    /// drive acts on it.
    pub(super) fn joints(&self) -> impl Iterator<Item = (usize, bool)> {
        self.trees
            .iter()
            .flat_map(|tree| tree.joints.iter().map(|joint| (joint.slot, tree.sprung)))
    }

    /// Hand over the sprung mechanisms, which are solved together with their contacts.
    pub(super) fn take_sprung(&mut self) -> Vec<DrivenTree> {
        self.trees.extract_if(.., |tree| tree.sprung).collect()
    }

    /// Whether the mechanism of any of these joints is solved as a whole while velocities
    /// are relaxed.
    pub(super) fn relaxes(&self, joint: Entity) -> bool {
        self.relaxed.binary_search(&joint).is_ok()
    }
}

impl TreeBody {
    /// Take from the response what a joint resists.
    fn resist(&mut self, resisted: &Block) {
        for row in 0..6 {
            for column in 0..6 {
                self.response[row][column] -= resisted[row][column];
            }
        }
    }

    /// Mobility of the body along a row, without any joint.
    fn free_mobility(&self, row: &Spatial) -> f64 {
        dot(&apply_mass(&self.mass, row), row)
    }

    /// Velocity change that every impulse on the body adds up to.
    fn velocity_change(&self) -> Spatial {
        let impulse = core::array::from_fn(|i| self.impulse[i] + self.known[i]);
        apply_mass(&self.mass, &impulse)
    }

    /// Velocity at the solution.
    fn solved(&self) -> Spatial {
        let change = apply_mass(&self.mass, &self.impulse);
        core::array::from_fn(|i| self.start[i] + change[i])
    }

    fn push(&mut self, gradient: &Spatial, impulse: f64) {
        for i in 0..6 {
            self.known[i] += gradient[i] * impulse;
        }
    }

    fn new(index: SolverBodyIndex) -> Self {
        Self {
            index,
            mass: [[0.0; 6]; 6],
            response: [[0.0; 6]; 6],
            start: [0.0; 6],
            velocity: [0.0; 6],
            impulse: [0.0; 6],
            known: [0.0; 6],
        }
    }
}

impl TreeJoint {
    fn new(
        entity: Entity,
        slot: usize,
        kind: JointKind,
        solver_bodies: [SolverBodyIndex; 2],
        link: Link,
    ) -> Self {
        Self {
            entity,
            slot,
            kind,
            parent: link.parent,
            child: link.child,
            parent_side: link.parent_side,
            solver_bodies,
            gradients: [[Vec3::ZERO; 4]; 6],
            parent_rows: [[0.0; 6]; 6],
            child_rows: [[0.0; 6]; 6],
            coupling: [[0.0; 6]; 6],
            factor: Factor::default(),
            resisted: [[0.0; 6]; 6],
            axis: Axis::default(),
            row: AxisRow::default(),
            impulse: [0.0; 6],
            held: HeldAxis::default(),
            velocity: 0.0,
            report: [0.0; 6],
            stop_report: 0.0,
        }
    }
}

type Sliders<'w, 's> = Query<
    'w,
    's,
    (
        &'static PrismaticJoint,
        &'static mut PrismaticJointSolverData,
    ),
>;
type Hinges<'w, 's> = Query<'w, 's, (&'static RevoluteJoint, &'static mut RevoluteJointSolverData)>;

impl DrivenTree {
    /// Take over the masses, rows and drives of the substep.
    ///
    /// Poses have not changed since the joints last prepared their velocity rows, so
    /// those gradients are current.
    fn prepare(
        &mut self,
        solver_bodies: &DisjointBodies,
        fixed: &Query<&mut FixedJointSolverData>,
        sliders: &Sliders,
        hinges: &Hinges,
        stage: Stage,
        dt: f32,
    ) {
        for body in &mut self.bodies {
            body.mass = solver_bodies
                .get_inertia(body.index)
                .map_or([[0.0; 6]; 6], inverse_mass);
        }
        for joint in &mut self.joints {
            let state = joint
                .solver_bodies
                .map(|body| solver_bodies.get(body).unwrap_or(&SolverBody::DUMMY));
            match joint.kind {
                JointKind::Fixed => {
                    if let Ok(data) = fixed.get(joint.entity) {
                        joint.prepare(&data.velocity_cache.gradients, Axis::default());
                    }
                }
                JointKind::Prismatic => {
                    if let Ok((slider, data)) = sliders.get(joint.entity) {
                        let inertias = joint.solver_bodies.map(|body| {
                            solver_bodies
                                .get_inertia(body)
                                .unwrap_or(&SolverBodyInertia::DUMMY)
                        });
                        let axis = Axis {
                            drive: slider.axis_drive(state, inertias, data, dt),
                            stops: slider.stops(state, data),
                            ..Default::default()
                        };
                        let mut gradients = data.velocity_cache.gradients;
                        gradients[2] = data.slide(state).0;
                        joint.prepare(&gradients, joint.at_stage(stage, axis));
                    }
                }
                JointKind::Revolute => {
                    if let Ok((hinge, data)) = hinges.get(joint.entity) {
                        let axis = Axis {
                            drive: hinge.axis_drive(state, data, dt),
                            rotor: data.velocity_cache.rotor(),
                            stops: hinge.stops(state, data),
                            ..Default::default()
                        };
                        let axis = joint.at_stage(stage, axis);
                        joint.prepare(&data.velocity_cache.gradients, axis);
                    }
                }
            }
            if stage == Stage::Relax && joint.kind != JointKind::Fixed {
                joint.velocity = joint.current_velocity(solver_bodies);
                let mut axis = joint.axis;
                axis.hold(joint.velocity);
                joint.set_axis(axis);
            }
        }
    }

    /// Report the impulses of the substep to the joints and open their drives.
    fn report(
        &self,
        fixed: &mut Query<&mut FixedJointSolverData>,
        sliders: &mut Sliders,
        hinges: &mut Hinges,
        dt: f32,
    ) {
        for joint in &self.joints {
            let drive = joint.axis.drive.map(|drive| (drive, joint.axis.driven));
            match joint.kind {
                JointKind::Fixed => {
                    if let Ok(mut data) = fixed.get_mut(joint.entity) {
                        data.record_velocity_impulse(joint.report, dt);
                    }
                }
                JointKind::Prismatic => {
                    if let Ok((_, mut data)) = sliders.get_mut(joint.entity) {
                        data.record_velocity_impulse(&joint.gradients, joint.report, dt);
                        data.record_stop_impulse(&joint.gradients[2], joint.stop_report, dt);
                        data.drive.open(drive);
                        data.drive.held = joint.axis.held();
                    }
                }
                JointKind::Revolute => {
                    if let Ok((_, mut data)) = hinges.get_mut(joint.entity) {
                        data.record_velocity_impulse(&joint.gradients, joint.report, dt);
                        data.record_stop_impulse(&joint.gradients[5], joint.stop_report, dt);
                        data.drive.open(drive);
                        data.drive.held = joint.axis.held();
                        if joint.axis.rotor.is_some() {
                            data.velocity_cache.turn_rotor(joint.velocity);
                        }
                    }
                }
            }
        }
    }
}

/// How a mechanism takes over its joints.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Stage {
    /// At the start of a substep, with drives and rotors that have not acted yet.
    Drive,
    /// At the poses that the substep reached. Drives resist changes from the velocities
    /// they gave, and what they and the stops gave still counts.
    Relax,
}

/// Solve the driven mechanisms without a slider position drive for the velocities at the
/// end of the substep.
fn solve_driven_trees(
    mut driven: ResMut<DrivenTrees>,
    mut solver_bodies: ResMut<SolverBodies>,
    mut fixed: Query<&mut FixedJointSolverData>,
    mut sliders: Sliders,
    mut hinges: Hinges,
    time: Res<Time>,
) {
    let dt = time.delta_secs();
    let access = solver_bodies.access();
    // SAFETY: The bodies are borrowed exclusively and only used through this value.
    let mut bodies = unsafe { DisjointBodies::new(&access) };
    for tree in &mut driven.trees {
        tree.prepare(&bodies, &fixed, &sliders, &hinges, Stage::Drive, dt);
        tree.settle(&mut bodies, dt);
        tree.report(&mut fixed, &mut sliders, &mut hinges, dt);
    }
}

/// Solve the mechanisms with a slider position drive for the contact impulses that the
/// warm start put on their bodies.
fn solve_sprung_trees(
    mut articulated: ResMut<ArticulatedContacts>,
    mut solver_bodies: ResMut<SolverBodies>,
    fixed: Query<&mut FixedJointSolverData>,
    sliders: Sliders,
    hinges: Hinges,
    time: Res<Time>,
) {
    let dt = time.delta_secs();
    articulated.solve_trees(&mut solver_bodies, |tree, bodies| {
        tree.prepare(bodies, &fixed, &sliders, &hinges, Stage::Drive, dt);
        tree.settle(bodies, dt);
    });
}

/// Solve the sprung mechanisms at the poses that the substep reached. This takes the place
/// of passes over their joints while velocities are relaxed. A mechanism that no other pass
/// moves is relaxed here together with its contacts.
#[allow(clippy::too_many_arguments)]
pub(super) fn relax_sprung_trees(
    mut articulated: ResMut<ArticulatedContacts>,
    mut solver_bodies: ResMut<SolverBodies>,
    mut graph: ResMut<ConstraintGraph>,
    config: Res<SolverConfig>,
    passes: Res<JointVelocitySolverConfig>,
    length_unit: Res<PhysicsLengthUnit>,
    fixed: Query<&mut FixedJointSolverData>,
    sliders: Sliders,
    hinges: Hinges,
    time: Res<Time>,
) {
    let dt = time.delta_secs();
    articulated.relax_trees(
        &mut solver_bodies,
        articulated_constraints(&mut graph),
        passes.iterations.get().into(),
        dt,
        config.max_overlap_solve_speed * length_unit.0,
        |tree, bodies| {
            tree.prepare(bodies, &fixed, &sliders, &hinges, Stage::Relax, dt);
            tree.settle(bodies, dt);
        },
    );
}

pub(super) fn report_sprung_trees(
    articulated: Res<ArticulatedContacts>,
    mut fixed: Query<&mut FixedJointSolverData>,
    mut sliders: Sliders,
    mut hinges: Hinges,
    time: Res<Time>,
) {
    for tree in articulated.sprung_trees() {
        tree.report(&mut fixed, &mut sliders, &mut hinges, time.delta_secs());
    }
}
