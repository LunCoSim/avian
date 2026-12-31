use super::super::super::articulated::HeldAxis;
use crate::dynamics::solver::solver_body::{SolverBody, SolverBodyInertia};
use crate::prelude::{AngularMotor, LinearMotor, MotorModel};
use bevy::prelude::*;

/// One scalar world-space Jacobian row. Impulse bounds apply to the accumulated
/// multiplier in this substep, including all nonlinear refinements.
pub(crate) struct ConstraintRow {
    pub linear1: Vec3,
    pub linear2: Vec3,
    pub angular1: Vec3,
    pub angular2: Vec3,
    pub error: f32,
    pub compliance: f32,
    pub bounds: [f64; 2],
}

impl Default for ConstraintRow {
    fn default() -> Self {
        Self {
            linear1: Vec3::ZERO,
            linear2: Vec3::ZERO,
            angular1: Vec3::ZERO,
            angular2: Vec3::ZERO,
            error: 0.0,
            compliance: 0.0,
            bounds: [f64::NEG_INFINITY, f64::INFINITY],
        }
    }
}

/// Solve coupled rows with an active set for unilateral constraints.
/// Locked body degrees of freedom contribute zero mobility.
pub(crate) fn solve_constraint_rows(
    bodies: [&mut SolverBody; 2],
    inertias: [&SolverBodyInertia; 2],
    rows: &[ConstraintRow; 6],
    accumulated: &mut [f64; 6],
    dt: f32,
) -> [f32; 6] {
    let [body1, body2] = bodies;
    let [inertia1, inertia2] = inertias;
    let m1 = inertia1.effective_inv_mass();
    let m2 = inertia2.effective_inv_mass();
    let i1 = inertia1.effective_inv_angular_inertia();
    let i2 = inertia2.effective_inv_angular_inertia();
    let matrix_i1 = Mat3::from(i1).as_dmat3();
    let matrix_i2 = Mat3::from(i2).as_dmat3();
    let mut mass = [[0.0_f64; 6]; 6];
    let mut rhs = [0.0_f64; 6];
    let (m1_wide, m2_wide) = (m1.as_dvec3(), m2.as_dvec3());
    let gradients = rows.each_ref().map(|row| {
        [row.linear1, row.linear2, row.angular1, row.angular2].map(|part| part.as_dvec3())
    });
    let responses = gradients.map(|[linear1, linear2, angular1, angular2]| {
        [
            m1_wide * linear1,
            m2_wide * linear2,
            matrix_i1 * angular1,
            matrix_i2 * angular2,
        ]
    });
    for (index, row) in rows.iter().enumerate() {
        let [linear1, linear2, angular1, angular2] = gradients[index];
        for (column, response) in responses.iter().enumerate() {
            mass[index][column] = linear1.dot(response[0])
                + linear2.dot(response[1])
                + angular1.dot(response[2])
                + angular2.dot(response[3]);
        }
        let alpha = f64::from(row.compliance) / f64::from(dt).powi(2);
        mass[index][index] += alpha;
        rhs[index] = -f64::from(row.error) - alpha * accumulated[index];
    }
    let mut clamped = [None; 6];
    let update = loop {
        let mut matrix = mass;
        let mut error = rhs;
        for (index, value) in clamped.iter().enumerate() {
            if let Some(value) = value {
                for row in 0..6 {
                    error[row] -= mass[row][index] * value;
                    matrix[row][index] = 0.0;
                    matrix[index][row] = 0.0;
                }
            }
        }
        let mut update = solve_mobile_rows(matrix, error);
        for (index, value) in clamped.iter().enumerate() {
            if let Some(value) = value {
                update[index] = *value;
            }
        }
        let mut changed = false;
        for index in 0..6 {
            let total = accumulated[index] + update[index];
            let bounded = total.clamp(rows[index].bounds[0], rows[index].bounds[1]);
            if clamped[index].is_none() && bounded != total {
                clamped[index] = Some(bounded - accumulated[index]);
                changed = true;
            }
        }
        if !changed {
            break update;
        }
    };
    let mut p1 = Vec3::ZERO;
    let mut p2 = Vec3::ZERO;
    let mut a1 = Vec3::ZERO;
    let mut a2 = Vec3::ZERO;
    let mut impulses = [0.0; 6];
    for index in 0..6 {
        // Native solver coordinates and corrections are explicitly f32.
        let impulse = update[index] as f32;
        impulses[index] = impulse;
        accumulated[index] += f64::from(impulse);
        p1 += rows[index].linear1 * impulse;
        p2 += rows[index].linear2 * impulse;
        a1 += rows[index].angular1 * impulse;
        a2 += rows[index].angular2 * impulse;
    }
    body1.delta_position += m1 * p1;
    body2.delta_position += m2 * p2;
    body1.delta_rotation = (Quat::from_scaled_axis(i1 * a1) * body1.delta_rotation).normalize();
    body2.delta_rotation = (Quat::from_scaled_axis(i2 * a2) * body2.delta_rotation).normalize();
    impulses
}

/// Prepare hard velocity gradients and their mass-weighted responses once after
/// positional projection. Poses and inertias stay fixed during velocity relaxation.
pub(crate) fn prepare_velocity_rows(
    inertias: [&SolverBodyInertia; 2],
    rows: &[ConstraintRow; 6],
    cache: &mut VelocityRowCache,
) {
    let [ia, ib] = inertias;
    let ma = ia.effective_inv_mass();
    let mb = ib.effective_inv_mass();
    let aa = ia.effective_inv_angular_inertia();
    let ab = ib.effective_inv_angular_inertia();
    cache.motor = None;
    cache.armature = None;
    cache.axis_softness = 0.0;
    cache.stop = None;
    cache.gradients = core::array::from_fn(|i| {
        [
            rows[i].linear1,
            rows[i].linear2,
            rows[i].angular1,
            rows[i].angular2,
        ]
    });
    cache.responses = core::array::from_fn(|i| {
        [
            ma * rows[i].linear1,
            mb * rows[i].linear2,
            aa * rows[i].angular1,
            ab * rows[i].angular2,
        ]
    });
    cache.factor = None;
    cache.mass = None;
}

/// Mobility of a joint's two bodies along one row, before any joint is taken into account.
pub(crate) fn two_body_mobility(
    [linear1, linear2, angular1, angular2]: [Vec3; 4],
    [a, b]: [&SolverBodyInertia; 2],
) -> f64 {
    f64::from(
        linear1.dot(a.effective_inv_mass() * linear1)
            + linear2.dot(b.effective_inv_mass() * linear2)
            + angular1.dot(a.effective_inv_angular_inertia() * angular1)
            + angular2.dot(b.effective_inv_angular_inertia() * angular2),
    )
}

/// The motor of a hinge or a slider, in the units of its axis.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AxisMotor {
    enabled: bool,
    model: MotorModel,
    target_velocity: f32,
    /// Largest torque of a hinge motor or force of a slider motor.
    max_effort: f32,
}

impl From<&AngularMotor> for AxisMotor {
    fn from(motor: &AngularMotor) -> Self {
        Self {
            enabled: motor.enabled,
            model: motor.motor_model,
            target_velocity: motor.target_velocity,
            max_effort: motor.max_torque,
        }
    }
}

impl From<&LinearMotor> for AxisMotor {
    fn from(motor: &LinearMotor) -> Self {
        Self {
            enabled: motor.enabled,
            model: motor.motor_model,
            target_velocity: motor.target_velocity,
            max_effort: motor.max_force,
        }
    }
}

/// The law of a joint's drive over one substep, as a compliant row on its free axis:
/// `impulse = (target - axis velocity) / softness`, bounded by `cap`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct AxisDrive {
    pub(crate) target: f64,
    pub(crate) softness: f64,
    pub(crate) cap: f64,
}

impl AxisDrive {
    /// The impulse of the drive at an axis velocity.
    pub(crate) fn impulse(&self, velocity: f64) -> f64 {
        let impulse = (self.target - velocity) / self.softness;
        bound_motor_impulse(impulse, self.cap, 0.0)
    }

    /// The implicit spring-damper of `motor` over a substep that starts at
    /// `position_error`. `mobility` is that of the joint's two bodies along the axis, by
    /// which normalized gains are scaled. Bodies that cannot move give them no scale.
    pub(crate) fn new(
        motor: impl Into<AxisMotor>,
        position_error: f32,
        mobility: f64,
        dt: f32,
    ) -> Option<Self> {
        let motor = motor.into();
        let (mut stiffness, mut damping, normalized) = super::super::motor_gains(motor.model);
        if normalized {
            if mobility <= 0.0 {
                return None;
            }
            stiffness /= mobility;
            damping /= mobility;
        }
        let h = f64::from(dt);
        let target_velocity = f64::from(motor.target_velocity);
        let resistance = damping + stiffness * h;
        let pull = stiffness * (f64::from(position_error) - h * target_velocity);
        (motor.enabled && resistance > 0.0 && h > 0.0).then(|| Self {
            target: target_velocity + pull / resistance,
            softness: 1.0 / (h * resistance),
            cap: f64::from(motor.max_effort) * h,
        })
    }
}

/// The hard limits of a joint's free axis at one pose.
#[derive(Clone, Copy, Debug)]
pub(crate) struct JointStops {
    /// The axis row as `[linear1, linear2, angular1, angular2]`.
    pub(crate) gradient: [Vec3; 4],
    /// How far the joint may still move down and up the axis. Negative beyond a limit.
    pub(crate) lower: f32,
    pub(crate) upper: f32,
}

/// What a joint keeps of the drive on its free axis.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct DriveState {
    /// Impulse of the drive in this substep, before velocities are relaxed.
    pub(crate) impulse: f64,
    /// Where contact passes accumulate the impulse of the drive.
    pub(crate) slot: Option<usize>,
    /// Whether the joint is solved as part of a mechanism with a position drive.
    pub(crate) in_driven_tree: bool,
    /// The drive's law this substep, once the mechanism has been solved with it.
    pub(crate) opened: Option<AxisDrive>,
    /// The state in which the mechanism's last solve found the axis.
    pub(crate) held: HeldAxis,
}

impl DriveState {
    /// Forget the previous step's drive, and note whether a mechanism solves this one.
    pub(crate) fn assign(&mut self, in_driven_tree: bool) {
        self.in_driven_tree = in_driven_tree;
        self.opened = None;
    }

    /// Take over the drive impulse that the mechanism was solved for this substep.
    pub(crate) fn open(&mut self, solved: Option<(AxisDrive, f64)>) {
        self.opened = solved.map(|(drive, _)| drive);
        self.impulse = solved.map_or(0.0, |(_, impulse)| impulse);
    }
}

/// Whether the motor drives the joint towards a position.
pub(crate) fn is_position_drive(motor: impl Into<AxisMotor>) -> bool {
    let motor = motor.into();
    let (stiffness, damping, _) = super::super::motor_gains(motor.model);
    motor.enabled && motor.max_effort > 0.0 && stiffness > 0.0 && damping >= 0.0
}

/// Whether the motor only drives the hinge towards a speed.
pub(crate) fn is_velocity_drive(motor: &AngularMotor) -> bool {
    let (stiffness, damping, _) = super::super::motor_gains(motor.motor_model);
    motor.enabled && stiffness == 0.0 && damping > 0.0
}

/// Whether an armature acts on the hinge axis.
pub(crate) fn has_armature(armature: f32) -> bool {
    armature_softness(armature).is_some()
}

/// Inverse armature inertia, for a finite positive armature.
fn armature_softness(armature: f32) -> Option<f64> {
    (armature.is_finite() && armature > 0.0).then(|| 1.0 / f64::from(armature))
}

/// Make `row` the joint's free axis. A drive and an armature act on it in
/// parallel: each is a soft element of the row, and the row's softness is their
/// series combination. The drive's limit bounds its own accumulated substep
/// impulse, including every contact/joint pass.
///
/// `axis_velocity` is the row's current velocity. It starts the rotor the first
/// time the armature takes part; afterwards the rotor keeps its own velocity.
///
/// `opened` is a drive whose law this substep has already been solved for its
/// `initial_impulse`. It resists changes from the current velocity. A drive at its
/// limit keeps its law, because its effort does not change until the law asks for less.
pub(crate) fn prepare_velocity_axis(
    cache: &mut VelocityRowCache,
    row: usize,
    drive: Option<AxisDrive>,
    opened: bool,
    armature: f32,
    axis_velocity: f64,
    initial_impulse: f64,
) {
    cache.axis = row;
    if cache.mobility(row) <= 0.0 {
        cache.rotor_velocity = None;
        return;
    }
    let rotor = armature_softness(armature);
    let Some(softness) = series_softness(drive.map(|drive| drive.softness), rotor) else {
        cache.rotor_velocity = None;
        return;
    };
    cache.axis_softness = softness;
    cache.armature = rotor.map(|softness| VelocityArmature {
        softness,
        factor: None,
    });
    cache.rotor_velocity = rotor.map(|_| cache.rotor_velocity.unwrap_or(axis_velocity));
    cache.motor = drive.map(|drive| {
        let holds = opened && !is_saturated(initial_impulse, drive.cap);
        VelocityMotor {
            target: if holds {
                axis_velocity + drive.softness * initial_impulse
            } else {
                drive.target
            },
            cap: drive.cap,
            accumulated: initial_impulse,
            softness: drive.softness,
            hard_factor: None,
            holds,
        }
    });
}

pub(crate) fn is_saturated(impulse: f64, cap: f64) -> bool {
    impulse.abs() >= cap * (1.0 - 1e-6)
}

/// Softness of soft elements acting in parallel on one row.
pub(crate) fn series_softness(drive: Option<f64>, rotor: Option<f64>) -> Option<f64> {
    match (drive, rotor) {
        (None, None) => None,
        (Some(softness), None) | (None, Some(softness)) => Some(softness),
        (Some(drive), Some(rotor)) => Some(1.0 / (1.0 / drive + 1.0 / rotor)),
    }
}

/// Project hard velocity gradients using their prepared constrained effective mass.
/// The impulse changes velocities only; it cannot repair or overwrite a pose.
///
/// A drive and a stop share the free-axis row. The drive acts first. The stop holds the
/// axis if it would still pass, and carries what the drive does not.
pub(crate) fn solve_velocity_rows(
    bodies: [&mut SolverBody; 2],
    cache: &mut VelocityRowCache,
) -> [f32; 6] {
    let [a, b] = bodies;
    let mass = *cache
        .mass
        .get_or_insert_with(|| mass_of_rows(&cache.gradients, &cache.responses));
    let row_velocity = |row: usize, a: &SolverBody, b: &SolverBody| {
        let row = cache.gradients[row];
        f64::from(
            row[0].dot(a.linear_velocity)
                + row[1].dot(b.linear_velocity)
                + row[2].dot(a.angular_velocity)
                + row[3].dot(b.angular_velocity),
        )
    };
    let mut rhs: [f64; 6] = core::array::from_fn(|i| -row_velocity(i, a, b));
    let axis_row = cache.axis;
    let axis_velocity = -rhs[axis_row];
    let driven = cache.motor.is_some();
    if let Some(stop) = cache.stop.as_ref().filter(|_| !driven) {
        rhs[stop.row] += stop.bias;
    }
    let rotor = cache
        .armature
        .map(|armature| armature.softness)
        .zip(cache.rotor_velocity);
    // Each soft element contributes its target velocity weighted by its stiffness.
    let mut axis = rhs;
    if cache.axis_softness > 0.0 {
        let drive = cache.motor.map_or(0.0, |motor| {
            motor.target / motor.softness - motor.accumulated
        });
        let rotor_momentum = rotor.map_or(0.0, |(softness, velocity)| velocity / softness);
        axis[axis_row] += cache.axis_softness * (drive + rotor_momentum);
    }
    let mut result = cache
        .factor
        .get_or_insert_with(|| MobileMassFactor::softened(mass, axis_row, cache.axis_softness))
        .solve(axis);
    let mut stop_impulse = 0.0;
    if let Some(stop) = cache.stop.as_mut().filter(|_| !driven) {
        if result[stop.row] * stop.sign < 0.0 {
            // The stop would pull the bodies together: it is not engaged in this pass.
            result = stop
                .other_factor
                .get_or_insert_with(|| MobileMassFactor::without(mass, stop.row))
                .solve(axis);
            result[stop.row] = 0.0;
        }
        stop_impulse = result[stop.row];
    }
    if let Some(motor) = &mut cache.motor {
        // With an armature the row impulse is shared: the drive takes what its
        // own soft law gives at the row's resulting velocity.
        let drive_impulse = if rotor.is_some() {
            let velocity =
                axis_velocity + (0..6).map(|j| mass[axis_row][j] * result[j]).sum::<f64>();
            (motor.target - velocity) / motor.softness - motor.accumulated
        } else {
            result[axis_row]
        };
        let mut bounded = bound_motor_impulse(drive_impulse, motor.cap, motor.accumulated);
        if bounded != drive_impulse {
            let mut limited = rhs;
            for i in 0..6 {
                limited[i] -= mass[i][axis_row] * bounded;
            }
            if let Some((armature, (_, velocity))) = cache.armature.as_mut().zip(rotor) {
                limited[axis_row] += velocity;
                result = armature
                    .factor
                    .get_or_insert_with(|| {
                        MobileMassFactor::softened(mass, axis_row, armature.softness)
                    })
                    .solve(limited);
                result[axis_row] += bounded;
            } else {
                result = motor
                    .hard_factor
                    .get_or_insert_with(|| MobileMassFactor::without(mass, axis_row))
                    .solve(limited);
                result[axis_row] = bounded;
            }
        }
        if let Some(stop) = &mut cache.stop {
            let velocity =
                axis_velocity + (0..6).map(|j| mass[axis_row][j] * result[j]).sum::<f64>();
            if (velocity - stop.bias) * stop.sign < 0.0 {
                let mut held = rhs;
                held[axis_row] += stop.bias;
                result = stop
                    .other_factor
                    .get_or_insert_with(|| MobileMassFactor::new(mass))
                    .solve(held);
                let demand = (motor.target - stop.bias) / motor.softness - motor.accumulated;
                bounded = bound_motor_impulse(demand, motor.cap, motor.accumulated);
                stop_impulse = result[axis_row] - bounded;
            }
        }
        motor.accumulated += f64::from(bounded as f32);
    }
    cache.stop_impulse = stop_impulse as f32;
    let result = result.map(|x| x as f32);
    for (response, lambda) in cache.responses.iter().zip(result) {
        a.linear_velocity += response[0] * lambda;
        b.linear_velocity += response[1] * lambda;
        a.angular_velocity += response[2] * lambda;
        b.angular_velocity += response[3] * lambda;
    }
    if rotor.is_some() {
        // The rotor is geared rigidly to the joint: it turns with the axis.
        cache.rotor_velocity = Some(row_velocity(axis_row, a, b));
    }
    result
}

/// Bound a drive's pass impulse by what remains of its torque budget.
///
/// A diverged solve leaves the budget non-finite. The bound is then non-finite
/// too, so the divergence reaches body state, where the application detects and
/// contains it, instead of aborting the step.
fn bound_motor_impulse(impulse: f64, cap: f64, accumulated: f64) -> f64 {
    let lower = -cap - accumulated;
    let upper = cap - accumulated;
    if lower <= upper {
        impulse.clamp(lower, upper)
    } else {
        f64::NAN
    }
}

// A rank-revealing symmetric elimination is required for valid locked axes.
// glam_matrix_extras' 6x6 LDLT divides by zero for these semidefinite systems.
// Null rows carry no mobility and therefore apply no physical correction.
#[cfg(feature = "3d")]
pub(crate) fn solve_mobile_rows(matrix: [[f64; 6]; 6], rhs: [f64; 6]) -> [f64; 6] {
    MobileMassFactor::new(matrix).solve(rhs)
}

/// Pivoted LDLᵀ of the mobile constraint subspace; null rows exert no impulse.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct MobileMassFactor {
    matrix: [[f64; 6]; 6],
    order: [usize; 6],
    rank: usize,
}
impl MobileMassFactor {
    /// The factor with `softness` added to `row`.
    fn softened(mut mass: [[f64; 6]; 6], row: usize, softness: f64) -> Self {
        if softness > 0.0 {
            mass[row][row] += softness;
        }
        Self::new(mass)
    }

    /// The factor with `row` left out.
    fn without(mut mass: [[f64; 6]; 6], row: usize) -> Self {
        for i in 0..6 {
            mass[i][row] = 0.0;
            mass[row][i] = 0.0;
        }
        Self::new(mass)
    }

    fn new(mut matrix: [[f64; 6]; 6]) -> Self {
        let mut order = [0, 1, 2, 3, 4, 5];
        let mut rank = 0;
        let scale = (0..6).map(|i| matrix[i][i]).fold(0.0_f64, f64::max);
        let tolerance = 64.0 * f64::EPSILON * scale;
        for pivot in 0..6 {
            let selected = (pivot..6)
                .max_by(|&a, &b| matrix[a][a].total_cmp(&matrix[b][b]))
                .unwrap();
            if matrix[selected][selected] <= tolerance {
                break;
            }
            matrix.swap(pivot, selected);
            for row in &mut matrix {
                row.swap(pivot, selected);
            }
            order.swap(pivot, selected);
            let diagonal = matrix[pivot][pivot];
            let mut factors = [0.0; 6];
            for row in pivot + 1..6 {
                factors[row] = matrix[row][pivot] / diagonal;
            }
            for row in pivot + 1..6 {
                for col in row..6 {
                    matrix[col][row] -= factors[row] * matrix[col][pivot];
                    matrix[row][col] = matrix[col][row];
                }
            }
            for row in pivot + 1..6 {
                matrix[row][pivot] = factors[row];
            }
            rank += 1;
        }
        Self {
            matrix,
            order,
            rank,
        }
    }
    /// Solve for the mobile rows. The rank is fixed at compile time in each
    /// branch so the triangular solves can unroll. Every branch performs the same
    /// operations in the same order as a loop over the runtime rank.
    fn solve(&self, rhs: [f64; 6]) -> [f64; 6] {
        match self.rank {
            0 => [0.0; 6],
            1 => self.solve_rank::<1>(rhs),
            2 => self.solve_rank::<2>(rhs),
            3 => self.solve_rank::<3>(rhs),
            4 => self.solve_rank::<4>(rhs),
            5 => self.solve_rank::<5>(rhs),
            _ => self.solve_rank::<6>(rhs),
        }
    }

    #[inline(always)]
    fn solve_rank<const RANK: usize>(&self, rhs: [f64; 6]) -> [f64; 6] {
        let mut value = [0.0; 6];
        for row in 0..RANK {
            value[row] = rhs[self.order[row]]
                - (0..row)
                    .map(|col| self.matrix[row][col] * value[col])
                    .sum::<f64>();
        }
        for (row, value) in value.iter_mut().enumerate().take(RANK) {
            *value /= self.matrix[row][row];
        }
        for row in (0..RANK).rev() {
            value[row] -= (row + 1..RANK)
                .map(|col| self.matrix[col][row] * value[col])
                .sum::<f64>();
        }
        let mut result = [0.0; 6];
        for row in 0..RANK {
            result[self.order[row]] = value[row];
        }
        result
    }
}

/// The mobility that one row's response gives another.
fn coupling(row: &[Vec3; 4], response: &[Vec3; 4]) -> f64 {
    f64::from(
        row[0].dot(response[0])
            + row[1].dot(response[1])
            + row[2].dot(response[2])
            + row[3].dot(response[3]),
    )
}

fn mass_of_rows(gradients: &[[Vec3; 4]; 6], responses: &[[Vec3; 4]; 6]) -> [[f64; 6]; 6] {
    core::array::from_fn(|i| core::array::from_fn(|j| coupling(&gradients[i], &responses[j])))
}

/// Substep-local gradients, responses and factorization for velocity relaxation.
///
/// The mass and its factors are made by the first pass that needs them. A joint that is
/// solved as part of a mechanism needs none.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct VelocityRowCache {
    pub(crate) gradients: [[Vec3; 4]; 6],
    responses: [[Vec3; 4]; 6],
    factor: Option<MobileMassFactor>,
    mass: Option<[[f64; 6]; 6]>,
    /// The row of the joint's free axis, if a drive or an armature acts on it.
    axis: usize,
    motor: Option<VelocityMotor>,
    armature: Option<VelocityArmature>,
    /// Softness of the free-axis row: its drive and armature in parallel.
    axis_softness: f64,
    /// Angular velocity of the armature's rotor about the free axis. It
    /// persists across substeps and steps while the armature takes part.
    rotor_velocity: Option<f64>,
    stop: Option<VelocityStop>,
    /// The part of the last solve's impulse that the stop carried.
    stop_impulse: f32,
    /// Time over which the next preparation looks ahead for a stop the joint
    /// reaches. Zero means the preparation's own time step.
    pub(crate) stop_horizon: f32,
}

impl VelocityRowCache {
    /// The prepared stop's row and the sign its impulse must have.
    pub(crate) fn stop(&self) -> Option<(usize, f64)> {
        self.stop.map(|stop| (stop.row, stop.sign))
    }

    /// The part of the last solve's impulse that the stop carried.
    pub(crate) fn stop_impulse(&self) -> f32 {
        self.stop_impulse
    }

    /// Softness of the prepared free-axis row, leaving out a drive at its
    /// torque limit, which applies a constant torque and does not resist.
    pub(crate) fn axis_softness(&self, drive_saturated: bool) -> Option<f64> {
        let drive = self
            .motor
            .filter(|_| !drive_saturated)
            .map(|motor| motor.softness);
        series_softness(drive, self.armature.map(|armature| armature.softness))
    }

    /// Whether the drive ended its last substep at its torque limit. A drive at its
    /// limit applies a constant torque and does not resist a contact.
    pub(crate) fn motor_is_saturated(&self) -> bool {
        self.motor
            .is_some_and(|motor| is_saturated(motor.accumulated, motor.cap))
    }

    /// Mobility of the joint's two bodies along a prepared row.
    pub(crate) fn mobility(&self, row: usize) -> f64 {
        coupling(&self.gradients[row], &self.responses[row])
    }

    /// Softness and angular momentum of the armature's rotor.
    pub(crate) fn rotor(&self) -> Option<(f64, f64)> {
        let softness = self.armature?.softness;
        Some((softness, self.rotor_velocity? / softness))
    }

    /// The rotor is geared rigidly to the joint: it turns with the axis.
    pub(crate) fn turn_rotor(&mut self, axis_velocity: f64) {
        self.rotor_velocity = Some(axis_velocity);
    }

    /// Count a free-axis impulse a contact pass already applied this substep. A
    /// drive and an armature share it in proportion to their stiffness: the drive
    /// counts its share against its budget, and the rotor follows the axis.
    pub(crate) fn add_axis_impulse(&mut self, impulse: f32) {
        let saturated = self.motor_is_saturated();
        let Some(softness) = self.axis_softness(saturated) else {
            return;
        };
        let impulse = f64::from(impulse);
        if let Some(motor) = self.motor.as_mut().filter(|_| !saturated) {
            motor.accumulated += impulse * softness / motor.softness;
            if motor.holds {
                motor.target += impulse * softness;
            }
        }
        if let Some(velocity) = self
            .rotor_velocity
            .as_mut()
            .filter(|_| self.armature.is_some())
        {
            *velocity -= impulse * softness;
        }
    }
}

/// A joint stop the bodies are pressed against: a row that may only push.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct VelocityStop {
    row: usize,
    /// `1` when the stop's impulse must be positive, `-1` when negative.
    sign: f64,
    /// Closing speed the remaining gap still allows, as a row velocity.
    bias: f64,
    /// Factor for a pass in which the stop is not in the state that the cache's factor
    /// assumes. Without a drive that factor holds the axis, and this one frees it. With
    /// a drive that factor is the drive's, and this one holds the axis.
    other_factor: Option<MobileMassFactor>,
}

/// Make `row` of the prepared rows a one-sided stop. `sign` is the direction its
/// impulse may take; `gap` is how far the joint still is from the stop. A drive on the
/// same row must be prepared first.
pub(crate) fn prepare_velocity_stop(
    cache: &mut VelocityRowCache,
    row: usize,
    sign: f64,
    gap: f64,
    dt: f32,
) {
    cache.stop = Some(VelocityStop {
        row,
        sign,
        bias: -sign * gap.max(0.0) / f64::from(dt).max(f64::MIN_POSITIVE),
        other_factor: None,
    });
}

/// The armature's rotor on the free-axis row.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct VelocityArmature {
    /// Inverse armature inertia.
    softness: f64,
    /// Factor with only the rotor on the axis row, for a pass in which the drive
    /// is at its torque limit.
    factor: Option<MobileMassFactor>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct VelocityMotor {
    target: f64,
    cap: f64,
    accumulated: f64,
    softness: f64,
    hard_factor: Option<MobileMassFactor>,
    /// The target makes the accumulated impulse hold the velocity at preparation.
    holds: bool,
}

#[cfg(all(test, feature = "3d"))]
mod tests {
    use super::{MobileMassFactor, bound_motor_impulse, solve_mobile_rows};

    #[test]
    fn a_drive_budget_bounds_its_impulse_and_carries_divergence_without_panicking() {
        assert_eq!(bound_motor_impulse(5.0, 2.0, 0.5), 1.5);
        assert_eq!(bound_motor_impulse(-5.0, 2.0, 0.5), -2.5);
        assert_eq!(bound_motor_impulse(0.25, 2.0, 0.5), 0.25);
        assert!(bound_motor_impulse(0.25, 2.0, f64::NAN).is_nan());
        assert!(bound_motor_impulse(0.25, f64::NAN, 0.0).is_nan());
        assert!(bound_motor_impulse(0.25, f64::INFINITY, f64::INFINITY).is_nan());
    }

    #[test]
    fn block_solves_mobile_rows_without_actuating_locked_directions() {
        let mut matrix = [[0.0; 6]; 6];
        matrix[0][0] = 2.0;
        matrix[2][2] = 4.0;
        matrix[3][3] = 3.0;
        matrix[0][3] = 1.0;
        matrix[3][0] = 1.0;
        let rhs = [3.0, 100.0, 8.0, 4.0, 200.0, 300.0];
        let result = solve_mobile_rows(matrix, rhs);
        assert_eq!([result[1], result[4], result[5]], [0.0; 3]);
        for row in [0, 2, 3] {
            let actual: f64 = (0..6).map(|col| matrix[row][col] * result[col]).sum();
            assert!((actual - rhs[row]).abs() < 1e-12);
        }
        let dependent = [[1.0; 6]; 6];
        let result = solve_mobile_rows(dependent, [6.0; 6]);
        assert!(result.into_iter().all(f64::is_finite));
        assert!((result.into_iter().sum::<f64>() - 6.0).abs() < 1e-12);
    }

    #[test]
    fn fixed_rank_solves_match_the_runtime_rank_loops_bit_for_bit() {
        fn runtime_rank(factor: &MobileMassFactor, rhs: [f64; 6]) -> [f64; 6] {
            let mut value = [0.0; 6];
            for row in 0..factor.rank {
                value[row] = rhs[factor.order[row]]
                    - (0..row)
                        .map(|col| factor.matrix[row][col] * value[col])
                        .sum::<f64>();
            }
            for row in 0..factor.rank {
                value[row] /= factor.matrix[row][row];
            }
            for row in (0..factor.rank).rev() {
                value[row] -= (row + 1..factor.rank)
                    .map(|col| factor.matrix[col][row] * value[col])
                    .sum::<f64>();
            }
            let mut result = [0.0; 6];
            for row in 0..factor.rank {
                result[factor.order[row]] = value[row];
            }
            result
        }
        for mobile in 0..=6 {
            let basis: [[f64; 6]; 6] = core::array::from_fn(|row| {
                core::array::from_fn(|col| ((row * 7 + col * 13) % 11) as f64 / 7.0 - 0.6)
            });
            let matrix = core::array::from_fn(|row| {
                core::array::from_fn(|col| {
                    if row >= mobile || col >= mobile {
                        return 0.0;
                    }
                    let coupling: f64 = (0..6).map(|k| basis[row][k] * basis[col][k]).sum();
                    coupling + if row == col { 1.0 } else { 0.0 }
                })
            });
            let factor = MobileMassFactor::new(matrix);
            assert_eq!(factor.rank, mobile);
            let rhs = [0.3, -1.7, 2.9, -0.0, 5.1, -4.4];
            assert_eq!(
                factor.solve(rhs).map(f64::to_bits),
                runtime_rank(&factor, rhs).map(f64::to_bits),
            );
        }
    }
}
