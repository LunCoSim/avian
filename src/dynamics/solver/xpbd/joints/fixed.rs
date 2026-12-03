use super::{FixedAngleConstraintShared, PointConstraintShared};
use crate::{
    dynamics::solver::{
        solver_body::{SolverBody, SolverBodyInertia},
        xpbd::*,
    },
    prelude::*,
};
use bevy::prelude::*;

/// Solver data for the [`FixedJoint`].
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Reflect)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serialize", reflect(Serialize, Deserialize))]
#[reflect(Component, Debug, PartialEq)]
pub struct FixedJointSolverData {
    pub(super) point_constraint: PointConstraintShared,
    pub(super) angle_constraint: FixedAngleConstraintShared,
    #[cfg(feature = "3d")]
    #[reflect(ignore)]
    #[cfg_attr(feature = "serialize", serde(skip))]
    pub(in crate::dynamics::solver::xpbd) velocity_cache: super::shared::VelocityRowCache,
}

impl XpbdConstraintSolverData for FixedJointSolverData {
    fn clear_lagrange_multipliers(&mut self) {
        self.point_constraint.clear_lagrange_multipliers();
        self.angle_constraint.clear_lagrange_multipliers();
    }

    fn total_position_lagrange(&self) -> Vector {
        self.point_constraint.total_position_lagrange()
    }

    fn total_rotation_lagrange(&self) -> AngularVector {
        self.angle_constraint.total_rotation_lagrange()
    }
}

impl XpbdConstraint<2> for FixedJoint {
    type SolverData = FixedJointSolverData;

    fn prepare(
        &mut self,
        bodies: [&RigidBodyQueryReadOnlyItem; 2],
        solver_data: &mut FixedJointSolverData,
    ) {
        let [body1, body2] = bodies;

        let Some(local_anchor1) = self.local_anchor1() else {
            return;
        };
        let Some(local_anchor2) = self.local_anchor2() else {
            return;
        };
        let Some(local_basis1) = self.local_basis1() else {
            return;
        };
        let Some(local_basis2) = self.local_basis2() else {
            return;
        };

        // Prepare the point-to-point constraint.
        solver_data
            .point_constraint
            .prepare(bodies, local_anchor1, local_anchor2);

        // Prepare the angular constraint.
        solver_data.angle_constraint.prepare(
            (*body1.rotation).into(),
            (*body2.rotation).into(),
            local_basis1,
            local_basis2,
        );
    }

    fn solve(
        &mut self,
        bodies: [&mut SolverBody; 2],
        inertias: [&SolverBodyInertia; 2],
        solver_data: &mut FixedJointSolverData,
        dt: f32,
    ) {
        let [body1, body2] = bodies;

        #[cfg(feature = "2d")]
        {
            solver_data
                .angle_constraint
                .solve([body1, body2], inertias, self.angle_compliance, dt);
            solver_data
                .point_constraint
                .solve([body1, body2], inertias, self.point_compliance, dt);
        }
        #[cfg(feature = "3d")]
        solve_fixed_block(
            [body1, body2],
            inertias,
            solver_data,
            self.point_compliance,
            self.angle_compliance,
            dt,
        );
    }
    #[cfg(feature = "3d")]
    fn prepare_velocity_projection(
        &mut self,
        bodies: [&SolverBody; 2],
        inertias: [&SolverBodyInertia; 2],
        data: &mut FixedJointSolverData,
        _dt: f32,
    ) {
        let [a, b] = bodies;
        let r1 = a.delta_rotation * data.point_constraint.world_r1;
        let r2 = b.delta_rotation * data.point_constraint.world_r2;
        let mut rows = core::array::from_fn(|_| super::shared::ConstraintRow::default());
        for (i, n) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
            if self.point_compliance == 0.0 {
                rows[i].linear1 = -n;
                rows[i].linear2 = n;
                rows[i].angular1 = n.cross(r1);
                rows[i].angular2 = r2.cross(n);
            }
            if self.angle_compliance == 0.0 {
                rows[i + 3].angular1 = -n;
                rows[i + 3].angular2 = n;
            }
        }
        super::shared::prepare_velocity_rows(inertias, &rows, &mut data.velocity_cache);
    }
    #[cfg(feature = "3d")]
    fn project_velocities(
        &mut self,
        bodies: [&mut SolverBody; 2],
        _inertias: [&SolverBodyInertia; 2],
        data: &mut FixedJointSolverData,
        dt: f32,
    ) {
        let impulse = super::shared::solve_velocity_rows(bodies, &mut data.velocity_cache);
        data.record_velocity_impulse(impulse, dt);
    }
}

#[cfg(feature = "3d")]
impl FixedJointSolverData {
    /// Adds a hard-row velocity impulse to the reported joint reaction.
    pub(crate) fn record_velocity_impulse(&mut self, impulse: [f32; 6], dt: f32) {
        self.point_constraint.total_lagrange -= dt * Vec3::new(impulse[0], impulse[1], impulse[2]);
        self.angle_constraint.total_lagrange -= dt * Vec3::new(impulse[3], impulse[4], impulse[5]);
    }
}

impl PositionConstraint for FixedJoint {}

impl AngularConstraint for FixedJoint {}

// Solve translation and rotation together: an off-center point correction must
// not undo the fixed orientation. The six rows are the world-space Jacobian of
// the two coincident joint frames. Locked degrees of freedom have zero mobility.
#[cfg(feature = "3d")]
fn solve_fixed_block(
    bodies: [&mut SolverBody; 2],
    inertias: [&SolverBodyInertia; 2],
    data: &mut FixedJointSolverData,
    point_compliance: f32,
    angle_compliance: f32,
    dt: f32,
) {
    let [body1, body2] = bodies;
    let mut accumulated = [0.0_f64; 6];
    // Newton refinement accounts for finite rotations of offset anchors.
    for _ in 0..3 {
        let r1 = body1.delta_rotation * data.point_constraint.world_r1;
        let r2 = body2.delta_rotation * data.point_constraint.world_r2;
        let separation = body2.delta_position - body1.delta_position + r2 - r1
            + data.point_constraint.center_difference;
        let angular_error = data
            .angle_constraint
            .error(body1.delta_rotation, body2.delta_rotation);
        if separation == Vec3::ZERO && angular_error == Vec3::ZERO {
            break;
        }
        let mut rows = core::array::from_fn(|_| super::shared::ConstraintRow::default());
        for (index, axis) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
            rows[index].linear1 = -axis;
            rows[index].linear2 = axis;
            rows[index].angular1 = axis.cross(r1);
            rows[index].angular2 = r2.cross(axis);
            rows[index].error = separation[index];
            rows[index].compliance = point_compliance;
            rows[index + 3].angular1 = -axis;
            rows[index + 3].angular2 = axis;
            rows[index + 3].error = angular_error[index];
            rows[index + 3].compliance = angle_compliance;
        }
        super::shared::solve_constraint_rows([body1, body2], inertias, &rows, &mut accumulated, dt);
    }
    data.point_constraint.total_lagrange -= Vec3::new(
        accumulated[0] as f32,
        accumulated[1] as f32,
        accumulated[2] as f32,
    );
    data.angle_constraint.total_lagrange -= Vec3::new(
        accumulated[3] as f32,
        accumulated[4] as f32,
        accumulated[5] as f32,
    );
}
