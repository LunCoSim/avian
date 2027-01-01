use core::cmp::Ordering;

use super::joints::*;
use crate::{
    dynamics::{
        joints::EntityConstraint,
        solver::{
            schedule::SubstepSolverSystems,
            solver_body::{
                SolverBodies, SolverBodiesAccess, SolverBody, SolverBodyIndex, SolverBodyInertia,
            },
            xpbd::{XpbdConstraint, XpbdConstraintSolverData},
        },
    },
    prelude::*,
};
use bevy::{ecs::component::Mutable, prelude::*};

/// A plugin for a joint solver using Extended Position-Based Dynamics (XPBD).
pub struct XpbdSolverPlugin;

impl Plugin for XpbdSolverPlugin {
    fn build(&self, app: &mut App) {
        app.register_type::<XpbdVelocityProjection>();
        #[cfg(feature = "3d")]
        {
            app.init_resource::<JointVelocitySolverConfig>()
                .register_type::<JointVelocitySolverConfig>();
            super::articulated::install(app);
            super::driven_trees::install(app);
            app.add_systems(
                SubstepSchedule,
                (
                    prepare_joint_velocities::<FixedJoint>,
                    prepare_joint_velocities::<PrismaticJoint>,
                    prepare_joint_velocities::<RevoluteJoint>,
                    super::driven_trees::relax_sprung_trees,
                    relax_joint_contact_velocities,
                    super::driven_trees::report_sprung_trees,
                )
                    .chain()
                    .after(XpbdSolverSystems::VelocityProjection)
                    .before(SubstepSolverSystems::Damping)
                    .run_if(has_rigid_joint_velocity_constraints),
            );
        }

        app.register_required_components::<FixedJoint, FixedJointSolverData>();
        app.register_required_components::<RevoluteJoint, RevoluteJointSolverData>();
        #[cfg(feature = "3d")]
        app.register_required_components::<SphericalJoint, SphericalJointSolverData>();
        app.register_required_components::<PrismaticJoint, PrismaticJointSolverData>();
        app.register_required_components::<DistanceJoint, DistanceJointSolverData>();

        // Configure scheduling.
        app.configure_sets(
            SubstepSchedule,
            (
                XpbdSolverSystems::SolveConstraints,
                XpbdSolverSystems::SolveUserConstraints,
                XpbdSolverSystems::VelocityProjection,
            )
                .chain()
                .after(SubstepSolverSystems::Relax)
                .before(SubstepSolverSystems::Damping),
        );

        // Prepare joints before the substepping loop.
        app.add_systems(
            PhysicsSchedule,
            (
                prepare_xpbd_joint::<FixedJoint>,
                prepare_xpbd_joint::<RevoluteJoint>,
                #[cfg(feature = "3d")]
                prepare_xpbd_joint::<SphericalJoint>,
                prepare_xpbd_joint::<PrismaticJoint>,
                prepare_xpbd_joint::<DistanceJoint>,
            )
                .chain()
                .in_set(SolverSystems::PrepareJoints),
        );

        // Solve joints with XPBD.
        app.add_systems(
            SubstepSchedule,
            (
                store_pre_solve_deltas,
                solve_xpbd_joint::<FixedJoint>,
                solve_xpbd_joint::<RevoluteJoint>,
                #[cfg(feature = "3d")]
                solve_xpbd_joint::<SphericalJoint>,
                solve_xpbd_joint::<PrismaticJoint>,
                solve_xpbd_joint::<DistanceJoint>,
            )
                .chain()
                .in_set(XpbdSolverSystems::SolveConstraints),
        );

        // Perform XPBD velocity updates after constraint solving.
        app.add_systems(
            SubstepSchedule,
            (project_linear_velocity, project_angular_velocity)
                .chain()
                .in_set(XpbdSolverSystems::VelocityProjection),
        );

        // Write back the forces applied by the XPBD joints.
        app.add_systems(
            PhysicsSchedule,
            (
                writeback_joint_forces::<FixedJoint>,
                writeback_joint_forces::<RevoluteJoint>,
                #[cfg(feature = "3d")]
                writeback_joint_forces::<SphericalJoint>,
                writeback_joint_forces::<PrismaticJoint>,
                writeback_joint_forces::<DistanceJoint>,
            )
                .chain()
                .in_set(SolverSystems::Finalize),
        );
    }
}

/// Number of coupled joint/contact velocity relaxation passes per substep.
#[derive(Resource, Reflect)]
#[reflect(Resource)]
pub struct JointVelocitySolverConfig {
    /// Fixed number of contact/joint passes, in addition to the native relaxation pass.
    pub iterations: core::num::NonZeroU8,
}
impl Default for JointVelocitySolverConfig {
    fn default() -> Self {
        Self {
            iterations: core::num::NonZeroU8::new(8).unwrap(),
        }
    }
}
#[cfg(feature = "3d")]
fn has_rigid_joint_velocity_constraints(
    joints: Query<
        (
            Option<&FixedJoint>,
            Option<&PrismaticJoint>,
            Option<&RevoluteJoint>,
        ),
        (
            Or<(With<FixedJoint>, With<PrismaticJoint>, With<RevoluteJoint>)>,
            Without<JointDisabled>,
        ),
    >,
    active: Query<(&RigidBody, &SolverBodyIndex), (Without<Sleeping>, Without<RigidBodyDisabled>)>,
) -> bool {
    joints.iter().any(|(fixed, slider, hinge)| {
        let bodies = if let Some(joint) = fixed {
            joint.entities()
        } else if let Some(joint) = slider {
            joint.entities()
        } else {
            hinge.unwrap().entities()
        };
        bodies.into_iter().any(|body| {
            active
                .get(body)
                .is_ok_and(|(body, index)| body.is_dynamic() && index.is_valid())
        })
    })
}

/// Take the velocity rows of the joints of one type at the bodies' current poses.
#[cfg(feature = "3d")]
fn prepare_joint_velocities<
    C: Component<Mutability = Mutable> + EntityConstraint<2> + XpbdConstraint<2>,
>(
    mut solver_bodies: ResMut<SolverBodies>,
    body_indices: Query<Option<&SolverBodyIndex>, (With<RigidBody>, Without<RigidBodyDisabled>)>,
    mut joints: Query<(&mut C, &mut C::SolverData), (Without<RigidBody>, Without<JointDisabled>)>,
    time: Res<Time>,
    mut articulated: ResMut<super::articulated::ArticulatedContacts>,
) where
    C::SolverData: Component<Mutability = Mutable>,
{
    let mut joints: Vec<_> = joints
        .iter_mut()
        .filter_map(|joint| bind_joint_bodies(joint, &body_indices))
        .collect();
    apply_joint_pass_by_assembly::<C>(
        &mut solver_bodies,
        &mut articulated,
        &mut joints,
        time.delta_secs(),
        JointSolverPhase::PrepareVelocities,
    );
}

/// Relax joints and contacts together. The joints of a sprung mechanism are solved as a
/// whole instead of in passes.
#[cfg(feature = "3d")]
#[allow(clippy::too_many_arguments)]
fn relax_joint_contact_velocities(
    mut solver_bodies: ResMut<SolverBodies>,
    body_indices: Query<Option<&SolverBodyIndex>, (With<RigidBody>, Without<RigidBodyDisabled>)>,
    mut fixed: Query<
        (Entity, &mut FixedJoint, &mut FixedJointSolverData),
        (Without<RigidBody>, Without<JointDisabled>),
    >,
    mut sliders: Query<
        (Entity, &mut PrismaticJoint, &mut PrismaticJointSolverData),
        (Without<RigidBody>, Without<JointDisabled>),
    >,
    mut hinges: Query<
        (Entity, &mut RevoluteJoint, &mut RevoluteJointSolverData),
        (Without<RigidBody>, Without<JointDisabled>),
    >,
    mut graph: ResMut<crate::dynamics::solver::constraint_graph::ConstraintGraph>,
    (mut articulated, driven): (
        ResMut<super::articulated::ArticulatedContacts>,
        Res<super::driven_trees::DrivenTrees>,
    ),
    islands: Res<crate::dynamics::solver::islands::PhysicsIslands>,
    body_islands: Query<&crate::dynamics::solver::islands::BodyIslandNode>,
    config: Res<crate::dynamics::solver::SolverConfig>,
    iterations: Res<JointVelocitySolverConfig>,
    length_unit: Res<PhysicsLengthUnit>,
    time: Res<Time>,
    mut diagnostics: ResMut<crate::dynamics::solver::SolverDiagnostics>,
) {
    let dt = time.delta_secs();
    let mut coupled_islands: smallvec::SmallVec<[_; 8]> = fixed
        .iter()
        .map(|(_, joint, _)| joint.entities())
        .chain(sliders.iter().map(|(_, joint, _)| joint.entities()))
        .chain(hinges.iter().map(|(_, joint, _)| joint.entities()))
        .flatten()
        .filter_map(|body| body_islands.get(body).ok().map(|node| node.island_id()))
        .collect();
    coupled_islands.sort_unstable();
    coupled_islands.dedup();
    // All relaxation passes share one component borrow, body binding and joint
    // order. No structural changes can occur until these query items are released.
    let mut fixed = bind_in_order(
        fixed
            .iter_mut()
            .filter(|(entity, ..)| !driven.relaxes(*entity)),
        &body_indices,
    );
    let mut sliders = bind_in_order(
        sliders
            .iter_mut()
            .filter(|(entity, ..)| !driven.relaxes(*entity)),
        &body_indices,
    );
    let mut hinges = bind_in_order(
        hinges
            .iter_mut()
            .filter(|(entity, ..)| !driven.relaxes(*entity)),
        &body_indices,
    );
    // Contact and island membership is immutable during these coupled passes.
    // Select each color once, retaining the native constraint rows and order.
    let selection_started = crate::utils::Instant::now();
    let mut contacts =
        crate::dynamics::solver::plugin::ContactSolveSelection::new(&mut graph, |contact| {
            islands
                .contact_node(contact.contact_id)
                .is_some_and(|node| coupled_islands.binary_search(&node.island_id()).is_ok())
        });
    diagnostics.relax_velocities += selection_started.elapsed();
    let mut assemblies = articulated.bind(core::mem::take(&mut contacts.articulated));
    assemblies.settle_drives(
        sliders
            .iter_mut()
            .map(|(_, data, _)| data.drive_account())
            .chain(hinges.iter_mut().map(|(_, data, _)| data.drive_account())),
    );
    apply_xpbd_joint_pass::<FixedJoint>(
        &mut solver_bodies,
        &mut fixed,
        dt,
        JointSolverPhase::ProjectVelocities,
    );
    apply_xpbd_joint_pass::<PrismaticJoint>(
        &mut solver_bodies,
        &mut sliders,
        dt,
        JointSolverPhase::ProjectVelocities,
    );
    apply_xpbd_joint_pass::<RevoluteJoint>(
        &mut solver_bodies,
        &mut hinges,
        dt,
        JointSolverPhase::ProjectVelocities,
    );
    let overlap_speed = config.max_overlap_solve_speed * length_unit.0;
    for _ in 0..iterations.iterations.get() {
        let start = crate::utils::Instant::now();
        assemblies.relax_shared(&mut solver_bodies, dt, overlap_speed);
        assemblies.settle_drives(
            sliders
                .iter_mut()
                .map(|(_, data, _)| data.drive_account())
                .chain(hinges.iter_mut().map(|(_, data, _)| data.drive_account())),
        );
        contacts.solve::<false>(&mut solver_bodies, &config, length_unit.0, dt);
        diagnostics.relax_velocities += start.elapsed();
        apply_xpbd_joint_pass::<FixedJoint>(
            &mut solver_bodies,
            &mut fixed,
            dt,
            JointSolverPhase::ProjectVelocities,
        );
        apply_xpbd_joint_pass::<PrismaticJoint>(
            &mut solver_bodies,
            &mut sliders,
            dt,
            JointSolverPhase::ProjectVelocities,
        );
        apply_xpbd_joint_pass::<RevoluteJoint>(
            &mut solver_bodies,
            &mut hinges,
            dt,
            JointSolverPhase::ProjectVelocities,
        );
    }
    let start = crate::utils::Instant::now();
    assemblies.settle_shared(&mut solver_bodies, dt, overlap_speed);
    diagnostics.relax_velocities += start.elapsed();
}

/// System sets for the XPBD constraint solver in the [`SubstepSchedule`].
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum XpbdSolverSystems {
    /// Solves constraints using Extended Position-Based Dynamics (XPBD).
    SolveConstraints,
    /// A system set for user constraints.
    SolveUserConstraints,
    /// Performs velocity updates after XPBD constraint solving.
    VelocityProjection,
}

/// A marker component for [rigid bodies](RigidBody) whose velocities should be projected
/// from the position corrections applied by XPBD constraints.
///
/// The XPBD solver only stores pre-solve deltas and projects velocities for bodies with this
/// component, so bodies that no XPBD constraint touches are skipped entirely.
///
/// This is inserted and removed automatically for the bodies of joints in the [`JointGraph`].
/// If you implement a [custom XPBD constraint](crate::dynamics::solver::xpbd#custom-constraints)
/// that is not registered in the joint graph, insert this component on the participating bodies
/// yourself, or the constraint will have no effect on their velocities.
///
/// [`JointGraph`]: crate::dynamics::joints::joint_graph::JointGraph
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq, Reflect)]
#[reflect(Component, Debug, Default, PartialEq)]
pub struct XpbdVelocityProjection;

/// Iterates through the XPBD joints of a given type and solves them.
pub fn prepare_xpbd_joint<
    C: Component<Mutability = Mutable> + EntityConstraint<2> + XpbdConstraint<2>,
>(
    bodies: Query<RigidBodyQueryReadOnly, Without<RigidBodyDisabled>>,
    mut joints: Query<(&mut C, &mut C::SolverData), (Without<RigidBody>, Without<JointDisabled>)>,
) where
    C::SolverData: Component<Mutability = Mutable>,
{
    for (mut joint, mut solver_data) in &mut joints {
        // Clear the Lagrange multipliers.
        solver_data.clear_lagrange_multipliers();

        // Get components for entities
        if let Ok([body1, body2]) = bodies.get_many(joint.entities()) {
            joint.prepare([&body1, &body2], &mut solver_data);
        }
    }
}

/// Iterates through the XPBD joints of a given type and solves them.
///
/// Corrections execute in ascending live entity-index order, independently of
/// archetype table packing. Deterministic replay still requires deterministic
/// entity creation and topology changes by the application.
pub fn solve_xpbd_joint<
    C: Component<Mutability = Mutable> + EntityConstraint<2> + XpbdConstraint<2>,
>(
    mut solver_bodies: ResMut<SolverBodies>,
    body_indices: Query<Option<&SolverBodyIndex>, (With<RigidBody>, Without<RigidBodyDisabled>)>,
    mut joints: Query<
        (Entity, &mut C, &mut C::SolverData),
        (Without<RigidBody>, Without<JointDisabled>),
    >,
    time: Res<Time>,
    #[cfg(feature = "3d")] mut articulated: ResMut<super::articulated::ArticulatedContacts>,
) where
    C::SolverData: Component<Mutability = Mutable>,
{
    let mut joints = bind_in_order(joints.iter_mut(), &body_indices);
    #[cfg(feature = "3d")]
    apply_joint_pass_by_assembly::<C>(
        &mut solver_bodies,
        &mut articulated,
        &mut joints,
        time.delta_secs(),
        JointSolverPhase::Position,
    );
    #[cfg(feature = "2d")]
    apply_xpbd_joint_pass::<C>(
        &mut solver_bodies,
        &mut joints,
        time.delta_secs(),
        JointSolverPhase::Position,
    );
}

#[derive(Clone, Copy)]
enum JointSolverPhase {
    Position,
    PrepareVelocities,
    ProjectVelocities,
}

/// A joint with its solver data and the indices of its bodies.
type BoundJoint<'a, C> = (
    Mut<'a, C>,
    Mut<'a, <C as XpbdConstraint<2>>::SolverData>,
    [SolverBodyIndex; 2],
);

/// Bind the current solver-body mapping once for this joint borrow. Static
/// bodies retain the native invalid-index representation; removed/disabled pairs
/// and equal indices never enter a solver pass.
fn bind_joint_bodies<
    'a,
    C: Component<Mutability = Mutable> + EntityConstraint<2> + XpbdConstraint<2>,
>(
    (joint, data): (Mut<'a, C>, Mut<'a, C::SolverData>),
    body_indices: &Query<Option<&SolverBodyIndex>, (With<RigidBody>, Without<RigidBodyDisabled>)>,
) -> Option<BoundJoint<'a, C>>
where
    C::SolverData: Component<Mutability = Mutable>,
{
    let indices = body_indices
        .get_many(joint.entities())
        .ok()?
        .map(|index| index.copied().unwrap_or(SolverBodyIndex::INVALID));
    (indices[0] != indices[1]).then_some((joint, data, indices))
}

/// Bind joints in the order in which a pass solves them.
///
/// Joint corrections share body state, so the order is that of the live entity slots,
/// independently of ECS table packing and [`Entity`]'s opaque bit encoding. The bound
/// joints are sorted rather than the query: a query sort builds a new query state from
/// every archetype of the world, and this runs in each substep.
fn bind_in_order<
    'a,
    C: Component<Mutability = Mutable> + EntityConstraint<2> + XpbdConstraint<2>,
>(
    joints: impl Iterator<Item = (Entity, Mut<'a, C>, Mut<'a, C::SolverData>)>,
    body_indices: &Query<Option<&SolverBodyIndex>, (With<RigidBody>, Without<RigidBodyDisabled>)>,
) -> Vec<BoundJoint<'a, C>>
where
    C::SolverData: Component<Mutability = Mutable>,
{
    let mut joints: Vec<_> = joints.collect();
    joints.sort_unstable_by_key(|(entity, ..)| entity.index());
    joints
        .into_iter()
        .filter_map(|(_, joint, data)| bind_joint_bodies((joint, data), body_indices))
        .collect()
}

fn apply_xpbd_joint_pass<
    C: Component<Mutability = Mutable> + EntityConstraint<2> + XpbdConstraint<2>,
>(
    solver_bodies: &mut SolverBodies,
    joints: &mut [BoundJoint<'_, C>],
    delta_secs: f32,
    phase: JointSolverPhase,
) where
    C::SolverData: Component<Mutability = Mutable>,
{
    // SAFETY: The bodies are borrowed exclusively.
    unsafe { solve_joints::<C>(&solver_bodies.access(), joints, delta_secs, phase) };
}

/// The number of joints of one type that is worth handing to other threads.
#[cfg(feature = "3d")]
const PARALLEL_JOINTS: usize = 8;

/// Apply a pass to the joints of each assembly on its own thread. Assemblies share no
/// body, so each joint finds the bodies as the serial pass would have left them.
#[cfg(feature = "3d")]
fn apply_joint_pass_by_assembly<
    C: Component<Mutability = Mutable> + EntityConstraint<2> + XpbdConstraint<2>,
>(
    solver_bodies: &mut SolverBodies,
    articulated: &mut super::articulated::ArticulatedContacts,
    joints: &mut [BoundJoint<'_, C>],
    delta_secs: f32,
    phase: JointSolverPhase,
) where
    C::SolverData: Component<Mutability = Mutable>,
{
    let [first, second] = [0, 1].map(|side| {
        let articulated = &*articulated;
        move |joint: &BoundJoint<'_, C>| articulated.assembly_of(joint.2[side])
    });
    // A custom constraint may join two assemblies. A body that does not exist joins none.
    let is_apart = |joint: &BoundJoint<'_, C>| {
        let [a, b] = joint.2;
        !a.is_valid() || !b.is_valid() || first(joint) == second(joint)
    };
    if joints.len() < PARALLEL_JOINTS || !joints.iter().all(is_apart) {
        apply_xpbd_joint_pass::<C>(solver_bodies, joints, delta_secs, phase);
        return;
    }
    let assembly = |joint: &BoundJoint<'_, C>| first(joint).or(second(joint));
    // The sort is stable, so each assembly keeps the order of its joints.
    joints.sort_by_key(assembly);
    let mut groups: Vec<_> = joints
        .chunk_by_mut(|a, b| assembly(a) == assembly(b))
        .collect();
    let access = solver_bodies.access();
    articulated.crew().for_each(&mut groups, |joints| {
        // SAFETY: The bodies are borrowed exclusively, and no two groups share a body.
        unsafe { solve_joints::<C>(&access, joints, delta_secs, phase) };
    });
}

/// # Safety
///
/// No body of the joints may be used in any other way during the call.
unsafe fn solve_joints<
    C: Component<Mutability = Mutable> + EntityConstraint<2> + XpbdConstraint<2>,
>(
    access: &SolverBodiesAccess,
    joints: &mut [BoundJoint<'_, C>],
    delta_secs: f32,
    phase: JointSolverPhase,
) where
    C::SolverData: Component<Mutability = Mutable>,
{
    let mut dummy_body1 = SolverBody::default();
    let mut dummy_body2 = SolverBody::default();

    for (joint, solver_data, [index1, index2]) in joints {
        let (mut body1, mut inertia1) = (&mut dummy_body1, &SolverBodyInertia::DUMMY);
        let (mut body2, mut inertia2) = (&mut dummy_body2, &SolverBodyInertia::DUMMY);

        // Get the solver bodies for the two jointed bodies.
        //
        // SAFETY: The two jointed bodies are distinct, and by the contract of this function
        // nothing else uses them.
        let (b1, b2) = unsafe { access.get_pair_unchecked_mut(*index1, *index2) };
        if let Some((body, inertia)) = b1 {
            body1 = body;
            inertia1 = inertia;
        }
        if let Some((body, inertia)) = b2 {
            body2 = body;
            inertia2 = inertia;
        }

        // If a body has a higher dominance, it is treated as a static or kinematic body.
        match (inertia1.dominance() - inertia2.dominance()).cmp(&0) {
            Ordering::Greater => inertia1 = &SolverBodyInertia::DUMMY,
            Ordering::Less => inertia2 = &SolverBodyInertia::DUMMY,
            _ => {}
        }

        match phase {
            JointSolverPhase::PrepareVelocities => joint.prepare_velocity_projection(
                [body1, body2],
                [inertia1, inertia2],
                solver_data,
                delta_secs,
            ),
            JointSolverPhase::ProjectVelocities => joint.project_velocities(
                [body1, body2],
                [inertia1, inertia2],
                solver_data,
                delta_secs,
            ),
            JointSolverPhase::Position => joint.solve(
                [body1, body2],
                [inertia1, inertia2],
                solver_data,
                delta_secs,
            ),
        }
    }
}

/// Stores the delta position and rotation of each body before XPBD constraints are solved.
fn store_pre_solve_deltas(
    solver_bodies: Res<SolverBodies>,
    mut query: Query<
        (
            &SolverBodyIndex,
            &mut PreSolveDeltaPosition,
            &mut PreSolveDeltaRotation,
        ),
        (With<XpbdVelocityProjection>, Without<RigidBodyDisabled>),
    >,
) {
    for (index, mut pre_solve_delta_position, mut pre_solve_delta_rotation) in &mut query {
        let Some(body) = solver_bodies.get(*index) else {
            continue;
        };
        pre_solve_delta_position.0 = body.delta_position;
        pre_solve_delta_rotation.0 = body.delta_rotation;
    }
}

/// Updates the linear velocity of all dynamic bodies based on the change in position from the XPBD solver.
fn project_linear_velocity(
    mut solver_bodies: ResMut<SolverBodies>,
    bodies: Query<
        (&SolverBodyIndex, &PreSolveDeltaPosition),
        (With<XpbdVelocityProjection>, RigidBodyActiveFilter),
    >,
    time: Res<Time>,
) {
    let delta_secs = time.delta_secs();

    let access = solver_bodies.access();

    for (index, pre_solve_delta_pos) in &bodies {
        // SAFETY: Each entity has a unique solver body index, so the accessed bodies are disjoint.
        let body = unsafe { access.body_unchecked_mut(*index) };
        // v = (x - x_prev) / h
        let new_lin_vel = (body.delta_position - pre_solve_delta_pos.0) / delta_secs;
        body.linear_velocity += new_lin_vel;
    }
}

/// Updates the angular velocity of all dynamic bodies based on the change in rotation from the XPBD solver.
#[cfg(feature = "2d")]
fn project_angular_velocity(
    mut solver_bodies: ResMut<SolverBodies>,
    bodies: Query<
        (&SolverBodyIndex, &PreSolveDeltaRotation),
        (With<XpbdVelocityProjection>, RigidBodyActiveFilter),
    >,
    time: Res<Time>,
) {
    let delta_secs = time.delta_secs();

    let access = solver_bodies.access();

    for (index, pre_solve_delta_rot) in &bodies {
        // SAFETY: Each entity has a unique solver body index, so the accessed bodies are disjoint.
        let body = unsafe { access.body_unchecked_mut(*index) };
        let new_ang_vel = pre_solve_delta_rot.angle_to(body.delta_rotation) / delta_secs;
        body.angular_velocity += new_ang_vel;
    }
}

/// Updates the angular velocity of all dynamic bodies based on the change in rotation from the XPBD solver.
#[cfg(feature = "3d")]
fn project_angular_velocity(
    mut solver_bodies: ResMut<SolverBodies>,
    bodies: Query<
        (&SolverBodyIndex, &PreSolveDeltaRotation),
        (With<XpbdVelocityProjection>, RigidBodyActiveFilter),
    >,
    time: Res<Time>,
) {
    let delta_secs = time.delta_secs();

    let access = solver_bodies.access();

    for (index, pre_solve_delta_rot) in &bodies {
        // SAFETY: Each entity has a unique solver body index, so the accessed bodies are disjoint.
        let body = unsafe { access.body_unchecked_mut(*index) };
        let delta_rot = body.delta_rotation.mul_quat(pre_solve_delta_rot.inverse());

        let mut new_ang_vel = 2.0 * delta_rot.xyz() / delta_secs;

        if delta_rot.w < 0.0 {
            new_ang_vel = -new_ang_vel;
        }

        body.angular_velocity += new_ang_vel;
    }
}

fn writeback_joint_forces<C: Component + EntityConstraint<2> + XpbdConstraint<2>>(
    mut joints: Query<(&C::SolverData, &mut JointForces), Without<JointDisabled>>,
    time: Res<Time>,
    substep_count: Res<SubstepCount>,
) where
    C::SolverData: Component<Mutability = Mutable>,
{
    let delta_secs = time.delta_secs();

    // Detailed Rigid Body Simulation with Extended Position Based Dynamics by Müller et al.
    // states that  `f = λ * n / h²`. However, with substepping, it seems that we need to accumulate
    // Lagrange multipliers across substeps, and use the formula `f = λ * n / dt^2 * substep_count`.
    let rhs = (delta_secs * delta_secs).recip_or_zero() * substep_count.0 as f32;

    for (solver_data, mut forces) in &mut joints {
        let force = forces.force() - solver_data.total_position_lagrange() * rhs;
        let torque = forces.torque() - solver_data.total_rotation_lagrange() * rhs;
        forces.set_force(force);
        forces.set_torque(torque);
        forces.set_motor_force(solver_data.total_motor_lagrange() * rhs);
    }
}
