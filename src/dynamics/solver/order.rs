//! The order in which the engine works on bodies, colliders and joints that share state.

use bevy::{
    ecs::entity::{Entity, EntityIndex},
    prelude::*,
};

/// The place of a [rigid body](crate::prelude::RigidBody), [collider](crate::prelude::Collider)
/// or joint in the order of solving.
///
/// The solver is iterative and its sums are rounded, so the order of joints and contacts
/// is part of the result. By default they follow the entity index, which the ECS gives out
/// in spawn order and reuses. The same scene then only gives the same bits if every entity
/// before it was spawned and despawned in the same order too.
///
/// An application that has a stable identity for its entities can give each one its rank by
/// that identity here. Only the order of the values matters: they need not be consecutive,
/// and may all change when an entity is added. Entities without a value come last, in the
/// order of their index.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Reflect)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serialize", reflect(Serialize, Deserialize))]
#[reflect(Debug, Component, Default, PartialEq)]
pub struct SolveOrder(pub u32);

/// What entities are sorted by.
pub(crate) type SolveKey = (bool, u32, EntityIndex);

pub(crate) fn solve_key(&(entity, order): &(Entity, Option<&SolveOrder>)) -> SolveKey {
    (
        order.is_none(),
        order.map_or(0, |order| order.0),
        entity.index(),
    )
}

/// For places that only know the entity.
pub(crate) type SolveOrders<'w, 's> = Query<'w, 's, &'static SolveOrder>;

pub(crate) fn solve_key_of(orders: &SolveOrders, entity: Entity) -> SolveKey {
    solve_key(&(entity, orders.get(entity).ok()))
}
