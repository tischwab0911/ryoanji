/*
 * Ryoanji N-body solver
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief  helper types
 *
 * @author Rio Yokota <rioyokota@gsic.titech.ac.jp>
 */

#pragma once

#include "cstone/cuda/annotation.hpp"
#include "cstone/sfc/box.hpp"
#include "cstone/util/array.hpp"

namespace ryoanji
{

template<class T>
using Vec3 = cstone::Vec3<T>;

template<class T>
using Vec4 = cstone::Vec4<T>;

using TreeNodeIndex = cstone::TreeNodeIndex;
using LocalIndex    = cstone::LocalIndex;

/*! @brief replica period of each axis: the box length on periodic axes, 0 on open and fixed ones
 *
 * The traversals and direct sums add the replicas shifted by -numShells..numShells periods along every
 * axis with a nonzero period, so a box periodic in z alone sums 2 numShells + 1 copies along z only.
 */
template<class T>
HOST_DEVICE_FUN Vec3<T> replicaPeriods(const cstone::Box<T>& box)
{
    constexpr auto pbc = cstone::BoundaryType::periodic;
    return {box.boundaryX() == pbc ? box.lx() : T(0), box.boundaryY() == pbc ? box.ly() : T(0),
            box.boundaryZ() == pbc ? box.lz() : T(0)};
}

//! @brief replica shells along an axis of period @p period: numShells, or 0 if the axis is not periodic
template<class T>
HOST_DEVICE_FUN int replicaShells(T period, int numShells)
{
    return period != T(0) ? numShells : 0;
}

} // namespace ryoanji
