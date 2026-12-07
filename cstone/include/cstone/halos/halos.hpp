/*
 * Cornerstone octree
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief  Implementation of halo discovery and halo exchange
 *
 * @author Sebastian Keller <sebastian.f.keller@gmail.com>
 */

#pragma once

#include <cstdio>
#include <span>
#include <stdexcept>

#include "cstone/domain/exchange_keys.hpp"
#include "cstone/domain/index_ranges.hpp"
#include "cstone/halos/exchange_halos.hpp"
#include "cstone/halos/halo_peers.hpp"
#include "cstone/primitives/primitives_acc.hpp"
#ifdef USE_CUDA
#include "cstone/halos/exchange_halos_gpu.cuh"
#endif

namespace cstone
{

template<class DevVec1, class DevVec2, class... Arrays>
void haloExchangeGpu(int epoch,
                     const SendList& incomingHalos,
                     const SendList& outgoingHalos,
                     DevVec1& sendScratchBuffer,
                     DevVec2& receiveScratchBuffer,
                     MPI_Comm comm,
                     execution::Gpu exec,
                     Arrays... arrays);

/*! @brief Halo send and receive lists disagree between ranks (thrown on all ranks together)
 *
 * A rank would wait for a halo message its peer never sends (hang), or a message would stay unmatched and,
 * once the halo tags are reused after a domain rebuild, be consumed by a later exchange as if it belonged to
 * it (silent corruption). The particle arrays are as distributed by the current sync; the halos are not
 * exchanged.
 */
struct HaloCountMismatch : public std::runtime_error
{
    using std::runtime_error::runtime_error;
};

template<class KeyType>
class Halos
{
public:
    Halos(int myRank, MPI_Comm comm)
        : myRank_(myRank)
        , comm_(comm)
    {
    }

    /*! @brief Determine halo send/receive indices by informing remote notes which halos are required locally
     *
     * @param[in]  leaves      (focus) tree leaves
     * @param[in]  assignment  assignment of @p leaves to ranks
     * @param[out] layout      Particle offsets for each node in @p leaves w.r.t to the final particle buffers,
     *                         including the halos, length = counts.size() + 1. The last element contains
     *                         the total number of locally present particles, i.e. assigned + halos.
     *                         [layout[i]:layout[i+1]] indexes particles in the i-th leaf cell.
     *                         If the i-th cell is not a halo and not locally owned, its particles are not present
     *                         and the corresponding layout range has length zero.
     * @return                 0 if all halo cells have been matched with a peer rank, 1 otherwise
     */
    void exchangeRequests(std::span<const KeyType> leaves,
                          std::span<const TreeIndexPair> assignment,
                          std::span<const LocalIndex> layout)
    {
        auto exteriorPeerFlags = haloPeers(myRank_, layout, assignment);
        exchangePeers(exteriorPeerFlags, exteriorPeers_, interiorPeers_, comm_);

        outgoingHaloIndices_ =
            exchangeRequestKeys<KeyType>(leaves, assignment, exteriorPeers_, interiorPeers_, layout, comm_);

        incomingHaloIndices_.resize(assignment.size());
        std::fill(incomingHaloIndices_.begin(), incomingHaloIndices_.end(), RecvList::value_type{0, 0});
        for (int peer : exteriorPeers_)
        {
            incomingHaloIndices_[peer] = {layout[assignment[peer].start()], layout[assignment[peer].end()]};
        }
    }

    /*! @brief repeat the halo exchange pattern from the previous sync operation for a different set of arrays
     *
     * @param[inout] arrays  std::vector<float or double> of size particleBufferSize_
     *
     * Arrays are not resized or reallocated. Function is const, but modifies mutable haloEpoch_ counter.
     * Note that if the ScratchVectors are on device, all arrays need to be on the device too.
     */
    template<class Scratch1, class Scratch2, class... Vectors>
    void exchangeHalos(execution::Cpu, std::tuple<Vectors&...> arrays, Scratch1&, Scratch2&) const
    {
        std::apply(
            [this](auto&... arrays)
            { haloexchange(haloEpoch_++, incomingHaloIndices_, outgoingHaloIndices_, comm_, rawPtr(arrays)...); },
            arrays);
    }

    template<class Scratch1, class Scratch2, class... Vectors>
    void exchangeHalos(execution::Gpu exec,
                       std::tuple<Vectors&...> arrays,
                       Scratch1& sendBuffer,
                       Scratch2& receiveBuffer) const
    {
        static_assert(IsDeviceVector<Scratch1>{} && IsDeviceVector<Scratch2>{});
        std::apply(
            [this, &sendBuffer, &receiveBuffer, exec](auto&... arrays)
            {
                haloExchangeGpu(haloEpoch_++, incomingHaloIndices_, outgoingHaloIndices_, sendBuffer, receiveBuffer,
                                comm_, exec, rawPtr(arrays)...);
            },
            arrays);
    }

    /*! @brief Collective check that every rank sends exactly the halo counts its peers expect
     *
     * @param[in] leaves      the (focus) tree leaves passed to exchangeRequests
     * @param[in] assignment  their assignment to ranks
     * @param[in] layout      the layout passed to exchangeRequests
     * @return                number of peers (on this rank) whose message count disagrees; each disagreement is
     *                        printed to stderr with the halo leaves this rank expects from that peer
     *
     * Receivers derive the expected count of each peer from their own layout, senders the sent count from the
     * requested key ranges in theirs. One MPI_Alltoall of the send counts compares the two.
     */
    int verifyExchangeCounts(std::span<const KeyType> leaves,
                             std::span<const TreeIndexPair> assignment,
                             std::span<const LocalIndex> layout) const
    {
        int numRanks = int(assignment.size());
        std::vector<unsigned long long> sends(numRanks, 0), received(numRanks, 0);
        for (int r = 0; r < numRanks && r < int(outgoingHaloIndices_.size()); ++r)
        {
            sends[r] = outgoingHaloIndices_[r].totalCount();
        }
        MPI_Alltoall(sends.data(), 1, MPI_UNSIGNED_LONG_LONG, received.data(), 1, MPI_UNSIGNED_LONG_LONG, comm_);

        int bad = 0;
        for (int peer = 0; peer < numRanks; ++peer)
        {
            unsigned long long expected = peer < int(incomingHaloIndices_.size()) ? incomingHaloIndices_[peer].count() : 0;
            if (peer == myRank_ || expected == received[peer]) { continue; }
            if (bad++ >= 4) { continue; }
            // the halo leaves this rank expects from peer: number, first and last with their counts
            TreeNodeIndex first = -1, last = -1, numLeaves = 0;
            for (TreeNodeIndex i = assignment[peer].start(); i < assignment[peer].end(); ++i)
            {
                if (layout[i + 1] == layout[i]) { continue; }
                if (first < 0) { first = i; }
                last = i;
                ++numLeaves;
            }
            std::fprintf(stderr,
                         "[cstone halo check] rank %d expects %llu halo particles from rank %d, which sends %llu; "
                         "%d expected leaves",
                         myRank_, expected, peer, received[peer], int(numLeaves));
            for (TreeNodeIndex i : {first, last})
            {
                if (i < 0) { continue; }
                std::fprintf(stderr, " | leaf %d keys [%llo, %llo) level %u count %u", int(i),
                             (unsigned long long)leaves[i], (unsigned long long)leaves[i + 1],
                             treeLevel<KeyType>(leaves[i + 1] - leaves[i]), unsigned(layout[i + 1] - layout[i]));
            }
            std::fprintf(stderr, "\n");
        }
        return bad;
    }

private:
    int myRank_;
    MPI_Comm comm_;

    RecvList incomingHaloIndices_;
    SendList outgoingHaloIndices_;

    std::vector<int> exteriorPeers_, interiorPeers_;

    /*! @brief Counter for halo exchange calls
     * Multiple client calls to domain::exchangeHalos() during a time-step
     * should get different MPI tags, because there is no global MPI_Barrier or MPI collective in between them.
     */
    mutable int haloEpoch_{0};
};

} // namespace cstone
