
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "ntt_tiling.h"
#include "bat_ntt_middle_montgomery_mul_helper.h"

#include <cstdint>

using namespace AscendC;
using namespace matmul;

namespace bat_ntt_5stage_fused {
namespace detail {
constexpr uint32_t CHUNK_COUNT = 4U;
constexpr uint32_t TAIL_TILE_COUNT = 2U;
constexpr uint32_t STAGE1_QUEUE_NUM = 2U;
constexpr uint32_t STAGE23_RING_MAX = 4U;
constexpr uint32_t STAGE4_RING_MAX = 4U;

__aicore__ inline uint64_t AlignUp32(uint64_t value)
{
    return (value + 31ULL) & ~31ULL;
}

template <AscendC::HardEvent event>
__aicore__ inline void SyncHardEvent()
{
    AscendC::TEventID eventId = GetTPipePtr()->FetchEventID(event);
    AscendC::SetFlag<event>(eventId);
    AscendC::WaitFlag<event>(eventId);
    GetTPipePtr()->ReleaseEventID<event>(eventId);
}

template <typename T>
__aicore__ inline T Max3(T a, T b, T c)
{
    T out = (a > b) ? a : b;
    return (out > c) ? out : c;
}

enum TracePhaseId : int32_t {
    TRACE_PUBLISH_CLOSURE = 1,
    TRACE_STAGE2_TILE = 2,
    TRACE_STAGE3_TILE = 3,
    TRACE_STAGE4_TILE = 4,
    TRACE_STAGE5_TILE = 5,
};

__aicore__ inline void TracePhase(int32_t, int32_t)
{
}
} // namespace detail

template <bool kTaskDriven>
class FiveStageSoaKernel {
public:
    Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>>
        stage2MatmulObj;
    Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>>
        stage4MatmulObj;

    template <typename TilingData>
    __aicore__ inline void Init(GM_ADDR aGrid,
                                GM_ADDR w1Soa,
                                GM_ADDR w2All,
                                GM_ADDR qsTensor,
                                GM_ADDR qMuTensor,
                                GM_ADDR w3MatSoa,
                                GM_ADDR out,
                                GM_ADDR workspace,
                                const TilingData& tiling,
                                TPipe* pipeIn)
    {
        pipe = pipeIn;
        if (!InitSchedule(tiling)) {
            return;
        }

        aGridGm.SetGlobalBuffer((__gm__ int32_t*)aGrid, tiling.totalCoeff);
        w1SoaBase = reinterpret_cast<__gm__ int8_t*>(w1Soa);
        w2AllGm.SetGlobalBuffer((__gm__ int32_t*)w2All, tiling.totalCoeff);
        qsTensorGm.SetGlobalBuffer((__gm__ int32_t*)qsTensor, tiling.limbCount);
        qMuTensorGm.SetGlobalBuffer((__gm__ int32_t*)qMuTensor, tiling.limbCount);
        w3MatSoaBase = reinterpret_cast<__gm__ int8_t*>(w3MatSoa);
        outBase = reinterpret_cast<__gm__ int32_t*>(out);
        outGm.SetGlobalBuffer(outBase, static_cast<int64_t>(tiling.totalCoeff) * detail::CHUNK_COUNT);

        GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
        if (userWorkspace == nullptr) {
            schedule.active = false;
            return;
        }
        auto* workspaceBytes = reinterpret_cast<__gm__ uint8_t*>(userWorkspace);
        const uint64_t fullStage1Bytes =
            detail::AlignUp32(static_cast<uint64_t>(tiling.totalCoeff) * detail::CHUNK_COUNT * sizeof(int8_t));
        const uint64_t closureDataBytes = kTaskDriven
            ? (static_cast<uint64_t>(tiling.closureSlotCount) * static_cast<uint64_t>(tiling.closureSlotBytes))
            : fullStage1Bytes;
        const uint64_t closureMetaBytes = kTaskDriven
            ? (static_cast<uint64_t>(tiling.closureWorkspaceBytes) - closureDataBytes)
            : 0ULL;
        const uint64_t stage1Bytes = closureDataBytes + closureMetaBytes;
        const uint64_t stage2Bytes = kTaskDriven ? static_cast<uint64_t>(tiling.stage23WorkspaceBytes)
                                                 : detail::AlignUp32(static_cast<uint64_t>(tiling.totalCoeff) *
                                                                     detail::CHUNK_COUNT * sizeof(int32_t));
        const uint64_t stage3Bytes = kTaskDriven
            ? static_cast<uint64_t>(tiling.stage3WorkspaceBytes)
            : detail::AlignUp32(static_cast<uint64_t>(tiling.totalCoeff) * detail::CHUNK_COUNT * sizeof(int8_t));
        stage1WsBase = reinterpret_cast<__gm__ int8_t*>(workspaceBytes);
        closureReadyBase = reinterpret_cast<__gm__ int32_t*>(workspaceBytes + closureDataBytes);
        closureOwnerBase = reinterpret_cast<__gm__ int32_t*>(workspaceBytes + closureDataBytes + closureReadyBytes(tiling));
        stage2WsBase = reinterpret_cast<__gm__ int32_t*>(workspaceBytes + stage1Bytes);
        stage3WsBase = reinterpret_cast<__gm__ int8_t*>(workspaceBytes + stage1Bytes + stage2Bytes);
        stage4WsBase = reinterpret_cast<__gm__ int32_t*>(workspaceBytes + stage1Bytes + stage2Bytes + stage3Bytes);

        stage1WsGm.SetGlobalBuffer(stage1WsBase, static_cast<int64_t>(closureDataBytes));
        stage2WsGm.SetGlobalBuffer(stage2WsBase, static_cast<int64_t>(stage2Bytes / sizeof(int32_t)));
        stage3WsGm.SetGlobalBuffer(stage3WsBase, static_cast<int64_t>(stage3Bytes));
        stage4WsGm.SetGlobalBuffer(
            stage4WsBase,
            (static_cast<int64_t>(tiling.stage4SlotCount) * static_cast<int64_t>(tiling.stage4SlotBytes)) /
                static_cast<int64_t>(sizeof(int32_t)));
        // Keep hot boundary tensors resident in L2 and bypass one-shot streams.
        aGridGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        w2AllGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        qsTensorGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        qMuTensorGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        outGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        stage1WsGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        stage2WsGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        stage3WsGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        stage4WsGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);

        const uint32_t queueCapacity = static_cast<uint32_t>(tileCapacity);
        const uint32_t stage1InputCapacity = static_cast<uint32_t>(stage1InputTileCapacity);
        const uint32_t stage3ScratchCapacity = static_cast<uint32_t>(stage3TileCapacity);
        const uint32_t packedTileCapacity = static_cast<uint32_t>(packedTileCoeffCapacity);
        const uint32_t buf3Bytes = static_cast<uint32_t>(detail::Max3(
            stage1InputCapacity * static_cast<uint32_t>(sizeof(int16_t)),
            stage3ScratchCapacity * static_cast<uint32_t>(sizeof(int32_t)),
            static_cast<uint32_t>(schedule.n2) * static_cast<uint32_t>(sizeof(int32_t))));
        pipe->InitBuffer(chunkBuf, packedTileCapacity * detail::CHUNK_COUNT * sizeof(int32_t));
        pipe->InitBuffer(stage1OutQueue0, detail::STAGE1_QUEUE_NUM, queueCapacity * sizeof(int8_t));
        pipe->InitBuffer(stage1OutQueue1, detail::STAGE1_QUEUE_NUM, queueCapacity * sizeof(int8_t));
        pipe->InitBuffer(stage1OutQueue2, detail::STAGE1_QUEUE_NUM, queueCapacity * sizeof(int8_t));
        pipe->InitBuffer(stage1OutQueue3, detail::STAGE1_QUEUE_NUM, queueCapacity * sizeof(int8_t));
        pipe->InitBuffer(buf0, stage1InputCapacity * static_cast<uint32_t>(sizeof(int32_t)));
        pipe->InitBuffer(buf1, queueCapacity * sizeof(int32_t));
        pipe->InitBuffer(buf2, queueCapacity * sizeof(int32_t));
        pipe->InitBuffer(buf3, buf3Bytes);
        pipe->InitBuffer(buf4, stage3ScratchCapacity * sizeof(int32_t));
        pipe->InitBuffer(buf5, stage3ScratchCapacity * sizeof(int32_t));
        pipe->InitBuffer(buf6, stage3ScratchCapacity * sizeof(int32_t));
        pipe->InitBuffer(buf7, stage3ScratchCapacity * sizeof(int32_t));
        pipe->InitBuffer(buf8, stage3ScratchCapacity * sizeof(int32_t));
        pipe->InitBuffer(buf9, stage3ScratchCapacity * sizeof(int32_t));
        if (tiling.matmulTmpUbSize1 > 0) {
            pipe->InitBuffer(matmulTmpBuf1, static_cast<uint32_t>(tiling.matmulTmpUbSize1));
        }
        if (tiling.matmulTmpUbSize2 > 0) {
            pipe->InitBuffer(matmulTmpBuf2, static_cast<uint32_t>(tiling.matmulTmpUbSize2));
        }

        stage2CubeTiling = tiling.stage2_stage2CubeTilingDesc;
        stage4CubeTiling = tiling.stage4_stage4CubeTilingDesc;
        stage2CubeM = tiling.stage2_stage2CubeM;
        stage2CubeN = tiling.stage2_stage2CubeN;
        stage2CubeK = tiling.stage2_stage2CubeK;
        stage4CubeM = tiling.stage4_stage4CubeM;
        stage4CubeN = tiling.stage4_stage4CubeN;
        stage4CubeK = tiling.stage4_stage4CubeK;
        stage2MatmulTmpUbSize = tiling.matmulTmpUbSize1;
        stage4MatmulTmpUbSize = tiling.matmulTmpUbSize2;
        stage2MatmulObj.SetOrgShape(stage2CubeTiling.M, stage2CubeTiling.N, stage2CubeTiling.Ka, stage2CubeTiling.Kb);
        stage4MatmulObj.SetOrgShape(stage4CubeTiling.M, stage4CubeTiling.N, stage4CubeTiling.Ka, stage4CubeTiling.Kb);
        InitSharedClosureMetadata();
    }

    __aicore__ inline void Process()
    {
        if (!schedule.active) {
            return;
        }

        if constexpr (!kTaskDriven) {
            int32_t nextGlobalTileTask = schedule.globalTileTaskBegin;
            for (int32_t limbIdx = 0; limbIdx < schedule.closureTaskCount; ++limbIdx) {
                const int32_t limb = schedule.closureTaskBegin + limbIdx;
                Stage1WarmupLimb(limb);
                while (HasPendingGlobalTileTask(nextGlobalTileTask)) {
                    const TileRef tile = BuildTileRef(nextGlobalTileTask);
                    if (tile.limb != limb) {
                        break;
                    }
                    Stage2CubeTile(tile);
                    PipeBarrier<PIPE_ALL>();
                    Slot slot;
                    LoadSlot(slot, tile, 0);
                    slot.state = SlotState::READY_S3;
                    RunStage3ToReadyS4(slot);
                    slot.stage4Slot = 0;
                    RunStage4ToReadyS5(slot);
                    RunStage5AndClear(slot);
                    ++nextGlobalTileTask;
                }
            }
            return;
        }

        int32_t nextGlobalTileTask = schedule.globalTileTaskBegin;
        const int32_t closureTaskEnd = schedule.closureTaskBegin + schedule.closureTaskCount;
        for (int32_t closureTask = schedule.closureTaskBegin; closureTask < closureTaskEnd; ++closureTask) {
            ProduceAndPublishClosure(closureTask);
            if (!HasPendingGlobalTileTask(nextGlobalTileTask)) {
                schedule.active = false;
                return;
            }
            const TileRef firstTile = BuildTileRef(nextGlobalTileTask);
            if (firstTile.limb != closureTask) {
                schedule.active = false;
                return;
            }
            RunStage2345WavefrontForLimb(closureTask);
            nextGlobalTileTask += schedule.pipelineTilesPerLimb;
        }
        if (nextGlobalTileTask != (schedule.globalTileTaskBegin + schedule.globalTileTaskCount)) {
            schedule.active = false;
        }
    }

private:
    struct Schedule {
        int32_t closureTaskBegin = 0;
        int32_t closureTaskCount = 0;
        int32_t globalTileTaskBegin = 0;
        int32_t globalTileTaskCount = 0;
        int32_t totalLimb = 0;
        int32_t coeffPerLimb = 0;
        int32_t coreCount = 0;
        int32_t n1 = 0;
        int32_t n2 = 0;
        int32_t stage1TileNum = 0;
        int32_t stage1TileLength = 0;
        int32_t stage1LastTileLength = 0;
        int32_t stage1TilesPerLimb = 0;
        int32_t stage2RowTileNum = 0;
        int32_t stage2RowTileRows = 0;
        int32_t stage2RowTileLastRows = 0;
        int32_t stage2RowTilesPerLimb = 0;
        int32_t stage3RowTileNum = 0;
        int32_t stage3RowTileRows = 0;
        int32_t stage3RowTileLastRows = 0;
        int32_t stage3RowTilesPerLimb = 0;
        int32_t stage4RowTileNum = 0;
        int32_t stage4RowTileRows = 0;
        int32_t stage4RowTileLastRows = 0;
        int32_t stage4RowTilesPerLimb = 0;
        int32_t stage5RowTileNum = 0;
        int32_t stage5RowTileRows = 0;
        int32_t stage5RowTileLastRows = 0;
        int32_t stage5RowTilesPerLimb = 0;
        int32_t pipelineTileRows = 0;
        int32_t pipelineTileLastRows = 0;
        int32_t pipelineTilesPerLimb = 0;
        int32_t closureRingSize = 0;
        int32_t closureSlotCount = 0;
        int32_t closureSlotBytes = 0;
        int32_t closurePublishEpoch = 0;
        int32_t stage23RingSize = 0;
        int32_t stage23SlotCount = 0;
        int32_t stage23SlotBytes = 0;
        int32_t stage23SlotCoeffCount = 0;
        int32_t stage3SlotCount = 0;
        int32_t stage3SlotBytes = 0;
        int32_t stage4RingSize = 0;
        int32_t stage4SlotCount = 0;
        int32_t stage4SlotBytes = 0;
        bool active = false;
      };

    struct TileRef {
        int32_t globalTaskId = 0;
        int32_t limb = 0;
        int32_t tileInLimb = 0;
        int32_t rowBegin = 0;
        int32_t rowCount = 0;
        int32_t coeffOffset = 0;
        int32_t coeffLength = 0;
    };

    enum class SlotState : int32_t {
        EMPTY = 0,
        READY_S2 = 1,
        READY_S3 = 2,
        READY_S4 = 3,
        READY_S5 = 4,
    };

      struct Slot {
          bool valid = false;
          TileRef tile {};
          SlotState state = SlotState::EMPTY;
          int32_t stage23Slot = -1;
          int32_t stage3Slot = -1;
          int32_t stage4Slot = -1;
      };

    struct Stage5Pending {
        bool valid = false;
        TileRef tile {};
        int32_t stage4Slot = -1;
    };

    struct Stage5PendingQueue {
        Stage5Pending entries[detail::STAGE4_RING_MAX];
        int32_t head = 0;
        int32_t tail = 0;
        int32_t depth = 0;
    };

    struct Stage23ReadyQueue {
        Slot entries[detail::STAGE23_RING_MAX];
        int32_t head = 0;
        int32_t tail = 0;
        int32_t depth = 0;
    };

    struct Stage23FreeQueue {
        int32_t entries[detail::STAGE23_RING_MAX] = {0};
        int32_t head = 0;
        int32_t tail = 0;
        int32_t depth = 0;
    };

    struct ClosureSlotMeta {
        int32_t ownerLimb = -1;
        int32_t ready = 0;
    };


    template <typename TilingData>
    __aicore__ inline bool InitSchedule(const TilingData& tiling)
    {
        const int32_t coreId = static_cast<int32_t>(GetBlockIdx());
        if (coreId < 0 || coreId >= tiling.coreCount || coreId >= optiling::BAT_NTT_5STAGE_MAX_CORE) {
            return false;
        }

        schedule.totalLimb = tiling.limbCount;
        schedule.coeffPerLimb = tiling.stage1_coeffPerLimb;
        schedule.coreCount = tiling.coreCount;
        schedule.n1 = tiling.n1;
        schedule.n2 = tiling.n2;
        schedule.stage1TileNum = tiling.stage1_headTileNum;
        schedule.stage1TileLength = tiling.stage1_headTileLength;
        schedule.stage1LastTileLength = tiling.stage1_headLastTileLength;
        schedule.stage1TilesPerLimb = tiling.stage1_tilesPerLimb;
        schedule.stage2RowTileNum = tiling.stage2_rowTileNum;
        schedule.stage2RowTileRows = tiling.stage2_rowTileRows;
        schedule.stage2RowTileLastRows = tiling.stage2_rowTileLastRows;
        schedule.stage2RowTilesPerLimb = tiling.stage2_rowTilesPerLimb;
        schedule.stage3RowTileNum = tiling.stage3_rowTileNum;
        schedule.stage3RowTileRows = tiling.stage3_rowTileRows;
        schedule.stage3RowTileLastRows = tiling.stage3_rowTileLastRows;
        schedule.stage3RowTilesPerLimb = tiling.stage3_rowTilesPerLimb;
        schedule.stage4RowTileNum = tiling.stage4_rowTileNum;
        schedule.stage4RowTileRows = tiling.stage4_rowTileRows;
        schedule.stage4RowTileLastRows = tiling.stage4_rowTileLastRows;
        schedule.stage4RowTilesPerLimb = tiling.stage4_rowTilesPerLimb;
        schedule.stage5RowTileNum = tiling.stage5_rowTileNum;
        schedule.stage5RowTileRows = tiling.stage5_rowTileRows;
        schedule.stage5RowTileLastRows = tiling.stage5_rowTileLastRows;
        schedule.stage5RowTilesPerLimb = tiling.stage5_rowTilesPerLimb;
        schedule.pipelineTileRows = tiling.pipelineTileRows;
        schedule.pipelineTileLastRows = tiling.pipelineTileLastRows;
        schedule.pipelineTilesPerLimb = tiling.pipelineTilesPerLimb;
        schedule.closureRingSize = tiling.closureRingSize;
        schedule.closureSlotCount = tiling.closureSlotCount;
        schedule.closureSlotBytes = tiling.closureSlotBytes;
        schedule.closurePublishEpoch = tiling.closurePublishEpoch;
        schedule.stage23RingSize = tiling.stage23RingSize;
        schedule.stage23SlotCount = tiling.stage23SlotCount;
        schedule.stage23SlotBytes = tiling.stage23SlotBytes;
        schedule.stage23SlotCoeffCount = tiling.stage23SlotCoeffCount;
        schedule.stage3SlotCount = tiling.stage3SlotCount;
        schedule.stage3SlotBytes = tiling.stage3SlotBytes;
        schedule.stage4RingSize = tiling.stage4RingSize;
        schedule.stage4SlotCount = tiling.stage4SlotCount;
        schedule.stage4SlotBytes = tiling.stage4SlotBytes;

        if constexpr (kTaskDriven) {
            schedule.closureTaskBegin = tiling.stage1_coreClosureBegin[coreId];
            schedule.closureTaskCount = tiling.stage1_coreClosureCount[coreId];
            schedule.globalTileTaskBegin = tiling.stage2_coreGlobalTileBegin[coreId];
            schedule.globalTileTaskCount = tiling.stage2_coreGlobalTileCount[coreId];
            if (schedule.closureTaskBegin < 0 || schedule.closureTaskCount < 0 || schedule.globalTileTaskBegin < 0 ||
                schedule.globalTileTaskCount < 0) {
                return false;
            }
            if (schedule.closureTaskBegin + schedule.closureTaskCount > tiling.closureTaskCount ||
                schedule.globalTileTaskBegin + schedule.globalTileTaskCount > tiling.globalTileTaskCount) {
                return false;
            }
            if (schedule.pipelineTilesPerLimb <= 0) {
                return false;
            }
            if (schedule.globalTileTaskBegin != schedule.closureTaskBegin * schedule.pipelineTilesPerLimb ||
                schedule.globalTileTaskCount != schedule.closureTaskCount * schedule.pipelineTilesPerLimb) {
                return false;
            }
        } else {
            schedule.closureTaskBegin = tiling.stage1_coreClosureBegin[coreId];
            schedule.closureTaskCount = tiling.stage1_coreClosureCount[coreId];
            schedule.globalTileTaskBegin = schedule.closureTaskBegin * tiling.stage2_rowTilesPerLimb;
            schedule.globalTileTaskCount = schedule.closureTaskCount * tiling.stage2_rowTilesPerLimb;
        }

        const int32_t stage3LogicalTileCapacity =
            ((schedule.stage3RowTileRows > schedule.stage3RowTileLastRows) ? schedule.stage3RowTileRows : schedule.stage3RowTileLastRows) *
            schedule.n2;
        const int32_t stage3HalfTileRows =
            (((schedule.stage3RowTileRows > schedule.stage3RowTileLastRows) ? schedule.stage3RowTileRows : schedule.stage3RowTileLastRows) + 1) / 2;
        const int32_t stage5TileCapacityLocal =
            ((schedule.stage5RowTileRows > schedule.stage5RowTileLastRows) ? schedule.stage5RowTileRows : schedule.stage5RowTileLastRows) *
            schedule.n2;
        stage1InputTileCapacity =
            (schedule.stage1TileLength > schedule.stage1LastTileLength) ? schedule.stage1TileLength : schedule.stage1LastTileLength;
        stage3TileCapacity = stage3HalfTileRows * schedule.n2;
        stage5TileCapacity = stage5TileCapacityLocal;
        stage23InputCoeffCapacity = schedule.stage23SlotCoeffCount;
        packedTileCoeffCapacity = (stage5TileCapacity > stage23InputCoeffCapacity) ? stage5TileCapacity : stage23InputCoeffCapacity;
        tileCapacity = (stage1InputTileCapacity > stage3TileCapacity) ? stage1InputTileCapacity : stage3TileCapacity;

        const bool pipelineScheduleOk =
            (!kTaskDriven) ||
            (schedule.pipelineTileRows > 0 && schedule.pipelineTileLastRows > 0 && schedule.pipelineTilesPerLimb > 0);
        const bool assignedWorkOk = kTaskDriven ? (schedule.closureTaskCount > 0 || schedule.globalTileTaskCount > 0)
                                                : (schedule.closureTaskCount > 0);
        schedule.active =
            (assignedWorkOk && schedule.totalLimb > 0 && schedule.coeffPerLimb > 0 && schedule.n1 > 0 &&
             schedule.n2 > 0 && schedule.stage1TileNum >= 0 && schedule.stage1TileLength > 0 &&
             schedule.stage1LastTileLength > 0 && schedule.stage1TilesPerLimb > schedule.stage1TileNum &&
             schedule.stage2RowTileRows > 0 && schedule.stage2RowTileLastRows > 0 && schedule.stage2RowTilesPerLimb > 0 &&
             schedule.stage3RowTileRows > 0 && schedule.stage3RowTileLastRows > 0 && schedule.stage3RowTilesPerLimb > 0 &&
             schedule.stage4RowTileRows > 0 && schedule.stage4RowTileLastRows > 0 && schedule.stage4RowTilesPerLimb > 0 &&
               schedule.stage5RowTileRows > 0 && schedule.stage5RowTileLastRows > 0 && schedule.stage5RowTilesPerLimb > 0 &&
               pipelineScheduleOk && tileCapacity > 0 && schedule.closureRingSize > 0 &&
               schedule.closureSlotCount >= schedule.coreCount * schedule.closureRingSize &&
               schedule.closureSlotBytes > 0 && schedule.stage23RingSize > 0 &&
               schedule.stage23RingSize <= static_cast<int32_t>(detail::STAGE23_RING_MAX) &&
               schedule.stage23SlotCount >= schedule.coreCount * schedule.stage23RingSize &&
               schedule.stage23SlotBytes > 0 && schedule.stage23SlotCoeffCount >= stage3LogicalTileCapacity &&
               stage3TileCapacity > 0 &&
               stage3LogicalTileCapacity >= stage3TileCapacity &&
               schedule.stage3SlotCount >= schedule.coreCount &&
               (schedule.stage3SlotCount % schedule.coreCount) == 0 &&
               schedule.stage3SlotBytes > 0 && schedule.stage4RingSize > 0 &&
               schedule.stage4RingSize <= static_cast<int32_t>(detail::STAGE4_RING_MAX) &&
               schedule.stage4SlotCount >= schedule.coreCount * schedule.stage4RingSize && schedule.stage4SlotBytes > 0 &&
               (schedule.stage1TileLength % schedule.n2) == 0 &&
               (schedule.stage1LastTileLength % schedule.n2) == 0);
        return schedule.active;
    }

    __aicore__ inline TileRef BuildTileRef(int32_t globalTaskId) const
    {
        TileRef tile;
        tile.globalTaskId = globalTaskId;
        tile.limb = globalTaskId / schedule.pipelineTilesPerLimb;
        tile.tileInLimb = globalTaskId % schedule.pipelineTilesPerLimb;
        if (tile.tileInLimb < schedule.pipelineTilesPerLimb - 1) {
            tile.rowBegin = tile.tileInLimb * schedule.pipelineTileRows;
            tile.rowCount = schedule.pipelineTileRows;
        } else {
            tile.rowBegin = (schedule.pipelineTilesPerLimb - 1) * schedule.pipelineTileRows;
            tile.rowCount = schedule.pipelineTileLastRows;
        }
        tile.coeffOffset = tile.rowBegin * schedule.n2;
        tile.coeffLength = tile.rowCount * schedule.n2;
        return tile;
    }

    __aicore__ inline int32_t ClosureWorkspaceLocalIndex(int32_t limb) const
    {
        if constexpr (!kTaskDriven) {
            return limb;
        }
        if (schedule.closureRingSize <= 0) {
            return 0;
        }
        return (limb - schedule.closureTaskBegin) % schedule.closureRingSize;
    }

    __aicore__ inline int32_t ClosureWorkspaceSlotIndex(int32_t limb) const
    {
        if constexpr (!kTaskDriven) {
            return limb;
        }
        const int32_t coreId = static_cast<int32_t>(GetBlockIdx());
        return coreId * schedule.closureRingSize + ClosureWorkspaceLocalIndex(limb);
    }

    __aicore__ inline int64_t ClosureWorkspaceBaseOffsetBySlot(int32_t slot) const
    {
        return static_cast<int64_t>(slot) * schedule.coeffPerLimb * detail::CHUNK_COUNT;
    }

    __aicore__ inline int64_t ClosureWorkspaceBaseOffset(int32_t limb) const
    {
        return ClosureWorkspaceBaseOffsetBySlot(ClosureWorkspaceSlotIndex(limb));
    }

    __aicore__ inline int32_t Stage2WorkspaceSlotIndex(int32_t localSlot) const
    {
        const int32_t coreId = static_cast<int32_t>(GetBlockIdx());
        return coreId * schedule.stage23RingSize + localSlot;
    }

    __aicore__ inline int64_t Stage2WorkspaceBaseOffset(int32_t localSlot) const
    {
        return static_cast<int64_t>(Stage2WorkspaceSlotIndex(localSlot)) *
               (static_cast<int64_t>(schedule.stage23SlotBytes) / static_cast<int64_t>(sizeof(int32_t)));
    }

    __aicore__ inline int32_t Stage3WorkspaceSlotIndex(int32_t localSlot) const
    {
        const int32_t coreId = static_cast<int32_t>(GetBlockIdx());
        const int32_t slotsPerCore = schedule.stage3SlotCount / schedule.coreCount;
        return coreId * slotsPerCore + localSlot;
    }

    __aicore__ inline int64_t Stage3WorkspaceBaseOffset(int32_t localSlot) const
    {
        return static_cast<int64_t>(Stage3WorkspaceSlotIndex(localSlot)) * schedule.stage3SlotBytes;
    }

    __aicore__ inline int32_t Stage4WorkspaceSlotIndex(int32_t localSlot) const
    {
        const int32_t coreId = static_cast<int32_t>(GetBlockIdx());
        return coreId * schedule.stage4RingSize + localSlot;
    }

    __aicore__ inline int64_t Stage4WorkspaceBaseOffset(int32_t localSlot) const
    {
        return static_cast<int64_t>(Stage4WorkspaceSlotIndex(localSlot)) *
               (static_cast<int64_t>(schedule.stage4SlotBytes) / static_cast<int64_t>(sizeof(int32_t)));
    }

    __aicore__ inline int32_t ResolveStage4Slot(const Slot& slot) const
    {
        if (slot.stage4Slot >= 0) {
            return slot.stage4Slot;
        }
        if (schedule.stage4RingSize <= 0) {
            return 0;
        }
        if (slot.stage3Slot >= 0) {
            return slot.stage3Slot % schedule.stage4RingSize;
        }
        return 0;
    }

    template <typename TilingData>
    __aicore__ inline uint64_t closureReadyBytes(const TilingData& tiling) const
    {
        return detail::AlignUp32(static_cast<uint64_t>(tiling.closureSlotCount) * sizeof(int32_t));
    }

    template <typename TilingData>
    __aicore__ inline uint64_t closureOwnerBytes(const TilingData& tiling) const
    {
        return detail::AlignUp32(static_cast<uint64_t>(tiling.closureSlotCount) * sizeof(int32_t));
    }

    __aicore__ inline void InitSharedClosureMetadata()
    {
        if constexpr (!kTaskDriven) {
            return;
        }
        if (schedule.closureRingSize <= 0 || schedule.closurePublishEpoch <= 0 || schedule.coreCount <= 0) {
            return;
        }
        const int32_t coreId = static_cast<int32_t>(GetBlockIdx());
        if (coreId < 0) {
            return;
        }
        const int32_t slotBase = coreId * schedule.closureRingSize;
        for (int32_t localSlot = 0; localSlot < schedule.closureRingSize; ++localSlot) {
            const int32_t slot = slotBase + localSlot;
            closureReady(slot) = 0;
            closureOwner(slot) = -1;
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline __gm__ volatile int32_t& closureReady(int32_t slot) const
    {
        return reinterpret_cast<__gm__ volatile int32_t*>(closureReadyBase)[slot];
    }

    __aicore__ inline __gm__ volatile int32_t& closureOwner(int32_t slot) const
    {
        return reinterpret_cast<__gm__ volatile int32_t*>(closureOwnerBase)[slot];
    }

    __aicore__ inline bool CheckTaskRange(int32_t taskBegin,
                                          int32_t taskCount,
                                          int32_t expectedTaskBegin,
                                          int32_t expectedTaskCount) const
    {
        return taskBegin == expectedTaskBegin && taskCount == expectedTaskCount;
    }

    __aicore__ inline bool HasPendingClosureTask(int32_t nextClosureTask) const
    {
        return nextClosureTask < (schedule.closureTaskBegin + schedule.closureTaskCount);
    }

    __aicore__ inline bool HasPendingGlobalTileTask(int32_t nextGlobalTileTask) const
    {
        return nextGlobalTileTask < (schedule.globalTileTaskBegin + schedule.globalTileTaskCount);
    }

    __aicore__ inline bool HasInFlightTileSlot(const Slot& slot0, const Slot& slot1) const
    {
        return slot0.valid || slot1.valid;
    }

    __aicore__ inline int32_t ClosureRingSlotForLimb(int32_t limb) const
    {
        return ClosureWorkspaceSlotIndex(limb);
    }

    __aicore__ inline int32_t LastGlobalTaskForLimb(int32_t limb) const
    {
        return (limb + 1) * schedule.pipelineTilesPerLimb - 1;
    }

    __aicore__ inline bool HasUnlaunchedStage2TaskForLimb(int32_t nextGlobalTileTask, int32_t limb) const
    {
        return nextGlobalTileTask <= LastGlobalTaskForLimb(limb);
    }

    __aicore__ inline bool SlotStillNeedsClosureRead(const Slot& slot, int32_t limb) const
    {
        return slot.valid && slot.tile.limb == limb && slot.state == SlotState::READY_S2;
    }

    __aicore__ inline bool CanReuseClosureSlot(int32_t slot,
                                               int32_t nextGlobalTileTask,
                                               const Slot& slot0,
                                               const Slot& slot1) const
    {
        // V2 only reuses slots that belong to the current core's local ring.
        if (closureReady(slot) != schedule.closurePublishEpoch) {
            return true;
        }
        const int32_t ownerLimb = closureOwner(slot);
        if (ownerLimb < 0) {
            return true;
        }
        if (HasUnlaunchedStage2TaskForLimb(nextGlobalTileTask, ownerLimb)) {
            return false;
        }
        return !SlotStillNeedsClosureRead(slot0, ownerLimb) && !SlotStillNeedsClosureRead(slot1, ownerLimb);
    }

    __aicore__ inline bool IsClosureReadyForLimb(int32_t limb) const
    {
        if constexpr (!kTaskDriven) {
            return true;
        }
        if (schedule.closureRingSize <= 0) {
            return false;
        }
        const int32_t slot = ClosureRingSlotForLimb(limb);
        return closureReady(slot) == schedule.closurePublishEpoch && closureOwner(slot) == limb;
    }

    __aicore__ inline bool CanPublishClosure(int32_t closureTask,
                                             int32_t nextGlobalTileTask,
                                             const Slot& slot0,
                                             const Slot& slot1) const
    {
        if constexpr (!kTaskDriven) {
            return false;
        }
        if (schedule.pipelineTilesPerLimb <= 0 || schedule.closureRingSize <= 0) {
            return false;
        }
        const int32_t slot = ClosureRingSlotForLimb(closureTask);
        return CanReuseClosureSlot(slot, nextGlobalTileTask, slot0, slot1);
    }

    __aicore__ inline void ProduceAndPublishClosure(int32_t closureTask)
    {
        const int32_t slot = ClosureRingSlotForLimb(closureTask);
        detail::TracePhase(detail::TRACE_PUBLISH_CLOSURE, closureTask);
        closureReady(slot) = 0;
        closureOwner(slot) = -1;
        PipeBarrier<PIPE_ALL>();
        Stage1WarmupLimb(closureTask);
        PipeBarrier<PIPE_ALL>();
        closureOwner(slot) = closureTask;
        PipeBarrier<PIPE_ALL>();
        closureReady(slot) = schedule.closurePublishEpoch;
    }

    __aicore__ inline void NoteStage2LimbConsumed(int32_t limb)
    {
        if constexpr (!kTaskDriven) {
            return;
        }
        if (schedule.closureRingSize <= 0) {
            return;
        }
        const int32_t slot = ClosureRingSlotForLimb(limb);
        if (closureOwner(slot) != limb || closureReady(slot) != schedule.closurePublishEpoch) {
            schedule.active = false;
        }
    }

    __aicore__ inline void NoteStage2Consumed(const TileRef& tile)
    {
        NoteStage2LimbConsumed(tile.limb);
    }

    __aicore__ inline bool TryLaunchNextTile(int32_t& nextGlobalTileTask, Slot& slot, int32_t stage3Slot)
    {
        if (!HasPendingGlobalTileTask(nextGlobalTileTask) || slot.valid) {
            return false;
        }
        const TileRef tile = BuildTileRef(nextGlobalTileTask);
        if constexpr (kTaskDriven) {
            if (!IsClosureReadyForLimb(tile.limb)) {
                return false;
            }
        }
        LoadSlot(slot, tile, stage3Slot);
        ++nextGlobalTileTask;
        return true;
    }

    __aicore__ inline bool AdvanceSlotToNextStage(Slot& slot)
    {
        if (!slot.valid) {
            return false;
        }
        switch (slot.state) {
            case SlotState::READY_S2:
                detail::TracePhase(detail::TRACE_STAGE2_TILE, slot.tile.globalTaskId);
                Stage2CubeTile(slot.tile);
                slot.state = SlotState::READY_S3;
                NoteStage2Consumed(slot.tile);
                PipeBarrier<PIPE_ALL>();
                return true;
            case SlotState::READY_S3:
                detail::TracePhase(detail::TRACE_STAGE3_TILE, slot.tile.globalTaskId);
                Stage3FusedTile(slot);
                slot.state = SlotState::READY_S4;
                PipeBarrier<PIPE_ALL>();
                return true;
            case SlotState::READY_S4:
                detail::TracePhase(detail::TRACE_STAGE4_TILE, slot.tile.globalTaskId);
                slot.stage4Slot = ResolveStage4Slot(slot);
                Stage4CubeTile(slot);
                slot.state = SlotState::READY_S5;
                PipeBarrier<PIPE_ALL>();
                return true;
            case SlotState::READY_S5:
                detail::TracePhase(detail::TRACE_STAGE5_TILE, slot.tile.globalTaskId);
                Stage5ComposeTile(slot);
                ClearSlot(slot);
                PipeBarrier<PIPE_ALL>();
                return true;
            default:
                return false;
        }
    }

    __aicore__ inline bool AdvanceSteadyStateTile(int32_t& nextGlobalTileTask, Slot& slot0, Slot& slot1)
    {
        if (TryLaunchNextTile(nextGlobalTileTask, slot0, 0)) {
            return true;
        }
        if (AdvanceSlotToNextStage(slot0)) {
            return true;
        }
        if (TryLaunchNextTile(nextGlobalTileTask, slot1, 1)) {
            return true;
        }
        if (AdvanceSlotToNextStage(slot1)) {
            return true;
        }
        return false;
    }

    __aicore__ inline void DrainInFlightTile(Slot& slot0, Slot& slot1)
    {
        if (AdvanceSlotToNextStage(slot0)) {
            return;
        }
        (void)AdvanceSlotToNextStage(slot1);
    }

    __aicore__ inline void LoadSlot(Slot& slot, const TileRef& tile, int32_t stage3Slot)
    {
        LoadSlot(slot, tile, -1, stage3Slot);
    }

    __aicore__ inline void LoadSlot(Slot& slot, const TileRef& tile, int32_t stage23Slot, int32_t stage3Slot)
    {
        slot.valid = true;
        slot.tile = tile;
        slot.state = SlotState::READY_S2;
        slot.stage23Slot = stage23Slot;
        slot.stage3Slot = stage3Slot;
        slot.stage4Slot = -1;
    }

    __aicore__ inline void ClearSlot(Slot& slot)
    {
        slot.valid = false;
        slot.tile = {};
        slot.state = SlotState::EMPTY;
        slot.stage23Slot = -1;
        slot.stage3Slot = -1;
        slot.stage4Slot = -1;
    }

    __aicore__ inline void RunA2(Slot& slot)
    {
        detail::TracePhase(detail::TRACE_STAGE2_TILE, slot.tile.globalTaskId);
        Stage2CubeTile(slot.tile, slot.stage23Slot);
        slot.state = SlotState::READY_S3;
        NoteStage2Consumed(slot.tile);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void RunStage3ToReadyS4(Slot& slot)
    {
        detail::TracePhase(detail::TRACE_STAGE3_TILE, slot.tile.globalTaskId);
        Stage3FusedTile(slot);
        slot.state = SlotState::READY_S4;
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void RunStage4ToReadyS5(Slot& slot)
    {
        detail::TracePhase(detail::TRACE_STAGE4_TILE, slot.tile.globalTaskId);
        Stage4CubeTile(slot);
        slot.state = SlotState::READY_S5;
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void RunStage5AndClear(Slot& slot)
    {
        detail::TracePhase(detail::TRACE_STAGE5_TILE, slot.tile.globalTaskId);
        Stage5ComposeTile(slot);
        ClearSlot(slot);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void DrainOldestStage5Pending(Stage5PendingQueue& queue)
    {
        if (queue.depth <= 0) {
            return;
        }
        const Stage5Pending& pending = queue.entries[queue.head];
        detail::TracePhase(detail::TRACE_STAGE5_TILE, pending.tile.globalTaskId);
        Stage5ComposeTile(pending.tile, pending.stage4Slot);
        PipeBarrier<PIPE_ALL>();
        queue.entries[queue.head] = {};
        queue.head = (queue.head + 1) % schedule.stage4RingSize;
        --queue.depth;
    }

    __aicore__ inline int32_t ReserveStage4Slot(Stage5PendingQueue& queue)
    {
        if (queue.depth >= schedule.stage4RingSize) {
            DrainOldestStage5Pending(queue);
        }
        return queue.tail;
    }

    __aicore__ inline void PublishStage5Pending(Stage5PendingQueue& queue, const Slot& slot)
    {
        queue.entries[queue.tail].valid = true;
        queue.entries[queue.tail].tile = slot.tile;
        queue.entries[queue.tail].stage4Slot = slot.stage4Slot;
        queue.tail = (queue.tail + 1) % schedule.stage4RingSize;
        ++queue.depth;
    }

    __aicore__ inline void DrainStage5PendingQueue(Stage5PendingQueue& queue)
    {
        while (queue.depth > 0) {
            DrainOldestStage5Pending(queue);
        }
    }

    __aicore__ inline void PushStage23Ready(Stage23ReadyQueue& queue, const Slot& slot)
    {
        queue.entries[queue.tail] = slot;
        queue.tail = (queue.tail + 1) % schedule.stage23RingSize;
        ++queue.depth;
    }

    __aicore__ inline Slot PopStage23Ready(Stage23ReadyQueue& queue)
    {
        Slot slot = queue.entries[queue.head];
        queue.entries[queue.head] = {};
        queue.head = (queue.head + 1) % schedule.stage23RingSize;
        --queue.depth;
        return slot;
    }

    __aicore__ inline void PushFreeStage23Slot(Stage23FreeQueue& queue, int32_t slot)
    {
        queue.entries[queue.tail] = slot;
        queue.tail = (queue.tail + 1) % schedule.stage23RingSize;
        ++queue.depth;
    }

    __aicore__ inline int32_t PopFreeStage23Slot(Stage23FreeQueue& queue)
    {
        const int32_t slot = queue.entries[queue.head];
        queue.head = (queue.head + 1) % schedule.stage23RingSize;
        --queue.depth;
        return slot;
    }

    __aicore__ inline void InitStage23FreeQueue(Stage23FreeQueue& queue)
    {
        for (int32_t localSlot = 0; localSlot < schedule.stage23RingSize; ++localSlot) {
            PushFreeStage23Slot(queue, localSlot);
        }
    }

    __aicore__ inline bool TryProduceStage23Tile(int32_t& nextGlobalTaskId,
                                                 int32_t globalTaskEnd,
                                                 Stage23FreeQueue& freeQueue,
                                                 Stage23ReadyQueue& readyQueue)
    {
        if (nextGlobalTaskId >= globalTaskEnd || freeQueue.depth <= 0) {
            return false;
        }
        Slot slot;
        LoadSlot(slot, BuildTileRef(nextGlobalTaskId), PopFreeStage23Slot(freeQueue), -1);
        RunA2(slot);
        PushStage23Ready(readyQueue, slot);
        ++nextGlobalTaskId;
        return true;
    }

    __aicore__ inline void RunStage2345WavefrontForLimb(int32_t limb)
    {
        Stage23ReadyQueue readyQueue {};
        Stage23FreeQueue freeQueue {};
        InitStage23FreeQueue(freeQueue);
        const int32_t globalTaskBegin = limb * schedule.pipelineTilesPerLimb;
        const int32_t globalTaskEnd = globalTaskBegin + schedule.pipelineTilesPerLimb;
        int32_t nextGlobalTaskId = globalTaskBegin;
        if (globalTaskBegin >= globalTaskEnd) {
            return;
        }

        while (readyQueue.depth > 0 || nextGlobalTaskId < globalTaskEnd) {
            while (readyQueue.depth < schedule.stage23RingSize && nextGlobalTaskId < globalTaskEnd && freeQueue.depth > 0) {
                (void)TryProduceStage23Tile(nextGlobalTaskId, globalTaskEnd, freeQueue, readyQueue);
            }
            if (readyQueue.depth <= 0) {
                schedule.active = false;
                return;
            }

            Slot current = PopStage23Ready(readyQueue);
            current.stage3Slot = 0;
            detail::TracePhase(detail::TRACE_STAGE3_TILE, current.tile.globalTaskId);
            Stage3FusedTile(current);
            PushFreeStage23Slot(freeQueue, current.stage23Slot);
        }
        detail::TracePhase(detail::TRACE_STAGE4_TILE, globalTaskBegin);
        Stage4CubeLimb(limb);
        PipeBarrier<PIPE_ALL>();
        for (int32_t globalTaskId = globalTaskBegin; globalTaskId < globalTaskEnd; ++globalTaskId) {
            const TileRef tile = BuildTileRef(globalTaskId);
            detail::TracePhase(detail::TRACE_STAGE5_TILE, tile.globalTaskId);
            Stage5ComposeTile(tile, 0);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void RunStage345WavefrontForLimb(int32_t limb)
    {
        Stage5PendingQueue stage5Queue {};
        Slot older;
        Slot newer;
        const int32_t globalTaskBegin = limb * schedule.pipelineTilesPerLimb;
        const int32_t globalTaskEnd = globalTaskBegin + schedule.pipelineTilesPerLimb;
        if (globalTaskBegin >= globalTaskEnd) {
            return;
        }

        LoadSlot(older, BuildTileRef(globalTaskBegin), 0);
        older.state = SlotState::READY_S3;
        if (globalTaskBegin + 1 < globalTaskEnd) {
            RunStage3ToReadyS4(older);
        }
        for (int32_t globalTaskId = globalTaskBegin + 1; globalTaskId < globalTaskEnd; ++globalTaskId) {
            LoadSlot(newer, BuildTileRef(globalTaskId), 1 - older.stage3Slot);
            newer.state = SlotState::READY_S3;
            older.stage4Slot = ReserveStage4Slot(stage5Queue);
            RunW34(newer, older);
            PublishStage5Pending(stage5Queue, older);
            older = newer;
            newer = {};
        }
        if (older.valid) {
            if (older.state == SlotState::READY_S3) {
                RunStage3ToReadyS4(older);
            }
            older.stage4Slot = ReserveStage4Slot(stage5Queue);
            RunStage4ToReadyS5(older);
            PublishStage5Pending(stage5Queue, older);
        }
        DrainStage5PendingQueue(stage5Queue);
    }

    __aicore__ inline void RunA3(Slot& slot)
    {
        RunStage3ToReadyS4(slot);
        slot.stage4Slot = ResolveStage4Slot(slot);
        RunStage4ToReadyS5(slot);
        RunStage5AndClear(slot);
    }

    __aicore__ inline void RunA4(Slot& slot)
    {
        slot.stage4Slot = ResolveStage4Slot(slot);
        RunStage4ToReadyS5(slot);
    }

    __aicore__ inline void RunA5(Slot& slot)
    {
        RunStage5AndClear(slot);
    }

    __aicore__ inline void RunW23(Slot& s2Slot, Slot& s3Slot)
    {
        detail::TracePhase(detail::TRACE_STAGE2_TILE, s2Slot.tile.globalTaskId);
        Stage2CubeTile(s2Slot.tile);
        s2Slot.state = SlotState::READY_S3;
        NoteStage2Consumed(s2Slot.tile);
        RunStage3ToReadyS4(s3Slot);
        s3Slot.stage4Slot = ResolveStage4Slot(s3Slot);
        RunStage4ToReadyS5(s3Slot);
        RunStage5AndClear(s3Slot);
    }

    __aicore__ inline void RunW34(Slot& s3Slot, Slot& s4Slot)
    {
        Stage3FusedTile(s3Slot);
        s3Slot.state = SlotState::READY_S4;
        PipeBarrier<PIPE_ALL>();
        s4Slot.stage4Slot = ResolveStage4Slot(s4Slot);
        Stage4CubeTile(s4Slot);
        s4Slot.state = SlotState::READY_S5;
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void RunW45(Slot& s4Slot, Slot& s5Slot)
    {
        s4Slot.stage4Slot = ResolveStage4Slot(s4Slot);
        Stage4CubeTile(s4Slot);
        s4Slot.state = SlotState::READY_S5;
        PipeBarrier<PIPE_ALL>();
        RunStage5AndClear(s5Slot);
    }

    __aicore__ inline void RunTileWavefront(int32_t globalTaskBegin, int32_t globalTaskCount)
    {
        Slot slot0;
        Slot slot1;
        int32_t globalTaskId = globalTaskBegin;
        const int32_t globalTaskEnd = globalTaskBegin + globalTaskCount;

        while (globalTaskId + 1 < globalTaskEnd) {
            LoadSlot(slot0, BuildTileRef(globalTaskId), 0);
            RunA2(slot0);

            LoadSlot(slot1, BuildTileRef(globalTaskId + 1), 1);
            RunW23(slot1, slot0);
            RunW34(slot1, slot0);
            RunW45(slot1, slot0);
            RunA5(slot1);
            globalTaskId += 2;
        }

        if (globalTaskId < globalTaskEnd) {
            LoadSlot(slot0, BuildTileRef(globalTaskId), 0);
            RunA2(slot0);
            RunA3(slot0);
            RunA4(slot0);
            RunA5(slot0);
        }
    }

    __aicore__ inline void AddModInplace(LocalTensor<int32_t> dst,
                                         LocalTensor<int32_t> addend,
                                         LocalTensor<int32_t> mask,
                                         int32_t q,
                                         uint32_t length)
    {
        Add(dst, dst, addend, length);
        Adds(dst, dst, -q, length);
        ShiftRight(mask, dst, static_cast<int32_t>(31), length);
        Muls(mask, mask, q, length);
        Sub(dst, dst, mask, length);
    }

    __aicore__ inline void AddSignedChunkModInplace(LocalTensor<int32_t> dst,
                                                    LocalTensor<int32_t> addend,
                                                    LocalTensor<int32_t> scratch,
                                                    LocalTensor<int32_t> mask,
                                                    int32_t q,
                                                    uint32_t length)
    {
        Add(dst, dst, addend, length);
        ShiftRight(mask, dst, static_cast<int32_t>(31), length);
        Muls(mask, mask, q, length);
        Sub(dst, dst, mask, length);

        Adds(scratch, dst, -q, length);
        ShiftRight(mask, scratch, static_cast<int32_t>(31), length);
        Muls(mask, mask, q, length);
        Sub(dst, scratch, mask, length);
    }

    __aicore__ inline void DoubleModInplace(LocalTensor<int32_t> dst,
                                            LocalTensor<int32_t> scratch,
                                            LocalTensor<int32_t> mask,
                                            int32_t q,
                                            uint32_t length)
    {
        Add(scratch, dst, dst, length);
        Adds(scratch, scratch, -q, length);
        ShiftRight(mask, scratch, static_cast<int32_t>(31), length);
        Muls(mask, mask, q, length);
        Sub(dst, scratch, mask, length);
    }

    __aicore__ inline void NormalizeChunkToMod(LocalTensor<int32_t> dst,
                                               LocalTensor<int32_t> src,
                                               LocalTensor<int32_t> mask,
                                               int32_t q,
                                               uint32_t length)
    {
        Adds(dst, src, static_cast<int32_t>(0), length);
        ShiftRight(mask, dst, static_cast<int32_t>(31), length);
        Muls(mask, mask, q, length);
        Sub(dst, dst, mask, length);
    }

    __aicore__ inline void MulBasisModInplace(LocalTensor<int32_t> dst,
                                              LocalTensor<int32_t> scratch,
                                              LocalTensor<int32_t> mask,
                                              int32_t q,
                                              uint32_t length)
    {
        for (int32_t i = 0; i < 8; ++i) {
            DoubleModInplace(dst, scratch, mask, q, length);
        }
    }

    __aicore__ inline void U32Lo8Local(LocalTensor<int32_t> out, LocalTensor<int32_t> in, uint32_t length)
    {
        auto inU32 = in.template ReinterpretCast<uint32_t>();
        auto outU32 = out.template ReinterpretCast<uint32_t>();
        ShiftLeft(outU32, inU32, static_cast<uint32_t>(24), length);
        ShiftRight(outU32, outU32, static_cast<uint32_t>(24), length);
    }

    __aicore__ inline void PackI32ToBalancedWord32Local(LocalTensor<int32_t> packedWords,
                                                        LocalTensor<int32_t> values,
                                                        LocalTensor<int32_t> scratch,
                                                        uint32_t length)
    {
        U32Lo8Local(packedWords, values, length);
        for (uint32_t chunk = 1; chunk < detail::CHUNK_COUNT; ++chunk) {
            Adds(values, values, static_cast<int32_t>(128), length);
            ShiftRight(values, values, static_cast<int32_t>(8), length);
            U32Lo8Local(scratch, values, length);
            auto scratchU32 = scratch.template ReinterpretCast<uint32_t>();
            ShiftLeft(scratchU32, scratchU32, static_cast<uint32_t>(chunk * 8U), length);
            Add(packedWords, packedWords, scratch, length);
        }
    }

    __aicore__ inline void PackI32ToBalancedWord32Local(LocalTensor<int32_t> packedWords,
                                                        LocalTensor<int32_t> values,
                                                        LocalTensor<int32_t> work,
                                                        LocalTensor<int32_t> scratch,
                                                        uint32_t length)
    {
        U32Lo8Local(packedWords, values, length);
        Adds(work, values, static_cast<int32_t>(128), length);
        ShiftRight(work, work, static_cast<int32_t>(8), length);
        for (uint32_t chunk = 1; chunk < detail::CHUNK_COUNT; ++chunk) {
            U32Lo8Local(scratch, work, length);
            auto scratchU32 = scratch.template ReinterpretCast<uint32_t>();
            ShiftLeft(scratchU32, scratchU32, static_cast<uint32_t>(chunk * 8U), length);
            Add(packedWords, packedWords, scratch, length);
            if (chunk + 1U < detail::CHUNK_COUNT) {
                Adds(work, work, static_cast<int32_t>(128), length);
                ShiftRight(work, work, static_cast<int32_t>(8), length);
            }
        }
    }

    __aicore__ inline void Stage1StorePackedByteLane(LocalTensor<int8_t> out,
                                                     LocalTensor<int32_t> packed,
                                                     LocalTensor<int32_t> scratch,
                                                     LocalTensor<int16_t> tmp16,
                                                     uint32_t byteShift,
                                                     uint32_t length)
    {
        const int32_t shiftLeftBits = static_cast<int32_t>(24U - byteShift);
        if (shiftLeftBits > 0) {
            ShiftLeft(scratch, packed, shiftLeftBits, length);
            ShiftRight(scratch, scratch, static_cast<int32_t>(24), length);
        } else {
            ShiftRight(scratch, packed, static_cast<int32_t>(24), length);
        }
        Cast(tmp16, scratch, RoundMode::CAST_NONE, length);

        constexpr int32_t kMask = 16;
        const uint8_t repeat = static_cast<uint8_t>(length / static_cast<uint32_t>(kMask * 2));
        const UnaryRepeatParams repeatParams = {1, 1, 1, 2};
        auto tmp16Hi = tmp16[static_cast<uint32_t>(kMask)];
        CastDeq<int8_t, int16_t, true, false, false>(out, tmp16, kMask, repeat, repeatParams);
        CastDeq<int8_t, int16_t, true, false, true>(out, tmp16Hi, kMask, repeat, repeatParams);
    }

    __aicore__ inline void CopyOutStage1LaneBulk(int32_t limb,
                                                  int32_t lane,
                                                  int32_t rowBegin,
                                                  int32_t rowCount,
                                                  LocalTensor<int8_t> laneData)
    {
        const int64_t baseOffset = ClosureWorkspaceBaseOffset(limb);
        const int64_t planeBase = baseOffset + static_cast<int64_t>(lane) * schedule.coeffPerLimb;
        const int64_t dstOffset = planeBase + static_cast<int64_t>(rowBegin) * schedule.n2;
        const DataCopyExtParams copyParams {
            static_cast<uint16_t>(rowCount),
            static_cast<uint32_t>(schedule.n2),
            0U,
            0U,
            0U
        };
        DataCopyPad(stage1WsGm[dstOffset], laneData, copyParams);
    }

    __aicore__ inline void Stage1WarmupLimb(int32_t limb)
    {
        auto in = buf0.Get<int32_t>();
        auto packed = buf1.Get<int32_t>();
        auto scratch = buf2.Get<int32_t>();
        auto tmp16 = buf3.Get<int16_t>();
        const int64_t limbBase = static_cast<int64_t>(limb) * schedule.coeffPerLimb;
        const float deqScale = 1.0f;
        const int16_t deqOffset = 0;
        const bool signMode = true;
        SetDeqScale(deqScale, deqOffset, signMode);
        int32_t tileOffset = 0;
        for (int32_t i = 0; i < schedule.stage1TileNum; ++i) {
            DataCopy(in, aGridGm[limbBase + tileOffset], schedule.stage1TileLength);
            detail::SyncHardEvent<AscendC::HardEvent::MTE2_V>();
            PackI32ToBalancedWord32Local(packed, in, scratch, static_cast<uint32_t>(schedule.stage1TileLength));
            auto lane0 = stage1OutQueue0.AllocTensor<int8_t>();
            auto lane1 = stage1OutQueue1.AllocTensor<int8_t>();
            auto lane2 = stage1OutQueue2.AllocTensor<int8_t>();
            auto lane3 = stage1OutQueue3.AllocTensor<int8_t>();
            Stage1StorePackedByteLane(lane0, packed, scratch, tmp16, 0U, static_cast<uint32_t>(schedule.stage1TileLength));
            Stage1StorePackedByteLane(lane1, packed, scratch, tmp16, 8U, static_cast<uint32_t>(schedule.stage1TileLength));
            Stage1StorePackedByteLane(lane2, packed, scratch, tmp16, 16U, static_cast<uint32_t>(schedule.stage1TileLength));
            Stage1StorePackedByteLane(lane3, packed, scratch, tmp16, 24U, static_cast<uint32_t>(schedule.stage1TileLength));
            stage1OutQueue0.EnQue(lane0);
            stage1OutQueue1.EnQue(lane1);
            stage1OutQueue2.EnQue(lane2);
            stage1OutQueue3.EnQue(lane3);

            const int32_t rowBegin = tileOffset / schedule.n2;
            const int32_t rowCount = schedule.stage1TileLength / schedule.n2;
            auto out0 = stage1OutQueue0.DeQue<int8_t>();
            auto out1 = stage1OutQueue1.DeQue<int8_t>();
            auto out2 = stage1OutQueue2.DeQue<int8_t>();
            auto out3 = stage1OutQueue3.DeQue<int8_t>();
            CopyOutStage1LaneBulk(limb, 0, rowBegin, rowCount, out0);
            CopyOutStage1LaneBulk(limb, 1, rowBegin, rowCount, out1);
            CopyOutStage1LaneBulk(limb, 2, rowBegin, rowCount, out2);
            CopyOutStage1LaneBulk(limb, 3, rowBegin, rowCount, out3);
            stage1OutQueue0.FreeTensor(out0);
            stage1OutQueue1.FreeTensor(out1);
            stage1OutQueue2.FreeTensor(out2);
            stage1OutQueue3.FreeTensor(out3);
            detail::SyncHardEvent<AscendC::HardEvent::MTE3_S>();
            tileOffset += schedule.stage1TileLength;
        }

        const int32_t stage1TailTiles = schedule.stage1TilesPerLimb - schedule.stage1TileNum;
        for (int32_t i = 0; i < stage1TailTiles; ++i) {
            DataCopy(in, aGridGm[limbBase + tileOffset], schedule.stage1LastTileLength);
            detail::SyncHardEvent<AscendC::HardEvent::MTE2_V>();
            PackI32ToBalancedWord32Local(packed, in, scratch, static_cast<uint32_t>(schedule.stage1LastTileLength));
            auto lane0 = stage1OutQueue0.AllocTensor<int8_t>();
            auto lane1 = stage1OutQueue1.AllocTensor<int8_t>();
            auto lane2 = stage1OutQueue2.AllocTensor<int8_t>();
            auto lane3 = stage1OutQueue3.AllocTensor<int8_t>();
            Stage1StorePackedByteLane(lane0, packed, scratch, tmp16, 0U, static_cast<uint32_t>(schedule.stage1LastTileLength));
            Stage1StorePackedByteLane(lane1, packed, scratch, tmp16, 8U, static_cast<uint32_t>(schedule.stage1LastTileLength));
            Stage1StorePackedByteLane(lane2, packed, scratch, tmp16, 16U, static_cast<uint32_t>(schedule.stage1LastTileLength));
            Stage1StorePackedByteLane(lane3, packed, scratch, tmp16, 24U, static_cast<uint32_t>(schedule.stage1LastTileLength));
            stage1OutQueue0.EnQue(lane0);
            stage1OutQueue1.EnQue(lane1);
            stage1OutQueue2.EnQue(lane2);
            stage1OutQueue3.EnQue(lane3);

            const int32_t rowBegin = tileOffset / schedule.n2;
            const int32_t rowCount = schedule.stage1LastTileLength / schedule.n2;
            auto out0 = stage1OutQueue0.DeQue<int8_t>();
            auto out1 = stage1OutQueue1.DeQue<int8_t>();
            auto out2 = stage1OutQueue2.DeQue<int8_t>();
            auto out3 = stage1OutQueue3.DeQue<int8_t>();
            CopyOutStage1LaneBulk(limb, 0, rowBegin, rowCount, out0);
            CopyOutStage1LaneBulk(limb, 1, rowBegin, rowCount, out1);
            CopyOutStage1LaneBulk(limb, 2, rowBegin, rowCount, out2);
            CopyOutStage1LaneBulk(limb, 3, rowBegin, rowCount, out3);
            stage1OutQueue0.FreeTensor(out0);
            stage1OutQueue1.FreeTensor(out1);
            stage1OutQueue2.FreeTensor(out2);
            stage1OutQueue3.FreeTensor(out3);
            detail::SyncHardEvent<AscendC::HardEvent::MTE3_S>();
            tileOffset += schedule.stage1LastTileLength;
        }
    }

    __aicore__ inline void Stage2CubeLimb(int32_t limb)
    {
        const uint32_t singleM = static_cast<uint32_t>(stage2CubeM);
        const uint32_t singleN = static_cast<uint32_t>(stage2CubeN);
        const uint32_t singleK = static_cast<uint32_t>(stage2CubeK);
        const uint64_t rhsElemPerLimb = static_cast<uint64_t>(schedule.coeffPerLimb) * detail::CHUNK_COUNT;
        const uint64_t lhsElemPerLimb = static_cast<uint64_t>(singleM) * singleK;
        const uint64_t outElemPerLimb = static_cast<uint64_t>(singleM) * singleN;
        const uint64_t rhsOffset = static_cast<uint64_t>(ClosureWorkspaceBaseOffset(limb));
        const uint64_t lhsOffset = static_cast<uint64_t>(limb) * lhsElemPerLimb;
        const uint64_t outOffset = static_cast<uint64_t>(limb) * outElemPerLimb;

        GlobalTensor<int8_t> rhsSlice;
        GlobalTensor<int8_t> lhsSlice;
        GlobalTensor<int32_t> outSlice;
        rhsSlice.SetGlobalBuffer(stage1WsBase + rhsOffset, rhsElemPerLimb);
        lhsSlice.SetGlobalBuffer(w1SoaBase + lhsOffset, lhsElemPerLimb);
        outSlice.SetGlobalBuffer(stage2WsBase + outOffset, outElemPerLimb);
        rhsSlice.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        lhsSlice.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        outSlice.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);

        if (stage2MatmulTmpUbSize > 0) {
            AscendC::LocalTensor<uint8_t> matmulTmp = matmulTmpBuf1.Get<uint8_t>();
            stage2MatmulObj.SetLocalWorkspace(matmulTmp);
        }

        stage2MatmulObj.SetSingleShape(singleM, singleN, singleK);
        stage2MatmulObj.SetTail(static_cast<int32_t>(singleM), static_cast<int32_t>(singleN), static_cast<int32_t>(singleK));
        stage2MatmulObj.SetTensorA(lhsSlice, false);
        stage2MatmulObj.SetTensorB(rhsSlice, false);
        stage2MatmulObj.IterateAll(outSlice, false);
        stage2MatmulObj.End();
    }

    __aicore__ inline void Stage2CubeTilePlane(const TileRef& tile, int32_t stage23Slot, int32_t plane)
    {
        const int32_t stage2RowBegin = plane * schedule.n1 + tile.rowBegin;
        const int32_t stage2RowCount = tile.rowCount;
        const uint64_t rhsElemPerLimb = static_cast<uint64_t>(schedule.coeffPerLimb) * detail::CHUNK_COUNT;
        const uint64_t lhsRowStride = static_cast<uint64_t>(stage2CubeK);
        const uint64_t outRowStride = static_cast<uint64_t>(schedule.stage23SlotCoeffCount);
        const uint64_t lhsElemPerLimb = static_cast<uint64_t>(schedule.n1 * detail::CHUNK_COUNT) * stage2CubeK;
        const uint64_t rhsOffset = static_cast<uint64_t>(ClosureWorkspaceBaseOffset(tile.limb));
        const uint64_t lhsLimbOffset = static_cast<uint64_t>(tile.limb) * lhsElemPerLimb;

        GlobalTensor<int8_t> rhsSlice;
        rhsSlice.SetGlobalBuffer(stage1WsBase + rhsOffset, rhsElemPerLimb);
        rhsSlice.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);

        if (stage2MatmulTmpUbSize > 0) {
            AscendC::LocalTensor<uint8_t> matmulTmp = matmulTmpBuf1.Get<uint8_t>();
            stage2MatmulObj.SetLocalWorkspace(matmulTmp);
        }

        const uint64_t lhsOffset = lhsLimbOffset + static_cast<uint64_t>(stage2RowBegin) * lhsRowStride;
        const uint64_t outOffset = static_cast<uint64_t>(Stage2WorkspaceBaseOffset(stage23Slot)) +
                                   static_cast<uint64_t>(plane) * outRowStride;
        const uint64_t lhsElemCount = static_cast<uint64_t>(stage2RowCount) * stage2CubeK;
        const uint64_t outElemCount = static_cast<uint64_t>(stage2RowCount) * stage2CubeN;

        GlobalTensor<int8_t> lhsSlice;
        GlobalTensor<int32_t> outSlice;
        lhsSlice.SetGlobalBuffer(w1SoaBase + lhsOffset, lhsElemCount);
        outSlice.SetGlobalBuffer(stage2WsBase + outOffset, outElemCount);
        lhsSlice.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        outSlice.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);

        stage2MatmulObj.SetSingleShape(static_cast<uint32_t>(stage2RowCount),
                                       static_cast<uint32_t>(stage2CubeN),
                                       static_cast<uint32_t>(stage2CubeK));
        stage2MatmulObj.SetTail(stage2RowCount, stage2CubeN, stage2CubeK);
        stage2MatmulObj.SetTensorA(lhsSlice, false);
        stage2MatmulObj.SetTensorB(rhsSlice, false);
        stage2MatmulObj.IterateAll(outSlice, false);
        stage2MatmulObj.End();
    }

    __aicore__ inline void Stage2CubeTile(const TileRef& tile, int32_t stage23Slot)
    {
        for (int32_t plane = 0; plane < static_cast<int32_t>(detail::CHUNK_COUNT); ++plane) {
            Stage2CubeTilePlane(tile, stage23Slot, plane);
        }
    }

    __aicore__ inline void Stage2CubeTile(const TileRef& tile)
    {
        Stage2CubeTile(tile, 0);
    }

    __aicore__ inline void CopyStage23Planes(LocalTensor<int32_t> packedPlanes,
                                             int32_t stage23Slot,
                                             int32_t coeffOffset,
                                             int32_t length,
                                             bool waitForMte)
    {
        const int64_t srcOffset = Stage2WorkspaceBaseOffset(stage23Slot) + coeffOffset;
        const uint32_t blockLen = static_cast<uint32_t>(length * static_cast<int32_t>(sizeof(int32_t)));
        const uint32_t srcStride =
            static_cast<uint32_t>((schedule.stage23SlotCoeffCount - length) * static_cast<int32_t>(sizeof(int32_t)));
        const DataCopyExtParams copyParams {
            static_cast<uint16_t>(detail::CHUNK_COUNT),
            blockLen,
            srcStride,
            0U,
            0U
        };
        const DataCopyPadExtParams<int32_t> padParams {false, 0U, 0U, 0};
        DataCopyPad(packedPlanes, stage2WsGm[srcOffset], copyParams, padParams);
        if (waitForMte) {
            detail::SyncHardEvent<AscendC::HardEvent::MTE2_V>();
        }
    }

    __aicore__ inline void CopyOutStage3LaneBulk(int32_t stage3Slot,
                                                  int32_t rowBegin,
                                                  int32_t lane,
                                                  int32_t rowCount,
                                                  LocalTensor<int8_t> laneData)
    {
        const int64_t slotBase = Stage3WorkspaceBaseOffset(stage3Slot);
        const int64_t dstOffset = slotBase + static_cast<int64_t>(rowBegin) * schedule.n2 * detail::CHUNK_COUNT +
                                  static_cast<int64_t>(lane) * schedule.n2;
        const DataCopyExtParams copyParams {
            static_cast<uint16_t>(rowCount),
            static_cast<uint32_t>(schedule.n2),
            0U,
            static_cast<uint32_t>((detail::CHUNK_COUNT - 1U) * schedule.n2),
            0U
        };
        DataCopyPad(stage3WsGm[dstOffset], laneData, copyParams);
    }

    __aicore__ inline void Stage3StoreDecomposed(int32_t stage3Slot,
                                                  int32_t rowBegin,
                                                  int32_t rowCount,
                                                  LocalTensor<int32_t> packed,
                                                  LocalTensor<int32_t> scratch,
                                                  LocalTensor<int16_t> tmp16)
    {
        const uint32_t length = static_cast<uint32_t>(rowCount * schedule.n2);
        auto lane0 = stage1OutQueue0.AllocTensor<int8_t>();
        auto lane1 = stage1OutQueue1.AllocTensor<int8_t>();
        auto lane2 = stage1OutQueue2.AllocTensor<int8_t>();
        auto lane3 = stage1OutQueue3.AllocTensor<int8_t>();
        Stage1StorePackedByteLane(lane0, packed, scratch, tmp16, 0U, length);
        Stage1StorePackedByteLane(lane1, packed, scratch, tmp16, 8U, length);
        Stage1StorePackedByteLane(lane2, packed, scratch, tmp16, 16U, length);
        Stage1StorePackedByteLane(lane3, packed, scratch, tmp16, 24U, length);
        stage1OutQueue0.EnQue(lane0);
        stage1OutQueue1.EnQue(lane1);
        stage1OutQueue2.EnQue(lane2);
        stage1OutQueue3.EnQue(lane3);

        auto out0 = stage1OutQueue0.DeQue<int8_t>();
        auto out1 = stage1OutQueue1.DeQue<int8_t>();
        auto out2 = stage1OutQueue2.DeQue<int8_t>();
        auto out3 = stage1OutQueue3.DeQue<int8_t>();
        CopyOutStage3LaneBulk(stage3Slot, rowBegin, 0, rowCount, out0);
        CopyOutStage3LaneBulk(stage3Slot, rowBegin, 1, rowCount, out1);
        CopyOutStage3LaneBulk(stage3Slot, rowBegin, 2, rowCount, out2);
        CopyOutStage3LaneBulk(stage3Slot, rowBegin, 3, rowCount, out3);
        stage1OutQueue0.FreeTensor(out0);
        stage1OutQueue1.FreeTensor(out1);
        stage1OutQueue2.FreeTensor(out2);
        stage1OutQueue3.FreeTensor(out3);
        detail::SyncHardEvent<AscendC::HardEvent::MTE3_S>();
    }

    __aicore__ inline void Stage3FusedChunk(const Slot& slot,
                                            LocalTensor<int32_t> packedPlanes,
                                            int32_t packedPlaneStride,
                                            int32_t packedCoeffOffset,
                                            int32_t tileRowOffset,
                                            int32_t rowCount)
    {
        const TileRef& tile = slot.tile;
        auto temp1 = buf1.Get<int32_t>();
        auto temp2 = buf2.Get<int32_t>();
        auto tmp16 = buf3.Get<int16_t>();
        auto recon = buf4.Get<int32_t>();
        auto temp4 = buf5.Get<int32_t>();
        auto temp5 = buf6.Get<int32_t>();
        const int32_t q = qsTensorGm.GetValue(tile.limb);
        const int32_t qMu = qMuTensorGm.GetValue(tile.limb);
        const int64_t limbBase = static_cast<int64_t>(tile.limb) * schedule.coeffPerLimb;
        const int32_t coeffOffset = tile.coeffOffset + tileRowOffset * schedule.n2;
        const uint32_t coeffLength = static_cast<uint32_t>(rowCount * schedule.n2);
        LocalTensor<int32_t> x0 = packedPlanes[packedCoeffOffset];
        LocalTensor<int32_t> x1 = packedPlanes[packedPlaneStride + packedCoeffOffset];
        LocalTensor<int32_t> x2 = packedPlanes[packedPlaneStride * 2 + packedCoeffOffset];
        LocalTensor<int32_t> x3 = packedPlanes[packedPlaneStride * 3 + packedCoeffOffset];
        batntt_middle_kernel::MontgomeryMulHelper helper(buf1, buf2, buf3, buf5, buf6, buf7, buf8, buf9);

        NormalizeChunkToMod(recon, x3, temp5, q, coeffLength);
        MulBasisModInplace(recon, temp4, temp5, q, coeffLength);
        AddSignedChunkModInplace(recon, x2, temp4, temp5, q, coeffLength);
        MulBasisModInplace(recon, temp4, temp5, q, coeffLength);
        AddSignedChunkModInplace(recon, x1, temp4, temp5, q, coeffLength);
        MulBasisModInplace(recon, temp4, temp5, q, coeffLength);
        AddSignedChunkModInplace(recon, x0, temp4, temp5, q, coeffLength);

        // Reuse the highest-plane slice as the Hadamard RHS buffer only after
        // the vector fold has finished consuming it.
        PipeBarrier<PIPE_ALL>();
        DataCopy(x3, w2AllGm[limbBase + coeffOffset], static_cast<int32_t>(coeffLength));
        detail::SyncHardEvent<AscendC::HardEvent::MTE2_V>();
        PipeBarrier<PIPE_ALL>();
        helper.MontgomeryMulVectorFast(recon, recon, x3, q, qMu, coeffLength);
        PackI32ToBalancedWord32Local(temp1, recon, temp2, temp4, coeffLength);
        Stage3StoreDecomposed(slot.stage3Slot, tile.rowBegin + tileRowOffset, rowCount, temp1, temp2, tmp16);
    }

    __aicore__ inline void Stage3FusedTile(const Slot& slot)
    {
        if (slot.stage23Slot < 0) {
            schedule.active = false;
            return;
        }
        auto packedPlanes = chunkBuf.Get<int32_t>();
        CopyStage23Planes(packedPlanes, slot.stage23Slot, 0, slot.tile.coeffLength, true);

        const int32_t firstRowCount = (slot.tile.rowCount + 1) / 2;
        const int32_t secondRowCount = slot.tile.rowCount - firstRowCount;
        const int32_t packedPlaneStride = slot.tile.coeffLength;
        Stage3FusedChunk(slot, packedPlanes, packedPlaneStride, 0, 0, firstRowCount);
        if (secondRowCount > 0) {
            Stage3FusedChunk(
                slot, packedPlanes, packedPlaneStride, firstRowCount * schedule.n2, firstRowCount, secondRowCount);
        }
    }

    __aicore__ inline void Stage4CubeLimb(int32_t limb)
    {
        const uint32_t singleM = static_cast<uint32_t>(stage4CubeM);
        const uint32_t singleN = static_cast<uint32_t>(stage4CubeN);
        const uint32_t singleK = static_cast<uint32_t>(stage4CubeK);
        const uint64_t rhsElemPerLimb = static_cast<uint64_t>(singleK) * singleN;
        const uint64_t lhsElemPerLimb = static_cast<uint64_t>(schedule.coeffPerLimb) * detail::CHUNK_COUNT;
        const uint64_t outElemPerLimb = static_cast<uint64_t>(schedule.coeffPerLimb) * detail::CHUNK_COUNT;
        const uint64_t rhsOffset = static_cast<uint64_t>(limb) * rhsElemPerLimb;
        const uint64_t lhsOffset = static_cast<uint64_t>(Stage3WorkspaceBaseOffset(0));
        const uint64_t outOffset = static_cast<uint64_t>(Stage4WorkspaceBaseOffset(0));

        GlobalTensor<int8_t> rhsSlice;
        GlobalTensor<int8_t> lhsSlice;
        GlobalTensor<int32_t> outSlice;
        rhsSlice.SetGlobalBuffer(w3MatSoaBase + rhsOffset, rhsElemPerLimb);
        lhsSlice.SetGlobalBuffer(stage3WsBase + lhsOffset, lhsElemPerLimb);
        outSlice.SetGlobalBuffer(stage4WsBase + outOffset, outElemPerLimb);
        rhsSlice.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        lhsSlice.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        outSlice.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);

        if (stage4MatmulTmpUbSize > 0) {
            AscendC::LocalTensor<uint8_t> matmulTmp = matmulTmpBuf2.Get<uint8_t>();
            stage4MatmulObj.SetLocalWorkspace(matmulTmp);
        }

        stage4MatmulObj.SetSingleShape(singleM, singleN, singleK);
        stage4MatmulObj.SetTail(static_cast<int32_t>(singleM), static_cast<int32_t>(singleN), static_cast<int32_t>(singleK));
        stage4MatmulObj.SetTensorA(lhsSlice, false);
        stage4MatmulObj.SetTensorB(rhsSlice, false);
        stage4MatmulObj.IterateAll(outSlice, false);
        stage4MatmulObj.End();
    }

    __aicore__ inline void Stage4CubeTile(const Slot& slot)
    {
        const TileRef& tile = slot.tile;
        const uint64_t rhsElemPerLimb = static_cast<uint64_t>(stage4CubeK) * stage4CubeN;
        const uint64_t rhsOffset = static_cast<uint64_t>(tile.limb) * rhsElemPerLimb;
        const int32_t stage4Slot = ResolveStage4Slot(slot);

        GlobalTensor<int8_t> rhsSlice;
        rhsSlice.SetGlobalBuffer(w3MatSoaBase + rhsOffset, rhsElemPerLimb);
        rhsSlice.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);

        if (stage4MatmulTmpUbSize > 0) {
            AscendC::LocalTensor<uint8_t> matmulTmp = matmulTmpBuf2.Get<uint8_t>();
            stage4MatmulObj.SetLocalWorkspace(matmulTmp);
        }

        const uint64_t lhsOffset =
            static_cast<uint64_t>(Stage3WorkspaceBaseOffset(slot.stage3Slot)) +
            static_cast<uint64_t>(tile.rowBegin) * stage4CubeK;
        const uint64_t outOffset =
            static_cast<uint64_t>(Stage4WorkspaceBaseOffset(stage4Slot)) +
            static_cast<uint64_t>(tile.rowBegin) * stage4CubeN;
        const uint64_t lhsElemCount = static_cast<uint64_t>(tile.rowCount) * stage4CubeK;
        const uint64_t outElemCount = static_cast<uint64_t>(tile.rowCount) * stage4CubeN;

        GlobalTensor<int8_t> lhsSlice;
        GlobalTensor<int32_t> outSlice;
        lhsSlice.SetGlobalBuffer(stage3WsBase + lhsOffset, lhsElemCount);
        outSlice.SetGlobalBuffer(stage4WsBase + outOffset, outElemCount);
        lhsSlice.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        outSlice.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);

        stage4MatmulObj.SetSingleShape(
            static_cast<uint32_t>(tile.rowCount), static_cast<uint32_t>(stage4CubeN), static_cast<uint32_t>(stage4CubeK));
        stage4MatmulObj.SetTail(tile.rowCount, stage4CubeN, stage4CubeK);
        stage4MatmulObj.SetTensorA(lhsSlice, false);
        stage4MatmulObj.SetTensorB(rhsSlice, false);
        stage4MatmulObj.IterateAll(outSlice, false);
        stage4MatmulObj.End();
    }

    __aicore__ inline void CopyOutStage5Scalar(int32_t limb, int32_t tileOffset, int32_t length, LocalTensor<int32_t> y)
    {
        const int64_t limbBase = static_cast<int64_t>(limb) * schedule.coeffPerLimb;
        const int64_t dstOffset = limbBase + tileOffset;
        detail::SyncHardEvent<AscendC::HardEvent::V_MTE3>();
        DataCopy(outGm[dstOffset], y, length);
    }

    __aicore__ inline void Stage5ComposeTile(const TileRef& tile, int32_t stage4Slot)
    {
        auto packed = chunkBuf.Get<int32_t>();
        auto y = buf3.Get<int32_t>();
        auto scratch = buf4.Get<int32_t>();
        auto mask = buf5.Get<int32_t>();
        const int32_t q = qsTensorGm.GetValue(tile.limb);
        const uint32_t count = static_cast<uint32_t>(schedule.n2);
        const int64_t srcOffset =
            Stage4WorkspaceBaseOffset(stage4Slot) +
            static_cast<int64_t>(tile.rowBegin) * schedule.n2 * detail::CHUNK_COUNT;
        DataCopy(packed, stage4WsGm[srcOffset], tile.coeffLength * detail::CHUNK_COUNT);
        detail::SyncHardEvent<AscendC::HardEvent::MTE2_V>();
        for (int32_t row = 0; row < tile.rowCount; ++row) {
            const int32_t inBase = row * schedule.n2 * detail::CHUNK_COUNT;
            LocalTensor<int32_t> x0 = packed[inBase];
            LocalTensor<int32_t> x1 = packed[inBase + schedule.n2];
            LocalTensor<int32_t> x2 = packed[inBase + schedule.n2 * 2];
            LocalTensor<int32_t> x3 = packed[inBase + schedule.n2 * 3];

            NormalizeChunkToMod(y, x3, mask, q, count);
            MulBasisModInplace(y, scratch, mask, q, count);
            NormalizeChunkToMod(scratch, x2, mask, q, count);
            AddModInplace(y, scratch, mask, q, count);
            MulBasisModInplace(y, scratch, mask, q, count);
            NormalizeChunkToMod(scratch, x1, mask, q, count);
            AddModInplace(y, scratch, mask, q, count);
            MulBasisModInplace(y, scratch, mask, q, count);
            NormalizeChunkToMod(scratch, x0, mask, q, count);
            AddModInplace(y, scratch, mask, q, count);
            CopyOutStage5Scalar(tile.limb, (tile.rowBegin + row) * schedule.n2, static_cast<int32_t>(count), y);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Stage5ComposeTile(const Slot& slot)
    {
        Stage5ComposeTile(slot.tile, ResolveStage4Slot(slot));
    }

    TPipe* pipe = nullptr;
    Schedule schedule;
    int32_t tileCapacity = 0;
    int32_t stage1InputTileCapacity = 0;
    int32_t stage3TileCapacity = 0;
    int32_t stage5TileCapacity = 0;
    int32_t stage23InputCoeffCapacity = 0;
    int32_t packedTileCoeffCapacity = 0;
    int32_t stage2CubeM = 0;
    int32_t stage2CubeN = 0;
    int32_t stage2CubeK = 0;
    int32_t stage4CubeM = 0;
    int32_t stage4CubeN = 0;
    int32_t stage4CubeK = 0;
    int32_t stage2MatmulTmpUbSize = 0;
    int32_t stage4MatmulTmpUbSize = 0;
    TCubeTiling stage2CubeTiling;
    TCubeTiling stage4CubeTiling;

    TBuf<QuePosition::VECCALC> chunkBuf;
    TQue<QuePosition::VECOUT, detail::STAGE1_QUEUE_NUM> stage1OutQueue0;
    TQue<QuePosition::VECOUT, detail::STAGE1_QUEUE_NUM> stage1OutQueue1;
    TQue<QuePosition::VECOUT, detail::STAGE1_QUEUE_NUM> stage1OutQueue2;
    TQue<QuePosition::VECOUT, detail::STAGE1_QUEUE_NUM> stage1OutQueue3;
    TBuf<QuePosition::VECCALC> buf0;
    TBuf<QuePosition::VECCALC> buf1;
    TBuf<QuePosition::VECCALC> buf2;
    TBuf<QuePosition::VECCALC> buf3;
    TBuf<QuePosition::VECCALC> buf4;
    TBuf<QuePosition::VECCALC> buf5;
    TBuf<QuePosition::VECCALC> buf6;
    TBuf<QuePosition::VECCALC> buf7;
    TBuf<QuePosition::VECCALC> buf8;
    TBuf<QuePosition::VECCALC> buf9;
    TBuf<QuePosition::VECCALC> matmulTmpBuf1;
    TBuf<QuePosition::VECCALC> matmulTmpBuf2;

    GlobalTensor<int32_t> aGridGm;
    GlobalTensor<int32_t> w2AllGm;
    GlobalTensor<int32_t> qsTensorGm;
    GlobalTensor<int32_t> qMuTensorGm;
    GlobalTensor<int32_t> outGm;
    GlobalTensor<int8_t> stage1WsGm;
    GlobalTensor<int32_t> stage2WsGm;
      GlobalTensor<int8_t> stage3WsGm;
      GlobalTensor<int32_t> stage4WsGm;
    __gm__ int8_t* w1SoaBase = nullptr;
    __gm__ int8_t* w3MatSoaBase = nullptr;
    __gm__ int32_t* outBase = nullptr;
    __gm__ int8_t* stage1WsBase = nullptr;
    __gm__ int32_t* closureReadyBase = nullptr;
    __gm__ int32_t* closureOwnerBase = nullptr;
    __gm__ int32_t* stage2WsBase = nullptr;
    __gm__ int8_t* stage3WsBase = nullptr;
    __gm__ int32_t* stage4WsBase = nullptr;
};
} // namespace bat_ntt_5stage_fused

extern "C" __global__ __aicore__ void ntt(GM_ADDR a_grid,
                                          GM_ADDR w1_soa,
                                          GM_ADDR w2_all,
                                          GM_ADDR qs_tensor,
                                          GM_ADDR q_mu_tensor,
                                          GM_ADDR w3_mm2_mat_soa,
                                          GM_ADDR out,
                                          GM_ADDR workspace,
                                          GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_2);
    if (!TILING_KEY_IS(57)) {
        return;
    }

    GET_TILING_DATA_WITH_STRUCT(optiling::NttTilingData, tilingData, tiling);
    TPipe pipe;
    bat_ntt_5stage_fused::FiveStageSoaKernel<true> kernel;
    REGIST_MATMUL_OBJ(&pipe,
                      GetSysWorkSpacePtr(),
                      kernel.stage2MatmulObj,
                      &tilingData.stage2_stage2CubeTilingDesc,
                      kernel.stage4MatmulObj,
                      &tilingData.stage4_stage4CubeTilingDesc);
    kernel.Init(a_grid, w1_soa, w2_all, qs_tensor, q_mu_tensor, w3_mm2_mat_soa, out, workspace, tilingData, &pipe);
    kernel.Process();
}
