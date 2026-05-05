#ifndef NTT_KERNEL_TILING_H
#define NTT_KERNEL_TILING_H

#include <cstdint>

#include "bat_ntt_middle_stage1_soa_tiling.h"
#include "bat_ntt_middle_stage2_soa_tiling.h"
#include "bat_ntt_stage3_soa_fused_tiling.h"
#include "bat_ntt_middle_stage4_mm2_cube_soa_tiling.h"
#include "bat_ntt_middle_stage5_compose_soa_tiling.h"

namespace optiling {
constexpr uint32_t BAT_NTT_5STAGE_MAX_CORE = 256;

struct NttTilingData {
    int32_t limbCount;
    int32_t n2;
    int32_t n1;
    int32_t totalCoeff;
    int32_t coreCount;
    int32_t closureTaskCount;
    int32_t globalTileTaskCount;
    int32_t closureRingSize;
    int32_t closureSlotCount;
    int32_t closureSlotBytes;
    int32_t closureWorkspaceBytes;
    int32_t closurePublishEpoch;
    int32_t stage23RingSize;
    int32_t stage23SlotCount;
    int32_t stage23SlotBytes;
    int32_t stage23WorkspaceBytes;
    int32_t stage23SlotCoeffCount;
    int32_t stage3SlotCount;
    int32_t stage3SlotBytes;
    int32_t stage3WorkspaceBytes;
    int32_t stage4RingSize;
    int32_t stage4SlotCount;
    int32_t stage4SlotBytes;
    int32_t stage4WorkspaceBytes;
    int32_t matmulTmpUbSize1;
    int32_t matmulTmpUbSize2;
    int32_t stage1_headTileNum;
    int32_t stage1_headTileLength;
    int32_t stage1_headLastTileLength;
    int32_t stage1_coeffPerLimb;
    int32_t stage1_tilesPerLimb;
    uint16_t stage1_coreClosureBegin[BAT_NTT_5STAGE_MAX_CORE];
    uint16_t stage1_coreClosureCount[BAT_NTT_5STAGE_MAX_CORE];
    TCubeTiling stage2_stage2CubeTilingDesc;
    uint16_t stage2_coreGlobalTileBegin[BAT_NTT_5STAGE_MAX_CORE];
    uint16_t stage2_coreGlobalTileCount[BAT_NTT_5STAGE_MAX_CORE];
    int32_t stage2_stage2CubeM;
    int32_t stage2_stage2CubeN;
    int32_t stage2_stage2CubeK;
    int32_t stage2_rowTileNum;
    int32_t stage2_rowTileRows;
    int32_t stage2_rowTileLastRows;
    int32_t stage2_rowTilesPerLimb;
    int32_t stage3_rowTileNum;
    int32_t stage3_rowTileRows;
    int32_t stage3_rowTileLastRows;
    int32_t stage3_rowTilesPerLimb;
    TCubeTiling stage4_stage4CubeTilingDesc;
    int32_t stage4_stage4CubeM;
    int32_t stage4_stage4CubeN;
    int32_t stage4_stage4CubeK;
    int32_t stage4_rowTileNum;
    int32_t stage4_rowTileRows;
    int32_t stage4_rowTileLastRows;
    int32_t stage4_rowTilesPerLimb;
    int32_t stage5_rowTileNum;
    int32_t stage5_rowTileRows;
    int32_t stage5_rowTileLastRows;
    int32_t stage5_rowTilesPerLimb;
    int32_t pipelineTileRows;
    int32_t pipelineTileLastRows;
    int32_t pipelineTilesPerLimb;
};
} // namespace optiling

#endif
