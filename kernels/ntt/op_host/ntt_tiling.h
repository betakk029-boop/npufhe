#ifndef NTT_TILING_H
#define NTT_TILING_H

#include <cstdint>

#include "bat_ntt_middle_stage1_soa_tiling.h"
#include "bat_ntt_middle_stage2_soa_tiling.h"
#include "bat_ntt_stage3_soa_fused_tiling.h"
#include "bat_ntt_middle_stage4_mm2_cube_soa_tiling.h"
#include "bat_ntt_middle_stage5_compose_soa_tiling.h"

namespace optiling {
constexpr uint32_t BAT_NTT_5STAGE_MAX_CORE = 256;

BEGIN_TILING_DATA_DEF(NttTilingData)
TILING_DATA_FIELD_DEF(int32_t, limbCount);
TILING_DATA_FIELD_DEF(int32_t, n2);
TILING_DATA_FIELD_DEF(int32_t, n1);
TILING_DATA_FIELD_DEF(int32_t, totalCoeff);
TILING_DATA_FIELD_DEF(int32_t, coreCount);
TILING_DATA_FIELD_DEF(int32_t, closureTaskCount);
TILING_DATA_FIELD_DEF(int32_t, globalTileTaskCount);
TILING_DATA_FIELD_DEF(int32_t, closureRingSize);
TILING_DATA_FIELD_DEF(int32_t, closureSlotCount);
TILING_DATA_FIELD_DEF(int32_t, closureSlotBytes);
TILING_DATA_FIELD_DEF(int32_t, closureWorkspaceBytes);
TILING_DATA_FIELD_DEF(int32_t, closurePublishEpoch);
TILING_DATA_FIELD_DEF(int32_t, stage23RingSize);
TILING_DATA_FIELD_DEF(int32_t, stage23SlotCount);
TILING_DATA_FIELD_DEF(int32_t, stage23SlotBytes);
TILING_DATA_FIELD_DEF(int32_t, stage23WorkspaceBytes);
TILING_DATA_FIELD_DEF(int32_t, stage23SlotCoeffCount);
TILING_DATA_FIELD_DEF(int32_t, stage3SlotCount);
TILING_DATA_FIELD_DEF(int32_t, stage3SlotBytes);
TILING_DATA_FIELD_DEF(int32_t, stage3WorkspaceBytes);
TILING_DATA_FIELD_DEF(int32_t, stage4RingSize);
TILING_DATA_FIELD_DEF(int32_t, stage4SlotCount);
TILING_DATA_FIELD_DEF(int32_t, stage4SlotBytes);
TILING_DATA_FIELD_DEF(int32_t, stage4WorkspaceBytes);
TILING_DATA_FIELD_DEF(int32_t, matmulTmpUbSize1);
TILING_DATA_FIELD_DEF(int32_t, matmulTmpUbSize2);
TILING_DATA_FIELD_DEF(int32_t, stage1_headTileNum);
TILING_DATA_FIELD_DEF(int32_t, stage1_headTileLength);
TILING_DATA_FIELD_DEF(int32_t, stage1_headLastTileLength);
TILING_DATA_FIELD_DEF(int32_t, stage1_coeffPerLimb);
TILING_DATA_FIELD_DEF(int32_t, stage1_tilesPerLimb);
TILING_DATA_FIELD_DEF_ARR(uint16_t, BAT_NTT_5STAGE_MAX_CORE, stage1_coreClosureBegin);
TILING_DATA_FIELD_DEF_ARR(uint16_t, BAT_NTT_5STAGE_MAX_CORE, stage1_coreClosureCount);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, stage2_stage2CubeTilingDesc);
TILING_DATA_FIELD_DEF_ARR(uint16_t, BAT_NTT_5STAGE_MAX_CORE, stage2_coreGlobalTileBegin);
TILING_DATA_FIELD_DEF_ARR(uint16_t, BAT_NTT_5STAGE_MAX_CORE, stage2_coreGlobalTileCount);
TILING_DATA_FIELD_DEF(int32_t, stage2_stage2CubeM);
TILING_DATA_FIELD_DEF(int32_t, stage2_stage2CubeN);
TILING_DATA_FIELD_DEF(int32_t, stage2_stage2CubeK);
TILING_DATA_FIELD_DEF(int32_t, stage2_rowTileNum);
TILING_DATA_FIELD_DEF(int32_t, stage2_rowTileRows);
TILING_DATA_FIELD_DEF(int32_t, stage2_rowTileLastRows);
TILING_DATA_FIELD_DEF(int32_t, stage2_rowTilesPerLimb);
TILING_DATA_FIELD_DEF(int32_t, stage3_rowTileNum);
TILING_DATA_FIELD_DEF(int32_t, stage3_rowTileRows);
TILING_DATA_FIELD_DEF(int32_t, stage3_rowTileLastRows);
TILING_DATA_FIELD_DEF(int32_t, stage3_rowTilesPerLimb);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, stage4_stage4CubeTilingDesc);
TILING_DATA_FIELD_DEF(int32_t, stage4_stage4CubeM);
TILING_DATA_FIELD_DEF(int32_t, stage4_stage4CubeN);
TILING_DATA_FIELD_DEF(int32_t, stage4_stage4CubeK);
TILING_DATA_FIELD_DEF(int32_t, stage4_rowTileNum);
TILING_DATA_FIELD_DEF(int32_t, stage4_rowTileRows);
TILING_DATA_FIELD_DEF(int32_t, stage4_rowTileLastRows);
TILING_DATA_FIELD_DEF(int32_t, stage4_rowTilesPerLimb);
TILING_DATA_FIELD_DEF(int32_t, stage5_rowTileNum);
TILING_DATA_FIELD_DEF(int32_t, stage5_rowTileRows);
TILING_DATA_FIELD_DEF(int32_t, stage5_rowTileLastRows);
TILING_DATA_FIELD_DEF(int32_t, stage5_rowTilesPerLimb);
TILING_DATA_FIELD_DEF(int32_t, pipelineTileRows);
TILING_DATA_FIELD_DEF(int32_t, pipelineTileLastRows);
TILING_DATA_FIELD_DEF(int32_t, pipelineTilesPerLimb);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(NTT, NttTilingData)
} // namespace optiling

#endif
