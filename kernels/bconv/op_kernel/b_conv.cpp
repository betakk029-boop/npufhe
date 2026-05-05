#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;
using namespace matmul;

namespace {

#define BCONV_V2_ENTRY_FUSED 1
#define BCONV_V2_ENTRY_STAGE2 2
#define BCONV_V2_ENTRY_STAGE3 3
#define BCONV_V2_ENTRY_STAGE1 4

#ifndef BCONV_V2_ENTRY_SELECT
#define BCONV_V2_ENTRY_SELECT BCONV_V2_ENTRY_FUSED
#endif

constexpr int32_t BYTE_LANES = 4;
constexpr int32_t MAX_SRC_BASES = 64;
constexpr int32_t MAX_DST_BASES = 64;
constexpr uint32_t BUFFER_NUM = 2U;
constexpr uint32_t VECTOR_CHUNK = 256U;
constexpr uint32_t PACK_ALIGN = 32U;
constexpr uint32_t MASK16 = 0xFFFFU;
constexpr uint32_t MERGE_BASE = 256U;
constexpr uint32_t STAGE_BUFFER_HEADER_BYTES = 512U;

enum StageBufferMetaIndex : uint32_t {
    META_USER_WORKSPACE_BYTES = 0U,
    META_STAGE1_WORKSPACE_BYTES = 1U,
    META_RHS_WORKSPACE_OFFSET_BYTES = 2U,
    META_RHS_WORKSPACE_BYTES = 3U,
    META_V_WORKSPACE_OFFSET_BYTES = 4U,
    META_V_WORKSPACE_BYTES = 5U,
    META_Z_WORKSPACE_OFFSET_BYTES = 6U,
    META_Z_WORKSPACE_BYTES = 7U,
    META_LHS_PAD_WORKSPACE_OFFSET_BYTES = 8U,
    META_LHS_PAD_WORKSPACE_BYTES = 9U,
    META_RHS_PAD_WORKSPACE_OFFSET_BYTES = 10U,
    META_RHS_PAD_WORKSPACE_BYTES = 11U,
    META_Z_PAD_WORKSPACE_OFFSET_BYTES = 12U,
    META_Z_PAD_WORKSPACE_BYTES = 13U,
    META_RHS_ELEM_COUNT = 14U,
    META_V_ELEM_COUNT = 15U,
    META_Z_ELEM_COUNT = 16U,
    META_CORE_COUNT = 17U,
    META_CUBE_SINGLE_N = 18U,
    META_CUBE_M = 19U,
    META_CUBE_K = 20U,
    META_PADDED_CUBE_M = 21U,
    META_PADDED_CUBE_N = 22U,
    META_PADDED_CUBE_K = 23U,
    META_COUNT = 24U,
};

static_assert(META_COUNT * sizeof(int64_t) <= STAGE_BUFFER_HEADER_BYTES, "stage buffer header must fit");

enum class DebugStopStage : int32_t {
    None = 0,
    AfterWorkspace = 1,
    AfterCube = 2,
    AfterPadInputs = 3,
};

constexpr DebugStopStage kDebugStopStage = DebugStopStage::None;
constexpr bool kDebugSkipLhsPadBuild = false;
constexpr bool kDebugSkipRhsPadBuild = false;

class KernelBConvV2Int32 {
public:
    Matmul<MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>,
           MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>>
        matmulObj;

    __aicore__ inline void Init(GM_ADDR x,
                                GM_ADDR lhsDense,
                                GM_ADDR y,
                                GM_ADDR workspace,
                                const int32_t* srcBases,
                                const int32_t* dstBases,
                                const int32_t* qHatInvModQ,
                                const int32_t* qHatInvModQShoup,
                                const int32_t* srcBasesInvFixed,
                                const int32_t* errorCompCoefs,
                                const int32_t* errorCompCoefsShoup,
                                const int32_t* mergeBaseShoup,
                                int32_t numSrcBases,
                                int32_t numDstBases,
                                int32_t polyDegree,
                                int32_t fixedShift,
                                int32_t coreCount,
                                int32_t cubeCoreMDim,
                                int32_t cubeCoreNDim,
                                uint32_t rhsElemCount,
                                uint32_t vElemCount,
                                uint32_t zElemCount,
                                uint32_t matmulTmpUbSize,
                                uint32_t rhsWorkspaceOffsetBytes,
                                uint32_t rhsWorkspaceBytes,
                                uint32_t vWorkspaceOffsetBytes,
                                uint32_t vWorkspaceBytes,
                                uint32_t zWorkspaceOffsetBytes,
                                uint32_t zWorkspaceBytes,
                                uint32_t lhsPadWorkspaceOffsetBytes,
                                uint32_t lhsPadWorkspaceBytes,
                                uint32_t rhsPadWorkspaceOffsetBytes,
                                uint32_t rhsPadWorkspaceBytes,
                                uint32_t zPadWorkspaceOffsetBytes,
                                uint32_t zPadWorkspaceBytes,
                                uint32_t cubeM,
                                uint32_t cubeK,
                                uint32_t cubeSingleN,
                                const TCubeTiling* cubeTilingData,
                                TPipe* pipeIn)
    {
        if (!InitCommon(srcBases,
                        dstBases,
                        qHatInvModQ,
                        qHatInvModQShoup,
                        srcBasesInvFixed,
                        errorCompCoefs,
                        errorCompCoefsShoup,
                        mergeBaseShoup,
                        numSrcBases,
                        numDstBases,
                        polyDegree,
                        fixedShift,
                        coreCount,
                        cubeCoreMDim,
                        cubeCoreNDim,
                        rhsElemCount,
                        vElemCount,
                        zElemCount,
                        matmulTmpUbSize,
                        rhsWorkspaceOffsetBytes,
                        rhsWorkspaceBytes,
                        vWorkspaceOffsetBytes,
                        vWorkspaceBytes,
                        zWorkspaceOffsetBytes,
                        zWorkspaceBytes,
                        lhsPadWorkspaceOffsetBytes,
                        lhsPadWorkspaceBytes,
                        rhsPadWorkspaceOffsetBytes,
                        rhsPadWorkspaceBytes,
                        zPadWorkspaceOffsetBytes,
                        zPadWorkspaceBytes,
                        cubeM,
                        cubeK,
                        cubeSingleN,
                        cubeTilingData,
                        pipeIn)) {
            return;
        }

        xGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(x),
                                static_cast<uint64_t>(this->numSrcBases) * static_cast<uint64_t>(this->polyDegree));
        lhsDenseGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(lhsDense),
                                       NeedInternalCubePad()
                                           ? static_cast<uint64_t>(GetPaddedCubeM()) * static_cast<uint64_t>(GetPaddedCubeK())
                                           : static_cast<uint64_t>(cubeM) * static_cast<uint64_t>(cubeK));
        yGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(y),
                                static_cast<uint64_t>(this->numDstBases) * static_cast<uint64_t>(this->polyDegree));

        GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
        if (userWorkspace == nullptr) {
            active = false;
            return;
        }
        enableCubePath = true;
        BindWorkspaceBase(reinterpret_cast<__gm__ uint8_t*>(userWorkspace));
        matmulObj.SetOrgShape(cubeTiling.M, cubeTiling.N, cubeTiling.Ka, cubeTiling.Kb);
    }

    __aicore__ inline void InitStage1(GM_ADDR x,
                                      GM_ADDR stageWorkspace,
                                      const int32_t* srcBases,
                                      const int32_t* dstBases,
                                      const int32_t* qHatInvModQ,
                                      const int32_t* qHatInvModQShoup,
                                      const int32_t* srcBasesInvFixed,
                                      const int32_t* errorCompCoefs,
                                      const int32_t* errorCompCoefsShoup,
                                      const int32_t* mergeBaseShoup,
                                      int32_t numSrcBases,
                                      int32_t numDstBases,
                                      int32_t polyDegree,
                                      int32_t fixedShift,
                                      int32_t coreCount,
                                      int32_t cubeCoreMDim,
                                      int32_t cubeCoreNDim,
                                      uint32_t rhsElemCount,
                                      uint32_t vElemCount,
                                      uint32_t zElemCount,
                                      uint32_t matmulTmpUbSize,
                                      uint32_t rhsWorkspaceOffsetBytes,
                                      uint32_t rhsWorkspaceBytes,
                                      uint32_t vWorkspaceOffsetBytes,
                                      uint32_t vWorkspaceBytes,
                                      uint32_t zWorkspaceOffsetBytes,
                                      uint32_t zWorkspaceBytes,
                                      uint32_t lhsPadWorkspaceOffsetBytes,
                                      uint32_t lhsPadWorkspaceBytes,
                                      uint32_t rhsPadWorkspaceOffsetBytes,
                                      uint32_t rhsPadWorkspaceBytes,
                                      uint32_t zPadWorkspaceOffsetBytes,
                                      uint32_t zPadWorkspaceBytes,
                                      uint32_t cubeM,
                                      uint32_t cubeK,
                                      uint32_t cubeSingleN,
                                      const TCubeTiling* cubeTilingData,
                                      TPipe* pipeIn)
    {
        if (!InitCommon(srcBases,
                        dstBases,
                        qHatInvModQ,
                        qHatInvModQShoup,
                        srcBasesInvFixed,
                        errorCompCoefs,
                        errorCompCoefsShoup,
                        mergeBaseShoup,
                        numSrcBases,
                        numDstBases,
                        polyDegree,
                        fixedShift,
                        coreCount,
                        cubeCoreMDim,
                        cubeCoreNDim,
                        rhsElemCount,
                        vElemCount,
                        zElemCount,
                        matmulTmpUbSize,
                        rhsWorkspaceOffsetBytes,
                        rhsWorkspaceBytes,
                        vWorkspaceOffsetBytes,
                        vWorkspaceBytes,
                        zWorkspaceOffsetBytes,
                        zWorkspaceBytes,
                        lhsPadWorkspaceOffsetBytes,
                        lhsPadWorkspaceBytes,
                        rhsPadWorkspaceOffsetBytes,
                        rhsPadWorkspaceBytes,
                        zPadWorkspaceOffsetBytes,
                        zPadWorkspaceBytes,
                        cubeM,
                        cubeK,
                        cubeSingleN,
                        cubeTilingData,
                        pipeIn)) {
            return;
        }

        xGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(x),
                                static_cast<uint64_t>(this->numSrcBases) * static_cast<uint64_t>(this->polyDegree));
        enableCubePath = false;
        BindWorkspaceBase(reinterpret_cast<__gm__ uint8_t*>(stageWorkspace));
        WriteStageWorkspaceHeader();
    }

    __aicore__ inline void InitStage2(GM_ADDR lhsDense,
                                      GM_ADDR stageWorkspace,
                                      const int32_t* srcBases,
                                      const int32_t* dstBases,
                                      const int32_t* qHatInvModQ,
                                      const int32_t* qHatInvModQShoup,
                                      const int32_t* srcBasesInvFixed,
                                      const int32_t* errorCompCoefs,
                                      const int32_t* errorCompCoefsShoup,
                                      const int32_t* mergeBaseShoup,
                                      int32_t numSrcBases,
                                      int32_t numDstBases,
                                      int32_t polyDegree,
                                      int32_t fixedShift,
                                      int32_t coreCount,
                                      int32_t cubeCoreMDim,
                                      int32_t cubeCoreNDim,
                                      uint32_t rhsElemCount,
                                      uint32_t vElemCount,
                                      uint32_t zElemCount,
                                      uint32_t matmulTmpUbSize,
                                      uint32_t rhsWorkspaceOffsetBytes,
                                      uint32_t rhsWorkspaceBytes,
                                      uint32_t vWorkspaceOffsetBytes,
                                      uint32_t vWorkspaceBytes,
                                      uint32_t zWorkspaceOffsetBytes,
                                      uint32_t zWorkspaceBytes,
                                      uint32_t lhsPadWorkspaceOffsetBytes,
                                      uint32_t lhsPadWorkspaceBytes,
                                      uint32_t rhsPadWorkspaceOffsetBytes,
                                      uint32_t rhsPadWorkspaceBytes,
                                      uint32_t zPadWorkspaceOffsetBytes,
                                      uint32_t zPadWorkspaceBytes,
                                      uint32_t cubeM,
                                      uint32_t cubeK,
                                      uint32_t cubeSingleN,
                                      const TCubeTiling* cubeTilingData,
                                      TPipe* pipeIn)
    {
        if (!InitCommon(srcBases,
                        dstBases,
                        qHatInvModQ,
                        qHatInvModQShoup,
                        srcBasesInvFixed,
                        errorCompCoefs,
                        errorCompCoefsShoup,
                        mergeBaseShoup,
                        numSrcBases,
                        numDstBases,
                        polyDegree,
                        fixedShift,
                        coreCount,
                        cubeCoreMDim,
                        cubeCoreNDim,
                        rhsElemCount,
                        vElemCount,
                        zElemCount,
                        matmulTmpUbSize,
                        rhsWorkspaceOffsetBytes,
                        rhsWorkspaceBytes,
                        vWorkspaceOffsetBytes,
                        vWorkspaceBytes,
                        zWorkspaceOffsetBytes,
                        zWorkspaceBytes,
                        lhsPadWorkspaceOffsetBytes,
                        lhsPadWorkspaceBytes,
                        rhsPadWorkspaceOffsetBytes,
                        rhsPadWorkspaceBytes,
                        zPadWorkspaceOffsetBytes,
                        zPadWorkspaceBytes,
                        cubeM,
                        cubeK,
                        cubeSingleN,
                        cubeTilingData,
                        pipeIn)) {
            return;
        }

        lhsDenseGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(lhsDense),
                                       NeedInternalCubePad()
                                           ? static_cast<uint64_t>(GetPaddedCubeM()) * static_cast<uint64_t>(GetPaddedCubeK())
                                           : static_cast<uint64_t>(cubeM) * static_cast<uint64_t>(cubeK));
        enableCubePath = true;
        BindWorkspaceBase(reinterpret_cast<__gm__ uint8_t*>(stageWorkspace));
        matmulObj.SetOrgShape(cubeTiling.M, cubeTiling.N, cubeTiling.Ka, cubeTiling.Kb);
    }

    __aicore__ inline void InitStage3(GM_ADDR stageWorkspace,
                                      GM_ADDR y,
                                      const int32_t* srcBases,
                                      const int32_t* dstBases,
                                      const int32_t* qHatInvModQ,
                                      const int32_t* qHatInvModQShoup,
                                      const int32_t* srcBasesInvFixed,
                                      const int32_t* errorCompCoefs,
                                      const int32_t* errorCompCoefsShoup,
                                      const int32_t* mergeBaseShoup,
                                      int32_t numSrcBases,
                                      int32_t numDstBases,
                                      int32_t polyDegree,
                                      int32_t fixedShift,
                                      int32_t coreCount,
                                      int32_t cubeCoreMDim,
                                      int32_t cubeCoreNDim,
                                      uint32_t rhsElemCount,
                                      uint32_t vElemCount,
                                      uint32_t zElemCount,
                                      uint32_t matmulTmpUbSize,
                                      uint32_t rhsWorkspaceOffsetBytes,
                                      uint32_t rhsWorkspaceBytes,
                                      uint32_t vWorkspaceOffsetBytes,
                                      uint32_t vWorkspaceBytes,
                                      uint32_t zWorkspaceOffsetBytes,
                                      uint32_t zWorkspaceBytes,
                                      uint32_t lhsPadWorkspaceOffsetBytes,
                                      uint32_t lhsPadWorkspaceBytes,
                                      uint32_t rhsPadWorkspaceOffsetBytes,
                                      uint32_t rhsPadWorkspaceBytes,
                                      uint32_t zPadWorkspaceOffsetBytes,
                                      uint32_t zPadWorkspaceBytes,
                                      uint32_t cubeM,
                                      uint32_t cubeK,
                                      uint32_t cubeSingleN,
                                      const TCubeTiling* cubeTilingData,
                                      TPipe* pipeIn)
    {
        if (!InitCommon(srcBases,
                        dstBases,
                        qHatInvModQ,
                        qHatInvModQShoup,
                        srcBasesInvFixed,
                        errorCompCoefs,
                        errorCompCoefsShoup,
                        mergeBaseShoup,
                        numSrcBases,
                        numDstBases,
                        polyDegree,
                        fixedShift,
                        coreCount,
                        cubeCoreMDim,
                        cubeCoreNDim,
                        rhsElemCount,
                        vElemCount,
                        zElemCount,
                        matmulTmpUbSize,
                        rhsWorkspaceOffsetBytes,
                        rhsWorkspaceBytes,
                        vWorkspaceOffsetBytes,
                        vWorkspaceBytes,
                        zWorkspaceOffsetBytes,
                        zWorkspaceBytes,
                        lhsPadWorkspaceOffsetBytes,
                        lhsPadWorkspaceBytes,
                        rhsPadWorkspaceOffsetBytes,
                        rhsPadWorkspaceBytes,
                        zPadWorkspaceOffsetBytes,
                        zPadWorkspaceBytes,
                        cubeM,
                        cubeK,
                        cubeSingleN,
                        cubeTilingData,
                        pipeIn)) {
            return;
        }

        yGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(y),
                                static_cast<uint64_t>(this->numDstBases) * static_cast<uint64_t>(this->polyDegree));
        enableCubePath = false;
        BindWorkspaceBase(reinterpret_cast<__gm__ uint8_t*>(stageWorkspace));
    }

    __aicore__ inline void Process()
    {
        if (!active) {
            return;
        }
        // Match VecCubeVec/tile.cpp: finish the whole vector-side workspace
        // production first, then hand off once to cube.
        BuildRhsAndVWorkspace(coeffBegin, coeffEnd);
        if constexpr (kDebugStopStage == DebugStopStage::AfterWorkspace) {
            PipeBarrier<PIPE_ALL>();
            return;
        }
        if (NeedInternalCubePad()) {
            SyncWorkspaceWriteToVecRead();
            BuildPaddedCubeInputs(cubeM, cubeSingleN, cubeK);
        }
        if constexpr (kDebugStopStage == DebugStopStage::AfterPadInputs) {
            PipeBarrier<PIPE_ALL>();
            return;
        }
        if constexpr (kDebugStopStage == DebugStopStage::AfterWorkspace) {
            SyncHardEvent<AscendC::HardEvent::MTE3_S>();
            PipeBarrier<PIPE_ALL>();
            return;
        }
        SyncVecWriteToCubeRead();
        RunCube();
        PipeBarrier<PIPE_ALL>();
        if constexpr (kDebugStopStage == DebugStopStage::AfterCube) {
            return;
        }
        SyncWorkspaceWriteToVecRead();
        MergeCubeOutputAndCompensate(coeffBegin, coeffEnd);
    }

    __aicore__ inline void ProcessStage2()
    {
        if (!active) {
            return;
        }
        RunCube();
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ProcessStage3()
    {
        if (!active) {
            return;
        }
        MergeCubeOutputAndCompensate(coeffBegin, coeffEnd);
    }

    __aicore__ inline void ProcessStage1()
    {
        if (!active) {
            return;
        }
        BuildRhsAndVWorkspace(coeffBegin, coeffEnd);
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline bool InitCommon(const int32_t* srcBases,
                                      const int32_t* dstBases,
                                      const int32_t* qHatInvModQ,
                                      const int32_t* qHatInvModQShoup,
                                      const int32_t* srcBasesInvFixed,
                                      const int32_t* errorCompCoefs,
                                      const int32_t* errorCompCoefsShoup,
                                      const int32_t* mergeBaseShoup,
                                      int32_t numSrcBases,
                                      int32_t numDstBases,
                                      int32_t polyDegree,
                                      int32_t fixedShift,
                                      int32_t coreCount,
                                      int32_t cubeCoreMDim,
                                      int32_t cubeCoreNDim,
                                      uint32_t rhsElemCount,
                                      uint32_t vElemCount,
                                      uint32_t zElemCount,
                                      uint32_t matmulTmpUbSize,
                                      uint32_t rhsWorkspaceOffsetBytes,
                                      uint32_t rhsWorkspaceBytes,
                                      uint32_t vWorkspaceOffsetBytes,
                                      uint32_t vWorkspaceBytes,
                                      uint32_t zWorkspaceOffsetBytes,
                                      uint32_t zWorkspaceBytes,
                                      uint32_t lhsPadWorkspaceOffsetBytes,
                                      uint32_t lhsPadWorkspaceBytes,
                                      uint32_t rhsPadWorkspaceOffsetBytes,
                                      uint32_t rhsPadWorkspaceBytes,
                                      uint32_t zPadWorkspaceOffsetBytes,
                                      uint32_t zPadWorkspaceBytes,
                                      uint32_t cubeM,
                                      uint32_t cubeK,
                                      uint32_t cubeSingleN,
                                      const TCubeTiling* cubeTilingData,
                                      TPipe* pipeIn)
    {
        pipe = pipeIn;
        active = false;
        enableCubePath = false;

        this->numSrcBases = numSrcBases;
        this->numDstBases = numDstBases;
        this->polyDegree = polyDegree;
        this->fixedShift = fixedShift;
        this->coreCount = coreCount;
        this->cubeCoreMDim = cubeCoreMDim;
        this->cubeCoreNDim = cubeCoreNDim;
        this->rhsElemCount = rhsElemCount;
        this->vElemCount = vElemCount;
        this->zElemCount = zElemCount;
        this->matmulTmpUbSize = matmulTmpUbSize;
        this->rhsWorkspaceOffsetBytes = rhsWorkspaceOffsetBytes;
        this->rhsWorkspaceBytes = rhsWorkspaceBytes;
        this->vWorkspaceOffsetBytes = vWorkspaceOffsetBytes;
        this->vWorkspaceBytes = vWorkspaceBytes;
        this->zWorkspaceOffsetBytes = zWorkspaceOffsetBytes;
        this->zWorkspaceBytes = zWorkspaceBytes;
        this->lhsPadWorkspaceOffsetBytes = lhsPadWorkspaceOffsetBytes;
        this->lhsPadWorkspaceBytes = lhsPadWorkspaceBytes;
        this->rhsPadWorkspaceOffsetBytes = rhsPadWorkspaceOffsetBytes;
        this->rhsPadWorkspaceBytes = rhsPadWorkspaceBytes;
        this->zPadWorkspaceOffsetBytes = zPadWorkspaceOffsetBytes;
        this->zPadWorkspaceBytes = zPadWorkspaceBytes;
        this->cubeM = cubeM;
        this->cubeK = cubeK;
        this->cubeSingleN = cubeSingleN;
        this->cubeTiling = *cubeTilingData;
        if (this->numSrcBases <= 0 || this->numDstBases <= 0 || this->polyDegree <= 0 ||
            this->fixedShift <= 32 || this->numSrcBases > MAX_SRC_BASES || this->numDstBases > MAX_DST_BASES ||
            this->coreCount <= 0 || this->cubeCoreMDim <= 0 || this->cubeCoreNDim <= 0) {
            return false;
        }
        const int32_t rawCoreId = static_cast<int32_t>(GetBlockIdx());
        if (rawCoreId < 0 || rawCoreId >= this->coreCount) {
            return false;
        }
        this->coreId = rawCoreId;
        const int64_t coeffBegin64 = static_cast<int64_t>(this->coreId) * static_cast<int64_t>(this->cubeSingleN);
        if (coeffBegin64 >= static_cast<int64_t>(this->polyDegree)) {
            return false;
        }
        coeffBegin = static_cast<int32_t>(coeffBegin64);
        const int64_t coeffLimit64 = coeffBegin64 + static_cast<int64_t>(this->cubeSingleN);
        const int64_t polyDegree64 = static_cast<int64_t>(this->polyDegree);
        const int64_t coeffEnd64 = coeffLimit64 < polyDegree64 ? coeffLimit64 : polyDegree64;
        coeffEnd = static_cast<int32_t>(coeffEnd64);
        if (coeffEnd <= coeffBegin) {
            return false;
        }

        for (int32_t src = 0; src < this->numSrcBases; ++src) {
            srcBasesCache[src] = static_cast<uint32_t>(srcBases[src]);
            qHatInvModQCache[src] = static_cast<uint32_t>(qHatInvModQ[src]);
            qHatInvModQShoupCache[src] = static_cast<uint32_t>(qHatInvModQShoup[src]);
            srcBasesInvFixedCache[src] = static_cast<uint32_t>(srcBasesInvFixed[src]);
            xRowBaseCache[src] = static_cast<uint64_t>(src) * static_cast<uint64_t>(this->polyDegree);
        }
        for (int32_t dst = 0; dst < this->numDstBases; ++dst) {
            dstBasesCache[dst] = static_cast<uint32_t>(dstBases[dst]);
            errorCompCoefsCache[dst] = static_cast<uint32_t>(errorCompCoefs[dst]);
            errorCompCoefsShoupCache[dst] = static_cast<uint32_t>(errorCompCoefsShoup[dst]);
            mergeBaseShoupCache[dst] = static_cast<uint32_t>(mergeBaseShoup[dst]);
            yRowBaseCache[dst] = static_cast<uint64_t>(dst) * static_cast<uint64_t>(this->polyDegree);
        }

        InitLocalBuffers();
        active = true;
        return true;
    }

    __aicore__ inline void BindWorkspaceBase(__gm__ uint8_t* workspaceBytes)
    {
        stageWorkspaceBase = workspaceBytes;
        rhsWorkspaceBase = reinterpret_cast<__gm__ int8_t*>(workspaceBytes + rhsWorkspaceOffsetBytes);
        vWorkspaceBase = reinterpret_cast<__gm__ int32_t*>(workspaceBytes + vWorkspaceOffsetBytes);
        zWorkspaceBase = reinterpret_cast<__gm__ int32_t*>(workspaceBytes + zWorkspaceOffsetBytes);
        lhsPadWorkspaceBase = reinterpret_cast<__gm__ int8_t*>(workspaceBytes + lhsPadWorkspaceOffsetBytes);
        rhsPadWorkspaceBase = reinterpret_cast<__gm__ int8_t*>(workspaceBytes + rhsPadWorkspaceOffsetBytes);
        zPadWorkspaceBase = reinterpret_cast<__gm__ int32_t*>(workspaceBytes + zPadWorkspaceOffsetBytes);
        rhsWorkspaceGlobal.SetGlobalBuffer(rhsWorkspaceBase, this->rhsElemCount);
        vWorkspaceGlobal.SetGlobalBuffer(vWorkspaceBase, this->vElemCount);
        zWorkspaceGlobal.SetGlobalBuffer(zWorkspaceBase, this->zElemCount);
        zPadWorkspaceGlobal.SetGlobalBuffer(
            zPadWorkspaceBase,
            static_cast<uint64_t>(this->coreCount) * static_cast<uint64_t>(GetPaddedCubeM()) *
                static_cast<uint64_t>(GetPaddedCubeSingleN()));
    }

    __aicore__ inline uint64_t GetStageWorkspaceUsedBytes() const
    {
        return static_cast<uint64_t>(zPadWorkspaceOffsetBytes) + static_cast<uint64_t>(zPadWorkspaceBytes);
    }

    __aicore__ inline void WriteStageWorkspaceHeader() const
    {
        if (coreId != 0 || stageWorkspaceBase == nullptr) {
            return;
        }
        GlobalTensor<int64_t> header;
        header.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(stageWorkspaceBase), META_COUNT);
        header.SetValue(META_USER_WORKSPACE_BYTES, static_cast<int64_t>(GetStageWorkspaceUsedBytes()));
        header.SetValue(META_STAGE1_WORKSPACE_BYTES,
                        static_cast<int64_t>(static_cast<uint64_t>(vWorkspaceOffsetBytes) +
                                             static_cast<uint64_t>(vWorkspaceBytes)));
        header.SetValue(META_RHS_WORKSPACE_OFFSET_BYTES, static_cast<int64_t>(rhsWorkspaceOffsetBytes));
        header.SetValue(META_RHS_WORKSPACE_BYTES, static_cast<int64_t>(rhsWorkspaceBytes));
        header.SetValue(META_V_WORKSPACE_OFFSET_BYTES, static_cast<int64_t>(vWorkspaceOffsetBytes));
        header.SetValue(META_V_WORKSPACE_BYTES, static_cast<int64_t>(vWorkspaceBytes));
        header.SetValue(META_Z_WORKSPACE_OFFSET_BYTES, static_cast<int64_t>(zWorkspaceOffsetBytes));
        header.SetValue(META_Z_WORKSPACE_BYTES, static_cast<int64_t>(zWorkspaceBytes));
        header.SetValue(META_LHS_PAD_WORKSPACE_OFFSET_BYTES, static_cast<int64_t>(lhsPadWorkspaceOffsetBytes));
        header.SetValue(META_LHS_PAD_WORKSPACE_BYTES, static_cast<int64_t>(lhsPadWorkspaceBytes));
        header.SetValue(META_RHS_PAD_WORKSPACE_OFFSET_BYTES, static_cast<int64_t>(rhsPadWorkspaceOffsetBytes));
        header.SetValue(META_RHS_PAD_WORKSPACE_BYTES, static_cast<int64_t>(rhsPadWorkspaceBytes));
        header.SetValue(META_Z_PAD_WORKSPACE_OFFSET_BYTES, static_cast<int64_t>(zPadWorkspaceOffsetBytes));
        header.SetValue(META_Z_PAD_WORKSPACE_BYTES, static_cast<int64_t>(zPadWorkspaceBytes));
        header.SetValue(META_RHS_ELEM_COUNT, static_cast<int64_t>(rhsElemCount));
        header.SetValue(META_V_ELEM_COUNT, static_cast<int64_t>(vElemCount));
        header.SetValue(META_Z_ELEM_COUNT, static_cast<int64_t>(zElemCount));
        header.SetValue(META_CORE_COUNT, static_cast<int64_t>(coreCount));
        header.SetValue(META_CUBE_SINGLE_N, static_cast<int64_t>(cubeSingleN));
        header.SetValue(META_CUBE_M, static_cast<int64_t>(cubeM));
        header.SetValue(META_CUBE_K, static_cast<int64_t>(cubeK));
        header.SetValue(META_PADDED_CUBE_M, static_cast<int64_t>(GetPaddedCubeM()));
        header.SetValue(META_PADDED_CUBE_N, static_cast<int64_t>(GetPaddedCubeSingleN()));
        header.SetValue(META_PADDED_CUBE_K, static_cast<int64_t>(GetPaddedCubeK()));
    }

    template <AscendC::HardEvent event>
    __aicore__ inline void SyncHardEvent() const
    {
        AscendC::TEventID eventId = GetTPipePtr()->FetchEventID(event);
        AscendC::SetFlag<event>(eventId);
        AscendC::WaitFlag<event>(eventId);
        GetTPipePtr()->ReleaseEventID<event>(eventId);
    }

    __aicore__ inline uint32_t AlignUp32(uint32_t value) const
    {
        return ((value + PACK_ALIGN - 1U) / PACK_ALIGN) * PACK_ALIGN;
    }

    __aicore__ inline void InitLocalBuffers()
    {
        pipe->InitBuffer(xBuf, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(zBuf, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(accBuf, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(packedBuf, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(scratchBuf, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(tmp16Buf, VECTOR_CHUNK * sizeof(int16_t) * 2U);
        pipe->InitBuffer(lane0Buf, VECTOR_CHUNK * sizeof(int8_t));
        pipe->InitBuffer(lane1Buf, VECTOR_CHUNK * sizeof(int8_t));
        pipe->InitBuffer(lane2Buf, VECTOR_CHUNK * sizeof(int8_t));
        pipe->InitBuffer(lane3Buf, VECTOR_CHUNK * sizeof(int8_t));

        pipe->InitBuffer(bufA, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(bufB, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(bufC, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(bufD, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(bufE, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(bufF, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(bufG, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(bufH, VECTOR_CHUNK * sizeof(int32_t));

        pipe->InitBuffer(vmmB1, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(vmmB2, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(vmmB3, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(vmmB4, VECTOR_CHUNK * sizeof(int32_t));

        pipe->InitBuffer(hiB1, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(hiB2, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(hiB3, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(hiB4, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(hiB5, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(hiB6, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(hiB7, VECTOR_CHUNK * sizeof(int32_t));
        pipe->InitBuffer(hiB8, VECTOR_CHUNK * sizeof(int32_t));

        if (enableCubePath && NeedInternalCubePad()) {
            pipe->InitBuffer(rhsPadChunkBuf, VECTOR_CHUNK * sizeof(int8_t));
            pipe->InitBuffer(zPadChunkBuf, VECTOR_CHUNK * sizeof(int32_t));
        }
        if (enableCubePath && matmulTmpUbSize > 0U) {
            pipe->InitBuffer(matmulTmpBuf, matmulTmpUbSize);
        }
    }

    __aicore__ inline void SyncVecWriteToCubeRead() const
    {
        PipeBarrier<PIPE_ALL>();
        SyncHardEvent<AscendC::HardEvent::MTE3_MTE1>();
        SyncHardEvent<AscendC::HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void SyncWorkspaceWriteToVecRead() const
    {
        PipeBarrier<PIPE_ALL>();
        SyncHardEvent<AscendC::HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void ZeroLocal(LocalTensor<int32_t> local, uint32_t length) const
    {
        Duplicate(local, static_cast<int32_t>(0), length);
    }

    __aicore__ inline void ZeroLocalI8(LocalTensor<int8_t> local, uint32_t length) const
    {
        for (uint32_t idx = 0; idx < length; ++idx) {
            local.SetValue(idx, static_cast<int8_t>(0));
        }
    }

    __aicore__ inline void CopyLocal(LocalTensor<int32_t> dst, LocalTensor<int32_t> src, uint32_t length) const
    {
        Muls(dst, src, 1, length);
    }

    __aicore__ inline void CopyInInt32Chunk(LocalTensor<int32_t> dst,
                                            GlobalTensor<int32_t>& src,
                                            uint64_t offset,
                                            uint32_t validLength,
                                            uint32_t workLength)
    {
        ZeroLocal(dst, workLength);
        const DataCopyExtParams copyParams{
            1,
            static_cast<uint32_t>(validLength * sizeof(int32_t)),
            0U,
            0U,
            0U};
        const DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
        DataCopyPad(dst, src[offset], copyParams, padParams);
        SyncHardEvent<AscendC::HardEvent::MTE2_V>();
    }

    __aicore__ inline void CopyInInt8Chunk(LocalTensor<int8_t> dst,
                                           GlobalTensor<int8_t>& src,
                                           uint64_t offset,
                                           uint32_t validLength,
                                           uint32_t workLength)
    {
        ZeroLocalI8(dst, workLength);
        const DataCopyExtParams copyParams{
            1,
            static_cast<uint32_t>(validLength * sizeof(int8_t)),
            0U,
            0U,
            0U};
        const DataCopyPadExtParams<int8_t> padParams{false, 0U, 0U, 0};
        DataCopyPad(dst, src[offset], copyParams, padParams);
        SyncHardEvent<AscendC::HardEvent::MTE2_V>();
    }

    __aicore__ inline void CopyInInt8ChunkWithRightPad(LocalTensor<int8_t> dst,
                                                       GlobalTensor<int8_t>& src,
                                                       uint64_t offset,
                                                       uint32_t validLength,
                                                       uint32_t workLength)
    {
        const uint32_t rightPadding = workLength > validLength ? (workLength - validLength) : 0U;
        const DataCopyExtParams copyParams{
            1,
            static_cast<uint32_t>(validLength * sizeof(int8_t)),
            0U,
            0U,
            0U};
        const DataCopyPadExtParams<int8_t> padParams{
            rightPadding > 0U, 0U, static_cast<uint8_t>(rightPadding), static_cast<int8_t>(0)};
        DataCopyPad(dst, src[offset], copyParams, padParams);
    }

    __aicore__ inline void CopyOutInt32Chunk(GlobalTensor<int32_t>& dst,
                                             uint64_t offset,
                                             LocalTensor<int32_t> src,
                                             uint32_t validLength)
    {
        const DataCopyExtParams copyParams{
            1,
            static_cast<uint32_t>(validLength * sizeof(int32_t)),
            0U,
            0U,
            0U};
        SyncHardEvent<AscendC::HardEvent::V_MTE3>();
        DataCopyPad(dst[offset], src, copyParams);
    }

    __aicore__ inline void CopyOutInt8Chunk(GlobalTensor<int8_t>& dst,
                                            uint64_t offset,
                                            LocalTensor<int8_t> src,
                                            uint32_t validLength)
    {
        const DataCopyExtParams copyParams{
            1,
            static_cast<uint32_t>(validLength * sizeof(int8_t)),
            0U,
            0U,
            0U};
        SyncHardEvent<AscendC::HardEvent::V_MTE3>();
        DataCopyPad(dst[offset], src, copyParams);
    }

    __aicore__ inline void CopyOutInt8ChunkFromMte2(GlobalTensor<int8_t>& dst,
                                                    uint64_t offset,
                                                    LocalTensor<int8_t> src,
                                                    uint32_t validLength)
    {
        const DataCopyExtParams copyParams{
            1,
            static_cast<uint32_t>(validLength * sizeof(int8_t)),
            0U,
            0U,
            0U};
        SyncHardEvent<AscendC::HardEvent::MTE2_MTE3>();
        DataCopyPad(dst[offset], src, copyParams);
    }

    __aicore__ inline void CopyOutInt8ChunkFromScalar(GlobalTensor<int8_t>& dst,
                                                      uint64_t offset,
                                                      LocalTensor<int8_t> src,
                                                      uint32_t validLength)
    {
        const DataCopyExtParams copyParams{
            1,
            static_cast<uint32_t>(validLength * sizeof(int8_t)),
            0U,
            0U,
            0U};
        SyncHardEvent<AscendC::HardEvent::S_MTE3>();
        DataCopyPad(dst[offset], src, copyParams);
    }

    __aicore__ inline void WaitInt8ChunkReusableAfterCopyOut() const
    {
        SyncHardEvent<AscendC::HardEvent::MTE3_S>();
        SyncHardEvent<AscendC::HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void CopyOutInt8Full(GlobalTensor<int8_t>& dst, LocalTensor<int8_t> src, uint32_t length)
    {
        const DataCopyExtParams copyParams{
            1,
            static_cast<uint32_t>(length * sizeof(int8_t)),
            0U,
            0U,
            0U};
        SyncHardEvent<AscendC::HardEvent::V_MTE3>();
        DataCopyPad(dst[0], src, copyParams);
    }

    __aicore__ inline void U32Lo16Local(LocalTensor<int32_t> out,
                                        LocalTensor<int32_t> in,
                                        uint32_t length) const
    {
        auto inU32 = in.template ReinterpretCast<uint32_t>();
        auto outU32 = out.template ReinterpretCast<uint32_t>();
        ShiftLeft(outU32, inU32, static_cast<uint32_t>(16), length);
        ShiftRight(outU32, outU32, static_cast<uint32_t>(16), length);
    }

    __aicore__ inline void U32Hi16Local(LocalTensor<int32_t> out,
                                        LocalTensor<int32_t> in,
                                        uint32_t length) const
    {
        auto inU32 = in.template ReinterpretCast<uint32_t>();
        auto outU32 = out.template ReinterpretCast<uint32_t>();
        ShiftRight(outU32, inU32, static_cast<uint32_t>(16), length);
    }

    __aicore__ inline void U32Lo8Local(LocalTensor<int32_t> out,
                                       LocalTensor<int32_t> in,
                                       uint32_t length) const
    {
        auto inU32 = in.template ReinterpretCast<uint32_t>();
        auto outU32 = out.template ReinterpretCast<uint32_t>();
        ShiftLeft(outU32, inU32, static_cast<uint32_t>(24), length);
        ShiftRight(outU32, outU32, static_cast<uint32_t>(24), length);
    }

    __aicore__ inline void BitwiseAnd32(LocalTensor<int32_t> dst,
                                        LocalTensor<int32_t> a,
                                        LocalTensor<int32_t> b,
                                        uint32_t length) const
    {
        auto aU16 = a.template ReinterpretCast<uint16_t>();
        auto bU16 = b.template ReinterpretCast<uint16_t>();
        auto dU16 = dst.template ReinterpretCast<uint16_t>();
        And(dU16, aU16, bU16, length * 2U);
    }

    __aicore__ inline void BitwiseOr32(LocalTensor<int32_t> dst,
                                       LocalTensor<int32_t> a,
                                       LocalTensor<int32_t> b,
                                       uint32_t length) const
    {
        auto aU16 = a.template ReinterpretCast<uint16_t>();
        auto bU16 = b.template ReinterpretCast<uint16_t>();
        auto dU16 = dst.template ReinterpretCast<uint16_t>();
        Or(dU16, aU16, bU16, length * 2U);
    }

    __aicore__ inline void BitwiseNot32(LocalTensor<int32_t> dst,
                                        LocalTensor<int32_t> a,
                                        uint32_t length) const
    {
        auto aU16 = a.template ReinterpretCast<uint16_t>();
        auto dU16 = dst.template ReinterpretCast<uint16_t>();
        Not(dU16, aU16, length * 2U);
    }

    __aicore__ inline void ComputeAddCarry(LocalTensor<int32_t> carry01,
                                           LocalTensor<int32_t> a,
                                           LocalTensor<int32_t> b,
                                           LocalTensor<int32_t> sum,
                                           uint32_t length) const
    {
        BitwiseAnd32(vmmTemp1(), a, b, length);
        BitwiseOr32(vmmTemp2(), a, b, length);
        BitwiseNot32(vmmTemp3(), sum, length);
        BitwiseAnd32(vmmTemp2(), vmmTemp2(), vmmTemp3(), length);
        BitwiseOr32(vmmTemp1(), vmmTemp1(), vmmTemp2(), length);
        auto tmpU32 = vmmTemp1().template ReinterpretCast<uint32_t>();
        auto outU32 = carry01.template ReinterpretCast<uint32_t>();
        ShiftRight(outU32, tmpU32, static_cast<uint32_t>(31), length);
    }

    __aicore__ inline void MulHiU32LocalVV(LocalTensor<int32_t> hiOut,
                                           LocalTensor<int32_t> aLocal,
                                           LocalTensor<int32_t> bLocal,
                                           uint32_t length) const
    {
        U32Lo16Local(hiTemp1(), aLocal, length);
        U32Hi16Local(hiTemp2(), aLocal, length);
        U32Lo16Local(hiTemp3(), bLocal, length);
        U32Hi16Local(hiTemp4(), bLocal, length);

        Mul(hiTemp7(), hiTemp1(), hiTemp3(), length);
        Mul(hiOut, hiTemp2(), hiTemp4(), length);
        Mul(hiTemp5(), hiTemp1(), hiTemp4(), length);
        Mul(hiTemp6(), hiTemp2(), hiTemp3(), length);

        U32Lo16Local(hiTemp1(), hiTemp5(), length);
        U32Hi16Local(hiTemp2(), hiTemp5(), length);
        U32Lo16Local(hiTemp3(), hiTemp6(), length);
        U32Hi16Local(hiTemp4(), hiTemp6(), length);

        Add(hiTemp3(), hiTemp1(), hiTemp3(), length);
        U32Lo16Local(hiTemp1(), hiTemp3(), length);
        {
            auto sumU32 = hiTemp3().template ReinterpretCast<uint32_t>();
            ShiftRight(sumU32, sumU32, static_cast<uint32_t>(16), length);
        }
        Add(hiTemp2(), hiTemp2(), hiTemp4(), length);
        Add(hiTemp2(), hiTemp2(), hiTemp3(), length);

        {
            auto tmpU32 = hiTemp1().template ReinterpretCast<uint32_t>();
            ShiftLeft(tmpU32, tmpU32, static_cast<uint32_t>(16), length);
        }
        Add(hiTemp3(), hiTemp7(), hiTemp1(), length);
        ComputeAddCarry(hiTemp4(), hiTemp7(), hiTemp1(), hiTemp3(), length);

        Add(hiOut, hiOut, hiTemp2(), length);
        Add(hiOut, hiOut, hiTemp4(), length);
    }

    __aicore__ inline void MulHiU32LocalVS(LocalTensor<int32_t> hiOut,
                                           LocalTensor<int32_t> aLocal,
                                           uint32_t rhs,
                                           uint32_t length) const
    {
        if (length == 0U) {
            return;
        }

        const int32_t rhsLo = static_cast<int32_t>(rhs & 0xFFFFU);
        const int32_t rhsHi = static_cast<int32_t>((rhs >> 16) & 0xFFFFU);

        U32Lo16Local(hiTemp6(), aLocal, length);
        U32Hi16Local(hiTemp7(), aLocal, length);

        Muls(hiTemp1(), hiTemp6(), rhsLo, length);
        {
            auto p0U32 = hiTemp1().template ReinterpretCast<uint32_t>();
            auto carry0U32 = hiOut.template ReinterpretCast<uint32_t>();
            ShiftRight(carry0U32, p0U32, static_cast<uint32_t>(16), length);
        }

        Muls(hiTemp6(), hiTemp6(), rhsHi, length);
        U32Hi16Local(hiTemp2(), hiTemp6(), length);
        U32Lo16Local(hiTemp6(), hiTemp6(), length);

        Muls(hiTemp7(), hiTemp7(), rhsLo, length);
        U32Lo16Local(hiOut, hiTemp7(), length);
        Add(hiTemp6(), hiTemp6(), hiOut, length);

        U32Lo16Local(hiOut, aLocal, length);
        Muls(hiOut, hiOut, rhsLo, length);
        {
            auto p0U32 = hiOut.template ReinterpretCast<uint32_t>();
            auto carry0U32 = hiOut.template ReinterpretCast<uint32_t>();
            ShiftRight(carry0U32, p0U32, static_cast<uint32_t>(16), length);
        }
        Add(hiTemp6(), hiTemp6(), hiOut, length);

        {
            auto sumLoU32 = hiTemp6().template ReinterpretCast<uint32_t>();
            auto carry16U32 = hiOut.template ReinterpretCast<uint32_t>();
            ShiftRight(carry16U32, sumLoU32, static_cast<uint32_t>(16), length);
        }

        U32Hi16Local(hiTemp7(), hiTemp7(), length);
        Add(hiTemp2(), hiTemp2(), hiTemp7(), length);
        Add(hiTemp2(), hiTemp2(), hiOut, length);

        U32Hi16Local(hiOut, aLocal, length);
        Muls(hiOut, hiOut, rhsHi, length);
        Add(hiOut, hiOut, hiTemp2(), length);
    }

    __aicore__ inline void MulHiI32LocalVS(LocalTensor<int32_t> hiOut,
                                           LocalTensor<int32_t> aLocal,
                                           int32_t rhs,
                                           uint32_t length) const
    {
        if (length == 0U) {
            return;
        }
        // BConv only feeds non-negative lane values here, so signed/unsigned high32
        // are identical; keep the scalar path to avoid the buggy VV broadcast path.
        MulHiU32LocalVS(hiOut, aLocal, static_cast<uint32_t>(rhs), length);
    }

    __aicore__ inline void NormalizeMod(LocalTensor<int32_t> dst,
                                        LocalTensor<int32_t> in,
                                        uint32_t mod,
                                        uint32_t length) const
    {
        auto inU32 = in.template ReinterpretCast<uint32_t>();
        auto signU32 = vmmTemp1().template ReinterpretCast<uint32_t>();
        ShiftRight(signU32, inU32, static_cast<uint32_t>(31), length);
        Muls(vmmTemp2(), vmmTemp1(), static_cast<int32_t>(mod), length);
        Add(vmmTemp3(), in, vmmTemp2(), length);

        Adds(vmmTemp4(), vmmTemp3(), -static_cast<int32_t>(mod), length);
        auto tmp4U32 = vmmTemp4().template ReinterpretCast<uint32_t>();
        auto sign2U32 = vmmTemp1().template ReinterpretCast<uint32_t>();
        ShiftRight(sign2U32, tmp4U32, static_cast<uint32_t>(31), length);
        Muls(vmmTemp2(), vmmTemp1(), static_cast<int32_t>(mod), length);
        Add(dst, vmmTemp4(), vmmTemp2(), length);
    }

    __aicore__ inline void AddModVec(LocalTensor<int32_t> dst,
                                     LocalTensor<int32_t> a,
                                     LocalTensor<int32_t> b,
                                     uint32_t mod,
                                     uint32_t length) const
    {
        Add(hiTemp7(), a, b, length);
        Adds(hiTemp8(), hiTemp7(), -static_cast<int32_t>(mod), length);

        auto tmp8U32 = hiTemp8().template ReinterpretCast<uint32_t>();
        auto signU32 = hiTemp7().template ReinterpretCast<uint32_t>();
        ShiftRight(signU32, tmp8U32, static_cast<uint32_t>(31), length);

        Muls(hiTemp7(), hiTemp7(), static_cast<int32_t>(mod), length);
        Add(dst, hiTemp8(), hiTemp7(), length);
    }

    __aicore__ inline void SubModVec(LocalTensor<int32_t> dst,
                                     LocalTensor<int32_t> a,
                                     LocalTensor<int32_t> b,
                                     uint32_t mod,
                                     uint32_t length) const
    {
        Sub(hiTemp7(), a, b, length);
        auto tmp7U32 = hiTemp7().template ReinterpretCast<uint32_t>();
        auto signU32 = hiTemp8().template ReinterpretCast<uint32_t>();
        ShiftRight(signU32, tmp7U32, static_cast<uint32_t>(31), length);

        Muls(hiTemp8(), hiTemp8(), static_cast<int32_t>(mod), length);
        Add(dst, hiTemp7(), hiTemp8(), length);
    }

    __aicore__ inline void VectorMulModShoup(LocalTensor<int32_t> outLocal,
                                             LocalTensor<int32_t> inLocal,
                                             uint32_t rhs,
                                             uint32_t rhsShoup,
                                             uint32_t mod,
                                             uint32_t length) const
    {
        const int32_t rhsShoupTwice = static_cast<int32_t>(rhsShoup << 1U);
        Muls(temp1(), inLocal, static_cast<int32_t>(rhs), length);
        MulHiI32LocalVS(temp2(), inLocal, rhsShoupTwice, length);
        Muls(temp3(), temp2(), static_cast<int32_t>(mod), length);
        Sub(temp4(), temp1(), temp3(), length);
        NormalizeMod(outLocal, temp4(), mod, length);
    }

    __aicore__ inline void AccumulateV(LocalTensor<int32_t> accLo,
                                       LocalTensor<int32_t> accHi,
                                       LocalTensor<int32_t> tRowLocal,
                                       uint32_t invFixed,
                                       uint32_t length) const
    {
        Muls(temp2(), tRowLocal, static_cast<int32_t>(invFixed), length);
        MulHiI32LocalVS(temp8(), tRowLocal, static_cast<int32_t>(invFixed), length);

        Add(temp1(), accLo, temp2(), length);
        ComputeAddCarry(temp3(), accLo, temp2(), temp1(), length);
        CopyLocal(accLo, temp1(), length);

        Add(accHi, accHi, temp8(), length);
        Add(accHi, accHi, temp3(), length);
    }

    __aicore__ inline void PackI32ToBalancedWord32Local(LocalTensor<int32_t> packedWords,
                                                        LocalTensor<int32_t> values,
                                                        LocalTensor<int32_t> scratch,
                                                        uint32_t length) const
    {
        U32Lo8Local(packedWords, values, length);
        for (uint32_t chunk = 1U; chunk < BYTE_LANES; ++chunk) {
            Adds(values, values, static_cast<int32_t>(128), length);
            ShiftRight(values, values, static_cast<int32_t>(8), length);
            U32Lo8Local(scratch, values, length);
            auto scratchU32 = scratch.template ReinterpretCast<uint32_t>();
            ShiftLeft(scratchU32, scratchU32, static_cast<uint32_t>(chunk * 8U), length);
            Add(packedWords, packedWords, scratch, length);
        }
    }

    __aicore__ inline void StorePackedByteLane(LocalTensor<int8_t> out,
                                               LocalTensor<int32_t> packed,
                                               LocalTensor<int32_t> scratch,
                                               LocalTensor<int16_t> tmp16,
                                               uint32_t byteShift,
                                               uint32_t length) const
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

    __aicore__ inline void BuildRhsAndVWorkspace(int32_t vecCoeffBegin, int32_t vecCoeffEnd)
    {
        auto xLocal = xBuf.Get<int32_t>();
        auto accLo = zBuf.Get<int32_t>();
        auto accHi = accBuf.Get<int32_t>();
        auto packed = packedBuf.Get<int32_t>();
        auto scratch = scratchBuf.Get<int32_t>();
        auto tmp16 = tmp16Buf.Get<int16_t>();
        auto lane0 = lane0Buf.Get<int8_t>();
        auto lane1 = lane1Buf.Get<int8_t>();
        auto lane2 = lane2Buf.Get<int8_t>();
        auto lane3 = lane3Buf.Get<int8_t>();
        const uint32_t vShift = static_cast<uint32_t>(fixedShift - 32);
        const float deqScale = 1.0f;
        const int16_t deqOffset = 0;
        const bool signMode = true;
        SetDeqScale(deqScale, deqOffset, signMode);

        for (int32_t coeffOffset = vecCoeffBegin; coeffOffset < vecCoeffEnd;
             coeffOffset += static_cast<int32_t>(VECTOR_CHUNK)) {
            const uint32_t validLength = static_cast<uint32_t>(
                (vecCoeffEnd - coeffOffset) > static_cast<int32_t>(VECTOR_CHUNK)
                    ? VECTOR_CHUNK
                    : static_cast<uint32_t>(vecCoeffEnd - coeffOffset));
            const uint32_t workLength = AlignUp32(validLength);
            ZeroLocal(accLo, workLength);
            ZeroLocal(accHi, workLength);

            for (int32_t srcRow = 0; srcRow < numSrcBases; ++srcRow) {
                const uint32_t mod = srcBasesCache[srcRow];
                const uint32_t qHatInv = qHatInvModQCache[srcRow];
                const uint32_t qHatInvShoup = qHatInvModQShoupCache[srcRow];
                const uint32_t invFixed = srcBasesInvFixedCache[srcRow];
                const uint64_t xOffset = xRowBaseCache[srcRow] + static_cast<uint64_t>(coeffOffset);
                CopyInInt32Chunk(xLocal, xGlobal, xOffset, validLength, workLength);

                VectorMulModShoup(xLocal, xLocal, qHatInv, qHatInvShoup, mod, workLength);
                AccumulateV(accLo, accHi, xLocal, invFixed, workLength);
                PackI32ToBalancedWord32Local(packed, xLocal, scratch, workLength);
                StorePackedByteLane(lane0, packed, scratch, tmp16, 0U, workLength);
                StorePackedByteLane(lane1, packed, scratch, tmp16, 8U, workLength);
                StorePackedByteLane(lane2, packed, scratch, tmp16, 16U, workLength);
                StorePackedByteLane(lane3, packed, scratch, tmp16, 24U, workLength);

                const uint64_t rhsRowStride = static_cast<uint64_t>(GetRhsRowStride());
                const uint64_t laneBase =
                    GetRhsCoreTileBase() +
                    static_cast<uint64_t>(srcRow * BYTE_LANES) * rhsRowStride +
                    static_cast<uint64_t>(coeffOffset - coeffBegin);
                CopyOutInt8Chunk(rhsWorkspaceGlobal, laneBase, lane0, validLength);
                CopyOutInt8Chunk(rhsWorkspaceGlobal, laneBase + rhsRowStride, lane1, validLength);
                CopyOutInt8Chunk(rhsWorkspaceGlobal,
                                 laneBase + rhsRowStride * 2ULL,
                                 lane2,
                                 validLength);
                CopyOutInt8Chunk(rhsWorkspaceGlobal,
                                 laneBase + rhsRowStride * 3ULL,
                                 lane3,
                                 validLength);
                PipeBarrier<PIPE_ALL>();
            }

            auto accHiU32 = accHi.template ReinterpretCast<uint32_t>();
            auto vValsU32 = xLocal.template ReinterpretCast<uint32_t>();
            ShiftRight(vValsU32, accHiU32, vShift, workLength);
            if (numSrcBases > 2) {
                // The fixed-point reciprocal path underestimates v by 1 once three
                // or more q-bases participate; compensate before writing workspace.
                Adds(xLocal, xLocal, static_cast<int32_t>(1), workLength);
            }
            const uint64_t vBase = GetVCoreTileBase() + static_cast<uint64_t>(coeffOffset - coeffBegin);
            CopyOutInt32Chunk(vWorkspaceGlobal, vBase, xLocal, validLength);
            PipeBarrier<PIPE_ALL>();
        }

        ZeroRhsAndVTail(static_cast<uint32_t>(vecCoeffEnd - coeffBegin));
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ZeroRhsAndVTail(uint32_t validCoeffCount)
    {
        auto zeroI8 = lane0Buf.Get<int8_t>();
        auto zeroI32 = xBuf.Get<int32_t>();
        const uint32_t rhsRowStride = GetRhsRowStride();
        if (validCoeffCount < rhsRowStride) {
            for (uint32_t tailOffset = validCoeffCount; tailOffset < rhsRowStride; tailOffset += VECTOR_CHUNK) {
                const uint32_t chunkLen =
                    (rhsRowStride - tailOffset) > VECTOR_CHUNK ? VECTOR_CHUNK : (rhsRowStride - tailOffset);
                ZeroLocalI8(zeroI8, chunkLen);

                for (uint32_t row = 0; row < cubeK; ++row) {
                    const uint64_t rowBase =
                        GetRhsCoreTileBase() + static_cast<uint64_t>(row) * static_cast<uint64_t>(rhsRowStride) + tailOffset;
                    CopyOutInt8Chunk(rhsWorkspaceGlobal, rowBase, zeroI8, chunkLen);
                }
            }
        }

        if (validCoeffCount < cubeSingleN) {
            for (uint32_t tailOffset = validCoeffCount; tailOffset < cubeSingleN; tailOffset += VECTOR_CHUNK) {
                const uint32_t chunkLen =
                    (cubeSingleN - tailOffset) > VECTOR_CHUNK ? VECTOR_CHUNK : (cubeSingleN - tailOffset);
                ZeroLocal(zeroI32, AlignUp32(chunkLen));
                CopyOutInt32Chunk(vWorkspaceGlobal, GetVCoreTileBase() + tailOffset, zeroI32, chunkLen);
            }
        }

        if (!NeedInternalCubePad()) {
            return;
        }

        for (uint32_t row = cubeK; row < GetPaddedCubeK(); ++row) {
            for (uint32_t col = 0; col < rhsRowStride; col += VECTOR_CHUNK) {
                const uint32_t chunkLen = (rhsRowStride - col) > VECTOR_CHUNK ? VECTOR_CHUNK : (rhsRowStride - col);
                ZeroLocalI8(zeroI8, chunkLen);
                const uint64_t rowBase =
                    GetRhsCoreTileBase() + static_cast<uint64_t>(row) * static_cast<uint64_t>(rhsRowStride) + col;
                CopyOutInt8Chunk(rhsWorkspaceGlobal, rowBase, zeroI8, chunkLen);
            }
        }
    }

    __aicore__ inline uint32_t AlignUpTo(uint32_t value, uint32_t align) const
    {
        if (align == 0U) {
            return value;
        }
        return ((value + align - 1U) / align) * align;
    }

    __aicore__ inline uint32_t GetBaseM() const
    {
        return cubeTiling.baseM > 0 ? static_cast<uint32_t>(cubeTiling.baseM) : 1U;
    }

    __aicore__ inline uint32_t GetBaseN() const
    {
        return cubeTiling.baseN > 0 ? static_cast<uint32_t>(cubeTiling.baseN) : 1U;
    }

    __aicore__ inline uint32_t GetBaseK() const
    {
        return cubeTiling.baseK > 0 ? static_cast<uint32_t>(cubeTiling.baseK) : 1U;
    }

    __aicore__ inline uint32_t GetPaddedCubeM() const
    {
        return AlignUpTo(cubeM, GetBaseM());
    }

    __aicore__ inline uint32_t GetPaddedCubeSingleN() const
    {
        return AlignUpTo(cubeSingleN, GetBaseN());
    }

    __aicore__ inline uint32_t GetPaddedCubeK() const
    {
        return AlignUpTo(cubeK, GetBaseK());
    }

    __aicore__ inline bool NeedInternalCubePad() const
    {
        return cubeM < GetBaseM() || cubeSingleN < GetBaseN() || cubeK < GetBaseK();
    }

    __aicore__ inline void BuildPaddedCubeInputs(uint32_t singleM, uint32_t singleN, uint32_t singleK)
    {
        (void)singleM;
        (void)singleN;
        (void)singleK;
    }

    __aicore__ inline void RunCube()
    {
        const uint32_t singleM = static_cast<uint32_t>(cubeTiling.M);
        const uint32_t singleN = static_cast<uint32_t>(cubeTiling.N);
        const uint32_t singleK = static_cast<uint32_t>(cubeTiling.Ka);
        const bool useInternalPad = NeedInternalCubePad();

        if (matmulTmpUbSize > 0U) {
            LocalTensor<uint8_t> matmulTmp = matmulTmpBuf.Get<uint8_t>();
            matmulObj.SetLocalWorkspace(matmulTmp);
        }
        if (!useInternalPad) {
            GlobalTensor<int8_t> rhsSlice;
            GlobalTensor<int32_t> zSlice;
            matmulObj.SetSingleShape(singleM, singleN, singleK);
            matmulObj.SetTail(static_cast<int32_t>(singleM), static_cast<int32_t>(singleN), static_cast<int32_t>(singleK));
            rhsSlice.SetGlobalBuffer(rhsWorkspaceBase + GetRhsCoreTileBase(),
                                     static_cast<uint64_t>(cubeK) * static_cast<uint64_t>(cubeSingleN));
            zSlice.SetGlobalBuffer(zWorkspaceBase + GetZCoreTileBase(),
                                   static_cast<uint64_t>(cubeM) * static_cast<uint64_t>(cubeSingleN));
            matmulObj.SetTensorA(lhsDenseGlobal, false);
            matmulObj.SetTensorB(rhsSlice, false);
            matmulObj.template IterateAll<false>(zSlice, false, true, true);
            matmulObj.End();
        } else {
            const uint32_t paddedM = GetPaddedCubeM();
            const uint32_t paddedN = GetPaddedCubeSingleN();
            GlobalTensor<int8_t> rhsPadSlice;
            GlobalTensor<int32_t> zPadSlice;
            const uint32_t paddedK = GetPaddedCubeK();

            matmulObj.SetSingleShape(singleM, singleN, singleK);
            matmulObj.SetTail(static_cast<int32_t>(singleM), static_cast<int32_t>(singleN), static_cast<int32_t>(singleK));

            rhsPadSlice.SetGlobalBuffer(rhsWorkspaceBase + GetRhsCoreTileBase(),
                                        static_cast<uint64_t>(paddedK) * static_cast<uint64_t>(paddedN));
            zPadSlice.SetGlobalBuffer(zPadWorkspaceBase + GetZPadCoreTileBase(),
                                      static_cast<uint64_t>(paddedM) * static_cast<uint64_t>(paddedN));

            matmulObj.SetTensorA(lhsDenseGlobal, false);
            matmulObj.SetTensorB(rhsPadSlice, false);
            matmulObj.template IterateAll<false>(zPadSlice, false, true, true);
            matmulObj.End();
        }
    }

    __aicore__ inline uint64_t GetLogicalZReadBase(uint32_t logicalRow, int32_t coeffOffset) const
    {
        const uint64_t colOffset = static_cast<uint64_t>(coeffOffset - coeffBegin);
        if (NeedInternalCubePad()) {
            return GetZPadCoreTileBase() + static_cast<uint64_t>(logicalRow) * static_cast<uint64_t>(GetPaddedCubeSingleN()) +
                   colOffset;
        }
        return GetZCoreTileBase() + static_cast<uint64_t>(logicalRow) * static_cast<uint64_t>(cubeSingleN) + colOffset;
    }

    __aicore__ inline void CopyInLogicalZChunk(LocalTensor<int32_t> dst,
                                               uint32_t logicalRow,
                                               int32_t coeffOffset,
                                               uint32_t validLength,
                                               uint32_t workLength)
    {
        const uint64_t zBase = GetLogicalZReadBase(logicalRow, coeffOffset);
        if (NeedInternalCubePad()) {
            CopyInInt32Chunk(dst, zPadWorkspaceGlobal, zBase, validLength, workLength);
            return;
        }
        CopyInInt32Chunk(dst, zWorkspaceGlobal, zBase, validLength, workLength);
    }

    __aicore__ inline void MergeCubeOutputAndCompensate(int32_t vecCoeffBegin, int32_t vecCoeffEnd)
    {
        auto zLocal = zBuf.Get<int32_t>();
        auto vLocal = xBuf.Get<int32_t>();
        auto accLocal = accBuf.Get<int32_t>();
        auto zLocal1 = scratchBuf.Get<int32_t>();
        auto accLocal1 = packedBuf.Get<int32_t>();
        auto outTmp0 = temp5();
        auto outTmp1 = temp6();
        auto tmpNorm0 = temp7();
        auto tmpNorm1 = temp8();

        for (int32_t coeffOffset = vecCoeffBegin; coeffOffset < vecCoeffEnd;
             coeffOffset += static_cast<int32_t>(VECTOR_CHUNK)) {
            const uint32_t validLength = static_cast<uint32_t>(
                (vecCoeffEnd - coeffOffset) > static_cast<int32_t>(VECTOR_CHUNK)
                    ? VECTOR_CHUNK
                    : static_cast<uint32_t>(vecCoeffEnd - coeffOffset));
            const uint32_t workLength = AlignUp32(validLength);
            const uint64_t vBase = GetVCoreTileBase() + static_cast<uint64_t>(coeffOffset - coeffBegin);

            // Reuse the same v chunk across all destination bases, matching the
            // fused v3 path instead of rereading it once per dst row.
            CopyInInt32Chunk(vLocal, vWorkspaceGlobal, vBase, validLength, workLength);

            for (int32_t dstRow = 0; dstRow < numDstBases; dstRow += 2) {
                const int32_t dstTile = (dstRow + 1 < numDstBases) ? 2 : 1;
                const uint32_t mod0 = dstBasesCache[dstRow];
                const uint32_t errCoef0 = errorCompCoefsCache[dstRow];
                const uint32_t errCoefShoup0 = errorCompCoefsShoupCache[dstRow];
                const uint32_t mergeBaseShoup0 = mergeBaseShoupCache[dstRow];

                uint32_t mod1 = 0U;
                uint32_t errCoef1 = 0U;
                uint32_t errCoefShoup1 = 0U;
                uint32_t mergeBaseShoup1 = 0U;
                if (dstTile == 2) {
                    mod1 = dstBasesCache[dstRow + 1];
                    errCoef1 = errorCompCoefsCache[dstRow + 1];
                    errCoefShoup1 = errorCompCoefsShoupCache[dstRow + 1];
                    mergeBaseShoup1 = mergeBaseShoupCache[dstRow + 1];
                }

                CopyInLogicalZChunk(
                    zLocal, static_cast<uint32_t>(dstRow * BYTE_LANES + 3), coeffOffset, validLength, workLength);
                NormalizeMod(accLocal, zLocal, mod0, workLength);
                if (dstTile == 2) {
                    CopyInLogicalZChunk(
                        zLocal1, static_cast<uint32_t>((dstRow + 1) * BYTE_LANES + 3), coeffOffset, validLength, workLength);
                    NormalizeMod(accLocal1, zLocal1, mod1, workLength);
                }

                for (int32_t lane = BYTE_LANES - 2; lane >= 0; --lane) {
                    CopyInLogicalZChunk(
                        zLocal, static_cast<uint32_t>(dstRow * BYTE_LANES + lane), coeffOffset, validLength, workLength);
                    VectorMulModShoup(accLocal, accLocal, MERGE_BASE, mergeBaseShoup0, mod0, workLength);
                    NormalizeMod(tmpNorm0, zLocal, mod0, workLength);
                    AddModVec(accLocal, accLocal, tmpNorm0, mod0, workLength);

                    if (dstTile == 2) {
                        CopyInLogicalZChunk(
                            zLocal1,
                            static_cast<uint32_t>((dstRow + 1) * BYTE_LANES + lane),
                            coeffOffset,
                            validLength,
                            workLength);
                        VectorMulModShoup(accLocal1, accLocal1, MERGE_BASE, mergeBaseShoup1, mod1, workLength);
                        NormalizeMod(tmpNorm1, zLocal1, mod1, workLength);
                        AddModVec(accLocal1, accLocal1, tmpNorm1, mod1, workLength);
                    }
                }

                VectorMulModShoup(tmpNorm0, vLocal, errCoef0, errCoefShoup0, mod0, workLength);
                SubModVec(outTmp0, accLocal, tmpNorm0, mod0, workLength);
                const uint64_t yOffset0 = yRowBaseCache[dstRow] + static_cast<uint64_t>(coeffOffset);
                CopyOutInt32Chunk(yGlobal, yOffset0, outTmp0, validLength);

                if (dstTile == 2) {
                    VectorMulModShoup(tmpNorm1, vLocal, errCoef1, errCoefShoup1, mod1, workLength);
                    SubModVec(outTmp1, accLocal1, tmpNorm1, mod1, workLength);
                    const uint64_t yOffset1 = yRowBaseCache[dstRow + 1] + static_cast<uint64_t>(coeffOffset);
                    CopyOutInt32Chunk(yGlobal, yOffset1, outTmp1, validLength);
                }
            }
        }
    }

    __aicore__ inline LocalTensor<int32_t> temp1() const { return bufA.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> temp2() const { return bufB.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> temp3() const { return bufC.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> temp4() const { return bufD.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> temp5() const { return bufE.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> temp6() const { return bufF.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> temp7() const { return bufG.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> temp8() const { return bufH.Get<int32_t>(); }

    __aicore__ inline LocalTensor<int32_t> vmmTemp1() const { return vmmB1.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> vmmTemp2() const { return vmmB2.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> vmmTemp3() const { return vmmB3.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> vmmTemp4() const { return vmmB4.Get<int32_t>(); }

    __aicore__ inline LocalTensor<int32_t> hiTemp1() const { return hiB1.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> hiTemp2() const { return hiB2.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> hiTemp3() const { return hiB3.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> hiTemp4() const { return hiB4.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> hiTemp5() const { return hiB5.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> hiTemp6() const { return hiB6.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> hiTemp7() const { return hiB7.Get<int32_t>(); }
    __aicore__ inline LocalTensor<int32_t> hiTemp8() const { return hiB8.Get<int32_t>(); }

    __aicore__ inline uint32_t GetRhsStoredRows() const
    {
        return NeedInternalCubePad() ? GetPaddedCubeK() : cubeK;
    }

    __aicore__ inline uint32_t GetRhsRowStride() const
    {
        return NeedInternalCubePad() ? GetPaddedCubeSingleN() : cubeSingleN;
    }

    __aicore__ inline uint64_t GetRhsCoreTileBase() const
    {
        return static_cast<uint64_t>(coreId) * static_cast<uint64_t>(GetRhsStoredRows()) *
               static_cast<uint64_t>(GetRhsRowStride());
    }

    __aicore__ inline uint64_t GetVCoreTileBase() const
    {
        return static_cast<uint64_t>(coreId) * static_cast<uint64_t>(cubeSingleN);
    }

    __aicore__ inline uint64_t GetZCoreTileBase() const
    {
        return static_cast<uint64_t>(coreId) * static_cast<uint64_t>(cubeM) * static_cast<uint64_t>(cubeSingleN);
    }

    __aicore__ inline uint64_t GetLhsPadCoreTileBase() const
    {
        return static_cast<uint64_t>(coreId) * static_cast<uint64_t>(GetPaddedCubeM()) *
               static_cast<uint64_t>(GetPaddedCubeK());
    }

    __aicore__ inline uint64_t GetRhsPadCoreTileBase() const
    {
        return static_cast<uint64_t>(coreId) * static_cast<uint64_t>(GetPaddedCubeK()) *
               static_cast<uint64_t>(GetPaddedCubeSingleN());
    }

    __aicore__ inline uint64_t GetZPadCoreTileBase() const
    {
        return static_cast<uint64_t>(coreId) * static_cast<uint64_t>(GetPaddedCubeM()) *
               static_cast<uint64_t>(GetPaddedCubeSingleN());
    }

private:
    TPipe* pipe = nullptr;
    bool active = false;
    bool enableCubePath = false;
    bool stoppedAfterPadInputs = false;
    int32_t numSrcBases = 0;
    int32_t numDstBases = 0;
    int32_t polyDegree = 0;
    int32_t fixedShift = 0;
    int32_t coreId = -1;
    int32_t coreCount = 0;
    int32_t cubeCoreMDim = 0;
    int32_t cubeCoreNDim = 0;
    int32_t coeffBegin = 0;
    int32_t coeffEnd = 0;
    uint32_t rhsElemCount = 0U;
    uint32_t vElemCount = 0U;
    uint32_t zElemCount = 0U;
    uint32_t matmulTmpUbSize = 0U;
    uint32_t rhsWorkspaceOffsetBytes = 0U;
    uint32_t rhsWorkspaceBytes = 0U;
    uint32_t vWorkspaceOffsetBytes = 0U;
    uint32_t vWorkspaceBytes = 0U;
    uint32_t zWorkspaceOffsetBytes = 0U;
    uint32_t zWorkspaceBytes = 0U;
    uint32_t lhsPadWorkspaceOffsetBytes = 0U;
    uint32_t lhsPadWorkspaceBytes = 0U;
    uint32_t rhsPadWorkspaceOffsetBytes = 0U;
    uint32_t rhsPadWorkspaceBytes = 0U;
    uint32_t zPadWorkspaceOffsetBytes = 0U;
    uint32_t zPadWorkspaceBytes = 0U;
    uint32_t cubeM = 0U;
    uint32_t cubeK = 0U;
    uint32_t cubeSingleN = 0U;
    TCubeTiling cubeTiling;

    uint32_t srcBasesCache[MAX_SRC_BASES] = {};
    uint32_t qHatInvModQCache[MAX_SRC_BASES] = {};
    uint32_t qHatInvModQShoupCache[MAX_SRC_BASES] = {};
    uint32_t srcBasesInvFixedCache[MAX_SRC_BASES] = {};
    uint32_t dstBasesCache[MAX_DST_BASES] = {};
    uint32_t errorCompCoefsCache[MAX_DST_BASES] = {};
    uint32_t errorCompCoefsShoupCache[MAX_DST_BASES] = {};
    uint32_t mergeBaseShoupCache[MAX_DST_BASES] = {};
    uint64_t xRowBaseCache[MAX_SRC_BASES] = {};
    uint64_t yRowBaseCache[MAX_DST_BASES] = {};

    GlobalTensor<int32_t> xGlobal;
    GlobalTensor<int8_t> lhsDenseGlobal;
    GlobalTensor<int8_t> rhsWorkspaceGlobal;
    GlobalTensor<int32_t> vWorkspaceGlobal;
    GlobalTensor<int32_t> zWorkspaceGlobal;
    GlobalTensor<int32_t> zPadWorkspaceGlobal;
    GlobalTensor<int32_t> yGlobal;
    __gm__ uint8_t* stageWorkspaceBase = nullptr;
    __gm__ int8_t* lhsPadWorkspaceBase = nullptr;
    __gm__ int8_t* rhsWorkspaceBase = nullptr;
    __gm__ int8_t* rhsPadWorkspaceBase = nullptr;
    __gm__ int32_t* vWorkspaceBase = nullptr;
    __gm__ int32_t* zWorkspaceBase = nullptr;
    __gm__ int32_t* zPadWorkspaceBase = nullptr;

    mutable TBuf<TPosition::VECCALC> xBuf;
    mutable TBuf<TPosition::VECCALC> zBuf;
    mutable TBuf<TPosition::VECCALC> accBuf;
    mutable TBuf<TPosition::VECCALC> packedBuf;
    mutable TBuf<TPosition::VECCALC> scratchBuf;
    mutable TBuf<TPosition::VECCALC> tmp16Buf;
    mutable TBuf<TPosition::VECCALC> lane0Buf;
    mutable TBuf<TPosition::VECCALC> lane1Buf;
    mutable TBuf<TPosition::VECCALC> lane2Buf;
    mutable TBuf<TPosition::VECCALC> lane3Buf;
    mutable TBuf<TPosition::VECCALC> bufA;
    mutable TBuf<TPosition::VECCALC> bufB;
    mutable TBuf<TPosition::VECCALC> bufC;
    mutable TBuf<TPosition::VECCALC> bufD;
    mutable TBuf<TPosition::VECCALC> bufE;
    mutable TBuf<TPosition::VECCALC> bufF;
    mutable TBuf<TPosition::VECCALC> bufG;
    mutable TBuf<TPosition::VECCALC> bufH;
    mutable TBuf<TPosition::VECCALC> vmmB1;
    mutable TBuf<TPosition::VECCALC> vmmB2;
    mutable TBuf<TPosition::VECCALC> vmmB3;
    mutable TBuf<TPosition::VECCALC> vmmB4;
    mutable TBuf<TPosition::VECCALC> hiB1;
    mutable TBuf<TPosition::VECCALC> hiB2;
    mutable TBuf<TPosition::VECCALC> hiB3;
    mutable TBuf<TPosition::VECCALC> hiB4;
    mutable TBuf<TPosition::VECCALC> hiB5;
    mutable TBuf<TPosition::VECCALC> hiB6;
    mutable TBuf<TPosition::VECCALC> hiB7;
    mutable TBuf<TPosition::VECCALC> hiB8;
    mutable TBuf<TPosition::VECCALC> lhsPadLocalBuf;
    mutable TBuf<TPosition::VECCALC> rhsPadChunkBuf;
    mutable TBuf<TPosition::VECCALC> zPadChunkBuf;
    mutable TBuf<> matmulTmpBuf;
};

}  // namespace

#if BCONV_V2_ENTRY_SELECT == BCONV_V2_ENTRY_FUSED
extern "C" __global__ __aicore__ void b_conv(GM_ADDR x,
                                                GM_ADDR lhs_dense,
                                                GM_ADDR y,
                                                GM_ADDR workspace,
                                                GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_2);

    if (!TILING_KEY_IS(1)) {
        return;
    }

    GET_TILING_DATA_WITH_STRUCT(BConvTilingData, tiling_data, tiling);
    AscendC::TPipe pipe;
    KernelBConvV2Int32 kernel;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), kernel.matmulObj, &tiling_data.cubeTilingData);
    kernel.Init(x,
                lhs_dense,
                y,
                workspace,
                tiling_data.srcBases,
                tiling_data.dstBases,
                tiling_data.qHatInvModQ,
                tiling_data.qHatInvModQShoup,
                tiling_data.srcBasesInvFixed,
                tiling_data.errorCompCoefs,
                tiling_data.errorCompCoefsShoup,
                tiling_data.mergeBaseShoup,
                tiling_data.numSrcBases,
                tiling_data.numDstBases,
                tiling_data.polyDegree,
                tiling_data.fixedShift,
                tiling_data.coreCount,
                tiling_data.cubeCoreMDim,
                tiling_data.cubeCoreNDim,
                tiling_data.rhsElemCount,
                tiling_data.vElemCount,
                tiling_data.zElemCount,
                tiling_data.matmulTmpUbSize,
                tiling_data.rhsWorkspaceOffsetBytes,
                tiling_data.rhsWorkspaceBytes,
                tiling_data.vWorkspaceOffsetBytes,
                tiling_data.vWorkspaceBytes,
                tiling_data.zWorkspaceOffsetBytes,
                tiling_data.zWorkspaceBytes,
                tiling_data.lhsPadWorkspaceOffsetBytes,
                tiling_data.lhsPadWorkspaceBytes,
                tiling_data.rhsPadWorkspaceOffsetBytes,
                tiling_data.rhsPadWorkspaceBytes,
                tiling_data.zPadWorkspaceOffsetBytes,
                tiling_data.zPadWorkspaceBytes,
                tiling_data.cubeM,
                tiling_data.cubeK,
                tiling_data.cubeSingleN,
                &tiling_data.cubeTilingData,
                &pipe);
    kernel.Process();
}
#endif

#if BCONV_V2_ENTRY_SELECT == BCONV_V2_ENTRY_STAGE1
extern "C" __global__ __aicore__ void b_conv_v2_stage1(GM_ADDR x,
                                                       GM_ADDR lhs_dense,
                                                       GM_ADDR stage_workspace,
                                                       GM_ADDR workspace,
                                                       GM_ADDR tiling)
{
    (void)lhs_dense;
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if (!TILING_KEY_IS(1)) {
        return;
    }

    GET_TILING_DATA_WITH_STRUCT(BConvTilingData, tiling_data, tiling);
    AscendC::TPipe pipe;
    KernelBConvV2Int32 kernel;
    kernel.InitStage1(x,
                      stage_workspace,
                      tiling_data.srcBases,
                      tiling_data.dstBases,
                      tiling_data.qHatInvModQ,
                      tiling_data.qHatInvModQShoup,
                      tiling_data.srcBasesInvFixed,
                      tiling_data.errorCompCoefs,
                      tiling_data.errorCompCoefsShoup,
                      tiling_data.mergeBaseShoup,
                      tiling_data.numSrcBases,
                      tiling_data.numDstBases,
                      tiling_data.polyDegree,
                      tiling_data.fixedShift,
                      tiling_data.coreCount,
                      tiling_data.cubeCoreMDim,
                      tiling_data.cubeCoreNDim,
                      tiling_data.rhsElemCount,
                      tiling_data.vElemCount,
                      tiling_data.zElemCount,
                      tiling_data.matmulTmpUbSize,
                      tiling_data.rhsWorkspaceOffsetBytes,
                      tiling_data.rhsWorkspaceBytes,
                      tiling_data.vWorkspaceOffsetBytes,
                      tiling_data.vWorkspaceBytes,
                      tiling_data.zWorkspaceOffsetBytes,
                      tiling_data.zWorkspaceBytes,
                      tiling_data.lhsPadWorkspaceOffsetBytes,
                      tiling_data.lhsPadWorkspaceBytes,
                      tiling_data.rhsPadWorkspaceOffsetBytes,
                      tiling_data.rhsPadWorkspaceBytes,
                      tiling_data.zPadWorkspaceOffsetBytes,
                      tiling_data.zPadWorkspaceBytes,
                      tiling_data.cubeM,
                      tiling_data.cubeK,
                      tiling_data.cubeSingleN,
                      &tiling_data.cubeTilingData,
                      &pipe);
    kernel.ProcessStage1();
}
#endif

#if BCONV_V2_ENTRY_SELECT == BCONV_V2_ENTRY_STAGE2
extern "C" __global__ __aicore__ void b_conv_v2_stage2(GM_ADDR lhs_dense,
                                                       GM_ADDR stage_workspace,
                                                       GM_ADDR stage_workspace_out,
                                                       GM_ADDR workspace,
                                                       GM_ADDR tiling)
{
    (void)stage_workspace_out;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_2);

    if (!TILING_KEY_IS(1)) {
        return;
    }

    GET_TILING_DATA_WITH_STRUCT(BConvTilingData, tiling_data, tiling);
    AscendC::TPipe pipe;
    KernelBConvV2Int32 kernel;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), kernel.matmulObj, &tiling_data.cubeTilingData);
    kernel.InitStage2(lhs_dense,
                      stage_workspace,
                      tiling_data.srcBases,
                      tiling_data.dstBases,
                      tiling_data.qHatInvModQ,
                      tiling_data.qHatInvModQShoup,
                      tiling_data.srcBasesInvFixed,
                      tiling_data.errorCompCoefs,
                      tiling_data.errorCompCoefsShoup,
                      tiling_data.mergeBaseShoup,
                      tiling_data.numSrcBases,
                      tiling_data.numDstBases,
                      tiling_data.polyDegree,
                      tiling_data.fixedShift,
                      tiling_data.coreCount,
                      tiling_data.cubeCoreMDim,
                      tiling_data.cubeCoreNDim,
                      tiling_data.rhsElemCount,
                      tiling_data.vElemCount,
                      tiling_data.zElemCount,
                      tiling_data.matmulTmpUbSize,
                      tiling_data.rhsWorkspaceOffsetBytes,
                      tiling_data.rhsWorkspaceBytes,
                      tiling_data.vWorkspaceOffsetBytes,
                      tiling_data.vWorkspaceBytes,
                      tiling_data.zWorkspaceOffsetBytes,
                      tiling_data.zWorkspaceBytes,
                      tiling_data.lhsPadWorkspaceOffsetBytes,
                      tiling_data.lhsPadWorkspaceBytes,
                      tiling_data.rhsPadWorkspaceOffsetBytes,
                      tiling_data.rhsPadWorkspaceBytes,
                      tiling_data.zPadWorkspaceOffsetBytes,
                      tiling_data.zPadWorkspaceBytes,
                      tiling_data.cubeM,
                      tiling_data.cubeK,
                      tiling_data.cubeSingleN,
                      &tiling_data.cubeTilingData,
                      &pipe);
    kernel.ProcessStage2();
}
#endif

#if BCONV_V2_ENTRY_SELECT == BCONV_V2_ENTRY_STAGE3
extern "C" __global__ __aicore__ void b_conv_v2_stage3(GM_ADDR stage_workspace,
                                                       GM_ADDR y,
                                                       GM_ADDR workspace,
                                                       GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if (!TILING_KEY_IS(1)) {
        return;
    }

    GET_TILING_DATA_WITH_STRUCT(BConvTilingData, tiling_data, tiling);
    AscendC::TPipe pipe;
    KernelBConvV2Int32 kernel;
    kernel.InitStage3(stage_workspace,
                      y,
                      tiling_data.srcBases,
                      tiling_data.dstBases,
                      tiling_data.qHatInvModQ,
                      tiling_data.qHatInvModQShoup,
                      tiling_data.srcBasesInvFixed,
                      tiling_data.errorCompCoefs,
                      tiling_data.errorCompCoefsShoup,
                      tiling_data.mergeBaseShoup,
                      tiling_data.numSrcBases,
                      tiling_data.numDstBases,
                      tiling_data.polyDegree,
                      tiling_data.fixedShift,
                      tiling_data.coreCount,
                      tiling_data.cubeCoreMDim,
                      tiling_data.cubeCoreNDim,
                      tiling_data.rhsElemCount,
                      tiling_data.vElemCount,
                      tiling_data.zElemCount,
                      tiling_data.matmulTmpUbSize,
                      tiling_data.rhsWorkspaceOffsetBytes,
                      tiling_data.rhsWorkspaceBytes,
                      tiling_data.vWorkspaceOffsetBytes,
                      tiling_data.vWorkspaceBytes,
                      tiling_data.zWorkspaceOffsetBytes,
                      tiling_data.zWorkspaceBytes,
                      tiling_data.lhsPadWorkspaceOffsetBytes,
                      tiling_data.lhsPadWorkspaceBytes,
                      tiling_data.rhsPadWorkspaceOffsetBytes,
                      tiling_data.rhsPadWorkspaceBytes,
                      tiling_data.zPadWorkspaceOffsetBytes,
                      tiling_data.zPadWorkspaceBytes,
                      tiling_data.cubeM,
                      tiling_data.cubeK,
                      tiling_data.cubeSingleN,
                      &tiling_data.cubeTilingData,
                      &pipe);
    kernel.ProcessStage3();
}
#endif
