#ifndef BAT_NTT_MIDDLE_MONTGOMERY_MUL_HELPER_H
#define BAT_NTT_MIDDLE_MONTGOMERY_MUL_HELPER_H

#include "kernel_operator.h"

using namespace AscendC;

namespace batntt_middle_kernel {
class MontgomeryMulHelper {
public:
    __aicore__ inline MontgomeryMulHelper(TBuf<QuePosition::VECCALC>& buf1,
                                          TBuf<QuePosition::VECCALC>& buf2,
                                          TBuf<QuePosition::VECCALC>& buf3,
                                          TBuf<QuePosition::VECCALC>& buf4,
                                          TBuf<QuePosition::VECCALC>& buf5,
                                          TBuf<QuePosition::VECCALC>& buf6,
                                          TBuf<QuePosition::VECCALC>& buf7,
                                          TBuf<QuePosition::VECCALC>& buf8)
        : buffer1(buf1), buffer2(buf2), buffer3(buf3), buffer4(buf4), buffer5(buf5), buffer6(buf6), buffer7(buf7),
          buffer8(buf8)
    {
    }

    __aicore__ inline void MontgomeryMulVector(LocalTensor<int32_t> out,
                                               LocalTensor<int32_t> a,
                                               LocalTensor<int32_t> b,
                                               int32_t q,
                                               int32_t qMu,
                                               uint32_t length)
    {
        auto temp1 = buffer1.Get<int32_t>();
        auto temp2 = buffer2.Get<int32_t>();
        auto temp3 = buffer3.Get<int32_t>();
        auto temp4 = buffer4.Get<int32_t>();
        auto temp5 = buffer5.Get<int32_t>();
        auto temp6 = buffer6.Get<int32_t>();
        auto temp7 = buffer7.Get<int32_t>();
        auto temp8 = buffer8.Get<int32_t>();

        Mul(temp1, a, b, length);
        MulHiU32_VV(temp8, a, b, length);

        {
            auto tLoU32 = temp1.template ReinterpretCast<uint32_t>();
            auto tmpU32 = temp3.template ReinterpretCast<uint32_t>();
            ShiftLeft(tmpU32, tLoU32, static_cast<uint32_t>(1), length);
            ShiftRight(tmpU32, tmpU32, static_cast<uint32_t>(1), length);
        }
        Muls(temp3, temp3, qMu, length);
        {
            auto tmpU32 = temp3.template ReinterpretCast<uint32_t>();
            ShiftLeft(tmpU32, tmpU32, static_cast<uint32_t>(1), length);
            ShiftRight(tmpU32, tmpU32, static_cast<uint32_t>(1), length);
        }

        Muls(temp4, temp3, q, length);
        MulHiU32_VS(temp5, temp3, static_cast<uint32_t>(q), length);

        U32Lo16(temp6, temp1, length);
        U32Lo16(temp7, temp4, length);
        Add(temp2, temp6, temp7, length);
        {
            auto loSumU32 = temp2.template ReinterpretCast<uint32_t>();
            auto carry16U32 = temp6.template ReinterpretCast<uint32_t>();
            ShiftRight(carry16U32, loSumU32, static_cast<uint32_t>(16), length);
        }

        U32Hi16(temp7, temp1, length);
        U32Hi16(temp2, temp4, length);
        Add(temp2, temp7, temp2, length);
        Add(temp2, temp2, temp6, length);
        {
            auto hiSumU32 = temp2.template ReinterpretCast<uint32_t>();
            auto carry32U32 = temp6.template ReinterpretCast<uint32_t>();
            ShiftRight(carry32U32, hiSumU32, static_cast<uint32_t>(16), length);
        }

        Add(temp2, temp1, temp4, length);
        {
            auto sumLowU32 = temp2.template ReinterpretCast<uint32_t>();
            auto sumBit31U32 = temp7.template ReinterpretCast<uint32_t>();
            ShiftRight(sumBit31U32, sumLowU32, static_cast<uint32_t>(31), length);
        }

        {
            auto carry32U32 = temp6.template ReinterpretCast<uint32_t>();
            auto tmpU32 = temp2.template ReinterpretCast<uint32_t>();
            ShiftLeft(tmpU32, carry32U32, static_cast<uint32_t>(1), length);
        }
        Add(temp2, temp2, temp7, length);

        Add(temp6, temp8, temp5, length);
        {
            auto highSumU32 = temp6.template ReinterpretCast<uint32_t>();
            auto highPartU32 = temp7.template ReinterpretCast<uint32_t>();
            ShiftLeft(highPartU32, highSumU32, static_cast<uint32_t>(1), length);
        }
        Add(temp1, temp7, temp2, length);

        Adds(temp1, temp1, -q, length);
        {
            auto tU32 = temp1.template ReinterpretCast<uint32_t>();
            auto maskU32 = temp2.template ReinterpretCast<uint32_t>();
            ShiftRight(maskU32, tU32, static_cast<uint32_t>(31), length);
        }
        Muls(temp2, temp2, q, length);
        Add(out, temp1, temp2, length);
    }

    __aicore__ inline void MontgomeryMulVectorFast(LocalTensor<int32_t> out,
                                                   LocalTensor<int32_t> a,
                                                   LocalTensor<int32_t> b,
                                                   int32_t q,
                                                   int32_t qMu,
                                                   uint32_t length)
    {
        auto temp1 = buffer1.Get<int32_t>();
        auto temp2 = buffer2.Get<int32_t>();
        auto temp3 = buffer3.Get<int32_t>();
        auto temp4 = buffer4.Get<int32_t>();
        auto temp5 = buffer5.Get<int32_t>();
        auto temp6 = buffer6.Get<int32_t>();
        auto temp7 = buffer7.Get<int32_t>();
        auto temp8 = buffer8.Get<int32_t>();

        Mul(temp1, a, b, length);
        MulHiU32_VVFast(temp8, a, b, length);

        {
            auto tLoU32 = temp1.template ReinterpretCast<uint32_t>();
            auto tmpU32 = temp3.template ReinterpretCast<uint32_t>();
            ShiftLeft(tmpU32, tLoU32, static_cast<uint32_t>(1), length);
            ShiftRight(tmpU32, tmpU32, static_cast<uint32_t>(1), length);
        }
        Muls(temp3, temp3, qMu, length);
        {
            auto tmpU32 = temp3.template ReinterpretCast<uint32_t>();
            ShiftLeft(tmpU32, tmpU32, static_cast<uint32_t>(1), length);
            ShiftRight(tmpU32, tmpU32, static_cast<uint32_t>(1), length);
        }

        Muls(temp4, temp3, q, length);
        MulHiU32_VSFast(temp5, temp3, static_cast<uint32_t>(q), length);

        Add(temp2, temp1, temp4, length);
        {
            auto aU16 = temp1.template ReinterpretCast<uint16_t>();
            auto bU16 = temp4.template ReinterpretCast<uint16_t>();
            auto carryU16 = temp6.template ReinterpretCast<uint16_t>();
            And(carryU16, aU16, bU16, length * 2);
        }
        {
            auto aU16 = temp1.template ReinterpretCast<uint16_t>();
            auto bU16 = temp4.template ReinterpretCast<uint16_t>();
            auto carryTmpU16 = temp7.template ReinterpretCast<uint16_t>();
            Or(carryTmpU16, aU16, bU16, length * 2);
            Adds(temp4, temp2, static_cast<int32_t>(0), length);
            auto nsumU16 = temp4.template ReinterpretCast<uint16_t>();
            Not(nsumU16, nsumU16, length * 2);
            And(carryTmpU16, carryTmpU16, nsumU16, length * 2);
        }
        {
            auto carryU16 = temp6.template ReinterpretCast<uint16_t>();
            auto carryTmpU16 = temp7.template ReinterpretCast<uint16_t>();
            Or(carryU16, carryU16, carryTmpU16, length * 2);
            auto carryU32 = temp6.template ReinterpretCast<uint32_t>();
            ShiftRight(carryU32, carryU32, static_cast<uint32_t>(31), length);
        }
        {
            auto sumLowU32 = temp2.template ReinterpretCast<uint32_t>();
            auto sumBit31U32 = temp7.template ReinterpretCast<uint32_t>();
            ShiftRight(sumBit31U32, sumLowU32, static_cast<uint32_t>(31), length);
        }

        {
            auto carry32U32 = temp6.template ReinterpretCast<uint32_t>();
            auto tmpU32 = temp2.template ReinterpretCast<uint32_t>();
            ShiftLeft(tmpU32, carry32U32, static_cast<uint32_t>(1), length);
        }
        Add(temp2, temp2, temp7, length);

        Add(temp6, temp8, temp5, length);
        {
            auto highSumU32 = temp6.template ReinterpretCast<uint32_t>();
            auto highPartU32 = temp7.template ReinterpretCast<uint32_t>();
            ShiftLeft(highPartU32, highSumU32, static_cast<uint32_t>(1), length);
        }
        Add(temp1, temp7, temp2, length);

        Adds(temp1, temp1, -q, length);
        {
            auto tU32 = temp1.template ReinterpretCast<uint32_t>();
            auto maskU32 = temp2.template ReinterpretCast<uint32_t>();
            ShiftRight(maskU32, tU32, static_cast<uint32_t>(31), length);
        }
        Muls(temp2, temp2, q, length);
        Add(out, temp1, temp2, length);
    }

private:
    __aicore__ inline void U32Lo16(LocalTensor<int32_t> out, LocalTensor<int32_t> in, uint32_t length)
    {
        auto inU32 = in.template ReinterpretCast<uint32_t>();
        auto outU32 = out.template ReinterpretCast<uint32_t>();
        ShiftLeft(outU32, inU32, static_cast<uint32_t>(16), length);
        ShiftRight(outU32, outU32, static_cast<uint32_t>(16), length);
    }

    __aicore__ inline void U32Hi16(LocalTensor<int32_t> out, LocalTensor<int32_t> in, uint32_t length)
    {
        auto inU32 = in.template ReinterpretCast<uint32_t>();
        auto outU32 = out.template ReinterpretCast<uint32_t>();
        ShiftRight(outU32, inU32, static_cast<uint32_t>(16), length);
    }

    __aicore__ inline void MulHiU32_VVFast(LocalTensor<int32_t> hiOut,
                                           LocalTensor<int32_t> aLocal,
                                           LocalTensor<int32_t> bLocal,
                                           uint32_t length)
    {
        auto temp1 = buffer1.Get<int32_t>();
        auto temp2 = buffer2.Get<int32_t>();
        auto temp3 = buffer3.Get<int32_t>();
        auto temp4 = buffer4.Get<int32_t>();
        auto temp5 = buffer5.Get<int32_t>();
        auto temp6 = buffer6.Get<int32_t>();
        auto temp7 = buffer7.Get<int32_t>();

        U32Lo16(temp3, aLocal, length);
        U32Hi16(temp4, aLocal, length);
        U32Lo16(temp5, bLocal, length);
        U32Hi16(temp6, bLocal, length);

        Mul(temp7, temp3, temp5, length);
        Mul(hiOut, temp4, temp6, length);
        Mul(temp2, temp3, temp6, length);
        Mul(temp6, temp4, temp5, length);

        U32Lo16(temp3, temp2, length);
        U32Hi16(temp4, temp2, length);
        U32Lo16(temp5, temp6, length);
        U32Hi16(temp6, temp6, length);

        Add(temp5, temp5, temp3, length);
        U32Hi16(temp3, temp7, length);
        Add(temp5, temp5, temp3, length);
        {
            auto sumU32 = temp5.template ReinterpretCast<uint32_t>();
            auto carryU32 = temp3.template ReinterpretCast<uint32_t>();
            ShiftRight(carryU32, sumU32, static_cast<uint32_t>(16), length);
        }
        Add(temp4, temp4, temp6, length);
        Add(temp4, temp4, temp3, length);
        Add(hiOut, hiOut, temp4, length);
    }

    __aicore__ inline void MulHiU32_VV(LocalTensor<int32_t> hiOut,
                                       LocalTensor<int32_t> aLocal,
                                       LocalTensor<int32_t> bLocal,
                                       uint32_t length)
    {
        auto temp1 = buffer1.Get<int32_t>();
        auto temp2 = buffer2.Get<int32_t>();
        auto temp3 = buffer3.Get<int32_t>();
        auto temp4 = buffer4.Get<int32_t>();
        auto temp5 = buffer5.Get<int32_t>();
        auto temp6 = buffer6.Get<int32_t>();
        auto temp7 = buffer7.Get<int32_t>();

        U32Lo16(temp3, aLocal, length);
        U32Hi16(temp4, aLocal, length);
        U32Lo16(temp5, bLocal, length);
        U32Hi16(temp6, bLocal, length);

        Mul(temp7, temp3, temp5, length);
        Mul(hiOut, temp4, temp6, length);
        Mul(temp2, temp3, temp6, length);
        Mul(temp6, temp4, temp5, length);

        U32Lo16(temp3, temp2, length);
        U32Hi16(temp4, temp2, length);
        U32Lo16(temp5, temp6, length);
        U32Hi16(temp6, temp6, length);

        Add(temp5, temp5, temp3, length);
        U32Lo16(temp3, temp5, length);
        {
            auto sumU32 = temp5.template ReinterpretCast<uint32_t>();
            ShiftRight(sumU32, sumU32, static_cast<uint32_t>(16), length);
        }
        Add(temp4, temp4, temp6, length);
        Add(temp4, temp4, temp5, length);

        {
            auto tmpU32 = temp3.template ReinterpretCast<uint32_t>();
            ShiftLeft(tmpU32, tmpU32, static_cast<uint32_t>(16), length);
        }
        Add(temp5, temp7, temp3, length);

        {
            auto p0U16 = temp7.template ReinterpretCast<uint16_t>();
            auto tmpU16 = temp3.template ReinterpretCast<uint16_t>();
            auto t1U16 = temp6.template ReinterpretCast<uint16_t>();
            And(t1U16, p0U16, tmpU16, length * 2);
        }
        {
            auto p0U16 = temp7.template ReinterpretCast<uint16_t>();
            auto tmpU16 = temp3.template ReinterpretCast<uint16_t>();
            auto t2U16 = temp2.template ReinterpretCast<uint16_t>();
            Or(t2U16, p0U16, tmpU16, length * 2);
            auto loU16 = temp5.template ReinterpretCast<uint16_t>();
            Not(loU16, loU16, length * 2);
            And(t2U16, t2U16, loU16, length * 2);
        }
        {
            auto t1U16 = temp6.template ReinterpretCast<uint16_t>();
            auto t2U16 = temp2.template ReinterpretCast<uint16_t>();
            Or(t1U16, t1U16, t2U16, length * 2);
            auto carU32 = temp6.template ReinterpretCast<uint32_t>();
            ShiftRight(carU32, carU32, static_cast<uint32_t>(31), length);
        }
        Add(hiOut, hiOut, temp4, length);
        Add(hiOut, hiOut, temp6, length);
    }

    __aicore__ inline void MulHiU32_VS(LocalTensor<int32_t> hiOut,
                                       LocalTensor<int32_t> aLocal,
                                       uint32_t bScalar,
                                       uint32_t length)
    {
        auto temp2 = buffer2.Get<int32_t>();
        auto temp6 = buffer6.Get<int32_t>();
        auto temp7 = buffer7.Get<int32_t>();

        const int32_t b0 = static_cast<int32_t>(bScalar & 0xFFFFu);
        const int32_t b1 = static_cast<int32_t>((bScalar >> 16) & 0xFFFFu);

        U32Lo16(temp6, aLocal, length);
        U32Hi16(temp7, aLocal, length);

        Muls(temp2, temp6, b0, length);
        {
            auto p0U32 = temp2.template ReinterpretCast<uint32_t>();
            auto c0U32 = hiOut.template ReinterpretCast<uint32_t>();
            ShiftRight(c0U32, p0U32, static_cast<uint32_t>(16), length);
        }

        Muls(temp6, temp6, b1, length);
        U32Hi16(temp2, temp6, length);
        U32Lo16(temp6, temp6, length);

        Muls(temp7, temp7, b0, length);
        U32Lo16(hiOut, temp7, length);
        Add(temp6, temp6, hiOut, length);

        U32Lo16(hiOut, aLocal, length);
        Muls(hiOut, hiOut, b0, length);
        {
            auto p0U32 = hiOut.template ReinterpretCast<uint32_t>();
            auto c0U32 = hiOut.template ReinterpretCast<uint32_t>();
            ShiftRight(c0U32, p0U32, static_cast<uint32_t>(16), length);
        }
        Add(temp6, temp6, hiOut, length);

        {
            auto sumLoU32 = temp6.template ReinterpretCast<uint32_t>();
            auto c16U32 = hiOut.template ReinterpretCast<uint32_t>();
            ShiftRight(c16U32, sumLoU32, static_cast<uint32_t>(16), length);
        }

        U32Hi16(temp7, temp7, length);
        Add(temp2, temp2, temp7, length);
        Add(temp2, temp2, hiOut, length);

        U32Hi16(hiOut, aLocal, length);
        Muls(hiOut, hiOut, b1, length);
        Add(hiOut, hiOut, temp2, length);
    }

    __aicore__ inline void MulHiU32_VSFast(LocalTensor<int32_t> hiOut,
                                           LocalTensor<int32_t> aLocal,
                                           uint32_t bScalar,
                                           uint32_t length)
    {
        auto temp2 = buffer2.Get<int32_t>();
        auto temp6 = buffer6.Get<int32_t>();
        auto temp7 = buffer7.Get<int32_t>();

        const int32_t b0 = static_cast<int32_t>(bScalar & 0xFFFFu);
        const int32_t b1 = static_cast<int32_t>((bScalar >> 16) & 0xFFFFu);

        U32Lo16(temp6, aLocal, length);
        U32Hi16(temp7, aLocal, length);

        Muls(temp6, temp6, b1, length);
        U32Hi16(temp2, temp6, length);
        U32Lo16(temp6, temp6, length);

        Muls(temp7, temp7, b0, length);
        U32Lo16(hiOut, temp7, length);
        Add(temp6, temp6, hiOut, length);

        U32Lo16(hiOut, aLocal, length);
        Muls(hiOut, hiOut, b0, length);
        {
            auto p0U32 = hiOut.template ReinterpretCast<uint32_t>();
            auto c0U32 = hiOut.template ReinterpretCast<uint32_t>();
            ShiftRight(c0U32, p0U32, static_cast<uint32_t>(16), length);
        }
        Add(temp6, temp6, hiOut, length);

        {
            auto sumLoU32 = temp6.template ReinterpretCast<uint32_t>();
            auto c16U32 = hiOut.template ReinterpretCast<uint32_t>();
            ShiftRight(c16U32, sumLoU32, static_cast<uint32_t>(16), length);
        }

        U32Hi16(temp7, temp7, length);
        Add(temp2, temp2, temp7, length);
        Add(temp2, temp2, hiOut, length);

        U32Hi16(hiOut, aLocal, length);
        Muls(hiOut, hiOut, b1, length);
        Add(hiOut, hiOut, temp2, length);
    }

    TBuf<QuePosition::VECCALC>& buffer1;
    TBuf<QuePosition::VECCALC>& buffer2;
    TBuf<QuePosition::VECCALC>& buffer3;
    TBuf<QuePosition::VECCALC>& buffer4;
    TBuf<QuePosition::VECCALC>& buffer5;
    TBuf<QuePosition::VECCALC>& buffer6;
    TBuf<QuePosition::VECCALC>& buffer7;
    TBuf<QuePosition::VECCALC>& buffer8;
};
} // namespace batntt_middle_kernel

#endif
