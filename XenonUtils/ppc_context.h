#ifndef PPC_CONTEXT_H_INCLUDED
#define PPC_CONTEXT_H_INCLUDED

#ifndef PPC_CONFIG_H_INCLUDED
#error "ppc_config.h must be included before ppc_context.h"
#endif

#include <climits>
#include <cmath>
#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <x86/avx.h>
#include <x86/sse.h>
#include <x86/sse4.1.h>

// SSE3 constants are missing from simde
#ifndef _MM_DENORMALS_ZERO_MASK
#define _MM_DENORMALS_ZERO_MASK 0x0040
#endif

#define PPC_JOIN(x, y) x##y
#define PPC_XSTRINGIFY(x) #x
#define PPC_STRINGIFY(x) PPC_XSTRINGIFY(x)
#define PPC_FUNC(x) void x(PPCContext& __restrict ctx, uint8_t* base)
#define PPC_FUNC_IMPL(x) extern "C" PPC_FUNC(x)
#define PPC_EXTERN_FUNC(x) extern PPC_FUNC(x)
#define PPC_WEAK_FUNC(x) __attribute__((weak,noinline)) PPC_FUNC(x)

#define PPC_FUNC_PROLOGUE() __builtin_assume(((size_t)base & 0x1F) == 0)

#ifndef PPC_LOAD_U8
#define PPC_LOAD_U8(x) *(volatile uint8_t*)(base + (x))
#endif

#ifndef PPC_LOAD_U16
#define PPC_LOAD_U16(x) __builtin_bswap16(*(volatile uint16_t*)(base + (x)))
#endif

#ifndef PPC_LOAD_U32
#define PPC_LOAD_U32(x) __builtin_bswap32(*(volatile uint32_t*)(base + (x)))
#endif

#ifndef PPC_LOAD_U64
#define PPC_LOAD_U64(x) __builtin_bswap64(*(volatile uint64_t*)(base + (x)))
#endif

// TODO: Implement.
// These are currently unused. However, MMIO loads could possibly be handled statically with some profiling and a fallback.
// The fallback would be a runtime exception handler which will intercept reads from MMIO regions 
// and log the PC for compiling to static code later.
#ifndef PPC_MM_LOAD_U8
#define PPC_MM_LOAD_U8(x)  PPC_LOAD_U8 (x)
#endif

#ifndef PPC_MM_LOAD_U16
#define PPC_MM_LOAD_U16(x) PPC_LOAD_U16(x)
#endif

#ifndef PPC_MM_LOAD_U32
#define PPC_MM_LOAD_U32(x) PPC_LOAD_U32(x)
#endif

#ifndef PPC_MM_LOAD_U64
#define PPC_MM_LOAD_U64(x) PPC_LOAD_U64(x)
#endif

#ifndef PPC_STORE_U8
#define PPC_STORE_U8(x, y) *(volatile uint8_t*)(base + (x)) = (y)
#endif

#ifndef PPC_STORE_U16
#define PPC_STORE_U16(x, y) *(volatile uint16_t*)(base + (x)) = __builtin_bswap16(y)
#endif

#ifndef PPC_STORE_U32
#define PPC_STORE_U32(x, y) *(volatile uint32_t*)(base + (x)) = __builtin_bswap32(y)
#endif

#ifndef PPC_STORE_U64
#define PPC_STORE_U64(x, y) *(volatile uint64_t*)(base + (x)) = __builtin_bswap64(y)
#endif

// MMIO Store handling is completely reliant on being preeceded by eieio.
// TODO: Verify if that's always the case.
#ifndef PPC_MM_STORE_U8
#define PPC_MM_STORE_U8(x, y)   PPC_STORE_U8 (x, y)
#endif

#ifndef PPC_MM_STORE_U16
#define PPC_MM_STORE_U16(x, y)  PPC_STORE_U16(x, y)
#endif

#ifndef PPC_MM_STORE_U32
#define PPC_MM_STORE_U32(x, y)  PPC_STORE_U32(x, y)
#endif

#ifndef PPC_MM_STORE_U64
#define PPC_MM_STORE_U64(x, y)  PPC_STORE_U64(x, y)
#endif

#ifndef PPC_CALL_FUNC
#define PPC_CALL_FUNC(x) x(ctx, base)
#endif

#define PPC_MEMORY_SIZE 0x100000000ull

#define PPC_LOOKUP_FUNC(x, y) *(PPCFunc**)(x + PPC_IMAGE_BASE + PPC_IMAGE_SIZE + (uint64_t(uint32_t(y) - PPC_CODE_BASE) * 2))

#ifndef PPC_CALL_INDIRECT_FUNC
#define PPC_CALL_INDIRECT_FUNC(x) (PPC_LOOKUP_FUNC(base, x))(ctx, base)
#endif

typedef void PPCFunc(struct PPCContext& __restrict__ ctx, uint8_t* base);

struct PPCFuncMapping
{
    size_t guest;
    PPCFunc* host;
};

extern PPCFuncMapping PPCFuncMappings[];

union PPCRegister
{
    int8_t s8;
    uint8_t u8;
    int16_t s16;
    uint16_t u16;
    int32_t s32;
    uint32_t u32;
    int64_t s64;
    uint64_t u64;
    float f32;
    double f64;
};

struct PPCXERRegister
{
    uint8_t so;
    uint8_t ov;
    uint8_t ca;
};

struct PPCCRRegister
{
    uint8_t lt;
    uint8_t gt;
    uint8_t eq;
    union
    {
        uint8_t so;
        uint8_t un;
    };

    template<typename T>
    inline void compare(T left, T right, const PPCXERRegister& xer) noexcept
    {
        lt = left < right;
        gt = left > right;
        eq = left == right;
        so = xer.so;
    }

    inline void compare(double left, double right) noexcept
    {
        un = __builtin_isnan(left) || __builtin_isnan(right);
        lt = !un && (left < right);
        gt = !un && (left > right);
        eq = !un && (left == right);
    }

    inline void setFromMask(simde__m128 mask, int imm) noexcept
    {
        int m = simde_mm_movemask_ps(mask);
        lt = m == imm; // all equal
        gt = 0;
        eq = m == 0; // none equal
        so = 0;
    }

    inline void setFromMask(simde__m128i mask, int imm) noexcept
    {
        int m = simde_mm_movemask_epi8(mask);
        lt = m == imm; // all equal
        gt = 0;
        eq = m == 0; // none equal
        so = 0;
    }
};

union alignas(0x10) PPCVRegister
{
    int8_t s8[16];
    uint8_t u8[16];
    int16_t s16[8];
    uint16_t u16[8];
    int32_t s32[4];
    uint32_t u32[4];
    int64_t s64[2];
    uint64_t u64[2];
    float f32[4];
    double f64[2];
};

#define PPC_ROUND_NEAREST 0x00
#define PPC_ROUND_TOWARD_ZERO 0x01
#define PPC_ROUND_UP 0x02
#define PPC_ROUND_DOWN 0x03
#define PPC_ROUND_MASK 0x03

struct PPCFPSCRRegister
{
    uint32_t csr;

    static constexpr size_t HostToGuest[] = { PPC_ROUND_NEAREST, PPC_ROUND_DOWN, PPC_ROUND_UP, PPC_ROUND_TOWARD_ZERO };

    // simde does not handle denormal flags, so we need to implement per-arch.
#if defined(__x86_64__) || defined(_M_X64)
    static constexpr size_t RoundShift = 13;
    static constexpr size_t RoundMask = SIMDE_MM_ROUND_MASK;
    static constexpr size_t FlushMask = SIMDE_MM_FLUSH_ZERO_MASK | _MM_DENORMALS_ZERO_MASK;
    static constexpr size_t GuestToHost[] = { SIMDE_MM_ROUND_NEAREST, SIMDE_MM_ROUND_TOWARD_ZERO, SIMDE_MM_ROUND_UP, SIMDE_MM_ROUND_DOWN };

    inline uint32_t getcsr() noexcept
    {
        return simde_mm_getcsr();
    }

    inline void setcsr(uint32_t csr) noexcept
    {
        simde_mm_setcsr(csr);
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    // RMode
    static constexpr size_t RoundShift = 22;
    static constexpr size_t RoundMask = 3 << RoundShift;
    // FZ and FZ16
    static constexpr size_t FlushMask = (1 << 19) | (1 << 24);
    // Nearest, Zero, -Infinity, -Infinity
    static constexpr size_t GuestToHost[] = { 0 << RoundShift, 3 << RoundShift, 1 << RoundShift, 2 << RoundShift };

    inline uint32_t getcsr() noexcept
    {
        uint64_t csr;
        __asm__ __volatile__("mrs %0, fpcr" : "=r"(csr));
        return csr;
    }

    inline void setcsr(uint32_t csr) noexcept
    {
        __asm__ __volatile__("msr fpcr, %0" : : "r"(csr));
    }
#else
#   error "Missing implementation for FPSCR."
#endif

    inline uint32_t loadFromHost() noexcept
    {
        csr = getcsr();
        return HostToGuest[(csr & RoundMask) >> RoundShift];
    }
        
    inline void storeFromGuest(uint32_t value) noexcept
    {
        csr &= ~RoundMask;
        csr |= GuestToHost[value & PPC_ROUND_MASK];
        setcsr(csr);
    }

    inline void overrideRoundingMode(uint32_t value) noexcept
    {
        setcsr((csr & ~RoundMask) | GuestToHost[value & PPC_ROUND_MASK]);
    }

    inline void restoreRoundingMode() noexcept
    {
        setcsr(csr);
    }

    inline void enableFlushModeUnconditional() noexcept
    {
        csr |= FlushMask;
        setcsr(csr);
    }

    inline void disableFlushModeUnconditional() noexcept
    {
        csr &= ~FlushMask;
        setcsr(csr);
    }

    inline void enableFlushMode() noexcept
    {
        if ((csr & FlushMask) != FlushMask) [[unlikely]]
        {
            csr |= FlushMask;
            setcsr(csr);
        }
    }

    inline void disableFlushMode() noexcept
    {
        if ((csr & FlushMask) != 0) [[unlikely]]
        {
            csr &= ~FlushMask;
            setcsr(csr);
        }
    }
};

struct alignas(0x40) PPCContext
{
    PPCRegister r3;
#ifndef PPC_CONFIG_NON_ARGUMENT_AS_LOCAL
    PPCRegister r0;
#endif
    PPCRegister r1;
#ifndef PPC_CONFIG_NON_ARGUMENT_AS_LOCAL
    PPCRegister r2;
#endif
    PPCRegister r4;
    PPCRegister r5;
    PPCRegister r6;
    PPCRegister r7;
    PPCRegister r8;
    PPCRegister r9;
    PPCRegister r10;
#ifndef PPC_CONFIG_NON_ARGUMENT_AS_LOCAL
    PPCRegister r11;
    PPCRegister r12;
#endif
    PPCRegister r13;
#ifndef PPC_CONFIG_NON_VOLATILE_AS_LOCAL
    PPCRegister r14;
    PPCRegister r15;
    PPCRegister r16;
    PPCRegister r17;
    PPCRegister r18;
    PPCRegister r19;
    PPCRegister r20;
    PPCRegister r21;
    PPCRegister r22;
    PPCRegister r23;
    PPCRegister r24;
    PPCRegister r25;
    PPCRegister r26;
    PPCRegister r27;
    PPCRegister r28;
    PPCRegister r29;
    PPCRegister r30;
    PPCRegister r31;
#endif

#ifndef PPC_CONFIG_SKIP_LR
    uint64_t lr;
#endif
#ifndef PPC_CONFIG_CTR_AS_LOCAL
    PPCRegister ctr;
#endif
#ifndef PPC_CONFIG_XER_AS_LOCAL
    PPCXERRegister xer;
#endif
#ifndef PPC_CONFIG_RESERVED_AS_LOCAL
    PPCRegister reserved;
#endif
#ifndef PPC_CONFIG_SKIP_MSR
    uint32_t msr = 0x200A000;
#endif
#ifndef PPC_CONFIG_CR_AS_LOCAL
    PPCCRRegister cr0;
    PPCCRRegister cr1;
    PPCCRRegister cr2;
    PPCCRRegister cr3;
    PPCCRRegister cr4;
    PPCCRRegister cr5;
    PPCCRRegister cr6;
    PPCCRRegister cr7;
#endif
    PPCFPSCRRegister fpscr;

#ifndef PPC_CONFIG_NON_ARGUMENT_AS_LOCAL
    PPCRegister f0;
#endif
    PPCRegister f1;
    PPCRegister f2;
    PPCRegister f3;
    PPCRegister f4;
    PPCRegister f5;
    PPCRegister f6;
    PPCRegister f7;
    PPCRegister f8;
    PPCRegister f9;
    PPCRegister f10;
    PPCRegister f11;
    PPCRegister f12;
    PPCRegister f13;
#ifndef PPC_CONFIG_NON_VOLATILE_AS_LOCAL
    PPCRegister f14;
    PPCRegister f15;
    PPCRegister f16;
    PPCRegister f17;
    PPCRegister f18;
    PPCRegister f19;
    PPCRegister f20;
    PPCRegister f21;
    PPCRegister f22;
    PPCRegister f23;
    PPCRegister f24;
    PPCRegister f25;
    PPCRegister f26;
    PPCRegister f27;
    PPCRegister f28;
    PPCRegister f29;
    PPCRegister f30;
    PPCRegister f31;
#endif

    PPCVRegister v0;
    PPCVRegister v1;
    PPCVRegister v2;
    PPCVRegister v3;
    PPCVRegister v4;
    PPCVRegister v5;
    PPCVRegister v6;
    PPCVRegister v7;
    PPCVRegister v8;
    PPCVRegister v9;
    PPCVRegister v10;
    PPCVRegister v11;
    PPCVRegister v12;
    PPCVRegister v13;
#ifndef PPC_CONFIG_NON_VOLATILE_AS_LOCAL
    PPCVRegister v14;
    PPCVRegister v15;
    PPCVRegister v16;
    PPCVRegister v17;
    PPCVRegister v18;
    PPCVRegister v19;
    PPCVRegister v20;
    PPCVRegister v21;
    PPCVRegister v22;
    PPCVRegister v23;
    PPCVRegister v24;
    PPCVRegister v25;
    PPCVRegister v26;
    PPCVRegister v27;
    PPCVRegister v28;
    PPCVRegister v29;
    PPCVRegister v30;
    PPCVRegister v31;
#endif
#ifndef PPC_CONFIG_NON_ARGUMENT_AS_LOCAL
    PPCVRegister v32;
    PPCVRegister v33;
    PPCVRegister v34;
    PPCVRegister v35;
    PPCVRegister v36;
    PPCVRegister v37;
    PPCVRegister v38;
    PPCVRegister v39;
    PPCVRegister v40;
    PPCVRegister v41;
    PPCVRegister v42;
    PPCVRegister v43;
    PPCVRegister v44;
    PPCVRegister v45;
    PPCVRegister v46;
    PPCVRegister v47;
    PPCVRegister v48;
    PPCVRegister v49;
    PPCVRegister v50;
    PPCVRegister v51;
    PPCVRegister v52;
    PPCVRegister v53;
    PPCVRegister v54;
    PPCVRegister v55;
    PPCVRegister v56;
    PPCVRegister v57;
    PPCVRegister v58;
    PPCVRegister v59;
    PPCVRegister v60;
    PPCVRegister v61;
    PPCVRegister v62;
    PPCVRegister v63;
#endif
#ifndef PPC_CONFIG_NON_VOLATILE_AS_LOCAL
    PPCVRegister v64;
    PPCVRegister v65;
    PPCVRegister v66;
    PPCVRegister v67;
    PPCVRegister v68;
    PPCVRegister v69;
    PPCVRegister v70;
    PPCVRegister v71;
    PPCVRegister v72;
    PPCVRegister v73;
    PPCVRegister v74;
    PPCVRegister v75;
    PPCVRegister v76;
    PPCVRegister v77;
    PPCVRegister v78;
    PPCVRegister v79;
    PPCVRegister v80;
    PPCVRegister v81;
    PPCVRegister v82;
    PPCVRegister v83;
    PPCVRegister v84;
    PPCVRegister v85;
    PPCVRegister v86;
    PPCVRegister v87;
    PPCVRegister v88;
    PPCVRegister v89;
    PPCVRegister v90;
    PPCVRegister v91;
    PPCVRegister v92;
    PPCVRegister v93;
    PPCVRegister v94;
    PPCVRegister v95;
    PPCVRegister v96;
    PPCVRegister v97;
    PPCVRegister v98;
    PPCVRegister v99;
    PPCVRegister v100;
    PPCVRegister v101;
    PPCVRegister v102;
    PPCVRegister v103;
    PPCVRegister v104;
    PPCVRegister v105;
    PPCVRegister v106;
    PPCVRegister v107;
    PPCVRegister v108;
    PPCVRegister v109;
    PPCVRegister v110;
    PPCVRegister v111;
    PPCVRegister v112;
    PPCVRegister v113;
    PPCVRegister v114;
    PPCVRegister v115;
    PPCVRegister v116;
    PPCVRegister v117;
    PPCVRegister v118;
    PPCVRegister v119;
    PPCVRegister v120;
    PPCVRegister v121;
    PPCVRegister v122;
    PPCVRegister v123;
    PPCVRegister v124;
    PPCVRegister v125;
    PPCVRegister v126;
    PPCVRegister v127;
#endif
};

inline uint8_t VectorMaskL[] =
{
    0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00,
    0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
    0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02,
    0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03,
    0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F,
};

inline uint8_t VectorMaskR[] =
{
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
    0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF,
    0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF,
    0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF,
};

inline uint8_t VectorShiftTableL[] =
{
    0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00,
    0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
    0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02,
    0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03,
    0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04,
    0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05,
    0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06,
    0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07,
    0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08,
    0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09,
    0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A,
    0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B,
    0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C,
    0x1C, 0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D,
    0x1D, 0x1C, 0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E,
    0x1E, 0x1D, 0x1C, 0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F,
};

inline uint8_t VectorShiftTableR[] =
{
    0x1F, 0x1E, 0x1D, 0x1C, 0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10,
    0x1E, 0x1D, 0x1C, 0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F,
    0x1D, 0x1C, 0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E,
    0x1C, 0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D,
    0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C,
    0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B,
    0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A,
    0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09,
    0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08,
    0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07,
    0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06,
    0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05,
    0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04,
    0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03,
    0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02,
    0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
};

inline simde__m128i simde_mm_adds_epu32(simde__m128i a, simde__m128i b)
{
    return simde_mm_add_epi32(a, simde_mm_min_epu32(simde_mm_xor_si128(a, simde_mm_cmpeq_epi32(a, a)), b));
}

inline simde__m128i simde_mm_avg_epi8(simde__m128i a, simde__m128i b)
{
    simde__m128i c = simde_mm_set1_epi8(char(128));
    return simde_mm_xor_si128(c, simde_mm_avg_epu8(simde_mm_xor_si128(c, a), simde_mm_xor_si128(c, b)));
}

inline simde__m128i simde_mm_avg_epi16(simde__m128i a, simde__m128i b)
{
    simde__m128i c = simde_mm_set1_epi16(short(32768));
    return simde_mm_xor_si128(c, simde_mm_avg_epu16(simde_mm_xor_si128(c, a), simde_mm_xor_si128(c, b)));
}

inline simde__m128 simde_mm_cvtepu32_ps_(simde__m128i src1)
{
    simde__m128i xmm1 = simde_mm_add_epi32(src1, simde_mm_set1_epi32(127));
    simde__m128i xmm0 = simde_mm_slli_epi32(src1, 31 - 8);
    xmm0 = simde_mm_srli_epi32(xmm0, 31);
    xmm0 = simde_mm_add_epi32(xmm0, xmm1);
    xmm0 = simde_mm_srai_epi32(xmm0, 8);
    xmm0 = simde_mm_add_epi32(xmm0, simde_mm_set1_epi32(0x4F800000));
    simde__m128 xmm2 = simde_mm_cvtepi32_ps(src1);
    return simde_mm_blendv_ps(xmm2, simde_mm_castsi128_ps(xmm0), simde_mm_castsi128_ps(src1));
}

inline simde__m128i simde_mm_perm_epi8_(simde__m128i a, simde__m128i b, simde__m128i c)
{
    simde__m128i d = simde_mm_set1_epi8(0xF);
    simde__m128i e = simde_mm_sub_epi8(d, simde_mm_and_si128(c, d));
    return simde_mm_blendv_epi8(simde_mm_shuffle_epi8(a, e), simde_mm_shuffle_epi8(b, e), simde_mm_slli_epi32(c, 3));
}

inline simde__m128i simde_mm_cmpgt_epu8(simde__m128i a, simde__m128i b)
{
    simde__m128i c = simde_mm_set1_epi8(char(128));
    return simde_mm_cmpgt_epi8(simde_mm_xor_si128(a, c), simde_mm_xor_si128(b, c));
}

inline simde__m128i simde_mm_cmpgt_epu16(simde__m128i a, simde__m128i b)
{
    simde__m128i c = simde_mm_set1_epi16(short(32768));
    return simde_mm_cmpgt_epi16(simde_mm_xor_si128(a, c), simde_mm_xor_si128(b, c));
}

inline simde__m128i simde_mm_vsr(simde__m128i a, simde__m128i b)
{
    // Shift is the first three bits (0-7), ignore the top 61 bits
    const simde__m128i shift = simde_mm_srli_epi64(simde_mm_slli_epi64(b, 61), 61);

    const simde__m128i result = simde_mm_srl_epi64(a, shift);
    // x86_64 can only bit-shift 64-bit XMM components independently, which means the bits
    // from the bottom of component 1 won't correctly shift into the top of component 0.
    // We can correctly byte-shift, though, so move the bytes down by half a component and
    // repeat to get the correct upper half of component 0.
    const simde__m128i c0UpperResult = simde_mm_srl_epi64(simde_mm_srli_si128(a, 4), shift);

    // Replace the upper half of component 0 with the correct version to get the final result
    return simde_mm_castps_si128(simde_mm_insert_ps(simde_mm_castsi128_ps(result), simde_mm_castsi128_ps(c0UpperResult), 0x10));
}

inline simde__m128i simde_mm_vctsxs(simde__m128 src)
{
    const simde__m128i signedInt = simde_mm_cvttps_epi32(src);

    // x86_64 uses 0x80000000 for overflows in either direction, so we need to special-case positive overflow to 0x7FFFFFFF
    // (~src & overflow) will set the sign bit for positive inputs that overflowed, and the blend will choose based on the sign bit
    const simde__m128i overflow = simde_mm_cmpeq_epi32(signedInt, simde_mm_set1_epi32(0x80000000));
    const simde__m128i posOverflow = simde_mm_andnot_si128(simde_mm_castps_si128(src), overflow);
    const simde__m128i dest = simde_x_mm_blendv_epi32(signedInt, simde_mm_set1_epi32(0x7FFFFFFF), posOverflow);

    // Change result to 0 if the input was NaN
    const simde__m128i nan = simde_mm_castps_si128(simde_mm_cmpunord_ps(src, src));
    return simde_mm_andnot_si128(nan, dest);
}

inline simde__m128i simde_mm_vctuxs(simde__m128 src)
{
    // Clamp to positive values. Note this will also change NaN to 0, which is desired
    const simde__m128 clamped = simde_mm_max_ps(src, simde_mm_set1_ps(0));

    // Before AVX512, we only have float -> signed int conversion
    // Set up bias to correct for unsigned values which would overflow signed int range
    const simde__m128 signBias = simde_mm_set1_ps(static_cast<float>(0x80000000));
    const simde__m128i signBit = simde_mm_set1_epi32(0x80000000);
    const simde__m128 signedOverflow = simde_mm_cmpge_ps(clamped, signBias);
    const simde__m128 inBias = simde_mm_and_ps(signedOverflow, signBias);
    const simde__m128i outBias = simde_mm_and_si128(simde_mm_castps_si128(signedOverflow), signBit);

    // Apply bias, convert, and reverse bias
    const simde__m128 biased = simde_mm_sub_ps(clamped, inBias);
    const simde__m128i signedInt = simde_mm_cvttps_epi32(biased);
    const simde__m128i unbiased = simde_mm_add_epi32(signedInt, outBias);

    // Saturate to 0xFFFFFFFF if unsigned overflow
    return simde_mm_or_si128(unbiased, simde_mm_cmpeq_epi32(signedInt, signBit));
}

inline simde__m128 simde_mm_vnan2(simde__m128 result, simde__m128 a, simde__m128 b)
{
    result = simde_mm_blendv_ps(result, a, simde_mm_cmpunord_ps(a, a));
    return simde_mm_or_ps(result, simde_mm_and_ps(simde_mm_cmpunord_ps(result, result), simde_mm_castsi128_ps(simde_mm_set1_epi32(0x00400000))));
}

inline simde__m128 simde_mm_vmaxfp(simde__m128 a, simde__m128 b)
{
    return simde_mm_vnan2(simde_mm_max_ps(a, b), a, b);
}

inline simde__m128 simde_mm_vminfp(simde__m128 a, simde__m128 b)
{
    return simde_mm_vnan2(simde_mm_min_ps(a, b), a, b);
}

template <bool Subtract>
inline simde__m128 simde_mm_vmaddsubfp(simde__m128 a, simde__m128 b, simde__m128 c)
{
    // Improve precision of intermediates by performing in double-precision and then rounding to single
    const simde__m256d aPd = simde_mm256_cvtps_pd(a);
    const simde__m256d bPd = simde_mm256_cvtps_pd(b);
    const simde__m256d cPd = simde_mm256_cvtps_pd(c);

    const simde__m256d mulPd = simde_mm256_mul_pd(aPd, bPd);
    // Note that this still has potential for 1 ULP error depending on how the double-precision result is rounded
    const simde__m256d resPd = Subtract ? simde_mm256_sub_pd(mulPd, cPd) : simde_mm256_add_pd(mulPd, cPd);

    return simde_mm256_cvtpd_ps(resPd);
}

inline simde__m128 simde_mm_vmaddfp(simde__m128 a, simde__m128 b, simde__m128 c)
{
    return simde_mm_vmaddsubfp<false>(a, b, c);
}

inline simde__m128 simde_mm_vnmsubfp(simde__m128 a, simde__m128 b, simde__m128 c)
{
    return simde_mm_xor_ps(simde_mm_vmaddsubfp<true>(a, b, c), simde_mm_castsi128_ps(simde_mm_set1_epi32(static_cast<int>(0x80000000))));
}

inline uint32_t PPCVmxDotProductPack(int64_t acc, uint32_t ref, int32_t top)
{
    uint32_t sign = ref;
    uint64_t mag = uint64_t(acc);
    if (acc < 0)
    {
        sign ^= 1;
        mag = uint64_t(-acc - 1);
    }

    if (mag == 0)
        return 0;

    const int32_t sh = (64 - __builtin_clzll(mag)) - 24;
    const uint64_t q = sh > 0 ? mag >> sh : mag << -sh;
    const int32_t exp = top + sh - 132;
    if (exp > 255)
        return sign << 31 | 0x7FC00000;
    if (exp < 0)
        return sign << 31;

    return sign << 31 | uint32_t(exp) << 23 | (uint32_t(q) & 0x7FFFFF);
}

inline uint32_t PPCVmxDotProduct(const uint32_t* a, const uint32_t* b, uint32_t lanes)
{
    for (uint32_t i = 0; i < lanes; ++i)
    {
        if ((a[i] & 0x7FFFFFFF) > 0x7F800000 || (b[i] & 0x7FFFFFFF) > 0x7F800000)
            return 0x7FC00000;
    }

    uint32_t sign[4]{};
    int32_t exp[4]{};
    uint64_t mant[4]{};
    uint32_t infSigns = 0;
    uint32_t negatives = 0;
    bool anyNonZero = false;

    for (uint32_t i = 0; i < lanes; ++i)
    {
        const uint32_t ea = (a[i] >> 23) & 0xFF;
        const uint32_t eb = (b[i] >> 23) & 0xFF;
        const uint64_t ma = ea != 0 ? (a[i] & 0x7FFFFF) | 0x800000 : 0;
        const uint64_t mb = eb != 0 ? (b[i] & 0x7FFFFF) | 0x800000 : 0;
        sign[i] = ((a[i] ^ b[i]) >> 31) & 1;
        exp[i] = int32_t(ea + eb);
        mant[i] = ma * mb;
        negatives += sign[i];
        anyNonZero |= mant[i] != 0;

        if ((a[i] & 0x7FFFFFFF) == 0x7F800000 || (b[i] & 0x7FFFFFFF) == 0x7F800000)
        {
            // inf * 0
            if (mant[i] == 0)
                return 0x7FC00000;

            infSigns |= 1u << sign[i];
        }
    }

    if (infSigns != 0)
        return infSigns == 3 ? 0x7FC00000 : infSigns == 2 ? 0xFF800000 : 0x7F800000;
    if (!anyNonZero)
        return negatives == lanes ? 0x80000000 : 0;

    int32_t top = -0x7FFFFFFF;
    for (uint32_t i = 0; i < lanes; ++i)
    {
        if (mant[i] != 0 && exp[i] > top)
            top = exp[i];
    }

    const uint32_t ref = 2 * negatives > lanes ? 1 : 0;
    int64_t acc = 0;
    for (uint32_t i = 0; i < lanes; ++i)
    {
        const int32_t sh = top - exp[i] + 18;
        const int64_t v = mant[i] != 0 && sh < 64 ? int64_t(mant[i] >> sh) : 0;
        acc += sign[i] == ref ? v : -v - 1;
    }

    return PPCVmxDotProductPack(acc, ref, top);
}

template <uint32_t Terms>
inline simde__m128 simde_mm_vmsumfp(simde__m128 a, simde__m128 b)
{
    const simde__m128i wa = simde_mm_castps_si128(a);
    const simde__m128i wb = simde_mm_castps_si128(b);
    const simde__m128i used = simde_mm_set_epi32(-1, -1, -1, Terms == 4 ? -1 : 0);
    const simde__m128i exponentMask = simde_mm_set1_epi32(0x7F800000);
    const simde__m128i ea = simde_mm_and_si128(wa, exponentMask);
    const simde__m128i eb = simde_mm_and_si128(wb, exponentMask);
    const simde__m128i zero = simde_mm_setzero_si128();

    if (simde_mm_movemask_ps(simde_mm_castsi128_ps(simde_mm_or_si128(simde_mm_cmpeq_epi32(ea, exponentMask), simde_mm_cmpeq_epi32(eb, exponentMask)))) & (Terms == 4 ? 0xF : 0xE))
    {
        uint32_t hostA[4];
        uint32_t hostB[4];
        simde_mm_storeu_si128(hostA, wa);
        simde_mm_storeu_si128(hostB, wb);

        const uint32_t guestA[] = { hostA[3], hostA[2], hostA[1], hostA[0] };
        const uint32_t guestB[] = { hostB[3], hostB[2], hostB[1], hostB[0] };
        return simde_mm_castsi128_ps(simde_mm_set1_epi32(int32_t(PPCVmxDotProduct(guestA, guestB, Terms))));
    }

    const simde__m128i live = simde_mm_andnot_si128(simde_mm_or_si128(simde_mm_cmpeq_epi32(ea, zero), simde_mm_cmpeq_epi32(eb, zero)), used);
    const simde__m128i exponent = simde_mm_and_si128(simde_mm_add_epi32(simde_mm_srli_epi32(ea, 23), simde_mm_srli_epi32(eb, 23)), live);
    simde__m128i top = simde_mm_max_epi32(exponent, simde_mm_shuffle_epi32(exponent, 0x4E));
    top = simde_mm_max_epi32(top, simde_mm_shuffle_epi32(top, 0xB1));
    const int32_t topExponent = simde_mm_cvtsi128_si32(top);

    const simde__m128i sign = simde_mm_and_si128(simde_mm_srai_epi32(simde_mm_xor_si128(wa, wb), 31), used);
    const uint32_t negatives = __builtin_popcount(simde_mm_movemask_ps(simde_mm_castsi128_ps(sign)));
    if (topExponent == 0)
        return simde_mm_castsi128_ps(simde_mm_set1_epi32(negatives == Terms ? int32_t(0x80000000) : 0));

    const uint32_t ref = 2 * negatives > Terms ? 1 : 0;
    const simde__m128i flip = simde_mm_and_si128(simde_mm_xor_si128(simde_mm_set1_epi32(-int32_t(ref)), sign), used);

    const simde__m128i fraction = simde_mm_set1_epi32(0x7FFFFF);
    const simde__m128i implicit = simde_mm_set1_epi32(0x800000);
    const simde__m128i ma = simde_mm_and_si128(simde_mm_or_si128(simde_mm_and_si128(wa, fraction), implicit), live);
    const simde__m128i mb = simde_mm_or_si128(simde_mm_and_si128(wb, fraction), implicit);
    const simde__m128i shift = simde_mm_add_epi32(simde_mm_sub_epi32(top, exponent), simde_mm_set1_epi32(18));

    const simde__m128i scale = simde_mm_sub_epi32(simde_mm_set1_epi32(1023), shift);
    const simde__m128d scaleLow = simde_mm_castsi128_pd(simde_mm_slli_epi64(simde_mm_cvtepu32_epi64(scale), 52));
    const simde__m128d scaleHigh = simde_mm_castsi128_pd(simde_mm_slli_epi64(simde_mm_cvtepu32_epi64(simde_mm_shuffle_epi32(scale, 0xEE)), 52));
    const simde__m128d productLow = simde_mm_mul_pd(simde_mm_cvtepi32_pd(ma), simde_mm_cvtepi32_pd(mb));
    const simde__m128d productHigh = simde_mm_mul_pd(simde_mm_cvtepi32_pd(simde_mm_shuffle_epi32(ma, 0xEE)), simde_mm_cvtepi32_pd(simde_mm_shuffle_epi32(mb, 0xEE)));
    const simde__m128i aligned = simde_mm_unpacklo_epi64(simde_mm_cvttpd_epi32(simde_mm_mul_pd(productLow, scaleLow)), simde_mm_cvttpd_epi32(simde_mm_mul_pd(productHigh, scaleHigh)));
    const simde__m128i terms = simde_mm_xor_si128(aligned, flip);
    const simde__m128i pair = simde_mm_add_epi64(simde_mm_cvtepi32_epi64(terms), simde_mm_cvtepi32_epi64(simde_mm_shuffle_epi32(terms, 0xEE)));

    const int64_t acc = simde_mm_cvtsi128_si64(pair) + simde_mm_extract_epi64(pair, 1);
    return simde_mm_castsi128_ps(simde_mm_set1_epi32(int32_t(PPCVmxDotProductPack(acc, ref, topExponent))));
}

inline constexpr uint32_t VectorReciprocalSqrtBase[] =
{
    0x7FF400, 0x785200, 0x715400, 0x6AE400, 0x64F200, 0x5F6E00, 0x5A4C00, 0x558000,
    0x510200, 0x4CCA00, 0x48D000, 0x450E00, 0x418200, 0x3E2400, 0x3AF200, 0x37E800,
    0x34FD00, 0x2F9700, 0x2AA500, 0x261800, 0x21E400, 0x1DFE00, 0x1A5C00, 0x16F800,
    0x13CA00, 0x10CE00, 0x0DFE00, 0x0B5700, 0x08D400, 0x067300, 0x043100, 0x020B00,
};

inline constexpr int32_t VectorReciprocalSqrtSlope[] =
{
    -1956, -1792, -1648, -1522, -1412, -1316, -1228, -1150, -1082, -1018, -962,
    -910,  -862,  -818,  -778,  -742,  -1384, -1267, -1165, -1077, -999,  -930,
    -869,  -814,  -764,  -720,  -680,  -643,  -609,  -579,  -550,  -523,
};

constexpr uint32_t PPCVmxReciprocalSqrtCell(uint32_t i)
{
    return (VectorReciprocalSqrtBase[i] >> 8) << 11 | uint32_t(-VectorReciprocalSqrtSlope[i]);
}

struct PPCVmxPlane32
{
    uint8_t lo[16];
    uint8_t hi[16];
};

template <uint32_t (*Cell)(uint32_t), uint32_t Byte>
inline constexpr PPCVmxPlane32 PPCVmxPlane32Table = []
{
    PPCVmxPlane32 plane{};
    for (uint32_t i = 0; i < 16; ++i)
    {
        plane.lo[i] = uint8_t(Cell(i) >> (8 * Byte));
        plane.hi[i] = uint8_t(Cell(i + 16) >> (8 * Byte));
    }
    return plane;
}();

template <const PPCVmxPlane32& Plane>
inline simde__m128i PPCVmxFetch32(simde__m128i controlLo, simde__m128i controlHi)
{
    const simde__m128i lo = simde_mm_loadu_si128(Plane.lo);
    const simde__m128i hi = simde_mm_loadu_si128(Plane.hi);
    return simde_mm_or_si128(simde_mm_shuffle_epi8(lo, controlLo), simde_mm_shuffle_epi8(hi, controlHi));
}

template <uint32_t (*Cell)(uint32_t), uint32_t Planes>
inline simde__m128i PPCVmxLookup32(simde__m128i index)
{
    const simde__m128i controlLo = simde_mm_or_si128(simde_mm_add_epi32(index, simde_mm_set1_epi32(0x70)), simde_mm_set1_epi32(int32_t(0x80808000)));
    const simde__m128i controlHi = simde_mm_xor_si128(controlLo, simde_mm_set1_epi32(0x80));
    const simde__m128i byte0 = PPCVmxFetch32<PPCVmxPlane32Table<Cell, 0>>(controlLo, controlHi);
    const simde__m128i byte1 = PPCVmxFetch32<PPCVmxPlane32Table<Cell, 1>>(controlLo, controlHi);
    const simde__m128i byte2 = PPCVmxFetch32<PPCVmxPlane32Table<Cell, 2>>(controlLo, controlHi);
    simde__m128i cell = simde_mm_or_si128(byte0, simde_mm_slli_epi32(byte1, 8));
    cell = simde_mm_or_si128(cell, simde_mm_slli_epi32(byte2, 16));
    if constexpr (Planes > 3)
    {
        const simde__m128i byte3 = PPCVmxFetch32<PPCVmxPlane32Table<Cell, 3>>(controlLo, controlHi);
        cell = simde_mm_or_si128(cell, simde_mm_slli_epi32(byte3, 24));
    }
    return cell;
}

inline bool PPCVmxAnyOutside(simde__m128i value, uint32_t lowest, uint32_t highest)
{
    const simde__m128i offset = simde_mm_add_epi32(value, simde_mm_set1_epi32(int32_t(0x80000000 - lowest)));
    const simde__m128i outside = simde_mm_cmpgt_epi32(offset, simde_mm_set1_epi32(int32_t(0x80000000 + (highest - lowest))));
    return simde_mm_testz_si128(outside, outside) == 0;
}

inline simde__m128 simde_mm_vrsqrtefp(simde__m128 v)
{
    const simde__m128i a = simde_mm_castps_si128(v);
    const simde__m128i e = simde_mm_srli_epi32(simde_mm_and_si128(a, simde_mm_set1_epi32(0x7F800000)), 23);
    const simde__m128i index = simde_mm_and_si128(simde_mm_srli_epi32(simde_mm_xor_si128(a, simde_mm_set1_epi32(1 << 23)), 19), simde_mm_set1_epi32(31));
    const simde__m128i cell = PPCVmxLookup32<PPCVmxReciprocalSqrtCell, 4>(index);
    const simde__m128i u = simde_mm_and_si128(simde_mm_srli_epi32(a, 9), simde_mm_set1_epi32(0x3FF));
    const simde__m128i product = simde_mm_madd_epi16(simde_mm_and_si128(cell, simde_mm_set1_epi32(0x7FF)), u);
    const simde__m128i tie = simde_mm_and_si128(simde_mm_srli_epi32(product, 2), simde_mm_set1_epi32(1));
    const simde__m128i quotient = simde_mm_srli_epi32(simde_mm_add_epi32(simde_mm_add_epi32(product, simde_mm_set1_epi32(1)), tie), 2);
    const simde__m128i mantissa = simde_mm_sub_epi32(simde_mm_and_si128(simde_mm_srli_epi32(cell, 3), simde_mm_set1_epi32(0x7FFF00)), quotient);
    const simde__m128i half = simde_mm_srai_epi32(simde_mm_sub_epi32(e, simde_mm_set1_epi32(127)), 1);
    const simde__m128i field = simde_mm_slli_epi32(simde_mm_sub_epi32(simde_mm_set1_epi32(126), half), 23);
    simde__m128i result = simde_mm_or_si128(field, mantissa);
    if (!PPCVmxAnyOutside(a, 1u << 23, (255u << 23) - 1))
        return simde_mm_castsi128_ps(result);

    const simde__m128i sign = simde_mm_and_si128(a, simde_mm_set1_epi32(int32_t(0x80000000)));
    const simde__m128i negative = simde_mm_srai_epi32(a, 31);
    const simde__m128i m = simde_mm_and_si128(a, simde_mm_set1_epi32(0x7FFFFF));
    const simde__m128i qnan = simde_mm_set1_epi32(0x7FC00000);
    result = simde_mm_blendv_epi8(result, qnan, negative);
    const simde__m128i maxExponent = simde_mm_cmpeq_epi32(e, simde_mm_set1_epi32(0xFF));
    const simde__m128i nan = simde_mm_andnot_si128(simde_mm_cmpeq_epi32(m, simde_mm_setzero_si128()), maxExponent);
    const simde__m128i infinity = simde_mm_and_si128(negative, qnan);
    result = simde_mm_blendv_epi8(result, simde_mm_blendv_epi8(infinity, simde_mm_or_si128(a, simde_mm_set1_epi32(0x00400000)), nan), maxExponent);
    return simde_mm_castsi128_ps(simde_mm_blendv_epi8(result, simde_mm_or_si128(sign, simde_mm_set1_epi32(0x7F800000)), simde_mm_cmpeq_epi32(e, simde_mm_setzero_si128())));
}

#if defined(__aarch64__) || defined(_M_ARM64)
inline uint64_t __rdtsc()
{
    uint64_t ret;
    asm volatile("mrs %0, cntvct_el0\n\t"
                 : "=r"(ret)::"memory");
    return ret;
}
#elif !defined(__x86_64__) && !defined(_M_X64)
#   error "Missing implementation for __rdtsc()"
#endif

#endif