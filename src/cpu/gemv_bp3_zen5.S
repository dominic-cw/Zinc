// Zen 5 x86-64 AVX-512 + GFNI + VNNI 3-bit bitplane GEMV
// ABI: rdi=mat, rsi=aq, rdx=sum_a, rcx=act_scale, r8=out_y
// Per-64 activation scales: steps 0-7 and 8-15 of a group sum apart (lo, hi), worked on as
// 16 lanes (rows 0-7 lo, rows 0-7 hi); y = lo + hi at the end, as the C oracle.

    .section .rodata
    .align 64
.Lshuf_8x8:
    .byte  8, 4, 0, 63,63,63,63,63,   9, 5, 1, 63,63,63,63,63
    .byte 10, 6, 2, 63,63,63,63,63,  11, 7, 3, 63,63,63,63,63
    .byte 20,16,12, 63,63,63,63,63,  21,17,13, 63,63,63,63,63
    .byte 22,18,14, 63,63,63,63,63,  23,19,15, 63,63,63,63,63

    .align 8
.Lbit_select:
    .quad 0x8040201008040201
.Lconst_3p5:
    .long 0x40600000
    .align 64
.Lev_idx:   // even dwords of two vectors
    .long 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
.Lod_idx:   // odd dwords of two vectors
    .long 1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31
.Ldup_idx:  // [v0 x8, v1 x8]
    .long 0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1

    .text
    .globl quarry_gemv_bp3_zen5_asm
    .type quarry_gemv_bp3_zen5_asm, @function

.macro BP3_STEP4 p0, p1, p2, p3, off, act, a0, a1, a2, a3
    vmovdqu8        \off(\p0), %zmm0{%k1}{z}
    vmovdqu8        \off(\p1), %zmm1{%k1}{z}
    vmovdqu8        \off(\p2), %zmm2{%k1}{z}
    vmovdqu8        \off(\p3), %zmm3{%k1}{z}

    vpermb          %zmm0, %zmm16, %zmm0
    vpermb          %zmm1, %zmm16, %zmm1
    vpermb          %zmm2, %zmm16, %zmm2
    vpermb          %zmm3, %zmm16, %zmm3

    vgf2p8affineqb  $0, %zmm0, %zmm17, %zmm0
    vgf2p8affineqb  $0, %zmm1, %zmm17, %zmm1
    vgf2p8affineqb  $0, %zmm2, %zmm17, %zmm2
    vgf2p8affineqb  $0, %zmm3, %zmm17, %zmm3

    vpdpbusd        \act, %zmm0, \a0
    vpdpbusd        \act, %zmm1, \a1
    vpdpbusd        \act, %zmm2, \a2
    vpdpbusd        \act, %zmm3, \a3
.endm

// 16 dots (lo rows, hi rows) as floats in t1; clobbers lo
.macro FOLD16 lo, hi, t1
    vmovdqa64       \lo, \t1
    vpermt2d        \hi, %zmm30, \t1
    vpermt2d        \hi, %zmm19, \lo
    vpaddd          \lo, \t1, \t1
    vpsrad          $5, \t1, \t1
    vcvtdq2ps       \t1, \t1
.endm

// group g = rbp: zmm28 = act scales, zmm13 = sums (16 lanes); clobbers rax, zmm12
.macro GROUP_ACT
    movq            80(%rsp), %rax
    vmovq           (%rax, %rbp, 8), %xmm12
    vpermd          %zmm12, %zmm31, %zmm28
    movq            16(%rsp), %rax
    vmovq           (%rax, %rbp, 8), %xmm12
    vcvtdq2ps       %xmm12, %xmm12
    vpermd          %zmm12, %zmm31, %zmm13
.endm

// y += (as ws) (tf - off), ws from the 8 f16 at sp
.macro ACC16 sp, tf, off, y, t
    vbroadcasti128  \sp, %ymm\t
    vcvtph2ps       %ymm\t, %zmm\t
    vmulps          %zmm28, %zmm\t, %zmm\t
    vsubps          \off, \tf, \tf
    vmulps          \tf, %zmm\t, %zmm\t
    vaddps          %zmm\t, \y, \y
.endm

    .align 32
quarry_gemv_bp3_zen5_asm:
    pushq   %rbp
    pushq   %rbx
    pushq   %r12
    pushq   %r13
    pushq   %r14
    pushq   %r15
    subq    $88, %rsp

    movq    %rdi, 0(%rsp)
    movq    %rsi, 8(%rsp)
    movq    %rdx, 16(%rsp)
    movq    %r8, 24(%rsp)
    movq    %rcx, 80(%rsp)

    movq    0(%rdi), %rax       // rows
    movq    16(%rdi), %r12      // n_groups
    movq    24(%rdi), %r13      // n_row_tiles
    movq    32(%rdi), %r14      // planes
    movq    40(%rdi), %r15      // scales_f16
    movq    48(%rdi), %rbx      // zeros_f16

    movq    %rax, 32(%rsp)
    movq    %r13, 40(%rsp)
    movq    %rbx, 48(%rsp)

    testq   %rax, %rax
    jz      .Ldone
    testq   %r12, %r12
    jz      .Lzero_out

    imulq   $384, %r12, %rbp
    movq    %rbp, 56(%rsp)      // tile_plane_stride
    movq    %r12, %r8
    shlq    $4, %r8
    movq    %r8, 64(%rsp)       // tile_scale_stride

    vmovdqa64    .Lshuf_8x8(%rip), %zmm16
    vpbroadcastq .Lbit_select(%rip), %zmm17
    vmovdqa64    .Lev_idx(%rip), %zmm30
    vmovdqa64    .Lod_idx(%rip), %zmm19
    vmovdqa64    .Ldup_idx(%rip), %zmm31
    movl    $0xffffff, %eax
    kmovd   %eax, %k1

    xorl    %eax, %eax
    movq    %rax, 72(%rsp)      // rt = 0
    testq   %rbx, %rbx
    jnz     .Ltail_tile

.Ltile4:
    movq    72(%rsp), %rax
    leaq    4(%rax), %r8
    shlq    $3, %r8
    cmpq    32(%rsp), %r8
    ja      .Ltail_tile

    movq    56(%rsp), %rbp
    movq    %rax, %r8
    imulq   %rbp, %r8
    addq    %r14, %r8
    leaq    (%r8, %rbp), %r9
    leaq    (%r9, %rbp), %r10
    leaq    (%r10, %rbp), %r11

    movq    64(%rsp), %rdx
    imulq   %rdx, %rax
    leaq    (%r15, %rax), %rdi
    leaq    (%rdi, %rdx), %rbx
    leaq    (%rbx, %rdx), %rcx

    vpxord  %zmm24, %zmm24, %zmm24
    vpxord  %zmm25, %zmm25, %zmm25
    vpxord  %zmm26, %zmm26, %zmm26
    vpxord  %zmm27, %zmm27, %zmm27

    movq    8(%rsp), %rsi
    xorl    %ebp, %ebp

    .align 16
.Ltile4_g:
    prefetcht0   384(%r8)
    prefetcht0   384(%r9)
    prefetcht0   384(%r10)
    prefetcht0   384(%r11)
    prefetcht0   576(%r8)
    prefetcht0   576(%r9)
    prefetcht0   576(%r10)
    prefetcht0   576(%r11)
    vpxord  %zmm20, %zmm20, %zmm20
    vpxord  %zmm21, %zmm21, %zmm21
    vpxord  %zmm22, %zmm22, %zmm22
    vpxord  %zmm23, %zmm23, %zmm23
    vpxord  %zmm8, %zmm8, %zmm8
    vpxord  %zmm9, %zmm9, %zmm9
    vpxord  %zmm10, %zmm10, %zmm10
    vpxord  %zmm11, %zmm11, %zmm11

    // steps 0-7 into lo, 8-15 into hi, 2 an iteration
    xorl    %eax, %eax
    .align 16
.Ltile4_lo:
    vpbroadcastq 0(%rsi, %rax, 8), %zmm18
    BP3_STEP4 %r8, %r9, %r10, %r11, 0, %zmm18, %zmm20, %zmm21, %zmm22, %zmm23
    vpbroadcastq 8(%rsi, %rax, 8), %zmm18
    BP3_STEP4 %r8, %r9, %r10, %r11, 24, %zmm18, %zmm20, %zmm21, %zmm22, %zmm23
    addq    $48, %r8
    addq    $48, %r9
    addq    $48, %r10
    addq    $48, %r11
    addq    $2, %rax
    cmpq    $8, %rax
    jb      .Ltile4_lo
    .align 16
.Ltile4_hi:
    vpbroadcastq 0(%rsi, %rax, 8), %zmm18
    BP3_STEP4 %r8, %r9, %r10, %r11, 0, %zmm18, %zmm8, %zmm9, %zmm10, %zmm11
    vpbroadcastq 8(%rsi, %rax, 8), %zmm18
    BP3_STEP4 %r8, %r9, %r10, %r11, 24, %zmm18, %zmm8, %zmm9, %zmm10, %zmm11
    addq    $48, %r8
    addq    $48, %r9
    addq    $48, %r10
    addq    $48, %r11
    addq    $2, %rax
    cmpq    $16, %rax
    jb      .Ltile4_hi

    GROUP_ACT
    vmulps  .Lconst_3p5(%rip){1to16}, %zmm13, %zmm29

    FOLD16  %zmm20, %zmm8, %zmm4
    ACC16   (%rdi), %zmm4, %zmm29, %zmm24, 14
    FOLD16  %zmm21, %zmm9, %zmm5
    ACC16   (%rbx), %zmm5, %zmm29, %zmm25, 15
    FOLD16  %zmm22, %zmm10, %zmm6
    ACC16   (%rcx), %zmm6, %zmm29, %zmm26, 14
    FOLD16  %zmm23, %zmm11, %zmm7
    ACC16   (%rcx, %rdx), %zmm7, %zmm29, %zmm27, 15

    // r8..r11 already advanced +384 (8 * 48) in .Ltile4_s
    addq    $16, %rdi
    addq    $16, %rbx
    addq    $16, %rcx
    addq    $128, %rsi
    incq    %rbp
    cmpq    %r12, %rbp
    jb      .Ltile4_g

    movq    72(%rsp), %rax
    movq    24(%rsp), %rdi
    shlq    $5, %rax
    vextractf64x4 $1, %zmm24, %ymm0
    vaddps  %ymm0, %ymm24, %ymm0
    vmovups %ymm0, 0(%rdi, %rax)
    vextractf64x4 $1, %zmm25, %ymm1
    vaddps  %ymm1, %ymm25, %ymm1
    vmovups %ymm1, 32(%rdi, %rax)
    vextractf64x4 $1, %zmm26, %ymm2
    vaddps  %ymm2, %ymm26, %ymm2
    vmovups %ymm2, 64(%rdi, %rax)
    vextractf64x4 $1, %zmm27, %ymm3
    vaddps  %ymm3, %ymm27, %ymm3
    vmovups %ymm3, 96(%rdi, %rax)

    addq    $4, 72(%rsp)
    jmp     .Ltile4

.Ltail_tile:
    movq    72(%rsp), %rax
    cmpq    40(%rsp), %rax
    jae     .Ldone

    movq    %rax, %r8
    imulq   56(%rsp), %r8
    addq    %r14, %r8

    movq    %rax, %rdi
    imulq   64(%rsp), %rdi
    addq    %r15, %rdi

    movq    48(%rsp), %rbx
    testq   %rbx, %rbx
    jz      .Ltail_noz
    movq    %rax, %r9
    imulq   64(%rsp), %r9
    addq    %r9, %rbx
.Ltail_noz:
    vpxord  %zmm24, %zmm24, %zmm24
    movq    8(%rsp), %rsi
    xorl    %ebp, %ebp

.Ltail_g:
    vpxord  %zmm20, %zmm20, %zmm20
    vpxord  %zmm8, %zmm8, %zmm8
    xorl    %ecx, %ecx
    movq    %r8, %r10
.Ltail_s:
    vpbroadcastq (%rsi, %rcx, 8), %zmm18
    vmovdqu8        0(%r10), %zmm0{%k1}{z}
    vpermb          %zmm0, %zmm16, %zmm0
    vgf2p8affineqb  $0, %zmm0, %zmm17, %zmm0
    vpdpbusd        %zmm18, %zmm0, %zmm20
    addq    $24, %r10
    incq    %rcx
    cmpq    $8, %rcx
    jb      .Ltail_s
.Ltail_s2:
    vpbroadcastq (%rsi, %rcx, 8), %zmm18
    vmovdqu8        0(%r10), %zmm0{%k1}{z}
    vpermb          %zmm0, %zmm16, %zmm0
    vgf2p8affineqb  $0, %zmm0, %zmm17, %zmm0
    vpdpbusd        %zmm18, %zmm0, %zmm8
    addq    $24, %r10
    incq    %rcx
    cmpq    $16, %rcx
    jb      .Ltail_s2

    FOLD16  %zmm20, %zmm8, %zmm4
    GROUP_ACT
    testq   %rbx, %rbx
    jnz     .Ltail_asym
    vmulps  .Lconst_3p5(%rip){1to16}, %zmm13, %zmm10
    jmp     .Ltail_acc
.Ltail_asym:
    vbroadcasti128  (%rbx), %ymm10
    vcvtph2ps       %ymm10, %zmm10
    vmulps  %zmm13, %zmm10, %zmm10
    addq    $16, %rbx
.Ltail_acc:
    ACC16   (%rdi), %zmm4, %zmm10, %zmm24, 9

    addq    $384, %r8
    addq    $16, %rdi
    addq    $128, %rsi
    incq    %rbp
    cmpq    %r12, %rbp
    jb      .Ltail_g

    movq    72(%rsp), %rax
    shlq    $3, %rax
    movq    32(%rsp), %rcx
    subq    %rax, %rcx
    movq    24(%rsp), %rdi
    leaq    (%rdi, %rax, 4), %rdi

    vextractf64x4 $1, %zmm24, %ymm0
    vaddps  %ymm0, %ymm24, %ymm24
    cmpq    $8, %rcx
    jb      .Ltail_mask
    vmovups %ymm24, (%rdi)
    jmp     .Ltail_next
.Ltail_mask:
    movl    $1, %eax
    shlx    %ecx, %eax, %eax
    decl    %eax
    kmovw   %eax, %k2
    vmovups %ymm24, (%rdi){%k2}
.Ltail_next:
    incq    72(%rsp)
    jmp     .Ltail_tile

.Lzero_out:
    movq    24(%rsp), %rdi
    xorl    %eax, %eax
    movq    32(%rsp), %rcx
.Lzero_loop:
    movl    %eax, (%rdi)
    addq    $4, %rdi
    decq    %rcx
    jnz     .Lzero_loop

.Ldone:
    vzeroupper
    addq    $88, %rsp
    popq    %r15
    popq    %r14
    popq    %r13
    popq    %r12
    popq    %rbx
    popq    %rbp
    ret

    .size quarry_gemv_bp3_zen5_asm, .-quarry_gemv_bp3_zen5_asm
    .section .note.GNU-stack,"",@progbits
