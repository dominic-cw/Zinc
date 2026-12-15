// Zen 5 Q4 gemv (AVX-512 VNNI), y bit for bit as gemv_q4_avx512.c.
// ABI: rdi=mat, rsi=aq, rdx=sum, rcx=act_scale, r8=y. Zero points or > 32 groups: the C.
// One 64-byte load is a step pair (lanes 0-7 step 2p, 8-15 step 2p+1); low nibbles meet the
// even activations and high nibbles the odd, which the prologue lays out per pair in BUF.

    .section .rodata
    .align 64
.Lce:   // even bytes of step 2p (lanes 0-1) and 2p+1 (lanes 2-3)
    .rept 8
    .byte 0,2,4,6
    .endr
    .rept 8
    .byte 8,10,12,14
    .endr
.Lco:
    .rept 8
    .byte 1,3,5,7
    .endr
    .rept 8
    .byte 9,11,13,15
    .endr
    .align 8
.Lzp:   .long 0x40f00000            // 7.5
.Lmask: .byte 0x0f

    .set BUF, 32768                 // 32 groups x 8 pairs x 128

#ifndef PFI
#define PFI prefetcht0  // the next tiles; -DPFI=... to try others
#endif

    .text
    .globl zinc_gemv_q4_zen5
    .type zinc_gemv_q4_zen5, @function

// one tile's step pair at src: low nibbles (w) into e, high (h) into o
.macro T1 src, w, h, e, o
    vmovdqu64       \src, \h
    vpandd          %zmm26, \h, \w
    vpsrlw          $4, \h, \h        // not gf2p8affine: that shares dpbusd's pipes
    vpandd          %zmm26, \h, \h
    vpdpbusd        %zmm24, \w, \e
    vpdpbusd        %zmm25, \h, \o
.endm

// pair p of nt tiles at r9 + k*r10 (k = 3: r12) into E (zmm4+k) and O (zmm8+k)
.macro STEP nt, p
    vmovdqa64       (\p*128)(%rax), %zmm24
    vmovdqa64       (\p*128+64)(%rax), %zmm25
    PFI      (\p*64)(%rbp)
    PFI      (\p*64)(%rbp,%r10)
    PFI      (\p*64)(%rbp,%r10,2)
    PFI      (\p*64)(%rbp,%r12)
    T1 (\p*64)(%r9), %zmm16, %zmm20, %zmm4, %zmm8
    .if \nt == 4
    T1 (\p*64)(%r9,%r10), %zmm17, %zmm21, %zmm5, %zmm9
    T1 (\p*64)(%r9,%r10,2), %zmm18, %zmm22, %zmm6, %zmm10
    T1 (\p*64)(%r9,%r12), %zmm19, %zmm23, %zmm7, %zmm11
    .endif
.endm

.macro ZERO nt
    vpxord  %zmm4, %zmm4, %zmm4
    vpxord  %zmm8, %zmm8, %zmm8
    .if \nt == 4
    vpxord  %zmm5, %zmm5, %zmm5
    vpxord  %zmm6, %zmm6, %zmm6
    vpxord  %zmm7, %zmm7, %zmm7
    vpxord  %zmm9, %zmm9, %zmm9
    vpxord  %zmm10, %zmm10, %zmm10
    vpxord  %zmm11, %zmm11, %zmm11
    .endif
.endm

// halves L, H folded to 16 dots; y += (as ws)(tf - off), ws from the f16 at sp
.macro FOLD l, h, sp, y
    vshufi64x2      $0x44, \h, \l, %zmm16
    vshufi64x2      $0xee, \h, \l, %zmm17
    vpaddd          %zmm17, %zmm16, %zmm16
    vcvtdq2ps       %zmm16, %zmm16
    vbroadcasti32x4 \sp, %ymm17
    vcvtph2ps       %ymm17, %zmm17
    vmulps          %zmm28, %zmm17, %zmm17
    vsubps          %zmm30, %zmm16, %zmm16
    vmulps          %zmm16, %zmm17, %zmm17
    vaddps          %zmm17, \y, \y
.endm

// one group of nt tiles; advances r9, r13, rax, r11
.macro GROUP nt
    ZERO \nt
    STEP \nt, 0
    STEP \nt, 1
    STEP \nt, 2
    STEP \nt, 3
    vpaddd  %zmm8, %zmm4, %zmm12
    .if \nt == 4
    vpaddd  %zmm9, %zmm5, %zmm13
    vpaddd  %zmm10, %zmm6, %zmm14
    vpaddd  %zmm11, %zmm7, %zmm15
    .endif
    ZERO \nt
    STEP \nt, 4
    STEP \nt, 5
    STEP \nt, 6
    STEP \nt, 7
    vpaddd  %zmm8, %zmm4, %zmm4
    .if \nt == 4
    vpaddd  %zmm9, %zmm5, %zmm5
    vpaddd  %zmm10, %zmm6, %zmm6
    vpaddd  %zmm11, %zmm7, %zmm7
    .endif
    vbroadcastss    (%rcx,%r11,8), %zmm28
    vbroadcastss    4(%rcx,%r11,8), %zmm28{%k2}
    vpbroadcastd    (%rdx,%r11,8), %zmm29
    vpbroadcastd    4(%rdx,%r11,8), %zmm29{%k2}
    vcvtdq2ps       %zmm29, %zmm29
    vmulps          %zmm29, %zmm31, %zmm30
    FOLD %zmm12, %zmm4, (%r13), %zmm0
    .if \nt == 4
    FOLD %zmm13, %zmm5, (%r13,%r14), %zmm1
    FOLD %zmm14, %zmm6, (%r13,%r14,2), %zmm2
    FOLD %zmm15, %zmm7, (%r13,%r15), %zmm3
    .endif
    addq    $512, %r9
    addq    $512, %rbp
    addq    $16, %r13
    addq    $1024, %rax
    incq    %r11
.endm

// y of tile rt+k (rsi = rt): lo + hi halves, rows past the end masked
.macro STORE k
    leaq    \k(%rsi), %rax
    shlq    $3, %rax
    movq    0(%rdi), %rbx
    subq    %rax, %rbx
    movl    $8, %r11d
    cmpq    %r11, %rbx
    cmovaq  %r11, %rbx
    movl    $0xff, %r11d
    bzhil   %ebx, %r11d, %r11d
    kmovw   %r11d, %k1
    vextractf64x4   $1, %zmm\k, %ymm16
    vaddps  %ymm16, %ymm\k, %ymm16
    vmovups %ymm16, (%r8,%rax,4){%k1}
.endm

    .align 32
zinc_gemv_q4_zen5:
    cmpq    $0, 48(%rdi)
    jne     1f
    cmpq    $32, 16(%rdi)
    jbe     2f
1:  jmp     zinc_gemv_q4_avx512
2:  pushq   %rbp
    pushq   %rbx
    pushq   %r12
    pushq   %r13
    pushq   %r14
    pushq   %r15
    movq    %rsp, %rax
    subq    $(BUF + 64), %rsp
    andq    $-64, %rsp
    movq    %rax, BUF(%rsp)

    // activations: pair i -> BUF[i] = (even, odd)
    vmovdqa64       .Lce(%rip), %zmm24
    vmovdqa64       .Lco(%rip), %zmm25
    movq    16(%rdi), %r10
    shlq    $3, %r10            // pairs
    xorl    %eax, %eax
    movq    %rsp, %r9
    testq   %r10, %r10
    jz      .Lact_done
.Lact:
    vbroadcasti32x4 (%rsi), %zmm16
    addq    $16, %rsi
    vpshufb %zmm24, %zmm16, %zmm17
    vpshufb %zmm25, %zmm16, %zmm18
    vmovdqa64 %zmm17, (%r9)
    vmovdqa64 %zmm18, 64(%r9)
    addq    $128, %r9
    incq    %rax
    cmpq    %r10, %rax
    jb      .Lact
.Lact_done:
    vpbroadcastb    .Lmask(%rip), %zmm26
    vbroadcastss    .Lzp(%rip), %zmm31
    movl    $0xff00, %eax
    kmovw   %eax, %k2

    movq    16(%rdi), %r10
    movq    %r10, %r14
    shlq    $4, %r14            // scale stride: ng*16
    leaq    (%r14,%r14,2), %r15
    shlq    $9, %r10            // tile stride: ng*512
    leaq    (%r10,%r10,2), %r12
    xorl    %esi, %esi          // rt

.Lblk4:
    leaq    4(%rsi), %rax
    cmpq    24(%rdi), %rax
    ja      .Ltail
    movq    %rsi, %r9
    imulq   %r10, %r9
    addq    32(%rdi), %r9
    leaq    (%r9,%r10,4), %rbp  // the next block, for prefetch
    movq    %rsi, %r13
    imulq   %r14, %r13
    addq    40(%rdi), %r13
    vpxord  %zmm0, %zmm0, %zmm0
    vpxord  %zmm1, %zmm1, %zmm1
    vpxord  %zmm2, %zmm2, %zmm2
    vpxord  %zmm3, %zmm3, %zmm3
    movq    %rsp, %rax
    xorl    %r11d, %r11d
    cmpq    $0, 16(%rdi)
    je      3f
    .align 32
.Lg4:
    GROUP 4
    cmpq    16(%rdi), %r11
    jb      .Lg4
3:  STORE 0
    STORE 1
    STORE 2
    STORE 3
    addq    $4, %rsi
    jmp     .Lblk4

.Ltail:
    cmpq    24(%rdi), %rsi
    jae     .Ldone
    movq    %rsi, %r9
    imulq   %r10, %r9
    addq    32(%rdi), %r9
    leaq    (%r9,%r10,4), %rbp  // the next block, for prefetch
    movq    %rsi, %r13
    imulq   %r14, %r13
    addq    40(%rdi), %r13
    vpxord  %zmm0, %zmm0, %zmm0
    movq    %rsp, %rax
    xorl    %r11d, %r11d
    cmpq    $0, 16(%rdi)
    je      4f
.Lg1:
    GROUP 1
    cmpq    16(%rdi), %r11
    jb      .Lg1
4:  STORE 0
    incq    %rsi
    jmp     .Ltail

.Ldone:
    movq    BUF(%rsp), %rsp
    popq    %r15
    popq    %r14
    popq    %r13
    popq    %r12
    popq    %rbx
    popq    %rbp
    vzeroupper
    ret
    .size zinc_gemv_q4_zen5, .-zinc_gemv_q4_zen5
    .section .note.GNU-stack,"",@progbits
