---------------------------- MODULE MC_TmemAlloc ----------------------------
EXTENDS TmemAlloc

\* Kernels.  Ours: the planned K4, 2 x 256 accumulator columns, ~209 KB of shared memory per CTA
\* (6 stages of 32 KB, epilogue staging, barriers: plan-v2 / design-k4.md section 2.2).
Ours2     == [cg |-> 2, cols |-> 512, smem |-> 209, n |-> 2]   \* cta_group::2 (v1)
\* The 1-SM kernel as built (v0, src/k4/sm100/): 4 stages of 48 KB; CUTLASS's builder gives 196,992 B, i.e. 193 KB.
Ours1     == [cg |-> 1, cols |-> 512, smem |-> 193, n |-> 2]   \* cta_group::1 (v0)
Ours2Half == [cg |-> 2, cols |-> 256, smem |-> 209, n |-> 2]   \* single-buffered accumulator
\* Foreign tcgen05 kernels (e.g. a library GEMM on another stream): shared memory decides co-residency.
PairSmall == [cg |-> 2, cols |-> 512, smem |-> 16,  n |-> 1]
PairBig   == [cg |-> 2, cols |-> 512, smem |-> 100, n |-> 1]
PairHalf  == [cg |-> 2, cols |-> 256, smem |-> 16,  n |-> 1]
OneSmall  == [cg |-> 1, cols |-> 512, smem |-> 16,  n |-> 2]
\* Clusters of two cta_group::1 CTAs that wait on each other after allocating (TMA multicast of B).
Ours1C    == [cg |-> 2, ag |-> 1, cols |-> 512, smem |-> 193, n |-> 2]
\* Foreign pairs at the shared-memory threshold beside a 193 KB CTA: 193 + 1 + s + 1 <= 228 iff s <= 33.
Pair33    == [cg |-> 2, cols |-> 512, smem |-> 33,  n |-> 1]
Pair34    == [cg |-> 2, cols |-> 512, smem |-> 34,  n |-> 1]
C1Small   == [cg |-> 2, ag |-> 1, cols |-> 512, smem |-> 16,  n |-> 1]

K_ours2_alone       == << Ours2 >>
K_ours2_one_small   == << Ours2, OneSmall >>
K_ours2_pair_big    == << Ours2, PairBig >>
K_ours2_pair_small  == << Ours2, PairSmall >>
K_ours1_pair_small  == << Ours1, PairSmall >>
K_half_pair_half    == << Ours2Half, PairHalf >>
K_two_pair_small    == << PairSmall, PairSmall >>
K_ours1c_alone      == << Ours1C >>
K_ours1c_pair_small == << Ours1C, PairSmall >>
K_ours1c_c1small    == << Ours1C, C1Small >>
K_ours1c_one_small  == << Ours1C, OneSmall >>
K_ours1_c1small     == << Ours1, C1Small >>
K_ours1c_pair33     == << Ours1C, Pair33 >>
K_ours1c_pair34     == << Ours1C, Pair34 >>
=============================================================================
