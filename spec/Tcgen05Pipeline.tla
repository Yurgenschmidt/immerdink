---------------------------- MODULE Tcgen05Pipeline ----------------------------
(***************************************************************************)
(* The load / MMA / epilogue hand-off of a B200 (sm_100a) K4 (issue 109,   *)
(* docs/NOTES-B200.md).  Companion of WgmmaPipeline.tla (the Hopper K4).   *)
(*                                                                         *)
(* What is new on sm_100a: the INT8 MMA (tcgen05.mma ... kind::i8) is      *)
(* issued by ONE thread and is asynchronous; its accumulator lives in      *)
(* Tensor Memory (TMEM), not in registers; the epilogue warps read it back *)
(* with tcgen05.ld.  So there are two hand-offs instead of one:            *)
(*                                                                         *)
(*   smem stages   producer (TMA) --FULL--> MMA thread --EMPTY--> producer *)
(*   accumulators  MMA thread --ACC_FULL--> epilogue --ACC_EMPTY--> MMA    *)
(*                                                                         *)
(* NB accumulator buffers (NB = 2: the epilogue of tile t overlaps the     *)
(* mainloop of tile t+1).  Cl = 2 models cta_group::2: a pair of CTAs, the *)
(* leader's MMA thread reads both CTAs' shared memory and writes both      *)
(* CTAs' TMEM; each CTA's epilogue reads its own TMEM.                     *)
(*                                                                         *)
(* Semantics encoded, from the PTX ISA 9.5 (sections quoted in             *)
(* docs/NOTES-B200.md):                                                    *)
(*  - 9.7.18.6.2: asynchronous tcgen05 operations "may execute and         *)
(*    complete in a different order than they were issued", except         *)
(*    pipelined pairs; mma D writes -> mma D writes to the same            *)
(*    accumulator are such a pair.  So MMAs into one buffer complete in    *)
(*    order, MMAs into different buffers in any order.                     *)
(*  - 9.7.18.12.1: tcgen05.commit makes an mbarrier "track the completion  *)
(*    of all the prior asynchronous tcgen05 operations ... initiated by    *)
(*    the executing thread"; .multicast::cluster signals the mbarriers of  *)
(*    the CTAs in ctaMask.  Shared-memory reads of an MMA are released     *)
(*    only through such a commit (9.7.18.6.5: they are not pipelined).     *)
(*  - 9.7.18.8.5: tcgen05.wait::ld blocks until prior tcgen05.ld complete. *)
(*  - 9.7.18.6.4.4: the hand-off patterns ld; wait::ld;                    *)
(*    fence::before_thread_sync; arrive  and  wait; fence::after_thread_   *)
(*    sync; mma.  Memory here is sequentially consistent, so a missing     *)
(*    fence is modelled by its worst case: the tcgen05 operation is not   *)
(*    ordered by the barrier, as if the barrier step were skipped.        *)
(*  - 9.7.18.7.1: TMEM is allocated and freed explicitly; everything       *)
(*    allocated must be freed before exit; alloc after                     *)
(*    relinquish_alloc_permit is illegal; cta_group::2 dealloc is          *)
(*    collective with the peer.  (Blocking allocation and co-resident      *)
(*    kernels are in TmemAlloc.tla; here allocation always succeeds.)      *)
(* The kernel structure follows CUTLASS 4.8's                              *)
(* sm100_gemm_tma_warpspecialized.hpp: allocation then a barrier before    *)
(* the first MMA, relinquish after the mainloop, the producer's tail wait  *)
(* (load_tail: "helps avoid early exit of ctas in Cluster"), collective    *)
(* free after every epilogue read.                                         *)
(* It does NOT follow CUTLASS on the two thread-sync fences: CUTLASS 4.8   *)
(* emits neither tcgen05.fence::after_thread_sync nor ::before_thread_     *)
(* sync (a grep of its include tree finds only wait::ld / wait::st), on    *)
(* the MMA side or in its epilogues.  The model's fences are the PTX      *)
(* text's; our epilogue (src/k4/sm100/k4_tc05_epilogue.cuh) emits both,   *)
(* and for the MMA side we rely on CUTLASS's production use (inferred,    *)
(* not checked).                                                           *)
(*                                                                         *)
(* Checked: SmemSafe (a copy never lands in a stage an MMA still reads),   *)
(* ReadsCorrect (an MMA reads exactly its iteration's data in every CTA),  *)
(* AccSafe (an MMA never writes a buffer an epilogue is reading),         *)
(* AccExact (every tcgen05.ld sees k = 0..KT-1 of its tile, in order),    *)
(* TmemLive (no TMEM access outside the allocation), AllocRules (no alloc  *)
(* after relinquish, no exit with TMEM held, no mbarrier signal to an     *)
(* exited CTA), and no deadlock before every CTA exits.                    *)
(***************************************************************************)
EXTENDS Integers, FiniteSets, Sequences

CONSTANTS S,      \* shared-memory stages
          KT,     \* k-steps per tile
          T,      \* tiles in the work list
          Cl,     \* CTAs per MMA (1: cta_group::1, 2: cta_group::2)
          NB,     \* accumulator buffers in TMEM (1 or 2)
          Mut     \* "none" or the name of a mutant

ASSUME S \in 1..6 /\ KT \in 1..4 /\ T \in 1..4 /\ Cl \in 1..2 /\ NB \in 1..2

CTAs   == 1..Cl
Lead   == 1
Stages == 0..(S - 1)
Bufs   == 0..(NB - 1)
Tiles  == 0..(T - 1)
N      == T * KT

TileOf(i)  == i \div KT
KOf(i)     == i % KT
StageOf(i) == i % S
RoundOf(i) == i \div S
BufOf(t)   == t % NB
UseOf(t)   == t \div NB

\* producer-side waits pass at once on the first round (the barrier's phase bit starts at 0);
\* consumer-side waits pass when the phase bit has flipped for their round
ProdOK(ph, round) == ph # ((round + 1) % 2)
ConsOK(ph, round) == ph # (round % 2)

AllK == [j \in 1..KT |-> j - 1]

VARIABLES
  smem,      \* [CTAs \X Stages -> Int]    iteration whose data the stage holds (-1: none)
  full,      \* [Stages -> [ph, arr, it]]  FULL barriers (in the leader CTA)
  empty,     \* [CTAs \X Stages -> 0..1]   EMPTY barriers (one arrival: a commit)
  pp,        \* [CTAs -> Nat]  next iteration the producer acquires (N .. N+S-1: its tail)
  tma,       \* set of copies in flight [c, st, it]
  mi,        \* next iteration the MMA thread issues
  q,         \* the MMA thread's asynchronous operations not yet complete (in issue order)
  rd,        \* [CTAs \X Stages -> SUBSET Nat]  issued MMAs that still read the stage
  acc,       \* [CTAs \X Bufs -> [tile, ks]]   what each TMEM accumulator holds
  accfull,   \* [CTAs \X Bufs -> 0..1]  ACC_FULL barriers (one arrival: a commit)
  accempty,  \* [Bufs -> [ph, cnt]]      ACC_EMPTY barriers (in the leader; Cl arrivals)
  ep,        \* [CTAs -> [t, s]]  epilogue: tile t, s = "wait" | "hold" (owns the buffer)
  pend,      \* [CTAs -> Int]     tile of an outstanding tcgen05.ld, -1: none
  tm,        \* [CTAs -> {"none", "live", "freed"}]  the CTA's TMEM allocation
  rel,       \* [CTAs -> BOOLEAN] relinquish_alloc_permit executed
  ex,        \* [CTAs -> BOOLEAN] exited
  bad        \* set of violation names

vars == <<smem, full, empty, pp, tma, mi, q, rd, acc, accfull, accempty, ep, pend, tm, rel, ex, bad>>

Idx  == CTAs \X Stages
AIdx == CTAs \X Bufs

Init ==
  /\ smem = [x \in Idx |-> -1]
  /\ full = [st \in Stages |-> [ph |-> 0, arr |-> FALSE, it |-> -1]]
  /\ empty = [x \in Idx |-> 0]
  /\ pp = [c \in CTAs |-> 0]
  /\ tma = {}
  /\ mi = 0
  /\ q = << >>
  /\ rd = [x \in Idx |-> {}]
  /\ acc = [x \in AIdx |-> [tile |-> -1, ks |-> << >>]]
  /\ accfull = [x \in AIdx |-> 0]
  /\ accempty = [b \in Bufs |-> [ph |-> 0, cnt |-> 0]]
  /\ ep = [c \in CTAs |-> [t |-> 0, s |-> "wait"]]
  /\ pend = [c \in CTAs |-> -1]
  /\ tm = [c \in CTAs |-> "none"]
  /\ rel = [c \in CTAs |-> FALSE]
  /\ ex = [c \in CTAs |-> FALSE]
  /\ bad = {}

\* ------------------------------------------------------- allocation (warp) --
Alloc(c) ==
  /\ tm[c] = "none"
  /\ tm' = [tm EXCEPT ![c] = "live"]
  /\ bad' = IF rel[c] THEN bad \cup {"alloc_after_relinquish"} ELSE bad
  /\ UNCHANGED <<smem, full, empty, pp, tma, mi, q, rd, acc, accfull, accempty, ep, pend, rel, ex>>

\* CUTLASS relinquishes after the mainloop; the rule only needs "after the allocation"
Relinquish(c) ==
  /\ ~rel[c]
  /\ tm[c] # "none" \/ Mut = "relinquish_first"
  /\ rel' = [rel EXCEPT ![c] = TRUE]
  /\ UNCHANGED <<smem, full, empty, pp, tma, mi, q, rd, acc, accfull, accempty, ep, pend, tm, ex, bad>>

\* ----------------------------------------------------------------- producer --
\* iterations 0..N-1 load; N..N+S-1 are the tail: wait until every stage was released
Produce(c) ==
  LET i == pp[c]
      st == StageOf(i)
  IN
  /\ i < N + S
  /\ ProdOK(empty[<<c, st>>], RoundOf(i))
  /\ IF i < N
     THEN /\ full' = IF c = Lead THEN [full EXCEPT ![st] = [ph |-> @.ph, arr |-> TRUE, it |-> i]]
                     ELSE full
          /\ tma' = tma \cup {[c |-> c, st |-> st, it |-> i]}
     ELSE UNCHANGED <<full, tma>>
  /\ pp' = [pp EXCEPT ![c] = IF Mut = "no_producer_tail" /\ i + 1 = N THEN N + S ELSE i + 1]
  /\ UNCHANGED <<smem, empty, mi, q, rd, acc, accfull, accempty, ep, pend, tm, rel, ex, bad>>

Land(x) ==
  /\ x \in tma
  /\ smem' = [smem EXCEPT ![<<x.c, x.st>>] = x.it]
  /\ bad' = IF rd[<<x.c, x.st>>] # {} THEN bad \cup {"smem_overwrite"} ELSE bad
  /\ tma' = tma \ {x}
  /\ UNCHANGED <<full, empty, pp, mi, q, rd, acc, accfull, accempty, ep, pend, tm, rel, ex>>

\* FULL completes when the leader armed it and every CTA's half of the iteration landed
FullDone(st) ==
  /\ full[st].arr
  /\ \A c \in CTAs : smem[<<c, st>>] = full[st].it
  /\ full' = [full EXCEPT ![st] = [ph |-> 1 - @.ph, arr |-> FALSE, it |-> @.it]]
  /\ UNCHANGED <<smem, empty, pp, tma, mi, q, rd, acc, accfull, accempty, ep, pend, tm, rel, ex, bad>>

\* ------------------------------------------------------- MMA thread (leader) --
MmaIssue ==
  LET i == mi
      t == TileOf(i)
      k == KOf(i)
      b == BufOf(t)
      st == StageOf(i)
      allocd == IF Mut = "no_alloc_sync" THEN tm[Lead] = "live" ELSE \A c \in CTAs : tm[c] = "live"
      accok == \/ k # 0
               \/ Mut \in {"no_accempty_wait", "no_fence_after_mma"}
               \/ ProdOK(accempty[b].ph, UseOf(t))
      mma == [op |-> "mma", it |-> i, b |-> b]
      ecom == IF Mut = "release_at_issue" THEN << >>
              ELSE << [op |-> "commit", bar |-> "empty", idx |-> st,
                       dst |-> IF Mut = "empty_commit_leader_only" THEN {Lead} ELSE CTAs] >>
      afull == [op |-> "commit", bar |-> "accfull", idx |-> b,
                dst |-> IF Mut = "accfull_leader_only" THEN {Lead} ELSE CTAs]
      ops == IF k # KT - 1 THEN << mma >> \o ecom
             ELSE IF Mut = "accfull_commit_early" THEN << afull, mma >> \o ecom
             ELSE << mma >> \o ecom \o << afull >>
  IN
  /\ i < N
  /\ allocd
  /\ accok
  /\ ConsOK(full[st].ph, RoundOf(i))
  /\ q' = q \o ops
  /\ rd' = [x \in Idx |-> IF x[2] = st THEN rd[x] \cup {i} ELSE rd[x]]
  /\ empty' = IF Mut = "release_at_issue"
              THEN [x \in Idx |-> IF x[2] = st THEN 1 - empty[x] ELSE empty[x]] ELSE empty
  /\ bad' = IF \A c \in CTAs : smem[<<c, st>>] = i THEN bad ELSE bad \cup {"data"}
  /\ mi' = i + 1
  /\ UNCHANGED <<smem, full, pp, tma, acc, accfull, accempty, ep, pend, tm, rel, ex>>

RemoveAt(s, j) == SubSeq(s, 1, j - 1) \o SubSeq(s, j + 1, Len(s))

\* the epilogue of CTA c owns buffer b: it passed ACC_FULL, or its tcgen05.ld of b is outstanding
Owns(c, b) == (ep[c].s = "hold" /\ BufOf(ep[c].t) = b) \/ (pend[c] >= 0 /\ BufOf(pend[c]) = b)

\* an MMA completes: no earlier MMA into the same buffer is still pending (pipelined D writes)
MmaDone(j) ==
  /\ j \in 1..Len(q)
  /\ q[j].op = "mma"
  /\ \A j2 \in 1..(j - 1) : ~(q[j2].op = "mma" /\ q[j2].b = q[j].b)
  /\ LET o == q[j]
         t == TileOf(o.it)
         k == KOf(o.it)
     IN
     /\ acc' = [x \in AIdx |-> IF x[2] # o.b THEN acc[x]
                               ELSE IF k = 0 THEN [tile |-> t, ks |-> << 0 >>]
                               ELSE [acc[x] EXCEPT !.ks = Append(@, k)]]
     /\ rd' = [x \in Idx |-> IF x[2] = StageOf(o.it) THEN rd[x] \ {o.it} ELSE rd[x]]
     /\ bad' = bad \cup (IF \E c \in CTAs : Owns(c, o.b) THEN {"acc_overwrite"} ELSE {})
                   \cup (IF \E c \in CTAs : tm[c] # "live" THEN {"tmem_dead"} ELSE {})
  /\ q' = RemoveAt(q, j)
  /\ UNCHANGED <<smem, full, empty, pp, tma, mi, accfull, accempty, ep, pend, tm, rel, ex>>

\* a commit fires when every MMA issued before it has completed
CommitFire(j) ==
  /\ j \in 1..Len(q)
  /\ q[j].op = "commit"
  /\ \A j2 \in 1..(j - 1) : q[j2].op # "mma"
  /\ LET o == q[j] IN
     /\ empty' = IF o.bar = "empty"
                 THEN [x \in Idx |-> IF x[1] \in o.dst /\ x[2] = o.idx THEN 1 - empty[x] ELSE empty[x]]
                 ELSE empty
     /\ accfull' = IF o.bar = "accfull"
                   THEN [x \in AIdx |-> IF x[1] \in o.dst /\ x[2] = o.idx THEN 1 - accfull[x] ELSE accfull[x]]
                   ELSE accfull
     /\ bad' = IF \E c \in o.dst : ex[c] THEN bad \cup {"signal_after_exit"} ELSE bad
  /\ q' = RemoveAt(q, j)
  /\ UNCHANGED <<smem, full, pp, tma, mi, rd, acc, accempty, ep, pend, tm, rel, ex>>

\* ------------------------------------------------------------------ epilogue --
ExpAE == IF Mut = "accempty_count_low" THEN Cl - 1 ELSE Cl

ArriveAE(e) == IF e.cnt + 1 >= ExpAE THEN [ph |-> 1 - e.ph, cnt |-> 0]
               ELSE [ph |-> e.ph, cnt |-> e.cnt + 1]

\* wait ACC_FULL; fence::after_thread_sync; tcgen05.ld (asynchronous)
EpWait(c) ==
  LET t == ep[c].t IN
  /\ ep[c].s = "wait"
  /\ t < T
  /\ pend[c] = -1
  /\ \/ Mut \in {"no_accfull_wait", "no_fence_after_ld"}
     \/ ConsOK(accfull[<<c, BufOf(t)>>], UseOf(t))
  /\ ep' = [ep EXCEPT ![c].s = "hold"]
  /\ pend' = [pend EXCEPT ![c] = t]
  /\ UNCHANGED <<smem, full, empty, pp, tma, mi, q, rd, acc, accfull, accempty, tm, rel, ex, bad>>

\* the tcgen05.ld reads TMEM
LdDone(c) ==
  LET t == pend[c] IN
  /\ t >= 0
  /\ bad' = bad \cup (IF acc[<<c, BufOf(t)>>] = [tile |-> t, ks |-> AllK] THEN {} ELSE {"acc"})
                \cup (IF tm[c] = "live" THEN {} ELSE {"tmem_dead"})
  /\ pend' = [pend EXCEPT ![c] = -1]
  /\ UNCHANGED <<smem, full, empty, pp, tma, mi, q, rd, acc, accfull, accempty, ep, tm, rel, ex>>

\* tcgen05.wait::ld; fence::before_thread_sync; arrive on the leader's ACC_EMPTY
EpArrive(c) ==
  LET t == ep[c].t IN
  /\ ep[c].s = "hold"
  /\ pend[c] = -1 \/ Mut \in {"no_wait_ld", "no_fence_before"}
  /\ accempty' = [accempty EXCEPT ![BufOf(t)] = ArriveAE(@)]
  /\ ep' = [ep EXCEPT ![c] = [t |-> t + 1, s |-> "wait"]]
  /\ bad' = IF ex[Lead] THEN bad \cup {"signal_after_exit"} ELSE bad
  /\ UNCHANGED <<smem, full, empty, pp, tma, mi, q, rd, acc, accfull, pend, tm, rel, ex>>

\* ------------------------------------------------------ free and exit --------
\* ready to free: every epilogue read of this CTA's TMEM is done
FreeReady(c) ==
  /\ tm[c] = "live"
  /\ IF Mut = "dealloc_after_issue" THEN mi = N
     ELSE IF Mut = "early_dealloc" THEN ep[c].t = T \/ (ep[c].t = T - 1 /\ ep[c].s = "hold")
     ELSE ep[c].t = T /\ pend[c] = -1

\* cta_group::2 frees collectively (both CTAs' warps take part)
Dealloc ==
  /\ \A c \in CTAs : FreeReady(c)
  /\ tm' = [c \in CTAs |-> "freed"]
  /\ UNCHANGED <<smem, full, empty, pp, tma, mi, q, rd, acc, accfull, accempty, ep, pend, rel, ex, bad>>

Exit(c) ==
  /\ ~ex[c]
  /\ pp[c] = N + S
  /\ ep[c].t = T /\ pend[c] = -1
  /\ c # Lead \/ mi = N
  /\ tm[c] = "freed" \/ (Mut = "no_dealloc" /\ tm[c] = "live")
  /\ ex' = [ex EXCEPT ![c] = TRUE]
  /\ bad' = IF tm[c] = "freed" THEN bad ELSE bad \cup {"leak"}
  /\ UNCHANGED <<smem, full, empty, pp, tma, mi, q, rd, acc, accfull, accempty, ep, pend, tm, rel>>

AllDone ==
  /\ \A c \in CTAs : ex[c]
  /\ tma = {}
  /\ q = << >>

Next ==
  \/ \E c \in CTAs : Alloc(c) \/ Relinquish(c) \/ Produce(c) \/ EpWait(c) \/ LdDone(c)
                     \/ EpArrive(c) \/ Exit(c)
  \/ \E x \in tma : Land(x)
  \/ \E st \in Stages : FullDone(st)
  \/ MmaIssue
  \/ \E j \in 1..Len(q) : MmaDone(j) \/ CommitFire(j)
  \/ Dealloc
  \/ AllDone /\ UNCHANGED vars

Spec == Init /\ [][Next]_vars

\* ---------------------------------------------------------------- properties --
TypeOK ==
  /\ mi \in 0..N
  /\ \A c \in CTAs : pp[c] \in 0..(N + S) /\ ep[c].t \in 0..T /\ tm[c] \in {"none", "live", "freed"}
  /\ \A b \in Bufs : accempty[b].cnt < Cl

SmemSafe     == "smem_overwrite" \notin bad
ReadsCorrect == "data" \notin bad
AccSafe      == "acc_overwrite" \notin bad
AccExact     == "acc" \notin bad
TmemLive     == "tmem_dead" \notin bad
AllocRules   == {"alloc_after_relinquish", "leak", "signal_after_exit"} \cap bad = {}

\* Witnesses (negative models): what the positive models must reach is reachable.
\* the double buffer overlaps: an MMA into one buffer is pending while an epilogue owns the other
NoOverlap == ~(\E j \in 1..Len(q), c \in CTAs :
                 q[j].op = "mma" /\ ep[c].s = "hold" /\ BufOf(ep[c].t) # q[j].b)
\* a commit that releases a stage is still pending when the MMA thread has issued everything
NoLateCommit == ~(mi = N /\ \E j \in 1..Len(q) : q[j].op = "commit" /\ q[j].bar = "empty")
=============================================================================
