---------------------------- MODULE TmemAlloc ----------------------------
(***************************************************************************)
(* Tensor Memory (TMEM) allocation across co-resident kernels on a B200    *)
(* (issue 109, docs/NOTES-B200.md).  Companion of Tcgen05Pipeline.tla,    *)
(* which models one kernel and lets allocation always succeed.            *)
(*                                                                         *)
(* Each SM has 512 TMEM columns.  PTX ISA 9.5 section 9.7.18.7.1:          *)
(* "tcgen05.alloc is a blocking instruction ... [it] blocks if the         *)
(* requested amount of Tensor Memory is not available and unblocks as     *)
(* soon as the requested amount of Tensor Memory becomes available"; with *)
(* .cta_group::2 "one warp from each of the peer CTAs must collectively   *)
(* perform the allocation and de-allocation".  The CTA scheduler places   *)
(* CTAs by shared memory (and registers, threads); whether it also looks  *)
(* at TMEM is not documented.  So a CTA can be placed on an SM whose      *)
(* columns another CTA holds, and then block in tcgen05.alloc.            *)
(*                                                                         *)
(* The hazard: a cta_group::2 pair holds columns on one SM while it waits *)
(* for its peer's columns on another SM.  Two such pairs placed crosswise *)
(* (A1 and B2 on SM 1, A2 and B1 on SM 2) can wait on each other forever.*)
(* A 1-SM CTA waits on nothing outside its SM once it holds its columns,  *)
(* so it always finishes and frees them.                                   *)
(*                                                                         *)
(* Three unknowns of the hardware are switches, so each answer is stated *)
(* under its assumption:                                                    *)
(*   PairAlloc = "atomic": a pair's collective allocation takes the       *)
(*       columns on both SMs at once or waits holding nothing;             *)
(*     = "split": each SM's half is taken when free, then the pair waits  *)
(*       for the other half (hold and wait).                               *)
(*   Gate = "none":   placement ignores TMEM;                              *)
(*        = "tmem":   placement reserves the CTA's columns (a CTA is      *)
(*          placed only where they are free, and they count as held    *)
(*          from then on).  Checking "free now" without reserving is   *)
(*          not enough: two clusters see the same free columns         *)
(*          (Gate = "check" is that variant; it deadlocks).            *)
(*        = "permit": a CTA is placed only on SMs whose resident CTAs have *)
(*          all relinquished their allocation permit (CUTLASS 4.8,         *)
(*          sm100_gemm_tma_warpspecialized.hpp: "Release the right to      *)
(*          allocate before deallocations so that the next CTA can         *)
(*          rasterize"; a hint, not documented semantics).                 *)
(*                                                                         *)
(* A kernel is [cg: CTAs per cluster (1 or 2), cols: columns per CTA,      *)
(* smem: shared memory per CTA in KB, n: clusters], with an optional ag:   *)
(* the allocation group (default cg).  ag = 1 with cg = 2 is a cluster of  *)
(* two cta_group::1 CTAs that allocate alone and then wait on each other   *)
(* (a TMA multicast cluster: each CTA must be ready before the other's     *)
(* loads land): the same hold-and-wait shape as a split pair allocation,  *)
(* whatever PairAlloc says, since no pair allocation is involved.  CTA lifecycle:        *)
(* placed -> holds (columns taken) -> run (the pair's cluster barrier      *)
(* after allocation passed) -> rel (relinquished, mainloop done) -> done   *)
(* (columns freed collectively, CTA exited).  Time is ignored.             *)
(*                                                                         *)
(* Checked: no deadlock (TLC's check; the finished state stutters),       *)
(* ColsOK (never more than 512 columns held per SM), SmemOK.              *)
(***************************************************************************)
EXTENDS Integers, FiniteSets, Sequences

CONSTANTS NSM,        \* SMs (one TPC = 2: a pair runs on the two SMs of a TPC)
          K,          \* sequence of kernels [cg, cols, smem, n]
          PairAlloc,  \* "atomic" | "split"
          Gate        \* "none" | "tmem" | "permit"

ASSUME PairAlloc \in {"atomic", "split"} /\ Gate \in {"none", "tmem", "check", "permit"}

ColCap  == 512
SmemCap == 228        \* KB per SM; each resident CTA also reserves 1 KB
SMs     == 1..NSM
Kern    == 1..Len(K)
CTAs    == UNION {{<<k, j, r>> : j \in 1..K[k].n, r \in 1..K[k].cg} : k \in Kern}

Peer(x) == <<x[1], x[2], 3 - x[3]>>
AG(k)   == IF "ag" \in DOMAIN K[k] THEN K[k].ag ELSE K[k].cg
Cl(x)   == {<<x[1], x[2], r>> : r \in 1..K[x[1]].cg}

VARIABLES
  sm,     \* [CTAs -> 0..NSM]  where the CTA is placed (0: not launched)
  st,     \* [CTAs -> {"off", "placed", "holds", "run", "rel", "done"}]
  nxt     \* [Kern -> Nat]     next cluster of each kernel to launch (clusters launch in order)

vars == <<sm, st, nxt>>

Resident(s) == {x \in CTAs : sm[x] = s /\ st[x] \notin {"off", "done"}}
Held(x)     == st[x] \in {"holds", "run", "rel"} \/ (Gate = "tmem" /\ st[x] = "placed")
ColsUsed(s) == LET H == {x \in Resident(s) : Held(x)} IN
               IF H = {} THEN 0 ELSE
               LET f[S \in SUBSET H] == IF S = {} THEN 0
                                        ELSE LET y == CHOOSE y \in S : TRUE IN K[y[1]].cols + f[S \ {y}]
               IN f[H]
SmemUsed(s) == LET R == Resident(s) IN
               IF R = {} THEN 0 ELSE
               LET f[S \in SUBSET R] == IF S = {} THEN 0
                                        ELSE LET y == CHOOSE y \in S : TRUE IN K[y[1]].smem + 1 + f[S \ {y}]
               IN f[R]
Free(s) == ColCap - ColsUsed(s)

Init ==
  /\ sm = [x \in CTAs |-> 0]
  /\ st = [x \in CTAs |-> "off"]
  /\ nxt = [k \in Kern |-> 1]

\* a cluster is placed whole (clusters are co-scheduled), rank r on SM p[r]
Launch(k, p) ==
  LET j == nxt[k]
      kk == K[k]
  IN
  /\ j <= kk.n
  /\ \A r \in 1..kk.cg : SmemUsed(p[r]) + kk.smem + 1 <= SmemCap
  /\ Gate \in {"tmem", "check"} => \A r \in 1..kk.cg : Free(p[r]) >= kk.cols
  /\ Gate = "permit" => \A r \in 1..kk.cg : \A y \in Resident(p[r]) : st[y] = "rel"
  /\ sm' = [x \in CTAs |-> IF x[1] = k /\ x[2] = j THEN p[x[3]] ELSE sm[x]]
  /\ st' = [x \in CTAs |-> IF x[1] = k /\ x[2] = j THEN "placed" ELSE st[x]]
  /\ nxt' = [nxt EXCEPT ![k] = j + 1]

Placements(k) ==
  IF K[k].cg = 1 THEN {<<s>> : s \in SMs}
  ELSE {<<a, b>> : <<a, b>> \in {pr \in SMs \X SMs : pr[1] # pr[2]}}

\* blocking allocation: enabled only when the columns are free
AllocOne(x) ==
  /\ st[x] = "placed"
  /\ AG(x[1]) = 1 \/ PairAlloc = "split"
  /\ Gate = "tmem" \/ Free(sm[x]) >= K[x[1]].cols
  /\ st' = [st EXCEPT ![x] = "holds"]
  /\ UNCHANGED <<sm, nxt>>

AllocPair(x) ==
  /\ AG(x[1]) = 2 /\ PairAlloc = "atomic" /\ x[3] = 1
  /\ st[x] = "placed" /\ st[Peer(x)] = "placed"
  /\ Gate = "tmem" \/ (Free(sm[x]) >= K[x[1]].cols /\ Free(sm[Peer(x)]) >= K[x[1]].cols)
  /\ st' = [st EXCEPT ![x] = "holds", ![Peer(x)] = "holds"]
  /\ UNCHANGED <<sm, nxt>>

\* the cluster barrier after allocation: every CTA of the cluster holds its columns
Sync(x) ==
  /\ st[x] = "holds"
  /\ \A y \in Cl(x) : st[y] \in {"holds", "run", "rel"}
  /\ st' = [st EXCEPT ![x] = "run"]
  /\ UNCHANGED <<sm, nxt>>

Relinquish(x) ==
  /\ st[x] = "run"
  /\ st' = [st EXCEPT ![x] = "rel"]
  /\ UNCHANGED <<sm, nxt>>

\* free and exit, collectively for a pair
Finish(x) ==
  /\ x[3] = 1
  /\ \A y \in Cl(x) : st[y] = "rel"
  /\ st' = [y \in CTAs |-> IF y \in Cl(x) THEN "done" ELSE st[y]]
  /\ UNCHANGED <<sm, nxt>>

AllDone == \A x \in CTAs : st[x] = "done"

Next ==
  \/ \E k \in Kern : \E p \in Placements(k) : Launch(k, p)
  \/ \E x \in CTAs : AllocOne(x) \/ AllocPair(x) \/ Sync(x) \/ Relinquish(x) \/ Finish(x)
  \/ AllDone /\ UNCHANGED vars

Spec == Init /\ [][Next]_vars

ColsOK == \A s \in SMs : ColsUsed(s) <= ColCap
SmemOK == \A s \in SMs : SmemUsed(s) <= SmemCap
=============================================================================
