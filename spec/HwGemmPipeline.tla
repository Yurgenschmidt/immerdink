---------------------------- MODULE HwGemmPipeline ----------------------------
(***************************************************************************)
(* The launch sequence of one IMD_HWGEMM imd_contract call (issue #75,     *)
(* docs/NOTES-HWGEMM.md §4.2) and its workspace layout.                    *)
(*                                                                         *)
(* An HWGEMM call computes C <- alpha * A B + beta * C with the hardware's *)
(* GEMMs. Each operand X in {A, B} is either read IN PLACE (it is affine)  *)
(* or PACKED: a gather kernel copies it, K-contiguous, into a workspace    *)
(* buffer first. With k-slabs the contracted index K = 0..K-1 is cut into  *)
(* slabs of L positions (the last one may be shorter); per slab s, in this *)
(* order on one stream:                                                    *)
(*     PACK_A(s)  (if A is packed)   positions of slab s -> bufA[0..L-1]   *)
(*     PACK_B(s)  (if B is packed)   positions of slab s -> bufB[0..L-1]   *)
(*     GEMM(s)    reads the slab's positions (buffer or in place), then    *)
(*                its epilogue writes C:                                   *)
(*                  slab 0:  beta = the caller's beta  (beta = 0: C is NOT *)
(*                           read: "zero" mode)                            *)
(*                  slab >0: beta = 1 (C read, the earlier slabs kept)     *)
(*                  alpha is applied to the slab's own sum, every slab.    *)
(* K0 (the scatter-vector kernel) runs first iff some kernel needs the     *)
(* vectors (a packed operand's gather, a scattered C store, or the GEMM's  *)
(* per-lambda base offsets of a multi-mode batch) and they are not         *)
(* plan-resident (IMD_VEC_RESIDENT).                                       *)
(*                                                                         *)
(* K tail (stage 2, DESIGN §6i.4): when BOTH operands are packed, each     *)
(* slab's packs also write the pad cells of their buffer (A: -0, B: +0;    *)
(* positions len..RoundQ(len)-1 of the slab) and the GEMM runs on the      *)
(* padded length, reading the pads too (exact: x + (-0) = x). Otherwise    *)
(* the GEMM runs on the slab's true length and reads no pad. Pads are      *)
(* tagged <<s, Pad>>: written by slab s's own pack (the buffer is reused,  *)
(* so a stale pad of an earlier slab is real data of that slab).           *)
(*                                                                         *)
(* Rows and columns are independent, so ONE row of A, ONE column of B and  *)
(* ONE output element stand for all (as in Pipeline's tags). Values are    *)
(* ghost tags:                                                             *)
(*   bufX[q]   <<s, h>>: position h of slab s; Junk: not written this call *)
(*   c[t]      for each term t of the output (the caller's C0 and every K  *)
(*             position h): n = how many times it is in C, a = how many    *)
(*             times alpha multiplied it, b = how many times beta did.     *)
(*             Correct end state: C0 once with one beta and no alpha (or   *)
(*             absent when beta = 0), every h exactly once with one alpha  *)
(*             and no beta.                                                *)
(* Kernels are launches on streams; a launch may start once every earlier  *)
(* launch of its stream has finished (stream order; no events modelled).   *)
(* Inside a launch, the steps (one per pack cell; one per GEMM read, then   *)
(* the epilogue after all of its reads) interleave freely.                 *)
(*                                                                         *)
(* Workspace (§4a style): regions vec, PA, PB at AlignWS-aligned offsets;  *)
(* a packed operand's region holds b * rows * Lhat FP64 values, Lhat = L   *)
(* rounded up to the GEMM K tile Q (one row here: Lhat cells), reused by   *)
(* every slab. Checked: offsets aligned, regions disjoint, every pack      *)
(* write inside its own region.                                            *)
(*                                                                         *)
(* Staged C (issue 75 step 3, DESIGN §6i.2): when C's fastest index is a *)
(* batch index (CStage; such a C is never affine, so CScatter), the GEMM  *)
(* writes alpha * its sum into workspace region PC instead, batch-slowest *)
(* and dense, and a COPY launch then stores PC into C through C's vectors *)
(* with the slab's beta mode (the same two operations as the direct       *)
(* store, so the same bits). PC holds GS batches; the batches run in      *)
(* NG = ceil(NE / GS) groups, per slab in this order on the one stream:   *)
(*     packs(s), then per group g: GEMM(s, g) -> PC, COPY(s, g) PC -> C.  *)
(* NE output elements (one per batch) stand for the batches; element e is *)
(* in group e div GS and in PC cell e mod GS. Unstaged: one group (the    *)
(* GEMM over every batch writes C itself), PC absent.                     *)
(*                                                                         *)
(* Out of scope here: alpha = 0 / k = 0 (beta-only kernel, no slabs) and   *)
(* K-empty (DIRECT) dispatch, which are IndexMap's; numerical error, which *)
(* is PROOFS L7's (the slab composition is DESIGN §3.8's K-segmentation).  *)
(* Mut names one realistic bug; every mutant has a model that fails.      *)
(***************************************************************************)
EXTENDS Integers, FiniteSets, Sequences

CONSTANTS K,        \* contracted length (positions 0..K-1)
          L,        \* slab length (k_slab; L >= K means one slab)
          Q,        \* GEMM K tile: the pack buffer width is L rounded up to Q
          PkA, PkB, \* operand packed (TRUE) or read in place (FALSE)
          CScatter, \* C stored through its scatter vectors (not affine)
          MultiBat, \* the batch has several modes: the GEMM reads per-lambda offsets from the vectors
          VecRes,   \* IMD_VEC_RESIDENT: the vectors are in plan memory, no K0
          Beta0,    \* the caller's beta is 0
          AlignWS,  \* workspace region alignment (bytes; real 256)
          VecBytes, \* bytes of the vec region (abstract)
          CStage,   \* C staged: GEMM -> PC, then COPY -> C (step 3)
          NE,       \* output elements = batches modelled
          GS,       \* batches per group (PC holds GS batches)
          Mut       \* "none" or the name of a mutant

ASSUME K \in 1..4 /\ L \in 1..4 /\ Q \in 1..4 /\ AlignWS \in 1..64 /\ VecBytes \in 1..64
ASSUME PkA \in BOOLEAN /\ PkB \in BOOLEAN /\ CScatter \in BOOLEAN /\ MultiBat \in BOOLEAN
ASSUME VecRes \in BOOLEAN /\ Beta0 \in BOOLEAN
ASSUME CStage \in BOOLEAN /\ (CStage => CScatter) /\ NE \in 1..3 /\ GS \in 1..2

Ops   == {"A", "B"}
Pk(x) == IF x = "A" THEN PkA ELSE PkB
S     == (K + L - 1) \div L                       \* number of slabs
Slabs == 0..(S - 1)
Start(s) == s * L
\* end (exclusive) of slab s: the last slab is shorter
End(s)   == IF Mut = "slab_last_full" THEN Start(s) + L
            ELSE IF Start(s) + L < K THEN Start(s) + L ELSE K
SlabPos(s) == Start(s)..(End(s) - 1)
Lhat  == ((L + Q - 1) \div Q) * Q                 \* pack buffer cells per row
Junk  == <<-1, -1>>
Pad   == -2                                       \* second component of a pad tag <<s, Pad>>
RoundQ(x) == ((x + Q - 1) \div Q) * Q
SLen(s) == End(s) - Start(s)                     \* true length of slab s
\* the GEMM runs on the padded length (and so the packs write pads) iff both operands are packed
PadOn  == (PkA /\ PkB) \/ Mut = "khat_with_inplace"
PadCells(s) == IF PadOn THEN SLen(s)..(RoundQ(SLen(s)) - 1) ELSE {}
\* the cells a pack launch of slab s writes as pads
PackPads(s) == IF Mut = "pads_not_written" \/ (Mut = "pad_last_slab_stale" /\ s > 0) THEN {}
               ELSE IF PkA /\ PkB THEN PadCells(s) ELSE {}

Elems == 0..(NE - 1)
NG    == IF CStage THEN (NE + GS - 1) \div GS ELSE 1  \* groups of batches
Grps  == 0..(NG - 1)
Grp(e)  == IF CStage THEN e \div GS ELSE 0
GroupEls(g) == {e \in Elems : Grp(e) = g}
Cell(e) == IF Mut = "pc_cell_by_batch" THEN e ELSE e % GS  \* e's PC cell
Cells   == 0..(GS - 1)

NeedVec == (PkA \/ PkB \/ CScatter \/ (MultiBat /\ Mut # "needvec_no_multibat"))

\* ------------------------------------------------------------ launches --
\* A launch: [kind, slab, op, st (stream)]. The design: one stream.
PackStream == IF Mut = "two_streams" THEN 2 ELSE 1
PackL(s, x) == <<[kind |-> "pack", slab |-> s, op |-> x, grp |-> 0, st |-> PackStream]>>
GemmL(s, g) == <<[kind |-> "gemm", slab |-> s, op |-> "", grp |-> g, st |-> 1]>>
CopyStream  == IF Mut = "copy_two_streams" THEN 2 ELSE 1
CopyL(s, g) == IF CStage /\ (Mut # "copy_last_slab_only" \/ s = S - 1)
               THEN <<[kind |-> "copy", slab |-> s, op |-> "", grp |-> g, st |-> CopyStream]>>
               ELSE << >>
PacksOf(s)  == (IF PkA /\ (Mut # "pack_once" \/ s = 0) THEN PackL(s, "A") ELSE << >>)
               \o (IF PkB /\ (Mut # "pack_once" \/ s = 0) THEN PackL(s, "B") ELSE << >>)
\* per group: its GEMM, then (staged) its copy; mutant: every GEMM of the slab first
RECURSIVE GroupSeq(_, _), GemmsOf(_, _), CopiesOf(_, _)
GroupSeq(s, g) == IF g >= NG THEN << >> ELSE GemmL(s, g) \o CopyL(s, g) \o GroupSeq(s, g + 1)
GemmsOf(s, g)  == IF g >= NG THEN << >> ELSE GemmL(s, g) \o GemmsOf(s, g + 1)
CopiesOf(s, g) == IF g >= NG THEN << >> ELSE CopyL(s, g) \o CopiesOf(s, g + 1)
WorkOf(s) == IF Mut = "gemms_then_copies" THEN GemmsOf(s, 0) \o CopiesOf(s, 0) ELSE GroupSeq(s, 0)
RECURSIVE SlabSeq(_)
SlabSeq(s) == IF s >= S THEN << >>
              ELSE PacksOf(s) \o WorkOf(s) \o SlabSeq(s + 1)
RECURSIVE PackSeq(_)
PackSeq(s) == IF s >= S THEN << >> ELSE PacksOf(s) \o PackSeq(s + 1)
RECURSIVE GemmSeq(_)
GemmSeq(s) == IF s >= S THEN << >> ELSE WorkOf(s) \o GemmSeq(s + 1)
K0L == IF NeedVec /\ ~VecRes /\ Mut # "no_k0"
       THEN <<[kind |-> "k0", slab |-> 0, op |-> "", grp |-> 0, st |-> 1]>> ELSE << >>
Launches == K0L \o (IF Mut = "pack_all_first" THEN PackSeq(0) \o GemmSeq(0) ELSE SlabSeq(0))
NL == Len(Launches)
LIdx == 1..NL

\* the epilogue's beta mode for slab s
BetaMode(s) ==
    IF s = 0
    THEN (IF Beta0 /\ Mut # "read_c_beta0" THEN "zero" ELSE "caller")
    ELSE (IF Mut = "beta_every_slab" THEN "caller"
          ELSE IF Mut = "later_beta_zero" THEN "zero" ELSE "one")
AlphaHere(s) == Mut # "alpha_last_only" \/ s = S - 1

\* ------------------------------------------------------------ workspace --
AlignUp(x) == ((x + AlignWS - 1) \div AlignWS) * AlignWS
VecSz == IF NeedVec /\ ~VecRes THEN VecBytes ELSE 0
LastLen == K - (S - 1) * L
PkSz(x) == IF ~Pk(x) THEN 0
           ELSE IF Mut = "ws_last_slab" THEN 8 * LastLen ELSE 8 * Lhat
OffVec == 0
OffA   == OffVec + AlignUp(VecSz)
OffB   == OffA + AlignUp(PkSz("A"))
\* PC: GS batches of C, after PB
PcSz   == IF ~CStage THEN 0 ELSE 8 * (IF Mut = "pc_short" THEN GS - 1 ELSE GS)
OffPC  == OffB + AlignUp(PkSz("B"))
WsBytes == OffPC + AlignUp(PcSz)
Off(x) == IF x = "A" THEN OffA ELSE OffB

RegionsOK ==
    /\ \A o \in {OffVec, OffA, OffB, OffPC} : o % AlignWS = 0
    /\ OffVec + VecSz <= OffA /\ OffA + PkSz("A") <= OffB /\ OffB + PkSz("B") <= OffPC
    /\ OffPC + PcSz <= WsBytes

\* -------------------------------------------------------------- state --
C0 == -1                                          \* the caller's original C term
Terms == {C0} \cup (0..(K - 1))
Lim == 3                                          \* counts saturate (keeps the state finite)
Sat(v) == IF v >= Lim THEN Lim ELSE v

VARIABLES
  vec,     \* the scatter vectors are valid
  buf,     \* [Ops -> [0..Lhat-1 -> tag]]
  todo,    \* [LIdx -> set of pending steps]
  rd,      \* [LIdx -> set of positions a GEMM launch has read]
  c,       \* [Elems -> [Terms -> [n, a, b]]]
  cInit,   \* [Elems -> C's element still holds the caller's original value]
  pc,      \* [Cells -> [slab, el, rd, al]]: what a GEMM epilogue left in PC
  bad      \* set of violation names

vars == <<vec, buf, todo, rd, c, cInit, pc, bad>>
PcJunk == [slab |-> -1, el |-> -1, rd |-> {}, al |-> FALSE]

\* the steps of launch i
StepsOf(i) ==
    LET l == Launches[i] IN
    CASE l.kind = "k0"   -> {<<"v", 0>>}
      [] l.kind = "pack" -> {<<"w", h>> : h \in SlabPos(l.slab)} \cup {<<"p", q>> : q \in PackPads(l.slab)}
      [] l.kind = "gemm" -> {<<"r", h>> : h \in SlabPos(l.slab)} \cup {<<"z", q>> : q \in PadCells(l.slab)}
                            \cup {<<"e", 0>>}
      [] l.kind = "copy" -> {<<"c", e>> : e \in GroupEls(l.grp)}

Init ==
  /\ vec = VecRes
  /\ buf = [x \in Ops |-> [q \in 0..(Lhat - 1) |-> Junk]]
  /\ todo = [i \in LIdx |-> StepsOf(i)]
  /\ rd = [i \in LIdx |-> {}]
  /\ c = [e \in Elems |-> [t \in Terms |-> IF t = C0 THEN [n |-> 1, a |-> 0, b |-> 0]
                                            ELSE [n |-> 0, a |-> 0, b |-> 0]]]
  /\ cInit = [e \in Elems |-> TRUE]
  /\ pc = [q \in Cells |-> PcJunk]
  /\ bad = {}

Finished(i) == todo[i] = {}
\* stream order: every earlier launch of the same stream has finished
MayRun(i) == \A j \in 1..(i - 1) : Launches[j].st = Launches[i].st => Finished(j)

K0Step(i) ==
  /\ Launches[i].kind = "k0" /\ <<"v", 0>> \in todo[i]
  /\ vec' = TRUE
  /\ todo' = [todo EXCEPT ![i] = @ \ {<<"v", 0>>}]
  /\ UNCHANGED <<buf, rd, c, cInit, pc, bad>>

\* a pack writes cell q = h - Start(s) of its operand's buffer, gathering through the vectors
PackStep(i, h) ==
  LET l == Launches[i]  q == h - Start(l.slab)  addr == Off(l.op) + 8 * q IN
  /\ l.kind = "pack" /\ <<"w", h>> \in todo[i]
  /\ buf' = [buf EXCEPT ![l.op] = IF q \in DOMAIN @ THEN [@ EXCEPT ![q] = <<l.slab, h>>] ELSE @]
  /\ bad' = bad \cup (IF ~vec THEN {"pack_reads_junk_vec"} ELSE {})
                \cup (IF addr < Off(l.op) \/ addr + 8 > Off(l.op) + PkSz(l.op) \/ q \notin DOMAIN buf[l.op]
                      THEN {"pack_outside_region"} ELSE {})
                \cup (IF h >= K THEN {"read_past_k"} ELSE {})
  /\ todo' = [todo EXCEPT ![i] = @ \ {<<"w", h>>}]
  /\ UNCHANGED <<vec, rd, c, cInit, pc>>

\* a pack writes pad cell q of its buffer (tag <<slab, Pad>>)
PadStep(i, q) ==
  LET l == Launches[i]  addr == Off(l.op) + 8 * q IN
  /\ l.kind = "pack" /\ <<"p", q>> \in todo[i]
  /\ buf' = [buf EXCEPT ![l.op] = IF q \in DOMAIN @ THEN [@ EXCEPT ![q] = <<l.slab, Pad>>] ELSE @]
  /\ bad' = bad \cup (IF addr < Off(l.op) \/ addr + 8 > Off(l.op) + PkSz(l.op) \/ q \notin DOMAIN buf[l.op]
                      THEN {"pack_outside_region"} ELSE {})
  /\ todo' = [todo EXCEPT ![i] = @ \ {<<"p", q>>}]
  /\ UNCHANGED <<vec, rd, c, cInit, pc>>

\* a GEMM on the padded length reads pad cell q of both operands: each must be a packed
\* buffer holding this slab's pad (an in-place operand has no cell there: it would read past k)
PadRead(i, q) ==
  LET l == Launches[i] IN
  /\ l.kind = "gemm" /\ <<"z", q>> \in todo[i]
  /\ bad' = bad \cup (IF \E x \in Ops : ~Pk(x) THEN {"inplace_read_past_k"} ELSE {})
                \cup (IF \E x \in Ops : Pk(x) /\ (q \notin DOMAIN buf[x] \/ buf[x][q] # <<l.slab, Pad>>)
                      THEN {"stale_pad"} ELSE {})
                \cup (IF MultiBat /\ ~vec THEN {"gemm_reads_junk_vec"} ELSE {})
  /\ todo' = [todo EXCEPT ![i] = @ \ {<<"z", q>>}]
  /\ UNCHANGED <<vec, buf, rd, c, cInit, pc>>

\* a GEMM reads position h of both operands: from the buffer (must hold <<s, h>>) or in place
OkRead(x, s, h) == ~Pk(x) \/ (h - Start(s) \in DOMAIN buf[x] /\ buf[x][h - Start(s)] = <<s, h>>)
ReadStep(i, h) ==
  LET l == Launches[i] IN
  /\ l.kind = "gemm" /\ <<"r", h>> \in todo[i]
  /\ rd' = [rd EXCEPT ![i] = @ \cup {h}]
  /\ bad' = bad \cup (IF \A x \in Ops : OkRead(x, l.slab, h) THEN {} ELSE {"stale_read"})
                \cup (IF h >= K THEN {"read_past_k"} ELSE {})
                \cup (IF MultiBat /\ ~vec THEN {"gemm_reads_junk_vec"} ELSE {})
  /\ todo' = [todo EXCEPT ![i] = @ \ {<<"r", h>>}]
  /\ UNCHANGED <<vec, buf, c, cInit, pc>>

\* C's element e <- RN(alpha * sum) + beta_mode * C, sum = the positions in `pos`
Store(ce, s, pos, al) ==
  LET bm == BetaMode(s)
      old(t) == IF bm = "zero" THEN [n |-> 0, a |-> 0, b |-> 0]
                ELSE IF bm = "caller" /\ ce[t].n > 0 THEN [ce[t] EXCEPT !.b = Sat(@ + 1)]
                ELSE ce[t]
      new(t) == IF t # C0 /\ t \in pos
                THEN [old(t) EXCEPT !.n = Sat(@ + 1), !.a = IF al THEN Sat(@ + 1) ELSE @]
                ELSE old(t)
  IN [t \in Terms |-> new(t)]

\* the epilogue, after every read of the launch, for each element of its group: unstaged, the
\* store into C; staged, RN(alpha * sum) into the element's PC cell (C not read, no vectors)
Epi(i) ==
  LET l == Launches[i]  s == l.slab  G == GroupEls(l.grp) IN
  /\ l.kind = "gemm" /\ todo[i] = {<<"e", 0>>}
  /\ IF CStage
     THEN /\ pc' = [q \in Cells |-> IF \E e \in G : Cell(e) = q
                                    THEN [slab |-> s, el |-> CHOOSE e \in G : Cell(e) = q,
                                          rd |-> rd[i], al |-> AlphaHere(s)]
                                    ELSE pc[q]]
          /\ bad' = bad \cup (IF \E e \in G : Cell(e) \notin Cells \/ OffPC + 8 * Cell(e) + 8 > OffPC + PcSz
                              THEN {"pc_outside_region"} ELSE {})
                        \cup (IF \E e1, e2 \in G : e1 # e2 /\ Cell(e1) = Cell(e2) THEN {"pc_cell_shared"} ELSE {})
          /\ UNCHANGED <<c, cInit>>
     ELSE /\ c' = [e \in Elems |-> IF e \in G THEN Store(c[e], s, rd[i], AlphaHere(s)) ELSE c[e]]
          /\ cInit' = [e \in Elems |-> IF e \in G THEN FALSE ELSE cInit[e]]
          /\ bad' = bad \cup (IF \E e \in G : Beta0 /\ BetaMode(s) # "zero" /\ cInit[e]
                              THEN {"read_c_when_beta0"} ELSE {})
                        \cup (IF CScatter /\ ~vec THEN {"store_reads_junk_vec"} ELSE {})
          /\ UNCHANGED pc
  /\ todo' = [todo EXCEPT ![i] = {}]
  /\ UNCHANGED <<vec, buf, rd>>

\* the copy of element e: PC cell -> C through C's vectors, with the slab's beta mode; the cell must
\* hold e's sum of this slab
CopyStep(i, e) ==
  LET l == Launches[i]  s == l.slab
      t == IF Cell(e) \in Cells THEN pc[Cell(e)] ELSE PcJunk IN
  /\ l.kind = "copy" /\ <<"c", e>> \in todo[i]
  /\ c' = [c EXCEPT ![e] = Store(@, s, t.rd, t.al)]
  /\ cInit' = [cInit EXCEPT ![e] = FALSE]
  /\ bad' = bad \cup (IF t.slab # s \/ t.el # e THEN {"stale_pc"} ELSE {})
                \cup (IF Beta0 /\ BetaMode(s) # "zero" /\ cInit[e] THEN {"read_c_when_beta0"} ELSE {})
                \cup (IF ~vec THEN {"store_reads_junk_vec"} ELSE {})
  /\ todo' = [todo EXCEPT ![i] = @ \ {<<"c", e>>}]
  /\ UNCHANGED <<vec, buf, rd, pc>>

Done == \A i \in LIdx : Finished(i)

Next ==
  \/ \E i \in LIdx : MayRun(i) /\
       \/ K0Step(i)
       \/ \E h \in 0..(K + L) : PackStep(i, h) \/ ReadStep(i, h)
       \/ \E q \in 0..(RoundQ(L) - 1) : PadStep(i, q) \/ PadRead(i, q)
       \/ Epi(i)
       \/ \E e \in Elems : CopyStep(i, e)
  \/ Done /\ UNCHANGED vars

Spec == Init /\ [][Next]_vars

\* ---------------------------------------------------------- properties --
NoBadStep == bad = {}

\* every position read exactly by the GEMM of its own slab
SlabsPartition ==
    /\ \A s \in Slabs : SlabPos(s) \subseteq 0..(K - 1)
    /\ \A h \in 0..(K - 1) : \E s \in Slabs : h \in SlabPos(s)
    /\ \A s1, s2 \in Slabs : s1 # s2 => SlabPos(s1) \cap SlabPos(s2) = {}

ResultExact ==
    Done => \A e \in Elems :
      /\ IF Beta0 THEN c[e][C0].n = 0
         ELSE c[e][C0] = [n |-> 1, a |-> 0, b |-> 1]
      /\ \A h \in 0..(K - 1) : c[e][h] = [n |-> 1, a |-> 1, b |-> 0]

TypeOK ==
  /\ vec \in BOOLEAN /\ DOMAIN cInit = Elems /\ DOMAIN pc = Cells
  /\ \A x \in Ops : DOMAIN buf[x] = 0..(Lhat - 1)

\* witness: a complete run exists (models are not vacuous)
NotDone == ~Done
=============================================================================
