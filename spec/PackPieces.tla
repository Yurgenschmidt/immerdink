----------------------------- MODULE PackPieces -----------------------------
(***************************************************************************)
(* Packing an operand in pieces (issue 82; design, not implemented).       *)
(*                                                                         *)
(* A pack is one operand X encoded for the INT8 GEMMs: per row a shift     *)
(* (sigma) and a flag, then N planes of residues (DESIGN §6b.4). A row is  *)
(* every contracted element of one combination of kept (R) and batch (L)   *)
(* indices. imd_pack writes the whole pack from the whole X. Here:         *)
(*   begin   marks every row "never packed" (flag 2), zeroes gaps and tail *)
(*   piece   encodes one box of X, held in its own small buffer, into the  *)
(*           rows it owns                                                  *)
(* Three specifications:                                                   *)
(*                                                                         *)
(* LayoutSpec: begin, then legal boxes in any order, overlaps and repeats  *)
(*   included (here one at a time). The rule for a legal box: all of K;    *)
(*   then, over the kept labels R \o L in the pack's order (first          *)
(*   fastest), complete labels, at most one range, then single indices.    *)
(*   Claims: the rule holds exactly when the box's rows are consecutive in *)
(*   the pack (RuleIsRun); the host query's suggestion is the smallest     *)
(*   legal box around an illegal one (EncloseLeast); a piece changes only  *)
(*   its own rows (OwnRowsOnly); a row nobody packed keeps flag 2          *)
(*   (MissingMarked); once all rows are covered the bytes are imd_pack's   *)
(*   (CoveredIsPack).                                                      *)
(*   A value is a tag that says which element of X it encodes, so equal    *)
(*   tags mean equal bytes; the numerics are PackedOperand's.              *)
(*                                                                         *)
(* OrderSpec: copies into piece buffers, begin, pieces and contractions on *)
(*   streams with events. A piece takes four steps in KL's real order:     *)
(*   index vectors into ws; scan the buffer (sigma); store sigma and flag; *)
(*   read the buffer AGAIN and store residues. A contraction reads the     *)
(*   residues (K4), later sigma and flags (K5); X's FP64 does not exist,   *)
(*   so a flagged row gives NaN. Claims: with the caller's edges no output *)
(*   is ever a wrong number (NeverWrong), and every output is exact or,    *)
(*   for a row never packed, NaN (Outcome). Each edge is necessary.        *)
(*                                                                         *)
(* KeySpec (constant-level): X need not exist, so a piece is identified by *)
(*   its indices, while the compatibility key (DESIGN §6b.2) compares only *)
(*   the fused (extent, stride) modes. Equal keys imply equal row maps iff *)
(*   the strides give every element its own address; hence the stride rule *)
(*   of C (§5) on the pack descriptor (KeyFixesRows).                      *)
(***************************************************************************)
EXTENDS Integers, Sequences, FiniteSets

CONSTANTS
    Lay,   \* [shapes: set of [e: extents of R \o L, nr: labels in R, k], kal, nal, N, mut]
    Ord,   \* [rows: row of each piece slot, fills, strm, bufs, ws, drop, skip, begin, early,
           \*  nocon: fills that no contraction reads]
    Keys   \* [ext: set of extent sequences, str: set of strides, rule: BOOLEAN]

VARIABLES
    sh, mem, done,                                        \* LayoutSpec (sh: also KeySpec)
    pc, stage, wsb, held, sig, flag, res, k4, out         \* OrderSpec
layVars == <<sh, mem, done>>
ordVars == <<pc, stage, wsb, held, sig, flag, res, k4, out>>
vars == <<sh, mem, done, pc, stage, wsb, held, sig, flag, res, k4, out>>

Max(S) == CHOOSE x \in S : \A y \in S : y <= x
CeilTo(x, q) == ((x + q - 1) \div q) * q
RECURSIVE Prod(_, _)                      \* product of e[1..d]
Prod(e, d) == IF d = 0 THEN 1 ELSE e[d] * Prod(e, d - 1)
\* mixed radix, first label fastest, the labels taken in the order o
RECURSIVE Enc(_, _, _, _)
Enc(e, o, x, d) == IF d = 0 THEN 0
                   ELSE Enc(e, o, x, d - 1) + x[o[d]] * Prod([i \in 1..Len(o) |-> e[o[i]]], d - 1)
DecAt(e, o, rho, d) == (rho \div Prod([i \in 1..Len(o) |-> e[o[i]]], d - 1)) % e[o[d]]
Dec(e, o, rho) == [l \in 1..Len(e) |-> DecAt(e, o, rho, CHOOSE d \in 1..Len(o) : o[d] = l)]
Id(n) == [i \in 1..n |-> i]

(* ----------------------------------------------------------------------- *)
(* LayoutSpec                                                               *)
(* ----------------------------------------------------------------------- *)
D(s)     == Len(s.e)
NRows(s) == Prod(s.e, D(s))               \* b r
R(s)     == Prod(s.e, s.nr)               \* r
KHat(s)  == CeilTo(s.k, Lay.kal)
Plane(s) == NRows(s) * KHat(s)
TailLen(s)  == (CeilTo(R(s), Lay.nal) - R(s)) * KHat(s)
ResLen(s) == Lay.N * Plane(s) + TailLen(s)
Guard    == 4                             \* cells after the pack that nobody may write

Zero == <<"0">>
Junk == <<"j">>
\* the bytes of one imd_pack of the whole X
PackImage(s) ==
    [sig  |-> [p \in 0..NRows(s)-1 |-> <<"s", Dec(s.e, Id(D(s)), p), 0, s.k>>],
     flag |-> [p \in 0..NRows(s)-1 |-> 0],
     res  |-> [a \in 0..ResLen(s)+Guard-1 |->
                 IF a >= ResLen(s) THEN Junk
                 ELSE IF a >= Lay.N * Plane(s) THEN Zero
                 ELSE LET h == a % KHat(s)  p == (a % Plane(s)) \div KHat(s) IN
                      IF h >= s.k THEN Zero
                      ELSE <<"r", a \div Plane(s), Dec(s.e, Id(D(s)), p), h>>]]
\* a reused buffer after begin: stale sigma and residues, flag 2 everywhere
BeginImage(s) ==
    [sig  |-> [p \in 0..NRows(s)-1 |-> Junk],
     flag |-> [p \in 0..NRows(s)-1 |-> IF Lay.mut = "no_begin" THEN 0 ELSE 2],
     res  |-> [a \in 0..ResLen(s)+Guard-1 |->
                 IF a >= Lay.N * Plane(s) /\ a < ResLen(s) /\ Lay.mut # "no_tail" THEN Zero ELSE Junk]]

\* boxes: st, ex per kept label; the K range [ks, ks + kx)
Ranges(n) == {<<a, x>> \in (0..n-1) \X (1..n) : a + x <= n}
Boxes(s) == {[st |-> [l \in 1..D(s) |-> f[l][1]], ex |-> [l \in 1..D(s) |-> f[l][2]],
              ks |-> kr[1], kx |-> kr[2]] :
             f \in {g \in [1..D(s) -> UNION {Ranges(s.e[l]) : l \in 1..D(s)}] :
                       \A l \in 1..D(s) : g[l] \in Ranges(s.e[l])},
             kr \in Ranges(s.k)}
KWhole(s, x) == x.kx = s.k
Complete(s, x, l) == x.ex[l] = s.e[l]
RunRule(s, x) == \A d \in 1..D(s) : x.ex[d] > 1 => \A l \in 1..d-1 : Complete(s, x, l)
Legal(s, x) == /\ KWhole(s, x) \/ Lay.mut = "cut_k"
               /\ RunRule(s, x) \/ Lay.mut = "any_rows"
Count(x) == Prod(x.ex, Len(x.ex))
First(s, x) == Enc(s.e, Id(D(s)), x.st, D(s))
\* the piece's own enumeration of its rows: the parent's label order
\* (mut own_order: its own order, as an AUTO order over the buffer's strides)
PieceOrd(s) == IF Lay.mut = "own_order" THEN [i \in 1..D(s) |-> D(s) + 1 - i] ELSE Id(D(s))
RowIdx(s, x, i) == LET y == Dec(x.ex, PieceOrd(s), i) IN [l \in 1..D(s) |-> x.st[l] + y[l]]
RowNo(s, x, i) == Enc(s.e, Id(D(s)), RowIdx(s, x, i), D(s))

\* what the host query proposes for a refused box: all of K, the slowest
\* label with more than one index keeps its range, every faster one is whole
Slowest(x) == IF \E l \in 1..Len(x.ex) : x.ex[l] > 1
              THEN Max({l \in 1..Len(x.ex) : x.ex[l] > 1}) ELSE 1
Enclose(s, x) ==
    [st |-> [l \in 1..D(s) |-> IF l < Slowest(x) THEN 0 ELSE x.st[l]],
     ex |-> [l \in 1..D(s) |-> IF l < Slowest(x) THEN s.e[l] ELSE x.ex[l]],
     ks |-> 0, kx |-> s.k]
Inside(x, y) == /\ \A l \in 1..Len(x.ex) : y.st[l] <= x.st[l] /\ x.st[l] + x.ex[l] <= y.st[l] + y.ex[l]
                /\ y.ks <= x.ks /\ x.ks + x.kx <= y.ks + y.kx

\* KL on the piece: its own rows and strides, base pointers moved to First,
\* the distance between planes and k-hat from the parent
Write(s, m, x) ==
    LET n   == Count(x)
        f   == First(s, x)
        kh  == CeilTo(x.kx, IF Lay.mut = "own_align" THEN 1 ELSE Lay.kal)
        pl  == IF Lay.mut = "own_plane" THEN n * kh ELSE Plane(s)
        pad == IF Lay.mut = "pad_rows" THEN CeilTo(n, Lay.nal) ELSE n   \* rows written per plane
        At(l, i, h) == l * pl + (f + i) * kh + h
        W   == (0..Lay.N-1) \X (0..pad-1) \X (0..kh-1)
        Val(t) == IF t[2] >= n \/ t[3] >= x.kx THEN Zero
                  ELSE <<"r", t[1], RowIdx(s, x, t[2]), x.ks + t[3]>>
        Hit(a) == {t \in W : At(t[1], t[2], t[3]) = a}
    IN [sig  |-> [p \in DOMAIN m.sig |-> IF p \in f..f+n-1 THEN <<"s", RowIdx(s, x, p - f), x.ks, x.kx>> ELSE m.sig[p]],
        flag |-> [p \in DOMAIN m.flag |-> IF p \in f..f+n-1 THEN 0 ELSE m.flag[p]],
        res  |-> [a \in DOMAIN m.res |-> IF Hit(a) # {} THEN Val(CHOOSE t \in Hit(a) : TRUE) ELSE m.res[a]]]

LayoutInit == /\ sh \in Lay.shapes /\ mem = BeginImage(sh) /\ done = {}
              /\ pc = <<>> /\ stage = <<>> /\ wsb = <<>> /\ held = <<>> /\ sig = <<>>
              /\ flag = <<>> /\ res = <<>> /\ k4 = <<>> /\ out = <<>>
Piece(x) == /\ Legal(sh, x)
            /\ mem' = Write(sh, mem, x)
            /\ done' = done \cup {RowNo(sh, x, i) : i \in 0..Count(x)-1}
            /\ UNCHANGED sh /\ UNCHANGED ordVars
LayoutNext == \E x \in Boxes(sh) : Piece(x)
LayoutSpec == LayoutInit /\ [][LayoutNext]_vars

\* the rule, without any mutation, against the enumeration
IsRun(s, x) == \A i \in 0..Count(x)-1 : RowNo(s, x, i) = RowNo(s, x, 0) + i
RuleIsRun == done = {} => \A x \in Boxes(sh) : /\ RunRule(sh, x) <=> IsRun(sh, x)
                                               /\ RowNo(sh, x, 0) = First(sh, x)
EncloseLeast == done = {} => \A x \in Boxes(sh) :
    LET y == Enclose(sh, x) IN
    /\ y \in Boxes(sh) /\ KWhole(sh, y) /\ RunRule(sh, y) /\ Inside(x, y)
    /\ KWhole(sh, x) /\ RunRule(sh, x) => y = x
    /\ \A z \in Boxes(sh) : KWhole(sh, z) /\ RunRule(sh, z) /\ Inside(x, z) => Inside(y, z)
All == 0..NRows(sh)-1
CoveredIsPack == done = All => mem = PackImage(sh)
MissingMarked == \A p \in All \ done : mem.flag[p] = 2
OwnRowsOnly == [][\A p \in All \ done' :
                     /\ mem'.sig[p] = mem.sig[p] /\ mem'.flag[p] = mem.flag[p]
                     /\ \A l \in 0..Lay.N-1, h \in 0..KHat(sh)-1 :
                          LET a == l * Plane(sh) + p * KHat(sh) + h IN mem'.res[a] = mem.res[a]]_vars
\* a row once packed keeps its final bytes, whatever is packed next to it
PackedRowsFinal == \A p \in done :
    LET w == PackImage(sh) IN
    /\ mem.sig[p] = w.sig[p] /\ mem.flag[p] = w.flag[p]
    /\ \A l \in 0..Lay.N-1, h \in 0..KHat(sh)-1 :
          LET a == l * Plane(sh) + p * KHat(sh) + h IN mem.res[a] = w.res[a]
GuardUntouched == \A a \in ResLen(sh)..ResLen(sh)+Guard-1 : mem.res[a] = Junk
\* witnesses (expected to fail)
NeverCovered == done # All
NeverRefused == \A x \in Boxes(sh) : Legal(sh, x)

(* ----------------------------------------------------------------------- *)
(* OrderSpec                                                                *)
(* ----------------------------------------------------------------------- *)
\* Operations in the order the host issues them. Slot t of a fill packs row
\* Ord.rows[t]; a row named twice is sent twice and its last slot counts.
Slots == 1..Len(Ord.rows)
Rows  == {Ord.rows[t] : t \in Slots}
Skipped(f, t) == <<f, t>> \in Ord.skip
SlotOps(f, t) == IF Skipped(f, t) THEN <<>>
                 ELSE <<[op |-> "copy", f |-> f, t |-> t], [op |-> "piece", f |-> f, t |-> t]>>
RECURSIVE Cat(_, _, _)
Cat(f, a, z) == IF a > z THEN <<>> ELSE SlotOps(f, a) \o Cat(f, a + 1, z)
\* early: the contraction is issued before the last slot of its fill
FillOps(f) ==
    LET n == Len(Ord.rows)
        c == IF f \in Ord.nocon THEN <<>> ELSE <<[op |-> "con", f |-> f, t |-> 0]>>
        b == IF Ord.begin THEN <<[op |-> "begin", f |-> f, t |-> 0]>> ELSE <<>>
    IN b \o (IF Ord.early THEN Cat(f, 1, n - 1) \o c \o Cat(f, n, n) ELSE Cat(f, 1, n) \o c)
RECURSIVE Fills(_)
Fills(f) == IF f = 0 THEN <<>> ELSE Fills(f - 1) \o FillOps(f)
Ops == Fills(Ord.fills)
OpSet == 1..Len(Ops)
Buf(o) == ((o.t - 1) % Ord.bufs) + 1                  \* piece buffer of a slot
Ws(o)  == ((o.t - 1) % Ord.ws) + 1                    \* workspace of a slot
Strm(o) == CASE o.op = "copy" -> Ord.strm.copy
             [] o.op = "piece" -> Ord.strm.piece[o.t]
             [] o.op = "begin" -> Ord.strm.begin
             [] OTHER -> Ord.strm.main
Steps(o) == CASE o.op \in {"begin", "copy"} -> 1 [] o.op = "piece" -> 4 [] o.op = "con" -> 2
\* the caller's edges, by name; Ord.drop removes one
Edge(n, i, j) ==                                      \* j, issued earlier, must finish before i
    LET a == Ops[i]  b == Ops[j] IN
    CASE n = "begin>piece" -> a.op = "piece" /\ b.op = "begin"
      [] n = "copy>piece"  -> a.op = "piece" /\ b.op = "copy" /\ Buf(a) = Buf(b)
      [] n = "piece>copy"  -> a.op = "copy" /\ b.op = "piece" /\ Buf(a) = Buf(b)
      [] n = "ws"          -> a.op = "piece" /\ b.op = "piece" /\ Ws(a) = Ws(b)
      [] n = "same_row"    -> a.op = "piece" /\ b.op = "piece" /\ Ord.rows[a.t] = Ord.rows[b.t]
      [] n = "piece>con"   -> a.op = "con" /\ b.op = "piece"
      [] n = "con>begin"   -> a.op = "begin" /\ b.op = "con"
      \* not implied by the others: a fill may send no piece at all ...
      [] n = "begin>con"   -> a.op = "con" /\ b.op = "begin"
      \* ... and a fill may be abandoned before any contraction reads it
      [] n = "piece>begin" -> a.op = "begin" /\ b.op = "piece"
EdgeNames == {"begin>piece", "copy>piece", "piece>copy", "ws", "same_row", "piece>con", "con>begin",
              "begin>con", "piece>begin"}
Pred(i) == {j \in 1..i-1 : \/ Strm(Ops[j]) = Strm(Ops[i])
                           \/ \E n \in EdgeNames \ Ord.drop : Edge(n, i, j)}
Finished(i) == pc[i] = Steps(Ops[i])
CanStep(i) == ~Finished(i) /\ (pc[i] = 0 => \A j \in Pred(i) : Finished(j))

Bad == <<0, 0>>                                       \* stale or mixed data
Tag(o) == <<o.f, o.t>>
Mix(S) == IF Cardinality(S) = 1 THEN CHOOSE x \in S : TRUE ELSE Bad
LastSlot(f, p) == LET S == {t \in Slots : Ord.rows[t] = p /\ ~Skipped(f, t)}
                  IN IF S = {} THEN 0 ELSE Max(S)
OrderInit ==
    /\ sh = <<>> /\ mem = <<>> /\ done = {}
    /\ pc = [i \in OpSet |-> 0]
    /\ stage = [b \in 1..Ord.bufs |-> Bad] /\ wsb = [w \in 1..Ord.ws |-> Bad]
    /\ held = [i \in OpSet |-> Bad]
    /\ sig = [p \in Rows |-> Bad] /\ res = [p \in Rows |-> Bad]
    /\ flag = [p \in Rows |-> 0]                      \* a reused buffer: good flags of old data
    /\ k4 = [f \in 1..Ord.fills |-> [p \in Rows |-> Bad]]
    /\ out = [f \in 1..Ord.fills |-> [p \in Rows |-> "none"]]
Step(i) ==
    LET o == Ops[i]  s == pc[i] + 1  p == IF o.t = 0 THEN 0 ELSE Ord.rows[o.t] IN
    /\ CanStep(i) /\ pc' = [pc EXCEPT ![i] = s] /\ UNCHANGED layVars
    /\ CASE o.op = "begin" ->
              flag' = [q \in Rows |-> 2] /\ UNCHANGED <<stage, wsb, held, sig, res, k4, out>>
         [] o.op = "copy" ->
              stage' = [stage EXCEPT ![Buf(o)] = Tag(o)] /\ UNCHANGED <<wsb, held, sig, flag, res, k4, out>>
         [] o.op = "piece" /\ s = 1 ->                \* index vectors
              wsb' = [wsb EXCEPT ![Ws(o)] = Tag(o)] /\ UNCHANGED <<stage, held, sig, flag, res, k4, out>>
         [] o.op = "piece" /\ s = 2 ->                \* KL pass 1: the shift
              /\ held' = [held EXCEPT ![i] = Mix({Tag(o), stage[Buf(o)], wsb[Ws(o)]})]
              /\ UNCHANGED <<stage, wsb, sig, flag, res, k4, out>>
         [] o.op = "piece" /\ s = 3 ->                \* sigma and flag are stored first ...
              /\ sig' = [sig EXCEPT ![p] = held[i]] /\ flag' = [flag EXCEPT ![p] = 0]
              /\ UNCHANGED <<stage, wsb, held, res, k4, out>>
         [] o.op = "piece" /\ s = 4 ->                \* ... the residues afterwards, from a second read
              /\ res' = [res EXCEPT ![p] = Mix({held[i], stage[Buf(o)], wsb[Ws(o)]})]
              /\ UNCHANGED <<stage, wsb, held, sig, flag, k4, out>>
         [] o.op = "con" /\ s = 1 ->                  \* K4
              k4' = [k4 EXCEPT ![o.f] = res] /\ UNCHANGED <<stage, wsb, held, sig, flag, res, out>>
         [] o.op = "con" /\ s = 2 ->                  \* K5
              /\ out' = [out EXCEPT ![o.f] = [q \in Rows |->
                    IF flag[q] # 0 THEN "nan"
                    ELSE IF LastSlot(o.f, q) # 0 /\ sig[q] = <<o.f, LastSlot(o.f, q)>> /\ k4[o.f][q] = sig[q]
                         THEN "exact" ELSE "wrong"]]
              /\ UNCHANGED <<stage, wsb, held, sig, flag, res, k4>>
OrderNext == \E i \in OpSet : Step(i)
OrderDone == \A i \in OpSet : Finished(i)
OrderSpec == OrderInit /\ [][OrderNext \/ (OrderDone /\ UNCHANGED vars)]_vars /\ WF_vars(OrderNext)

NeverWrong == \A f \in 1..Ord.fills, p \in Rows : out[f][p] # "wrong"
\* rows whose last slot was issued before the contraction are exact, the others NaN
Late(f, p) == LastSlot(f, p) = 0 \/ (Ord.early /\ LastSlot(f, p) = Len(Ord.rows))
Outcome == OrderDone => \A f \in (1..Ord.fills) \ Ord.nocon, p \in Rows : out[f][p] = IF Late(f, p) THEN "nan" ELSE "exact"
OrderTermination == <>OrderDone
\* witnesses (expected to fail)
Running(i) == pc[i] > 0 /\ ~Finished(i)
NeverTwoPieces == ~\E i, j \in OpSet : i # j /\ Ops[i].op = "piece" /\ Ops[j].op = "piece" /\ Running(i) /\ Running(j)
NeverNaN == \A f \in 1..Ord.fills, p \in Rows : out[f][p] # "nan"

(* ----------------------------------------------------------------------- *)
(* KeySpec                                                                  *)
(* ----------------------------------------------------------------------- *)
Abs(x) == IF x < 0 THEN -x ELSE x
Perms(n) == {o \in [1..n -> 1..n] : \A i, j \in 1..n : i # j => o[i] # o[j]}
\* the fused modes over X's strides: labels of extent 1 dropped, maximal runs s' = s e
RECURSIVE Fuse(_, _, _, _)
Fuse(e, s, o, d) ==
    IF d = 0 THEN <<>>
    ELSE LET q == Fuse(e, s, o, d - 1)  l == o[d] IN
         IF e[l] = 1 THEN q
         ELSE IF q # <<>> /\ s[l] = q[Len(q)][1] * q[Len(q)][2]
              THEN [q EXCEPT ![Len(q)] = <<q[Len(q)][1] * e[l], q[Len(q)][2]>>]
              ELSE Append(q, <<e[l], s[l]>>)
\* C's stride rule (DESIGN §5): in some order by |stride|, each stride exceeds the reach of the smaller ones
RECURSIVE Reach(_, _, _, _)
Reach(e, s, o, d) == IF d = 0 THEN 0 ELSE Reach(e, s, o, d - 1) + (e[o[d]] - 1) * Abs(s[o[d]])
StrideRule(e, s) == \E o \in Perms(Len(e)) : \A d \in 1..Len(e) :
                        e[o[d]] > 1 => Abs(s[o[d]]) > Reach(e, s, o, d - 1)
KeyInit == /\ \E e \in Keys.ext : \E s \in [1..Len(e) -> Keys.str] : sh = [e |-> e, s |-> s]
           /\ mem = <<>> /\ done = {}
           /\ pc = <<>> /\ stage = <<>> /\ wsb = <<>> /\ held = <<>> /\ sig = <<>>
           /\ flag = <<>> /\ res = <<>> /\ k4 = <<>> /\ out = <<>>
KeySpec == KeyInit /\ [][UNCHANGED vars]_vars
\* two packs of one descriptor with different label orders and the same key hold the same rows
KeyFixesRows ==
    (Keys.rule => StrideRule(sh.e, sh.s)) =>
        \A o, u \in Perms(Len(sh.e)) :
            Fuse(sh.e, sh.s, o, Len(o)) = Fuse(sh.e, sh.s, u, Len(u))
                => \A p \in 0..Prod(sh.e, Len(sh.e))-1 : Dec(sh.e, o, p) = Dec(sh.e, u, p)
\* witness: descriptors that pass the rule and have two orders with one key exist (labels of extent 1)
NeverSameKey == StrideRule(sh.e, sh.s) => \A o, u \in Perms(Len(sh.e)) :
                    o # u => Fuse(sh.e, sh.s, o, Len(o)) # Fuse(sh.e, sh.s, u, Len(u))
=============================================================================
