----------------------------- MODULE Epilogue -----------------------------
(***************************************************************************)
(* DESIGN §3.5: the K-chunked int8 GEMM with the modular epilogue, at the  *)
(* REAL width, symbolically (Apalache), for the real chunk length          *)
(* K_c' = 131008 (DESIGN v1.13: 2047*64; it was 131056) and EVERY real    *)
(* modulus p (p is a symbolic constant ranging over the 20 moduli).        *)
(*                                                                         *)
(* One output element of one plane: chunk after chunk, the int32           *)
(* accumulator acc sums at most K_c' products r*s of int8 residues (any    *)
(* order). Then the epilogue reads the stored byte W in [0, p), forms      *)
(* v = acc + J*W and stores v * J^-1 mod p: the byte k in [0, p) with      *)
(* J*k = v (mod p). J = 2^32 mod p for odd p and 1 for p = 256 (DESIGN     *)
(* v1.30), so J*W carries on the sum of the chunks before. The first       *)
(* chunk is the same with W = 0.                                           *)
(*                                                                         *)
(* v must be exact in int32. For p = 256 residues are in [-128, 127] and   *)
(* v is in [-128*127*K_c', 255 + K_c'*128^2], with max 2146435327. For     *)
(* odd p they are in [-127, 127] (narrower for small p; 127 covers all),   *)
(* and the larger term J*W < 2^16 stays below that maximum.                *)
(*                                                                         *)
(* Proved as an inductive invariant (spec/apalache/check.sh):              *)
(*   Init => IndInv, IndInv /\ Next => IndInv', IndInv => Safety.          *)
(* Expected violation: IndInv => VMaxTight, i.e. v <= 2146435326 FAILS     *)
(* (counterexample W = 255, acc = 131008 * 128^2, p = 256: reachable, all  *)
(* products (-128)*(-128) after a chunk that left W = 255), so 2146435327 *)
(* is the exact maximum.                                                   *)
(***************************************************************************)
EXTENDS Integers

CONSTANTS
    \* @type: Int;
    Kp,             \* chunk length K_c'
    \* @type: Int;
    p,              \* the modulus of this plane
    \* @type: Int;
    J               \* its store scale: 2^32 mod p, or 1 for p = 256

VARIABLES
    \* @type: Int;
    c,              \* products in the current chunk so far
    \* @type: Int;
    acc,            \* exact int32 accumulator of the current chunk
    \* @type: Int;
    W               \* u8 plane value: J^-1 times the residue, in [0, p)

Int32Min == -2147483648
Int32Max == 2147483647
RMin == IF p = 256 THEN -128 ELSE -127
PMax == IF p = 256 THEN 16384 ELSE 16129     \* RMin * RMin
PMin == IF p = 256 THEN -16256 ELSE -16129   \* RMin * 127

\* The 20 greedy moduli (DESIGN §2; spec/params_out.json "moduli").
\* @type: Set(<<Int, Int>>);
Moduli == {<<256, 1>>, <<255, 1>>, <<253, 81>>, <<251, 123>>, <<247, 139>>,
         <<241, 15>>, <<239, 110>>, <<233, 8>>, <<229, 161>>, <<227, 176>>,
         <<223, 7>>, <<217, 4>>, <<211, 51>>, <<199, 46>>, <<197, 88>>,
         <<193, 108>>, <<191, 147>>, <<181, 15>>, <<179, 126>>, <<173, 96>>}
ConstInit ==
    /\ Kp = 131008
    /\ \E m \in Moduli : p = m[1] /\ J = m[2]

V == acc + J * W    \* the input of the epilogue

Init == c = 0 /\ acc = 0 /\ W = 0

Next ==
    \/ /\ c < Kp                                   \* one more product
       /\ \E r \in -128..127, s \in -128..127 : r >= RMin /\ s >= RMin /\ acc' = acc + r * s
       /\ c' = c + 1
       /\ W' = W
    \/ /\ \E k \in 0..255 : k < p /\ (J * k - V) % p = 0 /\ W' = k   \* epilogue, next chunk
       /\ acc' = 0
       /\ c' = 0

IndInv ==
    /\ c \in 0..Kp
    /\ acc \in (PMin * Kp)..(PMax * Kp)
    /\ PMin * c <= acc
    /\ acc <= PMax * c
    /\ W \in 0..255
    /\ W < p

\* The epilogue may run in any state: its input fits int32 and lies in the
\* DESIGN range.
Safety ==
    /\ Int32Min <= V /\ V <= Int32Max
    /\ -Kp * 16384 <= V /\ V <= (p - 1) * J + Kp * 16384
    /\ V <= 2146435327
\* Expected violation: the stated maximum is attained.
VMaxTight == V <= 2146435326
=============================================================================
