-------------------------- MODULE MC_PackedOperand --------------------------
(***************************************************************************)
(* Model values for PackedOperand (DESIGN §6b). Each cfg substitutes        *)
(* Cmp and Strm with one of the scenarios below (cfgs cannot hold records  *)
(* or negative numbers).                                                   *)
(*                                                                         *)
(* Scaling (real -> model): moduli 256, 255, 253, ... -> 8, 7, 5, 3 (T = 5 *)
(* at N = 2, 11 at N = 3, 20 at N = 4; κ = ⌈√4⌉ = 2 < T, so RN accepts);   *)
(* k̂ = ⌈k⌉₁₆ -> ⌈k⌉₈ (k = 4: four padding positions); n̂ = ⌈n⌉₁₆ -> ⌈n⌉₂ *)
(* (r = 1: one overread row in the B role); one row of X, one column of Y, *)
(* b = 1. The values are chosen so σ < 0 occurs (S up to 36 > 16 = the RN *)
(* threshold at N = 2), with odd entries, so RN and TRUNC quantize         *)
(* differently, and so the two K orders pair different entries (E1 = E2 = *)
(* 2, both orders present).                                                *)
(*                                                                         *)
(* CompatSpec. Positive models (must pass; Cmp.check = FALSE: the pack is  *)
(* built to the plan's key; muts = {"none"} unless noted):                 *)
(*   pos_rn2       N = 2, RN, roles A and B, g ∈ {1, 2}, v1 default K      *)
(*                 order "21" ≠ the pack's "12" (adoption matters)         *)
(*   pos_trunc2    as pos_rn2 with TRUNC                                   *)
(*   pos_rn3       N = 3, g ∈ {1, 2, 3} (a short last group at g = 2)      *)
(*   pos_both      both operands packed (the partner's pack in the other   *)
(*                 role), N = 2                                            *)
(*   pos_flags     X has non-finite entries: flagged outputs take the      *)
(*                 native path on the FP64 data in the adopted order       *)
(*   pos_key_check plan creation compares keys; X's pack differs in one    *)
(*                 key component (N, rnd, kset, kalign) or the plan does   *)
(*                 not adopt the order: every one is rejected              *)
(*                 (PACK_MISMATCH), the matching pack is accepted          *)
(*   pos_key_check_both  both packed, the partner's pack in the other K    *)
(*                 order: rejected                                         *)
(* Negative models (must fail; one mutation, no key check):                *)
(*   neg_order          CEqual     plan keeps v1's default K order         *)
(*   neg_n              CEqual     pack made with N + 1                    *)
(*   neg_rnd            CEqual     pack made with the other rounding       *)
(*   neg_kset           CEqual     pack's K set lacks a partner-only label *)
(*   neg_kalign         CEqual     pack's k̂ alignment (format) differs     *)
(*   neg_partner_order  CEqual     both packed, K orders differ            *)
(*   neg_brole          CEqual     B role read with v1 RB block strides    *)
(*   neg_notail         NoOOBRead  no zeroed tail: the B-role GEMM's       *)
(*                                 padded rows of the last block overrun   *)
(*   neg_nopad          WEqual     both packs leave K padding junk         *)
(*   neg_noflags        CEqual     pack stores no non-finite flags         *)
(* v1.13 §4b (pack FORMAT carries the K alignment; A resolved from k):    *)
(*   pos_fmt2 / pos_fmt2_rn3 / pos_fmt2_both / pos_fmt2_flags  as pos_rn2, *)
(*                 pos_rn3, pos_both, pos_flags in format 2 (AUTO, kpmin 3 *)
(*                 < k = 4): σ, W, C equal, no OOB read (B-role tail at    *)
(*                 the format-2 k̂); AutoFormatsAgree                       *)
(*   pos_key_check_fmt2  pos_key_check in format 2 ("kalign" = format 1)   *)
(*   pos_hook_check      hook: an A16 pack (format 1), the plan forced to  *)
(*                 A64: rejected (FormatMismatchRejected)                  *)
(*   pos_hook_check_rev  hook: a format-2 pack, the AUTO plan format 1     *)
(*   pos_hook_check_both both packed in format 2, the plan format 1        *)
(*   pos_hook_agree      both forced to format 2: accepted, equal results  *)
(*   neg_fmt_hook        CEqual  the A16 pack read by an A64 plan without  *)
(*                               the key check (the FORMAT word matters)   *)
(*   neg_fmt_hook_rev    CEqual  a format-2 pack read by a format-1 plan   *)
(*   neg_witness_hook_reject  NeverMismatch (pos_hook_check rejects)       *)
(* v1.13 §4b PACK_MISMATCH reason order (review 2026-10-05, must-fix 4):   *)
(*   pos_reason_order    every key mutation in format 2 (kpmin 3): a       *)
(*                 reason iff mismatch; FORMAT only for the same tensor    *)
(*                 ("kset" straddles kpmin: CLASSES, not FORMAT)           *)
(*   pos_reason_hook     format-1 plan, format-2 pack (hook) with N / rnd  *)
(*                 / kset / order mutations: the other reason wins         *)
(*   pos_reason_both     both packed, formats forced apart                 *)
(*   neg_reason_fmt_first  FormatMeansSameTensor  the pre-review order     *)
(*                 (FORMAT word first) reports FORMAT for "kset"           *)
(* Contraction without the FP64 data (§6b.12; non-finite entries in X and  *)
(* in Y):                                                                  *)
(*   pos_nodata          X packed without data, Y in-line                  *)
(*   pos_nodata_fmt2     the same in format 2                              *)
(*   pos_nodata_both     both packed, both without data                    *)
(*   pos_nodata_one      both packed, only X without data                  *)
(*   neg_nodata_reads    NoMissingRead  the native path ignores nodata     *)
(*   neg_nodata_crt      NoDataOutcome  flagged outputs fall back to CRT   *)
(*   neg_nodata_ownflag  NoMissingRead  only the flags of the operand      *)
(*                       without data give NaN, not its partner's          *)
(*   neg_witness_partner_nan  NeverPartnerNaN (pos_nodata reaches NaN      *)
(*                       through the in-line partner's flag alone)         *)
(* Witnesses (must fail: the positives are not vacuous):                   *)
(*   neg_witness_mismatch      NeverMismatch    (pos_key_check rejects)    *)
(*   neg_witness_native_order  NativeOrderFree  (pos_flags: a flagged      *)
(*                 output depends on the K order, so a packed contraction  *)
(*                 equals the unpacked one only in the ADOPTED order; for  *)
(*                 unflagged outputs EmulatedOrderFree shows the order is  *)
(*                 irrelevant)                                             *)
(*                                                                         *)
(* StreamSpec. Positive (must pass):                                       *)
(*   pos_stream_same    pack, both contracts and a re-pack on ONE stream   *)
(*   pos_stream_events  contracts on streams 2 and 3 (concurrent readers), *)
(*                      RAW event pack -> contracts, WAR events contracts  *)
(*                      -> re-pack on stream 1                             *)
(*   pos_stream_free    as pos_stream_events, the buffer freed instead     *)
(*   pos_stream_writex  as pos_stream_events, the FP64 X overwritten       *)
(* Negative (NoStaleRead):                                                 *)
(*   neg_stream_no_raw       contract on another stream, no RAW event      *)
(*   neg_stream_no_war       re-pack without waiting for the readers       *)
(*   neg_stream_free_early   free without waiting for the readers          *)
(*   neg_stream_writex_early FP64 X overwritten while a contract may still *)
(*                           read it (K5's native path)                    *)
(* Witness: neg_witness_concurrent  NeverConcurrentReads (pos_stream_events)*)
(* Without the FP64 data (§6b.12):                                         *)
(*   pos_stream_drop_x       neg_stream_writex_early with data = NULL: X   *)
(*                           is overwritten right after the pack, on the   *)
(*                           pack's stream, with no edge from the          *)
(*                           contracts                                     *)
(*   neg_stream_drop_x_early PackReadsX1  X overwritten on another stream  *)
(*                           without waiting for the PACK                  *)
(*   neg_witness_drop_x      NeverDropBeforeUse (pos_stream_drop_x: the    *)
(*                           overwrite finishes before a contract starts)  *)
(***************************************************************************)
EXTENDS PackedOperand

VXa   == {-3, 1, 2}
VYa   == {3, -2, 1}
VXinf == {-3, 2, INF}
VYinf == {3, -2, INF}

\* kpmin: the toy K_PAD64_MIN (k = 4 here; 8: AUTO gives format 1, 3: format
\* 2); hookPlan / hookPack: 0 = AUTO, 1 / 2 = the format forced by the test hook
CmpBase == [N |-> 2, rnd |-> "RN", roles |-> {"A", "B"}, gs |-> {1, 2},
            defOrder |-> "21", both |-> FALSE, muts |-> {"none"},
            check |-> FALSE, vx |-> VXa, vy |-> VYa,
            kpmin |-> 8, hookPlan |-> 0, hookPack |-> 0, fmtFirst |-> FALSE,
            nodata |-> {}, ndBug |-> "none"]
CmpTrunc2   == [CmpBase EXCEPT !.rnd = "TRUNC"]
CmpRN3      == [CmpBase EXCEPT !.N = 3, !.gs = {1, 2, 3}]
CmpBoth     == [CmpBase EXCEPT !.both = TRUE]
CmpFlags    == [CmpBase EXCEPT !.vx = VXinf]
CmpKeyCheck == [CmpBase EXCEPT !.check = TRUE,
                    !.muts = {"none", "N", "rnd", "kset", "kalign", "order"}]
CmpKeyCheckBoth == [CmpBoth EXCEPT !.check = TRUE, !.muts = {"none", "partnerOrder"}]
\* negatives: one mutation each
CmpOrder    == [CmpBase EXCEPT !.muts = {"order"}]
CmpN        == [CmpBase EXCEPT !.muts = {"N"}]
CmpRnd      == [CmpBase EXCEPT !.muts = {"rnd"}]
CmpKset     == [CmpBase EXCEPT !.muts = {"kset"}]
CmpKalign   == [CmpBase EXCEPT !.muts = {"kalign"}]
CmpPartnerOrder == [CmpBoth EXCEPT !.muts = {"partnerOrder"}]
CmpBrole    == [CmpBase EXCEPT !.roles = {"B"}, !.muts = {"brole"}]
CmpNotail   == [CmpBase EXCEPT !.roles = {"B"}, !.muts = {"notail"}]
CmpNopad    == [CmpBoth EXCEPT !.muts = {"nopad"}]
CmpNoflags  == [CmpFlags EXCEPT !.muts = {"noflags"}]
\* v1.13 §4b: format 2 (A64: k̂ = ⌈4⌉_32 = 32, 28 padding positions; the B
\* role's tail is (n̂ − r)·32) under AUTO, and the test hook forcing formats
CmpFmt2      == [CmpBase EXCEPT !.kpmin = 3]
CmpFmt2Rn3   == [CmpRN3 EXCEPT !.kpmin = 3]
CmpFmt2Both  == [CmpBoth EXCEPT !.kpmin = 3]
CmpFmt2Flags == [CmpFlags EXCEPT !.kpmin = 3]
CmpKeyCheckFmt2 == [CmpKeyCheck EXCEPT !.kpmin = 3]
CmpHookCheck    == [CmpBase EXCEPT !.check = TRUE, !.hookPack = 1, !.hookPlan = 2]
CmpHookCheckRev == [CmpBase EXCEPT !.check = TRUE, !.hookPack = 2]
CmpHookCheckBoth == [CmpBoth EXCEPT !.check = TRUE, !.hookPack = 2]
CmpHookAgree    == [CmpBase EXCEPT !.check = TRUE, !.hookPack = 2, !.hookPlan = 2]
CmpHookNoCheck  == [CmpBase EXCEPT !.hookPack = 1, !.hookPlan = 2]
CmpHookNoCheckRev == [CmpBase EXCEPT !.hookPack = 2]
\* reason order (review 2026-10-05): every key mutation in format 2, the
\* hook-forced format mismatches, and the pre-review FORMAT-first order
CmpReasonHook   == [CmpKeyCheck EXCEPT !.hookPack = 2, !.muts = {"none", "N", "rnd", "kset", "order"}]
CmpReasonBoth   == [CmpKeyCheckBoth EXCEPT !.kpmin = 3, !.hookPack = 1]
CmpReasonOld    == [CmpKeyCheckFmt2 EXCEPT !.fmtFirst = TRUE]

\* §6b.12: packed operands without their FP64 data
CmpNoData     == [CmpFlags EXCEPT !.vy = VYinf, !.nodata = {"X"}]
CmpNoDataFmt2 == [CmpNoData EXCEPT !.kpmin = 3]
CmpNoDataBoth == [CmpNoData EXCEPT !.both = TRUE, !.nodata = {"X", "Y"}]
CmpNoDataOne  == [CmpNoData EXCEPT !.both = TRUE]
CmpNoDataReads   == [CmpNoData EXCEPT !.ndBug = "reads"]
CmpNoDataCrt     == [CmpNoData EXCEPT !.ndBug = "crt"]
CmpNoDataOwnflag == [CmpNoData EXCEPT !.ndBug = "ownflag"]

\* streams: pack, c1, c2, the later write (post) on postSt
StrmSame    == [pack |-> 1, c1 |-> 1, c2 |-> 1, postSt |-> 1, post |-> "repack",
                raw |-> FALSE, war |-> FALSE, nodata |-> FALSE]
StrmEvents  == [pack |-> 1, c1 |-> 2, c2 |-> 3, postSt |-> 1, post |-> "repack",
                raw |-> TRUE, war |-> TRUE, nodata |-> FALSE]
StrmFree    == [StrmEvents EXCEPT !.post = "free"]
StrmWriteX  == [StrmEvents EXCEPT !.post = "writeX"]
StrmNoRaw   == [StrmEvents EXCEPT !.raw = FALSE]
StrmNoWar   == [StrmEvents EXCEPT !.war = FALSE]
StrmFreeEarly  == [StrmFree EXCEPT !.war = FALSE]
StrmWriteXEarly == [StrmWriteX EXCEPT !.war = FALSE]
StrmDropX       == [StrmWriteXEarly EXCEPT !.nodata = TRUE]
StrmDropXEarly  == [StrmDropX EXCEPT !.postSt = 4]
=============================================================================
