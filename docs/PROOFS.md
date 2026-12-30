# Proofs of the parametric lemmas (Lean blueprint)

DESIGN.md's correctness rests on four lemmas that must hold **for every k, every N and
every input**; L7 (v1.19) adds the bound of the K-segmentation caller recipe, L5 and L6 the
lemmas NOTES-C1 reserved for its K-weights and device certificate, R1–R6 the integer facts
of the realization (DESIGN §2, §3.2, §3.4–§3.6), and L8 and R7 (v1.26) the conversion of a
product's residues to a reader's pack (DESIGN §6j). The other checks
only cover finitely many cases:
- TLA+ checks them exhaustively at toy sizes;
- `params.py` checks real-width instances;
- the oracle tests random and adversarial inputs.

The lemmas are proved by hand here. Each statement uses only integers, rationals (dyadic
values `m·2^e`) and finite sums, with no IEEE library, so it transcribes directly into Lean 4 +
Mathlib. The Mathlib pieces needed are standard: Chinese remainder / `Int.ModEq`,
Cauchy–Schwarz over `Finset` sums, `Int.ceil` / `Int.floor`, and `Nat.sqrt`. The Lean
theorem names are mapped in `proofs/NOTES.md`.

Notation:
- `‖v‖ = ‖v‖₂` and `‖v‖₁` are norms over a finite index set of size k.
- `RN` is round-to-nearest-even to an integer. `TRUNC` truncates toward zero.
- `ρ = 1/2` for RN and `ρ = 1` for TRUNC, so `|q(x) − x| ≤ ρ` for either quantizer q.
  (Strictly `< 1` for TRUNC; `≤` is enough here.)

---

## L1. Shift rule ⇒ norm budget (DESIGN §3.2–§3.3)

**Setting.**
- `a ∈ ℚ^k` is a row, not all zero. γ is the integer with `2^γ ≤ max_h |a_h| < 2^{γ+1}`.
- `x_h = a_h·2^{−γ}`, so `1 ≤ max|x_h| < 2` and `‖x‖ ≥ 1`.
- `F ∈ ℕ`, and `S = Σ_h ⌈x_h²·2^F⌉ ∈ ℕ`.
- `T ∈ ℕ`, and `κ = ⌈√k⌉ ∈ ℕ`.
- RN: `R = (2T − κ)²`, `c = 4`, and we assume `2T − κ ≥ 1`. TRUNC: `R = T²`, `c = 1`, and
  we assume `T ≥ 1`.
- Only `2^γ ≤ max_h |a_h|` is used, so all results stay sound if γ is underestimated.
- `u` is the largest integer with `c·S·4^u ≤ R·2^F`, and `σ = u − γ`.
- `a'_h = q(a_h·2^σ)`.

**Claim L1a (u exists).** The set `{u : c·S·4^u ≤ R·2^F}` is non-empty and bounded above.

*Proof.* It is bounded above because `S ≥ 2^F > 0`, so `c·S·4^u → ∞`. It is non-empty
because `R ≥ 1`, so the inequality holds for u small enough. ∎

(At `2T − κ = 0`, R = 0 and no u exists. This is the soundness boundary, checked by
`spec: OzakiScaling neg_kappa_2T`.)

**Claim L1b (budget).** `‖a'‖ ≤ T`.

*Proof.*
1. `‖a·2^σ‖² = 4^u·‖x‖² ≤ 4^u·S·2^{−F} ≤ R/c`, using `S ≥ ‖x‖²2^F`.
2. TRUNC: `|a'_h| ≤ |a_h 2^σ|`, so `‖a'‖ ≤ ‖a 2^σ‖ ≤ √R = T`.
3. RN: `‖a 2^σ‖ ≤ (2T − κ)/2 = T − κ/2`. Write `a' = a2^σ + δ` with `|δ_h| ≤ 1/2`. Then
   `‖δ‖ ≤ √k/2 ≤ κ/2`, and the triangle inequality gives `‖a'‖ ≤ T`. ∎

**Corollary L1c (CRT precondition).** For a column b treated the same way,
`Σ_h |a'_h||b'_h| ≤ ‖a'‖‖b'‖ ≤ T² ≤ H`, by Cauchy–Schwarz and `T = ⌊√H⌋`.

**Claim L1d (σ bound, used by L3).** With `s = √(1 + k·2^{−F})`:
- RN: `2^{−σ} < 2‖a‖·s/(T − κ/2)`;
- TRUNC: `2^{−σ} < 2‖a‖·s/T`.

*Proof.*
1. Maximality of u means `c·S·4^{u+1} > R·2^F`.
2. Each ceiling adds less than 1, so `S < ‖x‖²2^F + k ≤ ‖x‖²2^F·s²`, using `‖x‖ ≥ 1`.
3. Hence `4^u > R/(4c·‖x‖²s²)`, i.e. `2^u > √R/(2√c·‖x‖·s)`.
4. Then `2^{−σ} = 2^γ·2^{−u} < 2√c·‖x‖2^γ·s/√R = 2√c·‖a‖·s/√R`.
5. RN (c = 4, `√R = 2T − κ`) gives `2‖a‖s/(T − κ/2)`. TRUNC gives `2‖a‖s/T`. ∎

The factor `s` is necessary: without it the inequality is false, as shown by
`OzakiScaling neg_sigmabound_literal` and by counterexamples at N = 14 and N = 20 in
`params.py`.

---

## L2. Division-free running CRT (DESIGN §3.6)

**Setting.**
- `p_1..p_N` are pairwise coprime, `P = ∏ p_l`, and P is even.
- `H = (P − 2)/2`, `M_l = P/p_l`, and `q_l = M_l⁻¹ mod p_l`.
- `W_l ∈ [0, p_l)`.
- The algorithm:
  - `x_0 = 0`;
  - `y_l = (q_l·W_l) mod p_l`;
  - `x'_l = x_{l−1} + M_l·y_l`;
  - `x_l = x'_l − P·[x'_l ≥ P]`;
  - `z = (x_N ≤ H) ? x_N : x_N − P`.

**Claim L2a (bounds).** `0 ≤ x_l < P` and `x'_l < 2P` for all l. Hence an unsigned word
of `L_w ≥ ⌈log2(2P)⌉` bits never overflows.

*Proof.* By induction. `M_l·y_l ≤ M_l(p_l − 1) < P`, so `x'_l < 2P`, and one conditional
subtraction restores `x_l < P`. ∎

**Claim L2b (congruence).** `x_N ≡ W_j (mod p_j)` for every j.

*Proof.* `x_N ≡ Σ_l M_l y_l (mod P)`, because each subtraction removes a multiple of P.
Modulo p_j: `M_l ≡ 0` for l ≠ j, and `M_j y_j ≡ M_j q_j W_j ≡ W_j`. ∎

P need not be even: L2c holds for any H with `2H + 1 ≤ P`, including `H = ⌊(P−1)/2⌋`.

**Claim L2c (exact recovery).** If `Z ∈ ℤ`, `Z ≡ W_j (mod p_j)` for all j, and `|Z| ≤ H`,
then `z = Z`.

*Proof.*
1. By L2b and pairwise coprimality (Chinese remainder theorem), `z ≡ x_N ≡ Z (mod P)`.
2. `z ∈ [H+1−P, H]`, a window of exactly P consecutive integers that contains `[−H, H]`.
3. Two integers in such a window that are congruent mod P are equal. ∎

Combining L1c and L2c with `Z = Σ a'b'` gives that the emulated product is exact.

---

## L3. Error contract (DESIGN §3.8)

**Setting.**
- a and b are nonzero. For a zero row, σ := 0 gives `a' = 0` and `z = 0`, so
  `|D − Σab| ≤ u|D|`.
- a and b are finite, with quantized forms `a'_h = a_h2^σ + δ_h` and `b'_h = b_h2^τ + ε_h`,
  where `|δ_h|, |ε_h| ≤ ρ`.
- `z = Σ_h a'_h b'_h`, which is exact by L1 + L2 + L4.
- `D = RN_double(z·2^{−σ−τ})`, with no overflow or underflow.

**Claim L3a (ℓ1 form).**
`|z·2^{−σ−τ} − Σ a_h b_h| ≤ ρ(2^{−τ}‖a‖₁ + 2^{−σ}‖b‖₁) + k·ρ²·2^{−σ−τ}`.

*Proof.* Expand: `a'b'2^{−σ−τ} − ab = a_h ε_h 2^{−τ} + b_h δ_h 2^{−σ} + δ_h ε_h 2^{−σ−τ}`.
Then take absolute values and sum. ∎

**Claim L3b (normwise form).**
- RN: `|D − Σab| ≤ 2√k‖a‖‖b‖·s/(T − κ/2) + k·2^{−σ−τ−2} + u|D|`.
- TRUNC: `|D − Σab| ≤ 4√k‖a‖‖b‖·s/T + k·2^{−σ−τ} + u|D|`.

*Proof.*
1. Use `‖a‖₁ ≤ √k‖a‖` and L1d for `2^{−σ}` and `2^{−τ}` in L3a.
2. RN: `ρ·2·(√k‖a‖·2‖b‖s/(T − κ/2)) = 2√k‖a‖‖b‖s/(T − κ/2)`. TRUNC: `4√k‖a‖‖b‖s/T`.
3. The final rounding adds `|D − z2^{−σ−τ}| ≤ u|D|`, because RN to binary64 in the normal
   range satisfies `|fl(x) − x| ≤ u·|fl(x)|`. ∎

**Claim L3c (accuracy-aware planning, DESIGN §6f.2).**

**Notation.**
- δ = ½ (RN) or 1 (TRUNC), and d = T − κ/2 (RN) or T (TRUNC). L1d gives 2^{−σ} < 2‖a‖s/d.
- y = z·2^{−σ−τ}.
- E = 2δ(ν_a + ν_b)s/d + 4δ²k s²/d².
- 0 < ν_a, ν_b, with ‖a_i‖₁ ≤ ν_a‖a_i‖₂ for **every** row i and ‖b_j‖₁ ≤ ν_b‖b_j‖₂ for every
  column j.

Then for every (i, j), with x = Σ_h a_h b_h:

1. |y − x| ≤ E‖a_i‖‖b_j‖.
2. With |D − y| ≤ u|y|:
   - NORMWISE: |D − x| ≤ (E(1+u) + u)‖a_i‖‖b_j‖;
   - ELEMENTWISE, if ‖a_i‖‖b_j‖ ≤ ρ|x|: |D − x| ≤ (Eρ(1+u) + u)|x|;
   - ABSOLUTE, if ‖a_i‖‖b_j‖ ≤ M̄: |D − x| ≤ (E(1+u) + u)M̄.

   If D may be subnormal, the hypothesis becomes |D − y| ≤ u|y| + 2⁻¹⁰⁷⁵, and the ABSOLUTE
   form gains + 2⁻¹⁰⁷⁵.
3. DIRECT (`contract.cu`'s native path: acc = +0, acc = fma(a_h, b_h, acc), k steps) without
   underflow: |D − x| ≤ γ_k Σ_h|a_h b_h| ≤ γ_k‖a‖‖b‖, with γ_k = ku/(1 − ku) and ku < 1. With
   underflow, each step adds at most 2⁻¹⁰⁷⁵, and the bound gains k·2⁻¹⁰⁷⁵·(1 + γ_k) ≤ 2k·2⁻¹⁰⁷⁵
   for ku ≤ ½.

*Proof.*
1. In L3a, ‖a‖₁ ≤ ν_a‖a‖ and ‖b‖₁ ≤ ν_b‖b‖ hold for the row and column at hand, because the
   hypothesis is per row and column, so the scalar maximum is valid. Substitute 2^{−σ} and
   2^{−τ} from L1d: the first term is ≤ δ·2s/d·(ν_a + ν_b)‖a‖‖b‖. The second is
   ≤ kδ²·4‖a‖‖b‖s²/d². With ν = √k this is L3b.
2. |D − x| ≤ |D − y| + |y − x| ≤ u|y| + |y − x| ≤ u|x| + (1+u)|y − x|.
   - NORMWISE: |x| ≤ ‖a‖‖b‖ (Cauchy–Schwarz).
   - ELEMENTWISE: divide by |x| and use ‖a‖‖b‖ ≤ ρ|x|.
   - ABSOLUTE: |x| ≤ ‖a‖‖b‖ ≤ M̄.
3. Standard recursive-summation analysis (Higham, Thm 3.1, with one rounding per fma): each
   partial sum carries one factor (1 + θ), |θ| ≤ u, so
   |fl − x| ≤ Σ_h |a_h b_h|·((1+u)^{k−h+1} − 1) ≤ γ_k Σ|a_h b_h|. Then Σ|a_h b_h| ≤ ‖a‖‖b‖ by
   Cauchy–Schwarz. An underflowing step adds an absolute η ≤ 2⁻¹⁰⁷⁵, which is propagated by at
   most (1 + γ_k). ∎

Checked by `cert_error_estimate` (params.py) on emulated and native elements, including
constant rows.

---

## L4. K-chunked accumulation with modular carry (DESIGN §3.5)

**Setting.**
- Integers `r_h, s_h` with `|r_h s_h| ≤ Q`.
- Chunks `C_0, …, C_{n−1}` partition `[0, k)`, with `n ≥ 1` and `|C_c| ≤ K`.
- `Q·K ≤ A_max`, where `A_max = 2³¹ − 1`.
- The accumulator saturates: any partial sum in any order is clamped to `[−A_max−1, A_max]`.
- Epilogue: `W_0 = acc_0 mod p` and `W_c = (W_{c−1} + acc_c) mod p`, with mod in `[0, p)`.
- **[DESIGN v1.30]** The device stores `Ŵ_c = J⁻¹ W_c mod p` with `J = 2³² mod p` (1 for p = 256), from `v = acc_c + J Ŵ_{c−1}`.
  Multiplying by the unit J maps one recurrence to the other, so L4b holds as `J Ŵ_{n−1} ≡ Σ r_h s_h`.

**Claim L4a (no saturation, any order).** For every chunk and every accumulation order,
each partial sum `Σ_{h∈S} r_h s_h` (for `S ⊆ C_c`) has absolute value `≤ Q·K ≤ A_max`.
So saturation never triggers, and `acc_c = Σ_{h∈C_c} r_h s_h` exactly. ∎

**Claim L4b (carry).** `W_{n−1} ≡ Σ_{h<k} r_h s_h (mod p)`, and `W_{n−1} ∈ [0, p)`.

*Proof.* By induction on c, using that the chunks partition `[0,k)`. ∎

**Claim L4c (int32 epilogue).** This is a separate numeric fact, not a consequence of
`Q·K ≤ A_max`; it needs `(p − 1) + Q·K ≤ 2³¹ − 1`. `W_{c−1} + acc_c ∈ [−Q·K, (p − 1) + Q·K] ⊆ int32`. For
`Q = 128²` and the chunk length `K = 131008` used since DESIGN v1.13, the maximum is
2146435327, which is ≤ 2³¹ − 1. (With the earlier `K = 131056` it was 2147221759. The bound
is monotone in K, and Lean's `epi_input_int32` is stated for chunks of length ≤ 131056.) ∎

**[DESIGN v1.30]** With the stored bytes the input is `acc_c + J Ŵ_{c−1} ≤ Q_p·K + (p − 1)J`. For p = 256, J = 1: as above. For odd p,
`Q_p = ((p − 1)/2)² ≤ 127²` and `(p − 1)J < 2¹⁶`, so the maximum is below `127²·131008 + 2¹⁶ = 2113093568 < 2³¹` (`cert_kc`).

The hypothesis `Q·K ≤ A_max` must hold for **every** order (a bound on `Σ|products|`), not
just for the final sum. `spec: OzakiCRT neg_order` shows a data-sized chunk failing under
saturation.

---

## L5. K-weight cancellation and the guard (NOTES-C1 §4.4, stage 4)

NOTES-C1 §4.4 states L5 and gives the hand proof. Stage 4 was closed by its gate, so no API,
TLA+ `GuardSound` or `cert_kw_guard` exists. The lemma itself is proved here (issue #12, for
the paper track).

**Setting.**
- Rows a, columns b, and weights w ∈ ℤ^k.
- The weighted operands are `ã_h = a_h·2^{w_h}` and `b̃_h = b_h·2^{−w_h}`.
- σ, σ̃ are the fast shifts of a and ã at the same (N, k, rounding); τ, τ̃ are the same for
  the columns.
- `s² = 1 + k·2^{−F}`.

**Claim L5a.** `Σ_h ã_h b̃_h = Σ_h a_h b_h` exactly.

*Proof.* `2^{w_h}·2^{−w_h} = 1` term by term. ∎

**Claim L5b.** L1–L4 and L3c hold verbatim for (ã, b̃), using the weighted rows' norms and ℓ1
ratios.

*Proof.* They quantify over all rows. ∎

**Claim L5c (the guard).**
- `‖ã‖ < 2s·2^{σ−σ̃}·‖a‖`, and the same for the columns.
- For `G ≤ (σ̃ − σ) + (τ̃ − τ)`: `‖ã‖‖b̃‖ < 4s²·2^{−G}·‖a‖‖b‖`, for any integer G.
- If `G ≥ 3` and `s² ≤ 1 + 2^{−20}` (k ≤ 2⁴⁰ at F = 60): `‖ã‖‖b̃‖ < ‖a‖‖b‖`.

*Proof.*
1. L1b in norm form gives `‖ã‖ ≤ d·2^{−σ̃}`, since the rule bounds the scaled row before
   quantization.
2. L1d gives `d·2^{−σ} < 2s‖a‖`.
3. Divide, then multiply the two sides.
4. At G ≥ 3 the factor is `≤ 4(1 + 2^{−20})/8 < 1`. ∎

**Claim L5d (transfer to the request, exact half).** Write `g = 4s²·2^{−G}`, so
`‖ã‖‖b̃‖ ≤ g‖a‖‖b‖`. Then:
- ELEMENTWISE: `‖a‖‖b‖ ≤ cond·|x|` gives `‖ã‖‖b̃‖ ≤ max(1, g·cond)·|x|`.
- ABSOLUTE: `‖a‖‖b‖ ≤ M̄` gives `‖ã‖‖b̃‖ ≤ g·M̄`.
- NORMWISE: if the weighted bound β satisfies `β ≤ t′ = t/g`, then `|D − x| ≤ t‖a‖‖b‖`.

The FP evaluation of g (an exact ldexp, then one multiply by `1 ± 2^{−19}`) is not modelled;
NOTES-C1 §4.4 (d) argues it.

## L6. A-posteriori certificate (NOTES-C1 §4.4, stage 5, deferred)

NOTES-C1 §4.4 states L6 and gives the hand proof. Stage 5 is deferred (trigger T3, "e.g. for
the paper track"). Only the lemma is proved here; the device statistics, `CertSound` and the
certificates are not built.

**Setting.** As in L3, with:
- `‖a·2^σ‖, ‖b·2^τ‖ ≤ d` (L1b, before quantization);
- `√k ≤ κ`;
- `B̄ ≥ 2δκd + kδ²` and `X ≥ d²`.

**Claim L6a.** `|z − x·2^{σ+τ}| ≤ B̄`.

*Proof.* Apply L3a to the scaled rows (σ = τ = 0), then use `‖v‖₁ ≤ √k‖v‖ ≤ κd`. ∎

**Claim L6b.** If `|z| > B̄`, let `Y = |z| − B̄`. Then:
- `ρ = ‖a‖‖b‖/|x| ≤ X/Y`;
- with `|D − y| ≤ u|y|` (normal range), `|D − x| ≤ (u + (1+u)·B̄/Y)·|x|`.

*Proof.* `|x|·2^{σ+τ} ≥ Y` and `‖a‖‖b‖·2^{σ+τ} ≤ d² ≤ X`, so `|y − x| ≤ B̄·2^{−σ−τ} ≤ B̄|x|/Y`.
Then apply L3c step 2. ∎

**Claim L6c.** If `Y·2^r ≥ X`, then `ρ ≤ 2^r` and `B̄/Y ≤ B̄·2^r/X`. ∎

---

## L7. Segmented accumulation (DESIGN §3.8 "Segmented accumulation", the K-segmentation recipe)

**Setting.**
- K is partitioned into S ≥ 1 bands K_1 … K_S (any partition; the recipe uses contiguous
  bands of the canonical order). For a row a and a column b, `a^s` and `b^s` are their
  restrictions to K_s, `k_s = |K_s|`, `x_s = Σ_{h∈K_s} a_h b_h`, so `x = Σ_s x_s`.
- D_s is the emulated product of band s: one call at (N_s, k_s, rounding) with α = 1 and
  β = 0. Each band has its own σ_s, τ_s and N_s. A band of k_s = 1 is K-empty and runs
  DIRECT (one fma, `D_s = RN(a_h b_h)`, so `|D_s − x_s| ≤ u|x_s|`): it satisfies everything
  below with E_s = 0.
- `C_1 = D_1` and `C_s = fl(C_{s−1} + D_s)`: the calls after the first use β = 1 at α = 1, and
  §3.7's `fma(1, C, E)` is one rounding of the exact sum.
- `n_s = ‖a^s‖‖b^s‖`. E_s is L3c's E at (N_s, k_s, rounding) with the band's ν:
  ‖a^s‖₁ ≤ ν_a^s‖a^s‖ and ‖b^s‖₁ ≤ ν_b^s‖b^s‖ (ν = √k_s always qualifies).
- `γ_j = j·u/(1 − j·u)` for `j·u < 1`, and `γ = γ_{S−1}`.
- Hypotheses: every D_s satisfies L3c's final rounding `|D_s − y_s| ≤ u|y_s|` (normal range);
  every addition satisfies `|C_s − (C_{s−1} + D_s)| ≤ u|C_{s−1} + D_s|`. RN satisfies the
  latter absent overflow: an addition whose result underflows is exact.

**Claim L7a (recursive summation, γ_k).** Let `d_1 … d_S` be reals, `c_1 = d_1`, and
`|c_s − (c_{s−1} + d_s)| ≤ u|c_{s−1} + d_s|` for s ≥ 2. If `(S − 1)u < 1` then
`|c_S − Σ_s d_s| ≤ γ_{S−1}·Σ_s |d_s|`.

*Proof.* By induction on s, with `e_s = c_s − Σ_{t≤s} d_t` and `A_s = Σ_{t≤s} |d_t|`, show
`|e_s| ≤ γ_{s−1} A_s`. At s = 1, `e_1 = 0`. For the step, `c_{s+1} = c_s + d_{s+1} + θ`
with `|θ| ≤ u(|c_s| + |d_{s+1}|) ≤ u((1 + γ_{s−1})A_s + |d_{s+1}|)`, using
`|c_s| ≤ A_s + |e_s|`. So `|e_{s+1}| ≤ ((1 + γ_{s−1})(1 + u) − 1)A_s + u|d_{s+1}|`. Now
`(1 + γ_j)(1 + u) ≤ 1 + γ_{j+1}`, because `1 + γ_j = 1/(1 − ju)` and
`(1 + u)(1 − (j+1)u) = 1 − ju − (j+1)u² ≤ 1 − ju`; and `u ≤ γ_s` for s ≥ 1. Hence
`|e_{s+1}| ≤ γ_s A_{s+1}`. ∎ (Higham, Accuracy and Stability, §4.2, for recursive summation.)

**Claim L7b (segmented bound).** `|C_S − x| ≤ Σ_s n_s·W_s`, with
`W_s = u + (1 + u)E_s + γ(1 + u)(1 + E_s)`.

*Proof.* L3c (2) for band s: `|D_s − x_s| ≤ u|x_s| + (1 + u)|y_s − x_s| ≤ (u + (1 + u)E_s)n_s`,
using `|x_s| ≤ n_s` (Cauchy–Schwarz). Hence `|D_s| ≤ |x_s| + |D_s − x_s| ≤ (1 + u)(1 + E_s)n_s`.
L7a with `d_s = D_s` gives `|C_S − Σ D_s| ≤ γ Σ|D_s|`. The triangle inequality,
`|C_S − x| ≤ |C_S − Σ D_s| + Σ|D_s − x_s|`, finishes it. ∎

**Claim L7c (metric forms).** Let `W̄ = max_s W_s` and `N_S = Σ_s n_s`.
1. `N_S ≤ ‖a‖‖b‖`: Cauchy–Schwarz on the vectors `(‖a^s‖)_s`, `(‖b^s‖)_s`, with
   `Σ_s ‖a^s‖² = ‖a‖²`.
2. NORMWISE: `|C_S − x| ≤ W̄·‖a‖‖b‖`. ELEMENTWISE, if `N_S ≤ ρ_S|x|`:
   `|C_S − x| ≤ W̄ρ_S·|x|`, and ρ_S ≤ ρ. ABSOLUTE, if `N_S ≤ M̄`: `|C_S − x| ≤ W̄·M̄`.
3. With gradual underflow of some D_s (L3c's hypothesis `|D_s − y_s| ≤ u|y_s| + η`,
   η = 2⁻¹⁰⁷⁵), each band adds η to `|D_s − x_s|` and to `|D_s|`, so the bound gains
   `(1 + γ)·S·η`. Only the ABSOLUTE form keeps a meaning there.
4. Against L3c's unsegmented bound **with ν = √k** at the same N: `E_s ≤ E(k)`, since E grows
   with ν, s and k and falls with d, and `ν_s ≤ √k_s ≤ √k`, `s_s ≤ s`, `k_s ≤ k`,
   `κ_s ≤ κ` (so `d_s ≥ d`). So `W̄ ≤ E(1 + u) + u + γ(1 + u)(1 + E)`: the NORMWISE and
   ABSOLUTE bounds exceed L3c's by `γ(1 + u)(1 + E)·‖a‖‖b‖` only.
5. A whole-row ν < √k does **not** bound a band's ν_s. For `a = (1, ε, …, ε)` the whole-row
   ratio is near 1, while a band without the first entry has ratio √k_s. So compare only with
   the ν = √k bound, or measure ν per band.
6. ELEMENTWISE is **worse** than L3c's `u + Eρ(1 + u)` at high N: W̄ρ_S contains
   `(u + γ(1 + u))ρ_S` where L3c has u. Segmentation gives up the single final rounding.
7. ρ_S from the output. With `U_s = E_s(1 + u) + u` and `U ≥ max_s U_s`:
   `W̄ ≤ U + Su(1 + U)`, since `W_s = U_s + γ(1 + u)(1 + E_s)`, `γ(1 + u) ≤ Su` (L7d step 1,
   S ≤ 2²⁶) and `E_s ≤ U_s`. If `|C_S| > W̄·N_S` then
   `|x| ≥ |C_S| − |C_S − x| ≥ |C_S| − W̄·N_S > 0`, so `N_S/|x| ≤ N_S/(|C_S| − W̄·N_S)`, which
   increases with N_S and W̄: upper bounds of both, rounded outward as in DESIGN §6g.11, give
   a valid ρ_S. Without the normal-range hypothesis on the D_s (which a caller cannot check:
   D_s for s ≥ 2 is never materialized), (3) gives `|C_S − x| ≤ W̄·N_S + (1 + γ)·S·η`, and
   the same argument holds with the denominator `|C_S| − W̄·N_S − (1 + γ)·S·η`. Since γ ≤ 1
   for S ≤ 2²⁶, `(1 + γ)·S·η ≤ S·2⁻¹⁰⁷⁴`, a double (`params.kseg_eta`), which DESIGN §3.8's
   evaluation adds to U·n rounding upward. ∎

**Claim L7d (the recipe's request).** Let `t_eff > 0` be RN of a positive rational t̄, let
`S ≤ 2²⁶`, and let `t′ = RN(RN(min(t_eff, 1)·(1 − 2⁻⁵⁰)) − 4S·2⁻⁵³)` (`params.kseg_request`).
If `E(1 + u) + u ≤ t′` then `u + (1 + u)E + γ(1 + u)(1 + E) ≤ t̄`.

*Proof.*
1. `γ_{S−1}(1 + u) ≤ Su`: with j = S − 1 it is `j(1 + u) ≤ (j + 1)(1 − ju)`, i.e.
   `j(j + 2)u ≤ 1`, true for S ≤ 2²⁶.
2. `E ≤ E(1 + u) + u ≤ t′ ≤ 1`, so the left side is `≤ t′ + Su(1 + t′) ≤ t′ + 2Su`.
3. If `t_eff ≤ 1`: everything is in the normal range, since `t′ ≥ u` (step 2) forces
   `RN(min(t_eff, 1)(1 − 2⁻⁵⁰)) > 4Su ≥ 2⁻⁵¹`, so t_eff, t̄, the product and the difference
   are all normal. Hence `t_eff ≤ t̄(1 + u)`, the product rounds up by at most a factor
   `1 + u`, and `t′ > 0` rounds up by at most `1 + u` too, so
   `t′ ≤ t̄(1 − 2⁻⁵⁰)(1 + u)³ − 4Su < t̄(1 − 4u) − 4Su`, and `t′ + 2Su < t̄`.
4. If `t_eff > 1` then `t̄ > 1` (RN is monotone and 1 is a double), and
   `t′ ≤ (1 − 2⁻⁵⁰)(1 + u) − 4Su`, so `t′ + 2Su < 1 < t̄`. ∎

Checked by `cert_kseg_composition` (params.py) against exact rationals; `oracle.contract_segments`
is the recipe's bit-exact reference.

---

## L8. Residues to a reader's pack (DESIGN §6j, v1.26)

`imd_contract_to_pack` writes the pack of a product's output (§6b.4) from its residues, without the FP64 output. These
claims show that its fast kernel K6 gives the bytes of K5 followed by `imd_pack`.

**Setting.**
- `2 ≤ N ≤ 8`; `p_l`, `P`, `T`, `q_l` as in L2; `P < 2^64` and `T < 2^32` (`cert_to_pack_fixed`). `u = 2^-53`; RN53 is
  round-to-nearest-even to binary64; `fl(·)` is one binary64 operation, rounded to nearest.
- One reader row of k elements, `k ≤ 2^24`. Element h has residues `W_l ∈ [0, p_l)` of an integer X with `|X| ≤ T²`
  (L1c, L2c) and a shift `E = σ_i + τ_j ∈ [−960, 1022]`; no writer flag is set.
- `D = RN53(X·2^{−E})` (K5, §3.7). The row's shift σ' is §3.2's RN rule over the D: `γ = ⌊log2 max|D|⌋`,
  `S = Σ⌈D²·4^{−γ}·2^60⌉`, σ' = u − γ for the largest u with `4S·4^u ≤ (2T − κ)²·2^60`, κ = ⌈√k⌉.
- `w_l = round(2^64 q_l/p_l)`, `e_l = w_l − 2^64 q_l/p_l` (**[DESIGN v1.30]** with `q'_l = q_l J_l mod p_l` for `q_l`, because the
  stored byte is `J_l⁻¹` times the residue, R8: `q'_l Ŵ_l ≡ q_l W_l (mod p_l)`, which is all that L8a uses), and
  `B = max(Σ_{e_l>0} e_l(p_l − 1), Σ_{e_l<0} |e_l|(p_l − 1))`.

**Claim L8a (fixed point).** If `2^63 − 2^64 T²/P > B`, then `z := Σ_l w_l W_l mod 2^64`, read as a signed 64-bit
word, is `2^64 X/P + e` with `|e| ≤ B`.

*Proof.* By L2b, `X ≡ Σ_l M_l q_l W_l (mod P)`, so `X/P ≡ Σ_l q_l W_l/p_l (mod 1)`. Hence
`Σ w_l W_l = 2^64 X/P + 2^64 n + e` for an integer n and `e = Σ e_l W_l`; e is largest with `W_l = p_l − 1` where
`e_l > 0` and 0 elsewhere, smallest the other way, so `|e| ≤ B`. Then `|2^64 X/P + e| < 2^64 T²/P + B < 2^63`: the
signed residue mod 2^64 is that number. ∎

**Claim L8b (zero).** Under L8a, `z = 0` iff `X = 0`.

*Proof.* X = 0 gives every W_l = 0, so z = 0. If `|X| > BP/2^64`, then `|z| ≥ 2^64|X|/P − B > 0`. The finitely many
`0 < |X| ≤ BP/2^64` (none for N ≤ 6; `X = ±1` for N = 7; the 482 values `0 < |X| ≤ 241` for N = 8) are checked one by one (`cert_to_pack_fixed`). ∎

**Claim L8c (interval test).** Let `E_r` be any integer ≤ every E of the row, `d = min(E − E_r, 400)`, `x = fl(z)·2^{−64−d}`,
s the binary64 sum of the `x²` (each `fma(x, x, ·)` or `x·x` then `+`) along any tree of depth δ, `d_m` the least d over
`z ≠ 0`, Â a double ≥ `B√k·2^{−64}`, `A = Â·2^{−d_m}`, `ρ = (2T − κ)²/(4P²)`, `ρ_d = fl(ρ)`, η a double, and

    r = fl(√s),  lo = fl(fl(fl(fl(r(1 − η)) − A)²)(1 − η)),  hi = fl(fl(fl(fl(r(1 + η)) + A)²)(1 + η)),  f(t) = ⌊log4 fl(ρ_d / t)⌋.

If `s > 2^{−700}`, `fl(r(1 − η)) − A > 0`, `f(lo) = f(hi)`, and with `n = δ + 3`

    (1 + η)(1 − u)² ≥ (1 − u)^{−n} + 2^{−37}         (1 + η)(1 − u)^4 ≥ (1 + u)^4 (1 + k·2^{−60})
    (1 − η)(1 + u)² ≤ (1 + u)^{−n} − 2^{−37}         (1 − η)(1 + u)^4 ≤ (1 − u)^4

then `σ' = f(hi) + E_r`. (`cert_to_pack_interval`: these hold for η = 2^-35, δ ≤ 2^16 + 64, k ≤ 2^24; they fail for
η = 2^-37 or δ = 2^18.)

*Proof.*
1. *The rule in z's scale.* Let `S' = S·4^γ·2^{−60}`. As `ΣD² ≥ 4^γ`, `ΣD² ≤ S' ≤ ΣD²(1 + k·2^{−60})`. With
   `Q* = S'·4^{E_r}/P²`: `4S·4^u ≤ (2T − κ)²2^60 ⟺ 4^{u−γ−E_r} ≤ ρ/Q*`, so `σ' − E_r = ⌊log4(ρ/Q*)⌋`.
2. *Exact and kernel vectors.* Let `ξ_h = X_h·2^{E_r−E_h}/P` and `v_h = z_h·2^{−64−d_h}`. Each `D_h 2^{E_r}/P = ξ_h(1 + δ_h)`,
   `|δ_h| ≤ u` (L8d: no overflow or underflow), so `Q := Σ(D_h 2^{E_r}/P)²` has `(1−u)‖ξ‖ ≤ √Q ≤ (1+u)‖ξ‖`, and `Q ≤ Q* ≤ Q(1 + k·2^{−60})`.
3. *‖v − ξ‖ ≤ A + 2^{−388}.* Unclamped, `z_h ≠ 0`: `|v_h − ξ_h| = |e_h|·2^{−64−d_h} ≤ B·2^{−64−d_m}` (L8a). `z_h = 0`: X_h = 0 (L8b),
   both are 0. Clamped (`E_h − E_r > 400`): `|v_h| < 2^{63−464}` and `|ξ_h| < 2^{−401}`, so `|v_h − ξ_h| < 2^{−400}`; at most k of
   them add `√k·2^{−400} ≤ 2^{−388}`. By the triangle inequality the claim follows, and `2^{−388} < 2^{−38}√s` as `s > 2^{−700}`.
4. *The sum.* `x_h = v_h(1 + δ'_h)`, `|δ'_h| ≤ u` (the conversion of z; the power of two is exact, x normal). Each sum
   on the tree rounds once, so `(1 − u)^n ‖v‖² ≤ s ≤ (1 + u)^n ‖v‖²` (nonnegative terms).
5. *Upper end.* `√Q* ≤ (1 + u)(1 + k·2^{−60})^{1/2} ‖ξ‖` and `‖ξ‖ ≤ ‖v‖ + A + 2^{−388} ≤ √s((1 − u)^{−n} + 2^{−37}) + A`. Each of the
   five roundings of hi loses at most a factor `1 − u`, and `A ≥ B√k·2^{−64−d_m}`, so
   `hi ≥ (√s(1 + η)(1 − u)² + A)²(1 + η)(1 − u)^4`. The two upper inequalities give `hi ≥ (1 + u)² Q*`.
6. *Lower end.* Likewise `‖ξ‖ ≥ √s((1 + u)^{−n} − 2^{−37}) − A`, which is positive (it is at least
   `fl(r(1 − η)) − A > 0` by the lower inner inequality), and `lo ≤ (√s(1 − η)(1 + u)² − A)²(1 − η)(1 + u)^4`, so
   `lo ≤ (1 − u)² Q*`.
7. *The two floors.* `c(t) := fl(ρ_d/t)` lies in `[ρ/t·(1 − u)², ρ/t·(1 + u)²]`. If `f(hi) = j`, then
   `ρ/Q* ≥ (1 + u)² ρ/hi ≥ c(hi) ≥ 4^j`. If `f(lo) = j`, then `ρ/Q* ≤ (1 − u)² ρ/lo ≤ c(lo) < 4^{j+1}`. So
   `⌊log4(ρ/Q*)⌋ = j`, and by step 1, `σ' = j + E_r`.
8. *Range.* `hi > 2^{−701}`, so `f(hi) ≤ ⌊log4(ρ_max 2^702)⌋`; `lo < 2^{−1000}` (or `lo = 0`, `ρ_d/lo = +∞`, f = 512) would give
   `f(lo) ≥ ⌊log4(ρ_min 2^999)⌋`, which is larger for every N and k (`cert_to_pack_interval`). So `f(lo) = f(hi)` implies
   `lo ≥ 2^{−1000}`, and every quantity in steps 4–7 is a normal number, where the relative bounds hold. ∎

If every z of the row is 0, every X is 0 (L8b), D = 0, and §3.2 step 1 gives σ' = 0.

**Claim L8d (element).** Under L8c's setting, with σ' the row's shift and `t = max(−100, min(100, σ' − E))`,
`y = fma(fl(X), 2^t, 1.5·2^52)` equals `1.5·2^52 + a'`, `a' = RN(D·2^{σ'})` (ties to even, §3.3). Then
`a' = (y's significand mod 2^32) − 2^32·[bit 51 of y's significand is 0]`.

*Proof.*
- For `1 ≤ |X| < 2^63` and `E ∈ [−960, 1022]`, `|X|·2^{−E} ∈ [2^{−1022}, 2^{1023})`: normal, so RN53 commutes with the power of two and
  `D·2^{σ'} = fl(X)·2^{σ'−E}` exactly.
- `|a'| ≤ T` (L1b), so `|fl(X)·2^t| ≤ T + 1/2 < 2^{32}`. The fma's exact value lies in `[2^52, 2^53)`, where binary64 holds exactly
  the integers. It rounds once, to even, and `1.5·2^52` is even, so `y − 1.5·2^52 = RN(fl(X)·2^t)`.
- The clamp: if `σ' − E < −100`, `|X·2^{σ'−E}| < 2^{63−101}` and `|X·2^{−100}| < 2^{−37}`: both round to 0. If `σ' − E > 100` and
  X ≠ 0, then `|fl(X)·2^{σ'−E}| ≥ 2^{100} > T + 1/2`, a contradiction; so X = 0 and both give 0.
- y's significand field is `2^51 + a'`, which lies in `(2^51 − 2^32, 2^51 + 2^32)`: bit 51 is set iff `a' ≥ 0`. ∎

**Corollary L8e.** K6 (L8a–d, with R7 for X) and the exact path K6X (K5's decode, §3.2's rule, the pack emitter) give
the same σ', flag and residues for every row K6 decides. So which rows K6 decides, η within the inequalities, `E_r`,
the summation tree and the thread count cannot be seen in the bytes, and a reader's product gets today's bits; its
error bound is L3's.

**Claim L8f (the exact sum, K6S, DESIGN §6j "Small N", N ≤ 6).** Let `v_h = X_h·2^{−d_h}`, `d_h = min(E_h − E_r, 400)`, s the
binary64 sum of the `v_h²` (one fma each) along a tree of depth δ ≤ 2^16 + 64, `ρ4 = fl((2T − κ)²)/4`, η = 2^-34, and
`f(t) = ⌊log4 fl(ρ4 / fl(s·t))⌋`. If `s ≠ 0`, `f(1 − η) = f(1 + η) = f` and `f ≤ 250`, then `σ' = E_r + f`. `s = 0` iff every X is 0.

*Proof.*
1. *Exact products.* X is one double (R9) and `1 ≤ |X| < 2^48` unless 0, so v_h is exact and `v_h² ∈ [2^-800, 2^96]`: no
   underflow, s finite, and s = 0 only for a zero row. Unclamped, `v_h = D_h 2^{E_r}` (L8d: D neither overflows nor underflows).
2. *The rule.* With `S' = S·4^γ·2^-60` (L8c step 1), `4S·4^u ≤ (2T − κ)²·2^60 ⟺ S'·4^{σ'} ≤ (2T − κ)²/4`. So
   `σ' − E_r = ⌊log4(((2T − κ)²/4)/Q*)⌋` with `Q* = S'·4^{E_r}`, and `Q ≤ Q* ≤ Q(1 + k·2^-60)`, `Q = Σ (D_h 2^{E_r})²`.
3. *Clamped elements* (`E_h − E_r > 400`): `|v_h|` and `|D_h 2^{E_r}|` are below `2^{48 − 400}`; k of them change the norm by less
   than 2^-340. As `f ≤ 250` and `(2T − κ)/2 > T/2 ≥ 2^6`, `√s ≥ 2^{−251 + 6 − 1}`, so the change is below `2^-38 √s`.
4. *Rounding.* `(1 − u)^{δ+1} Σv² ≤ s ≤ (1 + u)^{δ+1} Σv²`. η covers this, step 3, `k·2^-60`, and the roundings of `s(1 ± η)`, ρ4, and
   the division (`cert_to_pack_small`, exact rationals), so L8c step 7 gives the floor.
5. *The element.* a' = fma(X, 2^{f − d}, 1.5·2^52): a clamped one has `|X 2^{f − 400}| < 2^{48 + 250 − 400} < 1/2` and a' = 0 on
   both paths; an unclamped one is L8d's. ∎

**Claim L8g (the scale pass in 32 bits, K6S).** Let `w32_l = round(2^32 q'_l / p_l)`, `z32 = Σ w32_l W_l mod 2^32` (signed),
`B32 = max(Σ_{e>0} e_l p_l, Σ_{e<0} |e_l| p_l)`, `e_l = w32_l − 2^32 q'_l / p_l`, `x_h = fl32(z32_h)·2^{−32 − min(E_h − E_r, 40)}`, s the sum of the
`x_h²`, in binary32 in each of 256 threads (at most `4⌈k/1024⌉` terms) and then in binary64, `A = (B32 + 1)(⌊√k⌋ + 1)·2^-32`, and
`η = (4⌈k/1024⌉ + 16)·2^-24`. If `s > 2^-40`, `lo = √s(1 − η) − A > 0`, `hi = √s(1 + η) + A`, and
`⌊log4(ρ/lo²)⌋ = ⌊log4(ρ/hi²)⌋ = f` (ρ of L8c, all in binary64), then `σ' = E_r + f`.

*Proof.* Let `ξ_h = X_h 2^{E_r − E_h}/P` as in L8c.
1. *One element.* `Σ w32_l W_l = 2^32 (X/P + n) + e`, `|e| ≤ B32`, as in L8a. If z32 does not wrap, `|z32 − 2^32 X/P| ≤ B32`. If it wraps
   (possible at N = 6, where `2^31 − 2^32 T²/P = 88 < B32`), then |z32| is the reflection of `2^32 |X|/P + |e|` at 2^31, and
   `2^32 |X|/P ≤ 2^31`, so `| |z32| − 2^32 |X|/P | ≤ |e|` still holds. Only squares enter s.
2. *The norm.* Up to the conversion's rounding, `| |x_h| − |ξ_h| | ≤ B32·2^-32` for `E_h − E_r ≤ 40`, and both are below 2^-41 otherwise. So
   the two norms differ by at most `√k (B32 + 1)·2^-32 ≤ A`.
3. *The sum.* x_h² has the conversion's error twice and one fma rounding per term; `n = 4⌈k/1024⌉ + 3` factors `1 ± 2^-24`, and then
   L8c's binary64 tree. A square below 2^-126 loses at most 2^-149 in all of k ≤ 2^24 terms: below 2^-85 s, as s > 2^-40. So √s is
   the norm up to a factor `1 ± η/2 (1 + 2^-7)`, and the rest of η, at least `2^-22`, covers the binary64 roundings,
   `k·2^-60` in Q*, and those of ρ/lo² and ρ/hi² (`cert_to_pack_small`). L8c steps 5 to 7 then give the floor. ∎

A row that L8g decides is decided by L8f too: its Q* is at least a relative 2^-22 away from a step, more than L8f's interval,
and `s > 2^-40` gives `f < 250`. So which rows take the exact sum cannot be seen in the marks either.

---

## R. Realization lemmas (DESIGN §2, §3.2, §3.4–§3.6)

These are the integer facts between L1–L4 and the device. `spec/params.py` certifies them at
the real parameters and the TLA+ models check them at toy widths. They are proved here for all
widths (issue #12).

**R1 (κ, DESIGN §3.2).** `c = isqrt(k)`, `κ = c + [c² < k]` equals `⌈√k⌉`.

**R2 (u by one compare, DESIGN §3.2).** Let `A = c·S` and `B = R·2^F` be positive integers, and
`ĉ = ⌊(bitlen B − bitlen A + 1)/2⌋` (an arithmetic shift).
- Then `A·4^{ĉ−1} ≤ B < A·4^{ĉ+1}`, so the largest u is `Rule(ĉ) ? ĉ : ĉ − 1`.
- *Proof.* `2^{a−1} ≤ A < 2^a`, `2^{b−1} ≤ B < 2^b`, and `b − a ≤ 2ĉ ≤ b − a + 1`. ∎

**R3 (S width, DESIGN §3.2).** With F = 60 and `max|x_h| < 2` (the upper half of the row
exponent), each term is `≤ 2⁶²`, so `S < 2¹²⁸` for `k < 2⁶⁶`.

**R4 (SMod, DESIGN §3.4).** `SMod(x, p) = r` if `r < ⌈p/2⌉`, else `r − p`, where
`r = x mod p ∈ [0, p)`.
- `SMod(x, p) ≡ x`, and it lies in `[−⌊p/2⌋, ⌈p/2⌉ − 1] ⊆ [−128, 127]` for p ≤ 256.
- So `−128·127 ≤ r·s ≤ 128²`.
- `SMod((μ mod p)(2^ε mod p), p) = SMod(μ·2^ε, p)`.
- For odd p, `SMod(−x, p) = −SMod(x, p)`; for p = 256 the two agree as bytes.
- The byte-weight sum `Σ b_i (2^{8i} mod p)` is `≡ X` and `≤ n·255²`.

**R5 (multiply-high reductions, DESIGN §3.4.1, §3.5, §3.6).** Let `m = ⌈D/p⌉` and
`e = mp − D < p`.
- If `s·e < D`, then `⌊s·m/D⌋ = ⌊s/p⌋`.
  - *Proof.* Write `s = pq + r`. Multiplying by p: `qD ≤ sm` and
    `p·sm = sD + se < sD + D ≤ p(q+1)D`. ∎
- Instances (each is the reduction the device code uses):
  - `mod_p_bytes32` (the packs): `D = 2³²`, `s < 2²⁴`, `p ≤ 256`.
  - The CRT digit `(q·W) mod p` (`crt_step`, `mod_p_small32`): `q·W < 2¹⁶`, so
    `mod_p_bytes32` applies.
  - The epilogue's `umulhi64` before DESIGN v1.30 (R8 replaced it): `D = 2⁶⁴`, `n = v + p⌈2³¹/p⌉ < 2³²`, giving `v mod p`, because
    p divides the bias.
    - On every reachable epilogue input this hypothesis holds (with R6's range, since
      `bias ≤ 2³¹ + p − 1`).
    - The same `umulhi64` reduces the residue map's `r·(2^ε mod p)`, with both factors `< p`.
- The device's 64-bit `umulhi` is built from 32-bit pieces (`src/device/modp.hpp`). That
  decomposition is not modelled; Lean models `⌊n·m/2⁶⁴⌋` directly.

**R8 (the epilogue's pair reduction, DESIGN §3.5 v1.30).** Let p be odd, `128 < p < 256`, `c = 256 − p`, `g = −p⁻¹ mod 2³²`,
`B = βp`, and let v be an integer with `0 ≤ B − v` and `B − v + 255c·2¹⁶ < 2³²`. With `f = (v g + β) mod 2³²` and its bytes
`b3 = ⌊f/2²⁴⌋`, `b2 = ⌊f/2¹⁶⌋ mod 256`, let `t = ⌊f/2¹⁶⌋ − c·b3`. Then `0 ≤ t < 2¹⁶`, `k := ⌊t/256⌋` is in `[0, p)`, and
`k ≡ v·2⁻³² (mod p)`.
- *Proof.* Put `n = B − v`. Then `f ≡ p⁻¹n (mod 2³²)`, so `p f = κ·2³² + n` for an integer κ, and `0 ≤ κ < p` because `f < 2³²` and
  `0 ≤ n < 2³²`. Modulo p, `κ·2³² ≡ −n ≡ v`. It remains to show `⌊t/256⌋ = κ`. Here `t = 256b3 + b2 − c b3 = p b3 + b2 ≥ 0`.
  - *Upper side.* `f ≥ 2²⁴b3 + 2¹⁶b2`, so `2²⁴t = 2²⁴p b3 + 2²⁴b2 = p(2²⁴b3 + 2¹⁶b2) + c·2¹⁶b2 ≤ p f + 255c·2¹⁶ = κ2³² + n + 255c·2¹⁶
    < (κ + 1)2³²`, so `t < 256(κ + 1)`, which is also ≤ 2¹⁶.
  - *Lower side.* `f ≥ κ2³²/p`. If `b3 > ⌊256κ/p⌋`, then `t ≥ p b3 > 256κ`. Otherwise `b3 = ⌊256κ/p⌋`; with `ρ = 256κ − p b3 ∈ [0, p)`,
    `b2 ≥ ⌊256ρ/p⌋ ≥ ρ`, so `t ≥ p b3 + ρ = 256κ`. ∎
- Two values share one multiply: the two t are the 16-bit halves of `a − c·h` with a the halves of the f and h their top bytes. As
  integers `a − c·h = t₀ + 2¹⁶t₁` with both t in `[0, 2¹⁶)`, so the word arithmetic mod 2³² gives them without a borrow.
- **CRT digit.** `q'_l = q_l J_l mod p_l` and `Ŵ_l ≡ J_l⁻¹W_l` give `(q'_l Ŵ_l) mod p_l = (q_l W_l) mod p_l`: K5's digit is the one of L2.
- Hand proof, not in Lean. `cert_pair_epilogue` checks the hypotheses for all 19 odd moduli and `cert_crt_y_reduction` the digit;
  `tests/test_mod_exhaustive.cpp` runs the device's code on every reachable v.

**R6 (the CRT word, DESIGN §2, §3.6).** Let `R_l = ∏_{j≥l} p_j`.
- **Peak bound.** `R_l | x_l`, so `x_l ≤ P − R_l` and `x'_l ≤ (P − R_l) + M_l(p_l − 1)`.
  - This is `crt_peak_exact`. It is attained: choose `W_j = (P − R_l) mod p_j` for j < l and
    `W_l = (p_l − 1)M_l mod p_l`.
- **No exact hit.** `x'_l = P` never occurs: it would force `p_l | M_l y_l`, hence `y_l = 0`
  and `x_l = P`. So `≥` and `>` agree.
- **Centring.**
  - **Word form** (DESIGN §3.6 and `CRTRealization`): on an unsigned `L_w`-bit word with
    `2P ≤ 2^{L_w}`, centring by a wrapped subtraction gives a word that, read as two's
    complement, is z.
    - Its sign bit is set exactly when the subtraction is taken. The subtraction's borrow-out
      is then 1, since `x < P`.
    - Borrows themselves are not modelled.
  - **Sign-magnitude form the device computes** (`crt_finish`: `neg = x > H`,
    `|z| = neg ? P − x : x`): this is z.
- **The design instance (the 20 moduli of DESIGN §2).** Pairwise coprime, P even,
  `T ≥ 180` for N ≥ 2.
  - L32 is the least limb count with `2P ≤ 2^{32·L32}`.
  - The exact peak is `≥ 2^{32(L32−1)}`, so every limb is needed.
  - The epilogue range at `K_c' = 131008` is
    `[−2129666048, (p − 1) + 2146435072] ⊆ int32`.
    - It is tight at p = 256. Odd p have the narrower `±⌊p/2⌋²·K_c'`.
  - The multipliers `q_l = M_l⁻¹ mod p_l` satisfy `M_l q_l ≡ 1` for every N ≤ 20.

**R7 (X from the fixed point, DESIGN §6j).** Let `z = 2^64 X/P + e`, `|e| ≤ B`, `|X| ≤ T²` (L8a), `W_0 = X mod 256`,
`W_1 = X mod 255`, and `D = ⌈BP/2^64⌉` (1 for N ≤ 6, 2 for N = 7, 242 for N = 8; `cert_to_pack_fixed`).
- `X0 = ⌊zP/2^64⌋` is `umulhi64(z mod 2^64, P) − P·[z < 0]`, and `Δ = X − X0` satisfies `|Δ| ≤ D`: `X0 ≤ X + eP/2^64 < X0 + 1`.
- `u = (W_0 − X0) mod 256` equals `Δ mod 256`, since `p_0 = 256`. Write `Δ = u + 256 j`. As `256 ≡ 1 (mod 255)`,
  `j ≡ W_1 − X0 − u (mod 255)`.
- If `D ≤ 257`, then `−2 ≤ j ≤ 1`: `j ≥ (−D − 255)/256 ≥ −2` and `j ≤ D/256`. The window `[−2, 252]` holds 255 consecutive
  integers, so `j = ((W_1 − X0 − u + 2) mod 255) − 2`.
- With `h = X0 mod 2^64`: `|X0| ≤ T² + D < 2^63`, so bit 63 of h is `[X0 < 0]`; the bytes of h sum to `h mod 255`, and
  `2^64 ≡ 1 (mod 255)`, so `s = Σ bytes(h) − bit63(h) ≡ X0 (mod 255)`, with `0 ≤ s ≤ 2040`.
- `v = W_1 + 2552 − s − u ∈ [257, 2806]`, and `2552 = 10·255 + 2`, so `v ≡ W_1 − X0 − u + 2 (mod 255)`. For `0 ≤ v < 65535`,
  `v mod 255 = v − 255·⌊(257v + 257)/2^16⌋`: with `v = 255q + r`, `257(v + 1) = 65536q + (257(r + 1) − q)` and
  `0 < 257(r + 1) − q < 65536` for `q ≤ 256`, `r ≤ 254`.
- `X = X0 + u + 256 j` computed mod 2^64 is X read as a signed word, since `|X| < 2^63`. ∎

**R9 (X in one double, K6S, N ≤ 6).** Let `w_l = round(2^F q'_l / p_l)` (`q'_l` and the stored byte W_l as in L8a) and `z = Σ w_l W_l mod 2^F`, signed. As in L8a,
`z P / 2^F = X + ε` with ε in an exact range [lo, hi] (`to_pack_small_constants`), and z does not wrap.
- *N ≤ 4, F = 32* (`P < 2^32`): `X0 = ⌊z P / 2^32⌋` has `X − X0 ∈ [−127, 127]` (99 at N = 4, 1 below); `W_0 = X mod 256`, as p = 256 is stored without a factor (R8), so
  `X − X0 = SMod(W_0 − X0, 256)`. One 32-bit multiply-add per plane, and no residue mod 255.
- *N = 5 (F = 52), N = 6 (F = 64)*: the top 52 bits of `z + 2^{F−1} mod 2^F` are the fraction of a double `φ ∈ [1, 2)` with
  `(φ − 1.5) P = X + ε'`, `|ε'| < 1/2` (0.033 and 0.057: ε and, at F = 64, the 12 bits cut off, `P / 2^52`). The addend
  `1.5·2^52 − 1.5 P` is an integer, hence exact, and `fma(φ, P, 1.5·2^52 − 1.5 P)` lies in [2^52, 2^53), where binary64 holds
  the integers: it is `1.5·2^52 + X`.
- *Residues of a', |a'| ≤ T < 2^24*: for odd p, `q = ⌊(a' m + 2^31) / 2^32⌋`, `m = round(2^32 / p)`, is RN(a' / p), since a' / p is
  at least 1/(2p) from a tie and `|a'|·|m p − 2^32| < 2^31` (N ≤ 6; it fails at N = 7). Then `a' − p q = SMod(a', p)`. ∎

---

## Formalization status

**Done.** All lemmas are machine-checked in `proofs/` (Lean 4.34.1, Mathlib v4.34.1), with no
`sorry`, `admit` or new axioms. Run `tools/check_proofs.sh`. The lemma-to-theorem map and
modelling choices are in `proofs/NOTES.md`.
- **Capstones.**
  - `emulated_product_exact` chains L1c + L4 + L2c.
  - `Residue.emulated_product_exact_smod` feeds it the SMod residues the device stores.
  - `Moduli.emulated_product_exact_design` instantiates it at the 20 moduli, K_c' = 131008
    and int32 saturation.
  - `Moduli.emulated_product_exact_shipped` does the same with the multipliers `q_l`
    checked in Lean.
- **Algorithm level only.** The capstones are stated at the algorithm level: the mathematical
  mod in the epilogue, and the CRT word as a natural number.
  - R5–R6 prove each machine-word realization step separately: the reductions, the
    epilogue's Barrett form from before DESIGN v1.30 on every reachable input, the centring
    forms, and no wrap. The epilogue's present form is R8, a hand proof outside Lean.
  - They are not composed into one statement about the kernel.
- **[v1.19]** L3c (the ν form, its NORMWISE / ELEMENTWISE / ABSOLUTE compositions with the
  final rounding, and the native chain's γ_k) and L7 were added for NOTES-C1 stage 3 (IR5).
  - L7 includes L7a, `kseg_compose`, `kseg_rows`, L7c (1)–(4) and (7), and the exact half of
    L7d.
- **[issue #12]** Added:
  - the realization lemmas R1–R6;
  - L7c (2)'s ELEMENTWISE and ABSOLUTE forms and (7) without the normal-range hypothesis;
  - L5 (a, c, d's exact half);
  - L6 (a–c).

Still taken as hypotheses:
- the IEEE rounding properties (of the final conversion, `|fl(y) − y| ≤ u|fl(y)|` or
  `≤ u|y|`, and of an addition, `|fl(a + b) − (a + b)| ≤ u|a + b|`);
- the floating-point evaluation of the requests (L5d's `1 ± 2^{−19}`, L7d's `t′`, ρ̂_S), which
  `params.py` certifies;
- the machine-level details of the realization that R5–R6 do not model:
  - the 32-bit decomposition of `umulhi64`;
  - the limb carry and borrow chains (TLA+ `CRTRealization`);
  - the composition of the pack path (byte weights → reduction → SMod → sign) into a single
    "emitted byte = SMod(a', p)" statement.

- **[v1.26] L8, R7, and R9 (DESIGN §6j) are hand proofs only, not in Lean.** `params.py` checks their real-width
  instances (`cert_to_pack_fixed`, `cert_to_pack_interval`: the margin, B, D, the zero values of L8b, the four
  inequalities of L8c, the range facts of L8c step 8 and L8d), and `spec/to_pack.py` is tested against the oracle
  (`spec/test_to_pack.py`, test (15)). L8c also takes as hypotheses the IEEE properties of one rounding (relative error
  ≤ u for a normal result; a correctly rounded `sqrt` and int64-to-binary64 conversion) and the bound
  `(1 ± u)^n` on a sum of nonnegative terms along a tree of depth n − 3; its exact-rational inequalities are what
  the certificate evaluates. The tests also check L8c's conclusion row by row, in exact rationals: on every row K6
  decides, and on sums s placed where `√s` is just above A, `[lo, hi]` must hold every Q* that steps 3 to 6 allow for
  the computed s; each x must be `fl(z)·2^{−64−d}` with d ≤ 400 and x² normal; and s > 2^-700. So a weaker η or
  absolute term fails a test, not only the certificate.

The following are now proved instead of assumed (R4, R5, R6):
- the residue map's int8 range;
- the facts about the 20 concrete moduli;
- the multipliers `q_l`.

## Formalization plan (as written before the proofs)

| Lemma | Lean statement sketch | Main Mathlib ingredients |
|---|---|---|
| L1a/b/c | `∀ a : Fin k → ℚ, a ≠ 0 → ‖q(a·2^σ)‖² ≤ T²` (and the CRT corollary) | `Int.ceil`, `Nat.sqrt`, Cauchy–Schwarz on `Finset` sums, triangle inequality |
| L1d | `2^{-σ} < 2‖a‖s/(T−κ/2)` | real `Real.sqrt`, maximality of u (`Nat.find`/`Int` greatest) |
| L2 | running-sum bounds, congruence, exact recovery | `Int.ModEq`, Chinese remainder for pairwise coprime moduli |
| L3 | ℓ1 and normwise bounds, final rounding as a hypothesis `|fl x − x| ≤ u|fl x|` | `Finset.sum` algebra, `abs_sub` lemmas |
| L4 | chunk sums, carry by induction | `Finset.sum_partition`/`sum_biUnion`, `Int.emod` lemmas |
| L8, R7 (v1.26, not started) | `z = 2^64 X/P + e`, `|e| ≤ B`; X from z and two residues; the interval brackets Q*; the fma gives a' | `Int.ModEq`, `Int.emod`, the floating-point hypotheses of L3 for the steps of L8c |

The floating-point rounding of the final result appears only as a stated hypothesis in L3.
Everything else is exact arithmetic over ℤ, ℚ or ℝ.
