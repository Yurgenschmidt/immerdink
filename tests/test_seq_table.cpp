// Issue 21 / R2: the per-device-class instruction-sequence defaults of src/host/seq_config.hpp, checked without CUDA (the header is CUDA-free).
// sm_90 (H100, H200) = E1 + Q1 + F1 + the binary64-limb CRT + klwarp + klload + k5fin + klf64 + kllong + O1 + fq + klcs + k5ro + kff64 + kfaff = 65471 (R2: 13, R4: 173, R5: 189, issue 21 2026-11-08: 447, 2026-11-12: 8127, 2026-11-13: 16319, then 65471; klshape stays off); sm_89 (RTX 4090) = E1 = 1; sm_120 and every class
// not listed = 0 (the limb CRT is slower on 1/64-rate FP64 cards). With IMMERDINK_SEQ_TWINS=OFF (IMD_NO_SEQ_TWINS) the F1 bit is not a supported set and a class
// default is masked to what the build can run. Also the forcing rules: the hooks force any combination of the bits 1 2 4 16 32 64 and 128 + F1 (a forced set has no limb-CRT bit; Q1 needs E1), and the K5 hook's
// three states (-1 follow the set, 0 integer, 1 limb) pick the CRT variant. CPU only.
#include <cstdio>

#include "seq_config.hpp"

namespace {
int failures = 0;
#define CHECK(x)                                                         \
  do {                                                                   \
    if (!(x)) {                                                          \
      std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x);         \
      ++failures;                                                        \
    }                                                                    \
  } while (0)
// the classes that carry the sm_90 set: H100 / H200, and B200 (issue 109)
bool sm90_set(const imd::detail::SeqClass& c) { return (c.cc_major == 9 || c.cc_major == 10) && c.cc_minor == 0; }
}  // namespace

int main() {
  using namespace imd::detail;
#ifdef IMD_NO_SEQ_TWINS
  CHECK(seq_default_for(9, 0) == (kSeqEmit | kSeqLimbCrt));   // 9: F1, klwarp, klload and k5fin are not compiled
  CHECK(!seq_valid(kSeqFinish) && !seq_valid(3) && seq_valid(kSeqEmit) && seq_valid(0));
#else
  CHECK(seq_default_for(9, 0) == 65471);
  CHECK(seq_default_for(9, 0) == (kSeqEmit | kSeqQuant | kSeqFinish | kSeqLimbCrt | kSeqKlWarp | kSeqKlLoad | kSeqK5Fin | kSeqKlF64 | kSeqKlLong | kSeqOffset | kSeqFloatQ | kSeqKlCs | kSeqK5Ro | kSeqKfF64 | kSeqKfAff));
  CHECK((seq_default_for(9, 0) & kSeqKlShape) == 0);   // klshape (slower) stays off; klwarp is on since R5 (docs/NOTES-26.md)
  CHECK((seq_default_for(9, 0) & kSeqQuant) != 0 && seq_valid(seq_default_for(9, 0) & ~kSeqLimbCrt));   // Q1 + klf64 on sm_90 since 2026-11-08; the row minus the limb-CRT bit is a forceable set (its twin, 8119)
  // every combination of the bits 1, 2, 4, 16, 32, 64 (issue 23: the KL cuts are independent of the emitter set) is a set unless Q1 lacks E1; with 128 (k5fin) it needs F1 too
  for (int b = 0; b < 256; ++b) {
    const bool bit8 = (b & kSeqLimbCrt) != 0;
    CHECK(seq_valid(b) == (!bit8 && ((b & kSeqQuant) == 0 || (b & kSeqEmit) != 0) && ((b & kSeqK5Fin) == 0 || (b & kSeqFinish) != 0)));
  }
  // issue 23, k5fin = 128: a set needs F1 (its kernels are F1 kernels); no class row carries it (default OFF until a device class has measured it)
  CHECK(!seq_valid(kSeqK5Fin) && !seq_valid(kSeqK5Fin | kSeqEmit) && !seq_valid(kSeqK5Fin | kSeqQuant | kSeqEmit));
  CHECK(seq_valid(kSeqK5Fin | kSeqFinish) && seq_valid(kSeqK5Fin | kSeqFinish | kSeqEmit) && seq_valid(kSeqK5Fin | 7) && seq_valid(132) && seq_valid(133) && seq_valid(135));
  CHECK(!seq_valid(kSeqK5Fin | kSeqLimbCrt | kSeqFinish) && !seq_valid(256) && !seq_valid(kSeqK5Fin | 2));
  CHECK(seq_effective(13, 133) == 133 && seq_effective(13, 132) == 132 && seq_effective(13 | kSeqK5Fin, -1) == (13 | kSeqK5Fin));
  CHECK(!seq_limb_crt(seq_effective(13, 133), -1) && seq_limb_crt(seq_effective(13, 133), 1));   // a forced 133 runs the integer CRT unless the K5 hook forces limbs
#endif
  CHECK(!seq_valid(kSeqK5Fin) && !seq_valid(kSeqK5Fin | kSeqLimbCrt));   // (in any build: bit 128 alone is not a set)
  CHECK(seq_default_for(8, 9) == 1);                          // RTX 4090: E1 only, no FP64-pipe set
  CHECK(seq_default_for(12, 0) == 0);                         // Blackwell sm_120: the baseline
  CHECK(seq_default_for(10, 0) == seq_default_for(9, 0));    // B200: the sm_90 set (issue 109, predicted, not measured)
  CHECK(seq_default_for(10, 3) == 0 && seq_default_for(10, 1) == 0 && seq_default_for(11, 0) == 0);   // B300, Thor: the baseline (FP64 rate)
  CHECK(seq_default_for(8, 0) == 0 && seq_default_for(8, 6) == 0 && seq_default_for(7, 5) == 0 && seq_default_for(0, 0) == 0);
  for (const SeqClass& c : kSeqClasses) {                     // no row but sm_90 carries the limb CRT, Q1 or klf64
    CHECK(((c.bits & (kSeqQuant | kSeqKlF64)) != 0) == sm90_set(c));
    CHECK(((c.bits & kSeqLimbCrt) != 0) == sm90_set(c));
    CHECK(((c.bits & (kSeqKlLoad | kSeqK5Fin)) != 0) == sm90_set(c));   // klwarp + klload + k5fin only on sm_90 (R4, R5); klshape in no row
    CHECK((c.bits & kSeqKlShape) == 0);
    CHECK(((c.bits & kSeqKlWarp) != 0) == sm90_set(c));   // klwarp in the sm_90 row only
    CHECK(sm90_set(c) || c.bits < 16);
  }
  // the KL bits (issue 23): values, independence from the other bits, the kernel's template value and the launch shape
  CHECK(kSeqKlWarp == 16 && kSeqKlLoad == 32 && kSeqKlShape == 64 && kSeqKl == 112);
  CHECK((kSeqKl & 15) == 0 && (kSeqKl & 128) == 0);
  CHECK(seq_kl_kb(0) == 0 && seq_kl_kb(kSeqKlWarp) == 1 && seq_kl_kb(kSeqKlLoad) == 2 && seq_kl_kb(kSeqKlWarp | kSeqKlLoad) == 3);
  CHECK(seq_kl_kb(kSeqKlShape) == 0 && seq_kl_kb(7) == 0 && seq_kl_kb(13) == 0);
  // klf64 (review 2026-11-08): valid only with klwarp; Kb bit 2 (instances 5 and 7)
  CHECK(!seq_valid(kSeqKlF64 | 1) && seq_kl_kb(kSeqKlF64) == 0);
#ifndef IMD_NO_SEQ_TWINS   // (a build without the twins refuses every KL bit)
  CHECK(seq_valid(kSeqKlF64 | kSeqKlWarp));
#endif
  CHECK(seq_kl_kb(kSeqKlF64 | kSeqKlWarp) == 5 && seq_kl_kb(kSeqKlF64 | kSeqKlWarp | kSeqKlLoad) == 7);
  CHECK(seq_kl_shape(kSeqKlShape) && !seq_kl_shape(kSeqKlWarp | kSeqKlLoad | 7) && !seq_kl_shape(13));
  // kllong (issue 21, task 15): bit 512, the direct loads for nc > 2 (klload covers nc <= 2); never in seq_kl_kb (the host sets Kb bit 1 per operand)
  CHECK(kSeqKlLong == 512 && (kSeqKl & kSeqKlLong) == 0 && seq_kl_kb(kSeqKlLong) == 0 && seq_kl_kb(kSeqKlLong | kSeqKlWarp) == 1);
  CHECK(seq_kl_direct(kSeqKlLoad, 1) && seq_kl_direct(kSeqKlLoad, 2) && !seq_kl_direct(kSeqKlLoad, 3) && !seq_kl_direct(kSeqKlLong, 2) &&
        seq_kl_direct(kSeqKlLong, 3) && seq_kl_direct(kSeqKlLong, 98) && !seq_kl_direct(447, 8) && seq_kl_direct(447, 2));
  for (const SeqClass& c : kSeqClasses) CHECK((c.bits & kSeqKlLong) == 0 || sm90_set(c));   // on in the sm_90 row only (k15e, 2026-11-12)
  CHECK(seq_pack_s(kSeqKlWarp | kSeqKlLoad | kSeqKlShape, 2) == 0 && seq_pack_s(kSeqEmit | kSeqKl, 2) == 1 && seq_pack_s(kSeqEmit | kSeqQuant | kSeqKl, 2) == 3);
  // O1 (issue 21, task 17): bit 1024, emitter S bit 4 at W = 2 only (5 = E1 + O1, 7 = E1 + Q1 + O1); nothing without E1; W = 3 runs E1 / E1 + nothing
  CHECK(kSeqOffset == 1024 && (kSeqOffset & (kSeqKl | kSeqKlF64 | kSeqKlLong | kSeqK5Fin | 15)) == 0);
  CHECK(seq_pack_s(kSeqEmit | kSeqOffset, 2) == 5 && seq_pack_s(kSeqEmit | kSeqQuant | kSeqOffset, 2) == 7 && seq_pack_s(kSeqEmit | kSeqOffset, 3) == 1 &&
        seq_pack_s(kSeqEmit | kSeqQuant | kSeqOffset, 3) == 1 && seq_pack_s(kSeqOffset, 2) == 0 && seq_pack_s(447 | kSeqOffset, 2) == 7);
  CHECK(seq_kl_kb(kSeqOffset) == 0 && seq_kl_kb(447 | kSeqOffset) == seq_kl_kb(447) && !seq_kl_direct(kSeqOffset, 8));
  for (const SeqClass& c : kSeqClasses) CHECK((c.bits & kSeqOffset) == 0 || sm90_set(c));   // on in the sm_90 row only (k15e, 2026-11-12)
  // fq (issue 21, task 18): bit 2048, emitter S bit 8 on top of O1 at W = 2 only (13 = E1 + O1 + fq, 15 = E1 + Q1 + O1 + fq); nothing without O1
  CHECK(kSeqFloatQ == 2048 && (kSeqFloatQ & (kSeqKl | kSeqKlF64 | kSeqKlLong | kSeqK5Fin | kSeqOffset | 15)) == 0);
  CHECK(seq_pack_s(kSeqEmit | kSeqOffset | kSeqFloatQ, 2) == 13 && seq_pack_s(kSeqEmit | kSeqQuant | kSeqOffset | kSeqFloatQ, 2) == 15 &&
        seq_pack_s(kSeqEmit | kSeqOffset | kSeqFloatQ, 3) == 1 && seq_pack_s(kSeqEmit | kSeqFloatQ, 2) == 1 && seq_pack_s(kSeqFloatQ, 2) == 0 &&
        seq_pack_s(447 | kSeqOffset | kSeqFloatQ, 2) == 15);
  CHECK(seq_kl_kb(kSeqFloatQ) == 0 && seq_kl_kb(447 | kSeqOffset | kSeqFloatQ) == seq_kl_kb(447) && !seq_kl_direct(kSeqFloatQ, 8));
  for (const SeqClass& c : kSeqClasses) CHECK((c.bits & kSeqFloatQ) == 0 || sm90_set(c));   // on in the sm_90 row only (k15e, 2026-11-12)
  // klcs (issue 21, task 20): bit 4096, Kb bit 8 (the launch keeps it on Kb 7 only); no emitter or direct-load effect; no dependency
  CHECK(kSeqKlCs == 4096 && (kSeqKlCs & (kSeqKl | kSeqKlF64 | kSeqKlLong | kSeqK5Fin | kSeqOffset | kSeqFloatQ | 15)) == 0);
  CHECK(seq_kl_kb(kSeqKlCs) == 8 && seq_kl_kb(4023 | kSeqKlCs) == (seq_kl_kb(4023) | 8) && seq_kl_kb(4023) == 7);
  CHECK(seq_pack_s(4023 | kSeqKlCs, 2) == seq_pack_s(4023, 2) && !seq_kl_direct(kSeqKlCs, 8) && seq_kl_direct(4023 | kSeqKlCs, 8));
  CHECK(!seq_valid(65536) && !seq_valid(65536 | 4023));   // beyond the 16 bits (16384 kff64 and 32768 kfaff are sets since task 28)
  CHECK(seq_valid(16384 | 4023) && seq_valid(32768 | 8192 | 4023) && !seq_valid(16384 | 8192));
#ifndef IMD_NO_SEQ_TWINS
  CHECK(seq_valid(kSeqKlCs) && seq_valid(4023 | kSeqKlCs));
#else
  CHECK(!seq_valid(kSeqKlCs));
#endif
  for (const SeqClass& c : kSeqClasses) CHECK((c.bits & kSeqKlCs) == 0 || sm90_set(c));   // on in the sm_90 row only (k15e, 2026-11-12)
  // k5ro (issue 21, the K5 exact FP64 finish): bit 8192, needs k5fin (so F1) and nothing else; no pack / KL effect; on in the sm_90 row only (k17, 2026-11-13)
  CHECK(kSeqK5Ro == 8192 && (kSeqK5Ro & (kSeqKl | kSeqKlF64 | kSeqKlLong | kSeqK5Fin | kSeqOffset | kSeqFloatQ | kSeqKlCs | 15)) == 0);
  CHECK(seq_kl_kb(8127 | kSeqK5Ro) == seq_kl_kb(8127) && seq_pack_s(8127 | kSeqK5Ro, 2) == seq_pack_s(8127, 2) && !seq_valid(kSeqK5Ro) && !seq_valid(kSeqK5Ro | 4));
#ifndef IMD_NO_SEQ_TWINS
  CHECK(seq_valid(kSeqK5Ro | 133) && seq_valid(kSeqK5Ro | 4023) && seq_valid(kSeqK5Ro | 8119));
  for (int b = 0; b < 8192; ++b) CHECK(seq_valid(b | kSeqK5Ro) == ((b & kSeqK5Fin) != 0 && seq_valid(b)));   // k5ro needs k5fin and nothing else
#else
  CHECK(!seq_valid(kSeqK5Ro | 133));
#endif
  for (const SeqClass& c : kSeqClasses) CHECK((c.bits & kSeqK5Ro) == 0 || sm90_set(c));
#ifndef IMD_NO_SEQ_TWINS   // (seq_effective masks a forced set to the supported bits: with the twins off only E1 is left)
  CHECK(seq_effective(13, 17) == 17 && seq_effective(13, 113) == 113 && seq_effective(13, -1) == 13 && (seq_effective(13, 125) & kSeqLimbCrt) == 0);
#endif
#ifndef IMD_NO_SEQ_TWINS
  // a class row MAY carry a KL bit later (per device class, with that class's own data): the default mask keeps it and the plan's set runs it
  CHECK(((kSeqEmit | kSeqFinish | kSeqLimbCrt | kSeqKlWarp) & kSeqDefaultMask) == (kSeqEmit | kSeqFinish | kSeqLimbCrt | kSeqKlWarp));
  CHECK(seq_effective(kSeqEmit | kSeqKlLoad, -1) == (kSeqEmit | kSeqKlLoad) && seq_kl_kb(seq_effective(13 | kSeqKlWarp | kSeqKlLoad, -1)) == 3);
#endif
  CHECK(seq_limb_crt(seq_effective(13, 113), 1) && !seq_limb_crt(seq_effective(13, 113), -1));
  // forcing: the hooks accept -1 and 0..7 only; bit 8 is a class default
  CHECK(!seq_valid(kSeqLimbCrt) && !seq_valid(13) && !seq_valid(-2) && !seq_valid(128) && !seq_valid(256) && !seq_valid(24) && seq_valid(-1));
#ifndef IMD_NO_SEQ_TWINS
  CHECK(seq_valid(16) && seq_valid(32) && seq_valid(64) && seq_valid(113) && seq_valid(119) && !seq_valid(2 | 16) && !seq_valid(2 | 112) && !seq_valid(127 + 1));
  CHECK(seq_valid(512) && seq_valid(512 | 439) && seq_valid(512 | 7) && !seq_valid(512 | 2) && !seq_valid(1024) && !seq_valid(512 | 256));
  CHECK(seq_valid(1025) && seq_valid(1024 | 439) && seq_valid(1024 | 951) && seq_valid(1024 | 7) && !seq_valid(1024 | 2) && !seq_valid(1024 | 512) &&
        !seq_valid(2048) && !seq_valid(2049));
  for (int b = 0; b < 2048; ++b) CHECK(seq_valid(b | 1024) == ((b & 1) != 0 && seq_valid(b & ~1024)));   // O1 needs E1 and nothing else
  CHECK(seq_valid(3073) && seq_valid(3079) && seq_valid(3511) && seq_valid(4023) && !seq_valid(2048) && !seq_valid(2049) && !seq_valid(2048 | 439) &&
        !seq_valid(8192) && !seq_valid(8192 | 3073));
  for (int b = 0; b < 4096; ++b) CHECK(seq_valid(b | 2048) == ((b & 1024) != 0 && seq_valid(b & ~2048)));   // fq needs O1 and nothing else
#else
  CHECK(!seq_valid(512) && !seq_valid(1025) && !seq_valid(1024) && !seq_valid(3073));
  CHECK(!seq_valid(16) && !seq_valid(32) && !seq_valid(64) && !seq_valid(113));   // the KL-bit kernels are twins too
#endif
  // what a plan runs: the class set unless forced, a forced set is masked to 0..7
  CHECK(seq_effective(seq_default_for(9, 0), -1) == seq_default_for(9, 0));
  CHECK(seq_effective(seq_default_for(9, 0), -1) & kSeqLimbCrt);
  CHECK(seq_effective(13, 0) == 0 && seq_effective(13, 1) == 1);
#ifndef IMD_NO_SEQ_TWINS
  CHECK(seq_effective(13, 7) == 7);
  CHECK((seq_effective(13, 5) & kSeqLimbCrt) == 0);
#endif
  // the CRT variant: follow / force integer / force limb
  CHECK(seq_limb_crt(13, -1) && seq_limb_crt(9, -1) && !seq_limb_crt(5, -1) && !seq_limb_crt(0, -1));
  CHECK(!seq_limb_crt(13, 0) && !seq_limb_crt(9, 0));         // "seq=default crt=int" on sm_90: the integer CRT
  CHECK(seq_limb_crt(13, 1) && seq_limb_crt(0, 1) && seq_limb_crt(1, 1));
  CHECK(!seq_limb_crt(seq_effective(13, 5), -1));              // a forced seq 5 runs the integer CRT
  CHECK(seq_limb_crt(seq_effective(13, 5), 1));                // ... unless the K5 hook forces the limb CRT
  if (failures) {
    std::fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  std::printf("PASS  sm_90 %d, sm_89 %d, sm_120 %d\n", seq_default_for(9, 0), seq_default_for(8, 9), seq_default_for(12, 0));
  return 0;
}
