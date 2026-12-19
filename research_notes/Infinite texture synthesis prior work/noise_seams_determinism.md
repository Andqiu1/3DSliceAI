# Hashed lattice noise, seam-free convolutional regions, and floating-point determinism

Scope of these notes: a neutral record of what sources say and what was measured. No design recommendations are made.

Evidence labels used throughout:

- **[DOC]** stated by official documentation or a standard.
- **[PAPER]** stated in a peer-reviewed paper or arXiv preprint.
- **[BLOG/FORUM]** stated by an individual author, forum post or issue report.
- **[SEARCH-SUMMARY]** taken from a search-result summary; the page itself was not read in full, so the wording is unconfirmed.
- **[LOCAL]** measured on the development laptop during this research (PyTorch 2.13.0+cpu, oneDNN/MKL-DNN v3.12.0, oneMKL 2026.1, AVX2 code path, 12 threads, Windows 11, Python 3.12.10). Single machine, CPU only, unpublished. No GPU was available, so nothing here was measured across devices.
- **[INFERENCE]** reasoning by the note author from the cited material.

Version note: the PyTorch "stable" documentation pages redirected to `/docs/2.16/` at the time of reading (pages dated Sep to Nov 2026). The laptop has PyTorch 2.13.0.

---

## A1. Which integer hashes are used for hashing a 2D or 3D lattice coordinate plus a seed, and what is known about their quality, speed and artefacts?

### Takeaway
Jarzynski and Olano (JCGT 2020) tested over 100 hash variants with TestU01 BigCrush and GPU timing, and list `pcg`, `xxhash32`, `pcg3d` and `pcg4d` among their exemplar picks, while reporting that the trig (sin-fract) hash and LCG show visible banding and that combining coordinates linearly before a 1D hash degrades every hash they tried. The Wang hash was not on their Pareto frontier, the murmur3 finalizer and lowbias32 are characterised by Wellons' avalanche-bias measure, not by BigCrush, and Squirrel3 had a documented weakness fixed in SquirrelNoise5.

### Cited Findings

Jarzynski and Olano, "Hash Functions for GPU Rendering", JCGT vol. 9 no. 3, pp. 20 to 38, 2020:

- [PAPER] Method: quality is the number of failed tests out of 160 in TestU01 BigCrush; speed is GPU time for a 1280×720 full-screen quad in Unreal Engine 4.19 on a GTX 1080, with each hash run 10,000 times chained and the median of five runs divided by 10,000. Hash input was an incrementing unsigned integer from 0; multidimensional inputs were fed in Morton order. — [JCGT paper](https://www.jcgt.org/published/0009/03/02/paper.pdf)
- [PAPER] Base hashes tested (Table 1) include bbs, city, esgtsa, fast, hashwithoutsine, hybridtaus, ign, iqint1/2/3, jkiss32, lcg, md5, murmur3, pcg, pcg2d, pcg3d, pcg4d, pseudo, ranlim32, superfast, tea, trig, wang, xorshift32, xorshift128, xxhash32. The paper says it evaluates over 100 variants. — [JCGT paper](https://www.jcgt.org/published/0009/03/02/paper.pdf)
- [PAPER] The paper's exemplar list per use case, ordered fastest to highest quality: (1→1) iqint1, pcg, xxhash32, pcg3d, pcg4d; (2→1) iqint3, xxhash32 multibyte2, pcg3d, pcg4d; (3→1) pcg3d16, xxhash32 multibyte3, pcg3d, pcg4d; (4→1) xxhash32 multibyte4, pcg4d; (N→N) pcg3d, pcg4d. — [JCGT paper](https://www.jcgt.org/published/0009/03/02/paper.pdf)
- [PAPER] The fastest hashes in all test cases were lcg, nested lcg and xorshift128, and the paper describes their quality as too poor to be practical without extra scrambling, so they are excluded from its exemplar list. — [JCGT paper](https://www.jcgt.org/published/0009/03/02/paper.pdf)
- [PAPER] Figure 1 caption: LCG and trig are described as obviously bad, with visible banding, linear artefacts and repeated patterns; iqint3 and xxhash32 look better in the 2D plot, and the plot does not reveal that xxhash32 is significantly higher quality. — [JCGT paper](https://www.jcgt.org/published/0009/03/02/paper.pdf)
- [PAPER] Combining dimensions by linear combination, `hash(aX + bY + cZ + d)`, is reported to destroy hash quality for all hashes tested and to create repeating patterns whose spacing depends on the constants (Figures 3 and 6a show this with the Wang hash). The fastest multidimensional hash in the test set is linear combination on lcg, which fails 90% of BigCrush tests. — [JCGT paper](https://www.jcgt.org/published/0009/03/02/paper.pdf)
- [PAPER] The XOR variant `hash(aX ^ bY ^ cZ)` improved low-quality hashes for N = 2 and made higher-quality hashes and higher dimensions worse. — [JCGT paper](https://www.jcgt.org/published/0009/03/02/paper.pdf)
- [PAPER] Nesting, `hash(X + hash(Y + hash(Z)))` (attributed to Perlin 1985), avoids the repetition of linear combination; in most cases quality improved as dimensions were added; cost grows linearly with the number of inputs. The paper names pcg as a good default for nested (N→1) use. — [JCGT paper](https://www.jcgt.org/published/0009/03/02/paper.pdf)
- [PAPER] pcg3d and pcg4d are native (3→3) and (4→4) hashes described as unbalanced generalised Feistel networks built on multiply-add rounds with one high-to-low xor-shift between rounds. pcg3d: each component is multiplied by 1664525 and offset by 1013904223; then `x += y*z; y += z*x; z += x*y`; then each component is xored with itself shifted right by 16; then the three cross-multiply-add steps are repeated. An earlier pcg3d and a 16-bit-output pcg3d16 were developed for Unreal Engine. — [JCGT paper](https://www.jcgt.org/published/0009/03/02/paper.pdf)
- [PAPER] A native multidimensional hash can be used with fewer input dimensions by holding the unused components constant, without loss of quality according to the paper. — [JCGT paper](https://www.jcgt.org/published/0009/03/02/paper.pdf)
- [PAPER] The paper states that data-structure hashes tend not to give high-quality random numbers with adjacent seeds, and that chained PRNG-style hashes (city, murmur3, ranlim32) fall short when used in parallel with neighbouring seeds. — [JCGT paper](https://www.jcgt.org/published/0009/03/02/paper.pdf)
- [PAPER] Stated limitations: BigCrush was designed for linear sequences; the authors note that a dedicated multidimensional test suite could catch problems that Morton-order 1D tests miss, and that PractRand is more thorough for high-quality generators. Per-hash failure counts are in a supplementary PDF that was not read for these notes. — [JCGT paper](https://www.jcgt.org/published/0009/03/02/paper.pdf)

Nathan Reed's commentary:

- [BLOG/FORUM] Reed names PCG as his default GPU hash and gives the 32-bit form: `state = input * 747796405 + 2891336453; word = ((state >> ((state >> 28) + 4)) ^ state) * 277803737; return (word >> 22) ^ word`. He identifies it as the RXS-M-XS variant from section 6.3.4 of O'Neill's PCG paper. — [Reed, Hash Functions for GPU Rendering](https://www.reedbeta.com/blog/hash-functions-for-gpu-rendering/)
- [BLOG/FORUM] Reed recommended the Wang hash in 2013; he reports that in the JCGT comparison it was not on the Pareto frontier and that PCG is slightly faster with much better statistical quality. — [Reed](https://www.reedbeta.com/blog/hash-functions-for-gpu-rendering/)
- [BLOG/FORUM] Reed's distinction: PRNGs aim at good distribution within one stateful stream and need not distribute well across streams seeded with consecutive values; hashes are stateless and aim at good distribution for consecutive or correlated inputs. He notes PCG was designed as a PRNG and finds it surprising that it works well as a hash. — [Reed](https://www.reedbeta.com/blog/hash-functions-for-gpu-rendering/)

Chris Wellons' hash prospecting:

- [BLOG/FORUM] Bias is measured by flipping each input bit for every input and counting how often each output bit flips; the ideal is half the time for all 32×32 pairs, and the score is the deviation from that (lower is better). — [Wellons, Prospecting for Hash Functions](https://nullprogram.com/blog/2018/07/31/)
- [BLOG/FORUM] lowbias32: xorshift 16, multiply 0x7feb352d, xorshift 15, multiply 0x846ca68b, xorshift 16; exact bias reported as about 0.1735. Wellons states it is less biased than the MurmurHash3 finalizer (constants 0x85ebca6b and 0xc2b2ae35, shifts 16, 13, 16). No numeric bias is given in the article for the murmur3 finalizer, Wang or Jenkins hashes. — [Wellons](https://nullprogram.com/blog/2018/07/31/)
- [BLOG/FORUM] triple32 (three multiplies; constants 0xed5ad4bb, 0xac4c1b51, 0x31848bab) has bias about 0.0209, which the article says is at the theoretical limit. Later updates on the page: in 2022 another contributor found better constants with a different search technique; in 2025 a second-order test was reported that finds statistically significant biases in triple32. — [Wellons](https://nullprogram.com/blog/2018/07/31/)

SquirrelNoise:

- [BLOG/FORUM] SquirrelNoise5 takes a 32-bit position and a seed: multiply by 0xd2a80a3f, add seed, xor with self >> 9, add 0xa884f197, xor >> 11, multiply by 0x6C736F4B, xor >> 13, add 0xB79F3ABB, xor >> 15, multiply by 0x1b56c4f5, xor >> 17. — [SquirrelNoise5 gist](https://gist.github.com/kevinmoran/0198d8e9de0da7057abe8b8b34d50f86)
- [BLOG/FORUM] The header comments credit Peter Schmidt-Nielsen's analysis for finding a weakness in SquirrelNoise3 (the version from the GDC 2017 talk "Noise-Based RNG"): repetition at very high position values because some high input bits did not influence some low output bits. Version 5 is stated to make all input bits affect all output bits, with a stated worst case of 49.99% influence against an ideal 50%. — [SquirrelNoise5 gist](https://gist.github.com/kevinmoran/0198d8e9de0da7057abe8b8b34d50f86)
- [BLOG/FORUM] Its 2D/3D/4D helpers fold coordinates into one index by linear combination with primes: `x + 198491317*y + 6542989*z + 357239*t`. Licence: CC-BY-3.0 US, attribution in source comments stated as sufficient. — [SquirrelNoise5 gist](https://gist.github.com/kevinmoran/0198d8e9de0da7057abe8b8b34d50f86)

Sin-fract ("trig") hash:

- [PAPER] The JCGT paper lists the trig hash (Rey 1998) among the tested hashes and shows it with visible banding and repeated patterns. — [JCGT paper](https://www.jcgt.org/published/0009/03/02/paper.pdf)
- [SEARCH-SUMMARY] Forum and blog reports attribute cross-GPU differences in `fract(sin(dot(...)) * 43758.5453)` to GPU-specific sine approximations amplified by the large multiplier; a Unity bug report ties an artefact to platform-dependent sin/cos precision on a specific NVIDIA driver; a Godot forum post reports the float hash breaking for inputs around 10,000. — [Unity forum](https://discussions.unity.com/t/am-i-over-complicating-this-random-function/654437); [Unity issue tracker](https://issuetracker.unity3d.com/issues/broken-shader-texture-with-noise-node-when-graphics-apis-are-set-to-direct3d12-or-vulkan-with-nvidia-gpu); [Godot forum](https://forum.godotengine.org/t/help-with-procedural-planets/139951); [danilw blog](https://danilw.github.io/blog/Hash_Noise_in_GPU_Shaders)

### Inferences
- [INFERENCE] SquirrelNoise5's multi-dimensional helpers use the linear-combination-with-primes construction that the JCGT paper reports as degrading every 1D hash it tested. The JCGT paper did not test SquirrelNoise5, so the size of the effect for that specific hash is not established by either source.
- [INFERENCE] The JCGT quality ranking is based on a 1D BigCrush stream in Morton order. It does not directly measure correlation between spatially adjacent lattice cells beyond what Morton order exposes, a limitation the authors themselves raise.
- [INFERENCE] lowbias32 and the murmur3 finalizer were scored by avalanche bias (Wellons); pcg, xxhash32, wang and murmur3 were scored by BigCrush failures (JCGT). The two sources use different metrics and no source read here puts lowbias32 and pcg on the same scale.

### Gaps
- The per-hash BigCrush failure counts and timings (supplementary PDF at jcgt.org) were not read. Exact numbers for pcg, pcg2d, pcg3d, xxhash32, wang and murmur3 are therefore not recorded here.
- The pcg2d code was not shown in the main paper text that was read (it is in the supplement). Its constants are not recorded here.
- No source was found that evaluates SquirrelNoise5 or lowbias32 with BigCrush, or that compares them with pcg3d on a common test.
- The sin-fract artefact reports come from search summaries of forum posts, not from a controlled study.

---

## A2. Why do float-coordinate noise functions break down far from the origin, and what do engines and games do about it?

### Takeaway
A float32 has about seven decimal digits, so its absolute resolution falls to 1 unit at about 10^7 and 64 units at 10^9; position-dependent maths then quantises or cancels. Documented responses are integer coordinates with wraparound handling (Minecraft's Far Lands were an integer overflow in the noise generator, distinct from float precision loss), 64-bit doubles (Unreal Engine 5), cell-index-plus-offset storage (Niagara), and moving the origin (UE4 rebasing, reported in forums).

### Cited Findings
- [BLOG/FORUM] Bruce Dawson's precision table for float32: resolution about 1.19e-7 at value 1; 6.1e-5 at 1,000; 9.77e-4 at 10,000; 7.81e-3 at 100,000; 1 at 10,000,000; 8 at 100,000,000; 64 at 1,000,000,000. He describes subtraction of nearby large values as catastrophic cancellation. — [Dawson, Don't Store That in a Float](https://randomascii.wordpress.com/2012/02/13/dont-store-that-in-a-float/)
- [BLOG/FORUM] Minecraft wiki: the Far Lands are described as a terrain generation bug in which the noise generators malfunction due to integer overflow; the listed breakdown coordinate for low noise is 12,550,824. They were fixed in Beta 1.8 pre-release. The wiki separately describes floating-point precision loss as a different effect that worsens gradually at each power of two, and "Stripe Lands" as a mostly Bedrock-only floating-point artefact in rendering and hitbox calculation. — [Minecraft Wiki, Far Lands](https://minecraft.wiki/w/Far_Lands)
- [DOC] Unreal Engine 5 Large World Coordinates introduces 64-bit double variants of core types where UE4 used 32-bit floats. The default `WORLD_MAX` in UE5 is about 88 million km; UE4's limit was about 21 km. Niagara stores particle positions as floats split into a grid-cell index plus an offset within the cell. — [Epic, Large World Coordinates in UE5](https://dev.epicgames.com/documentation/en-us/unreal-engine/large-world-coordinates-in-unreal-engine-5)
- [SEARCH-SUMMARY] UE4 forum posts describe world origin rebasing as shifting the origin toward the camera when the camera is far from the current origin (`UWorld::SetNewWorldOrigin`), with reported problems in multiplayer when client and server origins differ. — [Unreal forum thread](https://forums.unrealengine.com/t/questions-about-world-origin-shifting/37908)
- [LOCAL] In PyTorch, int64 to float32 conversion round-trips exactly for integers up to 2^24 and fails at 2^24 + 1 and 2^24 + 3.

### Inferences
- [INFERENCE] float32 has a 24-bit significand, so integers above 2^24 = 16,777,216 are not all representable. A lattice coordinate stored as float32 loses unit resolution there, and fractional offsets lose precision well before that. This matches Dawson's table (resolution 1 at 10^7) and the local round-trip result.
- [INFERENCE] An integer hash of an int64 coordinate involves no rounding, so its output at coordinate 10^12 is defined exactly as at coordinate 10. The limit moves from float precision to the integer width and to how high bits are folded into the hash input (see A3).
- [INFERENCE] The Minecraft case shows that integer coordinates are not automatically safe: the Far Lands arose from integer overflow inside the noise code, not from float rounding.

### Gaps
- The Minecraft wiki page as read did not confirm the commonly repeated details of the mechanism (the specific multiplier and 32-bit cast) or how the Beta 1.8 fix worked.
- Epic's own UE4 documentation of origin rebasing was not found; only forum descriptions were.
- No source was found that documents how a shipped game hashes 64-bit world coordinates into a 32-bit hash input.

---

## A3. How can these hashes be written in PyTorch with int64 tensors, what are the integer-semantics pitfalls, and how are integers converted to uniform or Gaussian floats deterministically?

### Takeaway
PyTorch documents `>>` as an arithmetic shift and documents shift counts outside the bit width as undefined; unsigned 16/32/64-bit dtypes exist with incomplete operator coverage. On the laptop, int64 multiply and add wrapped modulo 2^64, masked int64 implementations of lowbias32, the murmur3 finalizer, pcg and pcg3d matched a pure-Python uint32 reference exactly, and several float32 transcendentals were not correctly rounded. No documentation was found that guarantees integer tensor operations are bit-identical across CPU and CUDA, and no cross-device test could be run.

### Cited Findings

Documentation and issue tracker:

- [DOC] `torch.bitwise_right_shift` computes the right arithmetic shift, requires integral input, and states that behaviour is undefined when the shift amount is negative or at least the number of bits of the promoted left operand. — [PyTorch docs, bitwise_right_shift](https://docs.pytorch.org/docs/2.16/generated/torch.bitwise_right_shift.html)
- [DOC] `torch.div` with `rounding_mode="floor"` is documented as equivalent to Python `//` and NumPy `floor_divide`; `"trunc"` as equivalent to C-style integer division; the default mode promotes integer inputs to the default float type. — [PyTorch docs, torch.div](https://docs.pytorch.org/docs/2.16/generated/torch.div.html)
- [SEARCH-SUMMARY] PyTorch issue #58734 tracks uint16/uint32/uint64 support; a dev-discuss RFC on completing operator coverage for these dtypes lists lshift/rshift among failing operators and reports 34 ops with 183 failures in its survey. — [pytorch/pytorch#58734](https://github.com/pytorch/pytorch/issues/58734); [dev-discuss RFC](https://dev-discuss.pytorch.org/t/rfc-complete-uint16-uint32-uint64-operator-coverage-in-aten/3360)
- [DOC] PyTorch states that results are not guaranteed reproducible across releases, commits or platforms, and may differ between CPU and GPU even with identical seeds. The numerical accuracy note frames its non-identity statements in terms of floating-point computation. — [PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.16/notes/randomness.html); [PyTorch numerical accuracy notes](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html)
- [BLOG/FORUM] Dawson: IEEE 754 requires add, subtract, multiply, divide and square root to be correctly rounded; sin, cos and similar functions are not defined by the standard, and results differ between implementations (he cites AMD versus Intel often matching and PowerPC differing). — [Dawson, Floating-Point Determinism](https://randomascii.wordpress.com/2013/07/16/floating-point-determinism/)
- [PAPER] RepDL reports that basic functions such as log differ between math libraries (glibc versus Intel's library is its example) and that common libraries do not promise correct rounding in their documentation. — [RepDL, arXiv 2510.09180](https://arxiv.org/html/2510.09180v1)

Local measurements, integer semantics (PyTorch 2.13.0+cpu):

- [LOCAL] int64 multiply and add wrapped modulo 2^64: `2**62 * 4 → 0`, `(2**63 - 1) * 4 → -4`, `(2**63 - 1) + (2**63 - 1) → -2`. int32 multiply wrapped modulo 2^32.
- [LOCAL] `>>` on negative int64 and int32 was arithmetic: `-8 >> 1 → -4`, `-1 >> 1 → -1`. Masking first with `& 0xFFFFFFFF` gave the logical-shift result for the low 32 bits.
- [LOCAL] `torch.uint16`, `torch.uint32`, `torch.uint64` exist in 2.13.0. On these dtypes multiply, xor, and, and conversion to float32 worked; `>>` raised `NotImplementedError: "rshift_cpu" not implemented` and `+` raised `"add_stub" not implemented`.
- [LOCAL] Implementations that keep every value in [0, 2^32) inside an int64 tensor and apply `& 0xFFFFFFFF` after each multiply and add reproduced a pure-Python uint32 reference exactly on 20,007 inputs (edge values plus 20,000 random) for lowbias32, the murmur3 32-bit finalizer, pcg (the RXS-M-XS form given by Reed, including its data-dependent shift) and pcg3d.
- [LOCAL] Two multiply variants gave identical results: one relying on int64 wraparound of a 32×32-bit product, and one that splits the constant into 16-bit halves so no intermediate exceeds 2^48.
- [LOCAL] Negative int64 inputs with the same low 32 bits as a positive input produced the same hash after masking. An int32-dtype implementation with wraparound multiply and an emulated logical shift also matched the reference.

Local measurements, integer to float:

- [LOCAL] `(h >> 8).to(float32) * 2**-24` mapped `h = 0xFFFFFFFF` to 0.99999994 (below 1). `h.to(float32) / 2**32` mapped the same value to exactly 1.0.
- [LOCAL] On CPU, elementwise `log`, `exp`, `sqrt`, `tanh`, `cos`, `sin` and `erfinv` returned the same bits for a value whether it was evaluated inside a 100,003-element tensor, in a shifted slice, or as a one-element tensor (0 mismatches in 4,000). `torch.sigmoid` did not: 113 of 4,000 values differed between the long-tensor call and one-element calls.
- [LOCAL] Comparing float32 results with the float64 result rounded to float32, for identical float32 arguments: `sqrt` 0 of 100,003 differed; `tanh` 6; `exp` 3,758 (3.8%); `log` 6,889 (6.9%); `sigmoid` 22,432 (22.4%). The same comparison for `cos`, `sin` and `erfinv` was confounded because the argument scaling was done at different precisions, so those figures are not reported.
- [LOCAL] `log` and `cos` checksums were identical at 1 and 12 threads.

### Inferences
- [INFERENCE] Two's-complement wraparound of int64 multiply was observed, not found documented. The 16-bit-split multiply never overflows, so its result does not depend on wraparound behaviour.
- [INFERENCE] Integer add, multiply, xor, and, and shift have a single mathematically defined result at a given width (given wraparound or no overflow), unlike float operations where rounding and ordering vary. This is the reasoning behind the common expectation of identical integer results on CPU and CUDA; it is an expectation, not a documented PyTorch guarantee, and it was not tested here.
- [INFERENCE] The top 24 bits of a 32-bit hash fit exactly in a float32 significand, and multiplication by a power of two is exact, so that conversion involves only exactly representable values. A sum or difference of a few such values is also a fixed sequence of correctly rounded IEEE operations if the order is fixed.
- [INFERENCE] Box-Muller uses `log`, `sqrt` and `cos`/`sin`; inverse-CDF sampling uses `erfinv`. Per Dawson and RepDL, `log`, `cos`, `sin` and `erfinv` are outside the set of operations IEEE 754 requires to be correctly rounded, and the local comparison shows PyTorch's CPU float32 `log` and `exp` are not correctly rounded in several percent of cases. A sum of uniforms uses only add and multiply.
- [INFERENCE] The local `sigmoid` result shows that an elementwise float function in PyTorch CPU can return different bits for the same input depending on tensor length or position.

### Gaps
- No documentation was found stating whether integer tensor arithmetic (including overflow wrapping and shifts) is bit-identical between CPU and CUDA backends. No CUDA device was available to test it.
- Whether `torch.log`, `torch.cos`, `torch.erfinv` are bit-identical between CPU and CUDA was not found documented and could not be tested.
- The current state of unsigned dtype operator coverage in PyTorch 2.16 was not checked; the local result is for 2.13.0.
- Behaviour of the same hashes after ONNX export (integer operator support in ONNX Runtime or DirectML) was not researched.

---

## A4. How is multi-octave or multi-scale lattice noise built so coarse lattices stay aligned with fine ones at any coordinate?

### Takeaway
The alignment question reduces to integer floor division: PyTorch documents `rounding_mode="floor"` as Python-style floor division and `"trunc"` as C-style, and on the laptop `//`, floor-mode division and arithmetic right shift all agreed for negative int64 coordinates while truncation did not. No published source specific to multi-octave integer lattice alignment was retrieved.

### Cited Findings
- [DOC] `torch.div(..., rounding_mode="floor")` rounds toward negative infinity (Python `//`); `"trunc"` rounds toward zero (C-style). — [PyTorch docs, torch.div](https://docs.pytorch.org/docs/2.16/generated/torch.div.html)
- [DOC] `>>` on integer tensors is an arithmetic shift. — [PyTorch docs, bitwise_right_shift](https://docs.pytorch.org/docs/2.16/generated/torch.bitwise_right_shift.html)
- [PAPER] The JCGT paper notes that Perlin noise hashes several grid points near the query point, and that hash-based random numbers keyed on location are independent of thread count and evaluation order. — [JCGT paper](https://www.jcgt.org/published/0009/03/02/paper.pdf)
- [LOCAL] For c = [-9, -8, -5, -1, 0, 1, 7, 8, 9] (int64): `c // 4`, `torch.div(c, 4, rounding_mode="floor")` and `c >> 2` all gave [-3, -2, -2, -1, 0, 0, 1, 2, 2]. `rounding_mode="trunc"` gave [-2, -2, -1, 0, 0, 0, 1, 2, 2].
- [LOCAL] `c % 4`, `torch.remainder(c, 4)` and `c & 3` all gave the non-negative result [3, 0, 3, 3, 0, 1, 3, 0, 1]; `torch.fmod(c, 4)` gave [-1, 0, -1, -1, 0, 1, 3, 0, 1].
- [LOCAL] `x >> 3` equalled mathematical floor(x / 8) for -(2^40) - 1, 2^40 + 5 and -(2^62).

### Inferences
- [INFERENCE] With floor division, the coarse cell index of fine coordinate x at scale 2^k is the same function of x everywhere, including across zero, so cell boundaries fall at multiples of 2^k on both sides of the origin. With truncation, the cells adjacent to zero on the negative side merge with those on the positive side (indices -3..3 all map to 0 for divisor 4), which changes the lattice at the origin.
- [INFERENCE] Because floor division and remainder are exact integer operations, the coarse index and the within-cell offset of a coordinate are independent of which region or tile the coordinate was requested from.

### Gaps
- No primary source was retrieved that describes octave alignment for integer-coordinate noise in an infinite or tiled generator. The statements above rest on PyTorch documentation, local checks and reasoning.
- Interpolation between coarse lattice values (the float part of multi-scale noise) and its reproducibility were not researched separately.

---

## B1. What breaks translation equivariance in CNNs?

### Takeaway
The literature names four routes by which absolute position enters a CNN: borders and padding, downsampling without anti-aliasing, upsampling and nonlinearities that alias, and per-pixel inputs tied to the canvas. Normalisation over a whole feature map is separately documented as a cause of tile-to-tile differences in tiled VAE decoding. Sources disagree on whether removing padding helps: Islam et al. and InfinityGAN treat zero padding as the source, while Kayhan and van Gemert report that valid convolution is the most location-sensitive option for a classifier seeing a fixed-size image.

### Cited Findings

Padding and borders:

- [PAPER] Islam et al. identify zero padding at the image border as the key source of absolute position information. For VGG16 on natural images, position-readout Spearman correlation / MAE was .742 / .149 with padding and .381 / .223 without (horizontal pattern), and .814 / .109 versus .359 / .174 (Gaussian pattern). Their position-readout module alone, with no padding, gave near-zero correlation. — [Islam et al. 2020](https://arxiv.org/abs/2001.08248)
- [PAPER] Kayhan and van Gemert classify convolution types: valid (no padding, output shrinks), same (zero or circular padding), full (every filter value applied to every image value, output grows). They report valid convolution as the most sensitive to location exploitation, same-zero as also sensitive, same-circular and full as not sensitive. Their argument is that with valid convolution, positions near the image edge are covered by fewer filter positions, which a network can learn to detect. — [Kayhan and van Gemert 2020](https://arxiv.org/abs/2003.07064)
- [PAPER] Same paper: the boundary effect reaches as far as the receptive field. With a border of up to 512 pixels added around 112×112 images, ResNet-18 still classified location about 128 pixels from the boundary; BagNet-33 with its small receptive field did not at distant locations. A ResNet-50 with full convolution trained 15% slower on ImageNet. — [Kayhan and van Gemert 2020](https://arxiv.org/abs/2003.07064)
- [PAPER] Alsallakh et al.: with a zero input, average feature maps are constant except for a 1-pixel border, and the deviation grows in thickness and variance with depth, forming line artefacts at each border. Padding is applied unevenly when input size and stride do not match: for networks with five stride-2 layers the input has to be of the form 32·a + 1 for even padding, and 224×224 violates this so padding is consumed only on the left and top. Retraining at 225×225 reduced kernel asymmetry and raised MobileNet top-1 from 68.19 to 68.80. — [Alsallakh et al. 2021](https://arxiv.org/abs/2010.02178)
- [PAPER] Same paper, padding modes: symmetric mirror padding and circular padding give uniform "foveation" maps; reflect padding and partial convolution are biased; valid causes strong foveation; full avoids it at the cost of growing output; circular padding can cause border discontinuities unless the input is panoramic. The paper also notes that without padding, an input size violating its condition can cause uneven feature-map erosion. — [Alsallakh et al. 2021](https://arxiv.org/abs/2010.02178)
- [PAPER] Karras et al. list image borders, per-pixel noise inputs, positional encodings and aliasing as unintended positional references, and state that border padding is known to leak absolute image coordinates into internal representations. — [Karras et al. 2021](https://arxiv.org/abs/2106.12423)
- [PAPER] InfinityGAN: because training images have a fixed size, zero padding has a consistent pattern that the generator can memorise; when the latent is enlarged at test time the centre lacks the expected positional cue and textures repeat; and the region of inconsistency between independently generated patches grows as the network deepens. — [InfinityGAN, Lin et al. 2022](https://arxiv.org/abs/2104.03963)

Stride, pooling, upsampling, aliasing:

- [PAPER] Zhang: max pooling, strided convolution and average pooling ignore the sampling theorem, so small input shifts can change the output; low-pass filtering before downsampling restores shift invariance and, integrated correctly, improved ImageNet accuracy for ResNet, DenseNet and MobileNet. — [Zhang 2019](https://arxiv.org/abs/1904.11486)
- [PAPER] Karras et al.: non-ideal upsampling filters (nearest, bilinear, strided convolution) leave traces of the pixel grid, and pointwise nonlinearities create frequencies above the band limit. Their changes: windowed-sinc (Kaiser, n = 6) upsampling, nonlinearities wrapped in 2× up/downsampling, lowered cutoffs. Their translation-equivariance metric EQ-T is a PSNR in dB. In their ablation, re-adding per-pixel noise inputs lowered EQ-T from 63.01 to 24.46 dB. — [Karras et al. 2021](https://arxiv.org/abs/2106.12423)
- [BLOG/FORUM] Odena et al.: transposed convolution has uneven overlap when the kernel size is not divisible by the stride, producing checkerboard artefacts that compound across layers; resize (nearest or bilinear) followed by convolution removed the artefacts in their GAN and style-transfer experiments, and nearest-neighbour worked best for them. — [Odena et al., Distill 2016](https://distill.pub/2016/deconv-checkerboard/)

Normalisation over the feature map:

- [SEARCH-SUMMARY] ScaleCrafter attributes colour-tone mismatch between tiles in tiled VAE decoding to GroupNorm statistics being computed independently per tile, and synchronises them across tiles. The MultiDiffusion Tiled VAE implementation gathers GroupNorm statistics from all tiles before applying normalisation tile by tile. — [ScaleCrafter, arXiv 2310.07702](https://arxiv.org/pdf/2310.07702); [Tiled VAE technical notes](https://github.com/pkuliyi2015/multidiffusion-upscaler-for-automatic1111/wiki/Technical-Part)

Local measurements (small random-weight nets, float32, CPU):

- [LOCAL] Seven 3×3 convolutions with zero padding 1: a 100×100 window cut from a 300×300 field differed from the same area of the full-field output in a band exactly 7 pixels deep on each side (pixels matching the reference were found only in rows 7 to 92). The largest difference in the band was 0.020 against a largest output magnitude of 0.055.
- [LOCAL] Net with two valid convs, a 2× upsample, two valid convs; reference latent 80×80, windows of 40×40 and 30×44 at latent offsets (10,10), (11,7), (33,21), compared with the reference at output offset 2× the latent offset:
  - nearest: largest difference about 1e-7 for all three offsets, including the odd ones.
  - bilinear, `align_corners=False`: 0.008 to 0.013 over the whole window; at most 1.2e-7 after discarding a 2-pixel ring of the upsampled feature map before the following convolutions.
  - bilinear, `align_corners=True`: 0.026 to 0.050, with every output value differing.
  - transposed convolution, kernel 4, stride 2, no padding: 0.11 to 0.14 over the whole window.
- [LOCAL] Second run of the same upsampling nets, reporting how many final-output pixels per side had to be discarded before the window agreed with the reference to better than 1e-5 (remaining differences were 6e-8 to 1.3e-7): nearest 0; pixel shuffle 0; bilinear `align_corners=False` 1; bicubic `align_corners=False` 3; transposed convolution kernel 3 stride 2: 1; transposed convolution kernel 4 stride 2: 2; bilinear `align_corners=True`: never (2.2e-2 to 3.1e-2 still present after discarding 9 pixels).
- [LOCAL] Second run of the zero-padded 7-layer net with weights scaled so outputs spanned about −3 to 2.2: largest difference between window and full-field output was 2.03 with no crop (110 of 255 levels after sigmoid and 8-bit rounding), 1.37 after cropping 1 pixel, 0.45 after 4, 0.072 after 6 (4 levels), and exactly 0 after cropping 7 or more.

### Inferences
- [INFERENCE] The Islam and InfinityGAN finding (padding supplies position) and the Kayhan and van Gemert finding (valid convolution is most location-sensitive) concern different settings. Kayhan and van Gemert study a network that always sees a whole fixed-size image, where the image edge itself is the cue. InfinityGAN's generator consumes a latent field with no edge inside the receptive field of the kept output. The sources do not directly contradict each other, but neither tests the other's setting.
- [INFERENCE] `align_corners=True` makes the sampling positions depend on the tensor size, which is consistent with the local result that every output value changed when the window size changed. With `align_corners=False` and an integer scale factor the interior sampling pattern is periodic with the scale factor, and only the clamped border ring differed locally.
- [INFERENCE] The brief's target network has no normalisation layers, so the GroupNorm mechanism documented for tiled VAEs has no counterpart in it. Instance, layer and train-mode batch normalisation share the property of using statistics of the whole map; that general statement is the note author's, since the sources read cover GroupNorm specifically.

### Gaps
- No source read here measures translation equivariance of a small valid-convolution generator fed with lattice noise.
- The tiled-VAE findings are from search summaries; the papers were not read in full.
- The StyleGAN3 paper's sections beyond the first 100,000 characters (appendices) were not read.

---

## B2. How are receptive field, total stride and halo computed, what origin alignment do upsampling layers impose, and how is the valid output crop computed?

### Takeaway
Araujo et al. give closed forms for receptive-field size, effective stride, effective padding and the receptive-field region of each output; they cover dilation and interpolating upsampling but not transposed convolution. U-Net, InfinityGAN and StyleGAN3 each state an alignment or margin rule for their own architecture. The halo and alignment arithmetic for a generator with upsampling is derived below as inference, since no source read states it in general form.

### Cited Findings
- [PAPER] Receptive field size for a single-path network of L layers with kernel k_l and stride s_l: r_0 = Σ_{l=1..L} (k_l − 1) · Π_{i=1..l−1} s_i + 1. Recurrence: r_{l−1} = s_l · r_l + (k_l − s_l), r_L = 1. — [Araujo et al., Distill 2019](https://distill.pub/2019/computing-receptive-fields/)
- [PAPER] Effective stride S_0 = Π s_i; effective padding P_0 = Σ_l p_l · Π_{i<l} s_i. The input region of output index u_L starts at u_0 = −P_0 + u_L · S_0 and ends at v_0 = u_0 + r_0 − 1. Region recurrences: u_{l−1} = −p_l + u_l · s_l; v_{l−1} = −p_l + v_l · s_l + k_l − 1. — [Araujo et al.](https://distill.pub/2019/computing-receptive-fields/)
- [PAPER] Dilation α is handled by replacing k with α(k − 1) + 1. For interpolating upsampling the article says to treat the kernel size as the number of input features contributing to each output feature. Transposed convolution is not covered. — [Araujo et al.](https://distill.pub/2019/computing-receptive-fields/)
- [PAPER] For multi-path networks the alignment criteria are equal effective stride on all paths and equal receptive-field centre offset; without alignment the receptive field may not be shift-invariant. — [Araujo et al.](https://distill.pub/2019/computing-receptive-fields/)
- [PAPER] U-Net uses only the valid part of each convolution, so the output is smaller than the input; skip connections crop the encoder map because every convolution loses border pixels; and the input tile size is chosen so that every 2×2 max-pooling is applied to a layer with even height and width. — [Ronneberger et al. 2015](https://arxiv.org/abs/1505.04597)
- [PAPER] InfinityGAN removes all padding from its StyleGAN2-based texture synthesiser and changes the blur kernel from 4 to 3, which makes features odd-sized in all layers because of the transposed convolutions. It trains on 101×101 patches from 197×197 images, and aligns a single centre pixel of the structure-latent slice with the centre pixel of the output patch. — [InfinityGAN](https://arxiv.org/abs/2104.03963)
- [PAPER] StyleGAN3 keeps a fixed-size margin around the target canvas and crops to this extended canvas after each layer; the authors report a 10-pixel margin was sufficient. — [Karras et al. 2021](https://arxiv.org/abs/2106.12423)
- [LOCAL] In the nearest-neighbour 2× net above, window outputs matched the reference when compared at output offset equal to 2× the latent offset, for both even and odd latent offsets.

### Inferences
- [INFERENCE] Valid crop arithmetic for a stride-1 convolution of kernel k: output size = input size − (k − 1), losing (k − 1)/2 per side for odd k. For a chain of n valid 3×3 stride-1 convolutions the halo is n pixels per side; this matches the 7-pixel contaminated band measured locally for seven padded 3×3 layers.
- [INFERENCE] With a 2× nearest upsample in the chain, sizes compose as n → n − (k − 1) for each convolution and n → 2n for the upsample. A convolution before the upsample costs (k − 1)/2 latent cells per side, which is 2 × (k − 1)/2 output pixels per side; a convolution after costs (k − 1)/2 output pixels per side. The total halo in latent cells is the sum of the pre-upsample losses plus the post-upsample losses divided by the upsampling factor, rounded up.
- [INFERENCE] If the total upsampling factor is U and the input is an integer latent lattice, shifting the input window by one latent cell shifts the output by U pixels. Two independently generated regions therefore sample the same output pixels through the same phase of the upsampler when their output origins differ by a multiple of U; equivalently, when each region is obtained from a window of whole latent cells. This is the generator-side counterpart of Araujo et al.'s effective-stride relation u_0 = −P_0 + u_L · S_0 read in reverse.
- [INFERENCE] For interpolating upsamplers with `align_corners=False` and for transposed convolutions, the local results show an additional border ring whose values depend on the window edge (clamped samples, or partial kernel overlap). In the 2× test nets the ring cost 1 final-output pixel per side for bilinear and for transposed convolution with kernel 3, 2 for transposed convolution with kernel 4, and 3 for bicubic; nearest and pixel shuffle had none. These counts are for those specific nets (two valid 3×3 convolutions after the upsampler) and were not derived in general form.

### Gaps
- No source read gives a closed-form halo and alignment rule for generators with upsampling and valid convolutions; the arithmetic above is derived, with partial local confirmation.
- Receptive-field treatment of transposed convolution is absent from Araujo et al. and was not found elsewhere.
- InfinityGAN's exact margin computation per layer was not extracted from the paper or its code.

---

## B3. How do tiled or patch-based inference systems obtain seam-free results, and what bugs cause small seams?

### Takeaway
Three documented strategies are: valid convolutions with extra input context (U-Net's overlap-tile, InfinityGAN's padding-free generator), a cropped margin after each layer (StyleGAN3), and sharing normalisation statistics across tiles (tiled VAE decoders). Documented seam causes are zero padding at tile edges, per-tile GroupNorm statistics, and decoder behaviour at absolute image boundaries.

### Cited Findings
- [PAPER] U-Net's overlap-tile strategy is described as allowing seamless segmentation of arbitrarily large images: each tile's prediction needs input from a larger surrounding area, and missing context at the image border is extrapolated by mirroring. — [Ronneberger et al. 2015](https://arxiv.org/abs/1505.04597)
- [PAPER] InfinityGAN: the structure synthesiser is an implicit function evaluated independently per location, and the texture synthesiser is fully convolutional without padding, so it produces consistent pixel values at the same location regardless of which coordinates were queried; the paper states the composition is guaranteed seamless. Examples: a 1024×2048 image from 242 independently synthesised patches and a 1024×1024 image from 121. Parallel batching gave up to 7.20× speed-up (8192×8192, batch 128, 8 GPUs: 19.09 s versus 137.44 s). The paper does not describe overlap blending. — [InfinityGAN](https://arxiv.org/abs/2104.03963)
- [PAPER] InfinityGAN adds noise to all layers of the texture synthesiser; StyleGAN3 removes per-pixel noise inputs and reports that re-adding them lowers its equivariance metric from 63.01 to 24.46 dB. — [InfinityGAN](https://arxiv.org/abs/2104.03963); [Karras et al. 2021](https://arxiv.org/abs/2106.12423)
- [SEARCH-SUMMARY] Tiled VAE decoding: per-tile GroupNorm causes colour-tone mismatch between tiles (ScaleCrafter); UltraFlash computes GroupNorm statistics once from reference patches and reuses them, and reports that boundary error of standard patch-wise decoding shrinks only slowly as overlap grows; MatE reports that the decoder can still create seams at absolute image boundaries even when latent tiling is seamless. — [ScaleCrafter](https://arxiv.org/pdf/2310.07702); [UltraFlash](https://arxiv.org/pdf/2610.33581); [MatE](https://arxiv.org/pdf/2512.18312)
- [PAPER] Alsallakh et al. report that uneven padding consumption depends on input size relative to stride, which produces asymmetric behaviour at one pair of borders. — [Alsallakh et al. 2021](https://arxiv.org/abs/2010.02178)
- [LOCAL] See B1: zero padding contaminated exactly one pixel per 3×3 layer per side; `align_corners=True` changed every output value when window size changed; an un-cropped bilinear border ring and an un-cropped transposed-convolution border produced differences four to six orders of magnitude larger than float noise.

### Inferences
- [INFERENCE] InfinityGAN's per-layer noise and StyleGAN3's finding about per-pixel noise are compatible only if the noise is itself a function of global position: noise drawn per call would differ between two patches covering the same location. The InfinityGAN summary read here does not state how its per-layer noise is indexed, so this point is unresolved from the sources.
- [INFERENCE] The seam causes documented above fall into two size classes in the local measurements: structural errors (padding, border rings, size-dependent sampling) of order 1e-2 relative to an output range of order 1e-1, and floating-point path differences of order 1e-7 to 1e-8 (see B4).

### Gaps
- No catalogue of "common seam bugs" from a primary source was found; the list above is assembled from separate papers and local measurement.
- Tiled super-resolution systems (for example tile-and-blend ESRGAN pipelines) were not researched.
- The tiled-VAE sources were read only as search summaries.

---

## B4. Is convolution output for the same input window bit-identical at a different position inside a larger tensor, or at a different batch size?

### Takeaway
PyTorch's documentation says no such guarantee exists: results for a slice or for a batched call are not guaranteed bitwise identical to the individual computation. A forum report shows a 2.6e-6 batch-size difference on CUDA and none on CPU. On the laptop, results were bit-identical across batch sizes in every case tried; across positions they were bit-identical with oneDNN for windows of 64 pixels and larger, but not for small windows (about 97% of values differed from the large-field result for inputs of 46 pixels and smaller) and not always with PyTorch's non-oneDNN CPU path. All such differences were at float-rounding scale (relative size about 1e-7 to 2e-6).

### Cited Findings

Documentation:

- [DOC] PyTorch is not guaranteed to produce bitwise identical results for floating-point computations that are mathematically identical. A batched product is not guaranteed bitwise identical to the per-item product, and an operation applied to a tensor slice is not guaranteed to give results identical to the slice of the operation applied to the full tensor. CPU and GPU results can differ even for bitwise-identical inputs. — [PyTorch numerical accuracy notes](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html)
- [DOC] With `torch.backends.cudnn.benchmark = True`, cuDNN may select different convolution algorithms on later runs even on the same machine; setting it to `False` makes the selection deterministic. The selected algorithm may itself be nondeterministic unless `torch.use_deterministic_algorithms(True)` or `torch.backends.cudnn.deterministic = True` is set. — [PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.16/notes/randomness.html)
- [DOC] cuDNN: most routines of a given version give the same bitwise results across runs on GPUs of the same architecture. Listed exceptions are backward-filter algorithms 0 and 3, backward-data algorithm 0, max-pooling backward, spatial transformer sampler backward, and the non-deterministic CTC loss algorithm; the cause given is atomic operations. `cudnnConvolutionForward` is not in the exception list. No cuDNN routine guarantees bitwise reproducibility across different GPU architectures (the example is Volta versus Turing). — [cuDNN developer guide, Odds and Ends, v9.28.1](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/developer/misc.html)
- [DOC] TF32 reads only the first 10 bits of the input mantissa; by default it is disabled for matrix multiplication and enabled for convolutions on NVIDIA Ampere and later. — [PyTorch numerical accuracy notes](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html)
- [DOC] oneDNN: for most primitives, results in a fixed hardware and software environment (library and runtime versions, environment variables) are expected to be bitwise identical run to run. A `deterministic` primitive attribute (default false) forces deterministic implementations, because some implementations use non-deterministic constructs such as atomics; the page mentions a possible performance effect on convolution, matmul and normalisation, especially on some GPU devices. — [oneDNN deterministic attribute](https://uxlfoundation.github.io/oneDNN/dev_guide_attributes_deterministic.html)
- [SEARCH-SUMMARY] oneDNN dispatches JIT implementations by CPU instruction set; `ONEDNN_MAX_CPU_ISA` (formerly `DNNL_MAX_CPU_ISA`) caps the instruction set and can be set only once before first use. — [oneDNN CPU dispatcher control](https://oneapi-src.github.io/oneDNN/v2/dev_guide_cpu_dispatcher_control.html)
- [SEARCH-SUMMARY] Intel oneMKL Conditional Numerical Reproducibility gives run-to-run bitwise reproducibility for a fixed instruction-set branch, a fixed number of threads and within one executable; aligned data is recommended; on non-Intel CPUs a different (compatible) code path runs, and the mode can reduce performance. — [oneMKL CNR guide](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-linux/2025-2/get-started-with-conditional-num-reproducibility.html)

Papers and reports:

- [PAPER] Schlögl, Hofer and Böhme (NeurIPS 2023): with a fixed model and fixed input, inference results are not consistent across platforms and sometimes not deterministic on one platform; the causes named are differences in SIMD use on CPUs and runtime selection of convolution algorithms on GPUs; 75 platforms were studied. — [Schlögl et al. 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/af076c3bdbf935b81d808e37c5ede463-Abstract-Conference.html)
- [PAPER] RepDL lists sources: non-associative summation, atomic-add reductions in some convolution implementations, runtime algorithm selection by benchmarking in cuDNN, batching and caching routing the same request to different implementations, math-library differences, hardware-specific matrix-multiplication order in cuBLAS and MKL, and compiler reordering and FMA contraction. — [RepDL](https://arxiv.org/html/2510.09180v1)
- [BLOG/FORUM] PyTorch forum, 2018: the first sample of a batch of 100 versus the same sample alone through `nn.Conv2d` differed by 0 on CPU and by 2.6e-6 on CUDA; a PyTorch developer attributed it to cuDNN's default use of nondeterministic algorithms, and the poster reported that `cudnn.deterministic = True` removed the difference. — [PyTorch forum thread](https://discuss.pytorch.org/t/nn-conv2d-output-varies-depending-on-batchsize-in-cuda/31365)
- [BLOG/FORUM] Dawson: fused multiply-add keeps full precision of the product and changes results relative to machines or builds without it; `a*b + c*d` can be non-zero under FMA where it would be zero without. — [Dawson, Floating-Point Determinism](https://randomascii.wordpress.com/2013/07/16/floating-point-determinism/)

Local measurements (seven valid 3×3 convolutions, channels 8→32→…→3, LeakyReLU 0.2, default initialisation, float32, input 1×8×300×300 Gaussian, largest output magnitude 0.055):

- [LOCAL] Same call repeated: identical. Same input at 1, 2, 4 and 12 threads: identical (0 of 245,388 values differ).
- [LOCAL] Eight 96×96 windows at different offsets, compared with the matching area of the 300×300 result: 0 of 161,376 values differed, whether the windows were run one at a time or as one batch of 8, at 1, 4 and 12 threads.
- [LOCAL] Nine windows of varied sizes (17×19 up to 200×90) against the 300×300 result: 1,700 of 179,499 values differed (0.95%), largest difference 5.6e-8; essentially the same at 1, 4 and 12 threads (1,700, 1,700, 1,702). With `channels_last`: 1,029 differed, largest 1.5e-8.
- [LOCAL] oneDNN enabled versus disabled (`torch.backends.mkldnn.flags(enabled=False)`) on the same input: 191,042 of 245,388 values differed (77.9%), largest difference 3.4e-8.
- [LOCAL] With oneDNN disabled: varied windows against the full result differed in 12.4% of values (largest 1.1e-8), and same-size windows run as one batch differed from the full result in 16.9% of values.
- [LOCAL] float32 result versus float64 result cast to float32: 77.3% of values differed, largest difference 3.4e-8.
- [LOCAL] In the upsampling nets of B1, windows of a different shape from the reference were not bit-identical in about 93% of values even where the largest difference was about 1e-7.

Local measurements, second run (same architecture, weights scaled by 2.2 so outputs had standard deviation 0.69 and range about −3.0 to 2.2):

- [LOCAL] Per window shape against the 300×300 result, oneDNN on: inputs of 64×64, 77×131, 96×96, 96×97, 97×96, 100×100, 128×128, 150×150 and 200×90 gave 0 differing values. Inputs of 17×19, 22×22, 23×23, 24×24, 30×30, 31×31, 33×47 and 46×46 gave 93 to 97% differing values, spread over all rows and columns, with largest difference 1.6e-6 to 2.3e-6.
- [LOCAL] Two windows of the same shape at different offsets, compared on their overlap, oneDNN on: 96×96 gave 0 of 90,438 differing; 77×77 gave 0 of 48,714; 33×33 gave 6 of 2,724 differing (largest 1.2e-7).
- [LOCAL] The same comparison with oneDNN off: 96×96 gave 65 of 90,438 differing (largest 2.4e-7); 77×77 gave 12 of 48,714; 96×96 at 1 thread gave 498 of 90,438 (largest 4.8e-7).
- [LOCAL] Batch size 1 versus 2, 3 and 8 for eight 96×96 windows, and a permuted batch order: 0 of 161,376 values differed, with oneDNN on and with it off.
- [LOCAL] Same-shape 40×40 latent windows of the nearest, bilinear (`align_corners=False`) and transposed-convolution (kernel 4, stride 2) upsampling nets at a latent offset of (3, 5): 0 differing values on the overlap after discarding 4 border pixels.

### Inferences
- [INFERENCE] The local pattern is consistent with the code path depending on tensor shape: the differing values were confined to small windows (inputs of 46 pixels and below) and covered nearly all of their values, which points to a different implementation or blocking being chosen for small spatial sizes, not to a vector-width remainder at one edge. Schlögl et al. name SIMD use as the CPU-side cause in general. The specific oneDNN mechanism was not identified.
- [INFERENCE] The first run's "0.95% of values differ for varied windows" is explained by the second run: the differing values came from the small windows in that set.
- [INFERENCE] Position-independence at the bit level was observed for larger shapes with oneDNN, and failed in a few values for a 33×33 window and for the non-oneDNN path, where it also changed with thread count. It is an observed property of one library version and instruction set on one machine. PyTorch's documentation explicitly declines to guarantee it, and the forum report shows batch-size dependence on CUDA with default cuDNN settings.
- [INFERENCE] Differences of 1e-8 to 1e-7 against outputs of magnitude 0.05 (first run), and of about 2e-6 against outputs of magnitude 1 to 3 (second run), correspond to relative differences of roughly 1e-7 to 2e-6, the order of float32 unit roundoff accumulated over a few hundred terms.

### Gaps
- No documentation was found describing whether cuDNN forward convolution with a fixed algorithm is bitwise invariant to position within the tensor or to batch size. No GPU was available to test it.
- Which cuDNN forward algorithms (direct, GEMM, FFT, Winograd) are selected for small 3×3 layers under `benchmark = False`, and their relative numerical behaviour, was not found in the documentation read. The NeurIPS 2023 abstract names runtime algorithm selection as a cause without listing algorithms.
- The local runs used random weights, one architecture and one machine. oneDNN verbose logging was not used, so which oneDNN implementation handled each shape is not known.

---

## C1. What do official sources say about run-to-run, cross-device and cross-runtime reproducibility, how large are typical differences, and does 8-bit quantisation of the output equalise results?

### Takeaway
PyTorch and cuDNN documentation offer run-to-run determinism under stated settings on one platform and explicitly disclaim it across releases, platforms, CPU versus GPU and GPU architectures. Reported float32 differences between CPU and GPU are around 1e-6 to 1e-5, with larger gaps attributed to TF32. No source read states whether rounding outputs to 8 bits makes cross-device results equal. Locally, two CPU code paths whose float outputs differed in 97% of values produced 8-bit outputs that differed in 172 of 5,668,704 bytes (about 30 per million); float16 and bfloat16 differed from float32 in 2.7% and 21% of bytes.

### Cited Findings

Official documentation:

- [DOC] PyTorch: completely reproducible results are not guaranteed across PyTorch releases, individual commits or different platforms, and results may not be reproducible between CPU and GPU even with identical seeds. — [PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.16/notes/randomness.html)
- [DOC] PyTorch: `torch.use_deterministic_algorithms(True)` selects deterministic algorithms where available and raises an error for operations known to be nondeterministic without an alternative. `cudnn.deterministic` controls only the cuDNN algorithm determinism. The 2.16 page also mentions an opt-in deterministic float16 backward in cuDNN from version 9.18 in its attention-backend table. — [PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.16/notes/randomness.html)
- [DOC] cuDNN: same version plus same GPU architecture gives bitwise-identical results across runs for most routines; no guarantee across architectures. The section read does not address reproducibility across cuDNN versions. — [cuDNN developer guide v9.28.1](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/developer/misc.html)
- [DOC] PyTorch numerical accuracy notes describe reduced-precision reductions for FP16 and BF16 GEMMs (flag on by default for BF16), accumulation error in scaled dot-product attention with low-precision buffers, and device-specific behaviour on AMD Instinct (denormal flushing on MI200, round-down accumulation for TF32 on MI300 versus round-to-nearest on NVIDIA). — [PyTorch numerical accuracy notes](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html)
- [DOC] oneDNN: run-to-run bitwise identity is expected for most primitives in an identical hardware and software environment. — [oneDNN deterministic attribute](https://uxlfoundation.github.io/oneDNN/dev_guide_attributes_deterministic.html)

ONNX Runtime and other runtimes:

- [SEARCH-SUMMARY] ONNX Runtime's threading documentation says the default intra-op thread count is the number of physical cores. — [ONNX Runtime threading docs](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)
- [SEARCH-SUMMARY] A paper on neural-network verification states that ONNX does not specify the order of operations and that ONNX Runtime, unlike PyTorch or Keras, does not offer ways to fix behaviour. — [arXiv 2501.05867](https://arxiv.org/pdf/2501.05867)
- [SEARCH-SUMMARY] DirectML issue #362: CPU and DirectML on an NVIDIA GPU matched within 1e-5, while results on an Intel integrated GPU diverged; the issue is tagged as likely hardware- or driver-specific and was first seen through ONNX Runtime. — [DirectML issue 362](https://github.com/microsoft/DirectML/issues/362)

Reported magnitudes:

- [SEARCH-SUMMARY] PyTorch forum answers describe CPU versus GPU gaps of about 1e-6 in float32 as expected from limited precision, with per-element differences around 1e-7 for float32 and 1e-15 for float64; unexpectedly large gaps on Ampere GPUs are commonly traced to TF32. — [PyTorch forum, precision difference](https://discuss.pytorch.org/t/precision-difference-between-gpu-and-cpu/26969); [PyTorch forum, A100 numerical error](https://discuss.pytorch.org/t/numerical-error-on-a100-gpus/148032)
- [SEARCH-SUMMARY] An NVIDIA forum post reports a float32 difference of about 1.5e-5 between CPU (MKL) and GPU (cuDNN) with deterministic algorithms on and TF32 off, with float64 agreeing much more closely. The page returned HTTP 403 when fetched, so details are unconfirmed. — [NVIDIA developer forum](https://forums.developer.nvidia.com/t/numerical-precision-difference-f32-between-cpu-mkl-and-gpu-cudnn/350581)
- [BLOG/FORUM] PyTorch forum: 2.6e-6 difference on CUDA between batch sizes 1 and 100; 0 on CPU. — [PyTorch forum thread](https://discuss.pytorch.org/t/nn-conv2d-output-varies-depending-on-batchsize-in-cuda/31365)
- [PAPER] Cankaya (2026) describes inference engines as giving outputs that are deterministic yet not invariant to the computation setup, and claims bitwise re-computation is possible across several NVIDIA GPU variants by software emulation provided the needed setup information is available and no atomic functions are used in the backend. No numbers are in the abstract. — [arXiv 2606.00279](https://arxiv.org/abs/2606.00279)
- [PAPER] Shanmugavelu et al. (2024) examine PyTorch's deterministic options on GPU, quantify run-to-run variability from floating-point non-associativity, assess the completeness of the documentation, and evaluate a Groq accelerator as deterministic inference hardware. No numbers are in the abstract. — [arXiv 2408.05148](https://arxiv.org/abs/2408.05148)

Local measurements on 8-bit output (same 7-layer net as B4; output mapped by sigmoid × 255 and rounded):

- [LOCAL] oneDNN versus the other CPU convolution path: 77.9% of float values differed (largest 3.4e-8); 0 of 245,388 8-bit values differed.
- [LOCAL] float32 versus float64-then-cast: 77.3% of floats differed; 0 of 245,388 8-bit values differed.
- [LOCAL] Windows versus full-field results (all cases in B4): 0 8-bit differences.
- [LOCAL] bfloat16 network versus float32: largest float difference 3.1e-4; 458 of 245,388 8-bit values differed (0.19%). float16 versus float32: largest difference 3.5e-5; 157 of 245,388 differed (0.06%).
- [LOCAL] Limitation of the four results above: this network's outputs lay within ±0.055, so after the sigmoid the 8-bit values occupied only a few levels around 127 to 128.
- [LOCAL] Second run with weights scaled by 2.2 (outputs about −3.0 to 2.2, 217 distinct 8-bit levels), eight 500×500 inputs, 5,668,704 output values: oneDNN versus the other CPU convolution path differed in 5,501,043 float values (97.0%), largest difference 5.0e-6, and in 172 8-bit values (3.0e-5 of the total). oneDNN float32 versus float64-then-cast differed in 148 8-bit values (2.6e-5).
- [LOCAL] Same scaled net on the 300×300 input: bfloat16 versus float32 had largest float difference 2.7e-2 and 51,969 of 245,388 8-bit values differing (21.2%), largest 8-bit error 2. float16 versus float32 had largest difference 3.0e-3 and 6,605 of 245,388 differing (2.7%), largest 8-bit error 1.
- [LOCAL] In the window-versus-full-field comparisons of the second run (B4), no 8-bit differences occurred, including for the small windows whose floats differed by up to 2.3e-6; those samples were at most a few thousand values each.

### Inferences
- [INFERENCE] Rounding to 8 bits is a discontinuous map: two floats that differ by any non-zero amount land in different bytes whenever a rounding boundary lies between them. If outputs are spread smoothly over the range and two runtimes differ by δ in units of one 8-bit step, the chance that a given value straddles a boundary is about δ. For a float difference of 1e-7 to 1e-6 of full scale, δ is about 2.5e-5 to 2.5e-4 steps, giving on the order of tens to hundreds of differing bytes per million values, each by ±1. For the first local run (difference about 3e-8 before a sigmoid of slope ≤ 0.25), δ is about 2e-6, giving an expected count below 1 in 245,388 values, consistent with the observed 0. For the second run the observed rate was 3.0e-5 per byte with float differences up to 5e-6. This estimate is the note author's and is not taken from a source.
- [INFERENCE] The second local run is a direct instance of "mostly equal, not equal" after 8-bit rounding, for two float32 code paths on the same CPU. No source read measures the corresponding rate between CPU and GPU or between runtimes, where reported float differences (1e-6 to 1e-5) are of similar or larger size.
- [INFERENCE] The local half-precision results differed from float32 by three to four orders of magnitude more than the float32 code paths differed from each other, and changed 2.7% (float16) and 21% (bfloat16) of 8-bit values in the scaled net. PyTorch's documentation separately lists several reduced-precision behaviours specific to FP16/BF16 and to device families.
- [INFERENCE] TF32 is documented as enabled by default for cuDNN convolutions on Ampere and later; it is a documented source of GPU-versus-CPU differences larger than ordinary float32 rounding.

### Gaps
- No official ONNX Runtime statement on determinism or cross-execution-provider reproducibility was retrieved. TensorRT's documentation on determinism was not researched.
- No measurement was found, in any source, of the byte-level agreement rate of 8-bit image outputs between CPU and GPU or between PyTorch and ONNX Runtime for a small conv net.
- Whether reproducibility holds across cuDNN versions is not addressed in the cuDNN section read.
- The Shanmugavelu et al. and Cankaya papers were read at abstract level only; their quantitative results are not recorded.
- The NVIDIA forum figure of 1.5e-5 is unconfirmed (page not accessible).

---

## C2. What techniques are reported to give stronger guarantees?

### Takeaway
Sources describe four approaches: integer-only networks (Ballé et al. for cross-platform entropy coding; Jacob et al. for integer-arithmetic inference), restricting to correctly rounded IEEE 754 operations with a fixed operation order (Dawson; RepDL), reproducibility modes in vendor libraries with stated conditions (oneMKL CNR, oneDNN deterministic attribute), and the discipline used in game lockstep networking (same binary, same instruction set, controlled FPU state). Each source states conditions and costs; none claims cross-platform float determinism for unmodified mainstream deep-learning runtimes.

### Cited Findings

Integer-only inference:

- [PAPER] Ballé, Johnston and Minnen (ICLR 2019): range coding fails catastrophically if the prior is computed even slightly differently on sender and receiver, which the authors say is common with floating-point maths across hardware or software platforms because round-off is platform dependent; they propose integer networks as the remedy. — [Ballé et al., Integer Networks](https://research.google/pubs/integer-networks-for-data-compression-with-latent-variable-models/)
- [SEARCH-SUMMARY] A later paper notes the Ballé et al. approach is limited to quantised latent-variable models and attributes cross-platform mismatch also to parallel computation order and differing operator implementations across software packages. — [arXiv 2410.09872](https://export.arxiv.org/pdf/2410.09872)
- [PAPER] Jacob et al. (2018) propose a quantisation scheme allowing inference with integer-only arithmetic, with a co-designed training procedure, evaluated on ImageNet and COCO with MobileNets on common CPUs. The abstract's claims concern efficiency and accuracy; it does not discuss bit-exact reproducibility. — [Jacob et al. 2018](https://arxiv.org/abs/1712.05877)

Correct rounding and fixed order:

- [BLOG/FORUM] Dawson: IEEE 754 guarantees correctly rounded add, subtract, multiply, divide and square root, so a program built only from these with the same inputs, settings and evaluation order can be deterministic; the standard does not guarantee the same program gives identical results on all conforming systems. Not covered: transcendental functions, reciprocal and reciprocal-square-root estimate instructions (vendors differ in low bits), and text conversion. Compilers may reorder operations; FMA contraction changes results; flush-to-zero and rounding-mode settings are per thread. — [Dawson, Floating-Point Determinism](https://randomascii.wordpress.com/2013/07/16/floating-point-determinism/)
- [BLOG/FORUM] Dawson's scenarios: same binary on the same processor is the easiest case; same binary on different CPUs needs care with CPU-feature dispatch paths, transcendentals and estimate instructions; different binaries (compilers, flags, architectures) is much harder. — [Dawson](https://randomascii.wordpress.com/2013/07/16/floating-point-determinism/)
- [PAPER] RepDL's design: correctly rounded basic operations including exp and log via correctly rounded libraries or higher-precision algorithms; sequential summation by default with pairwise summation under a separate API name; each function defined by a fixed computation graph, with mathematically equivalent alternatives given different names; unsafe compiler optimisations disabled, with FMA contraction kept enabled. It argues sequential summation per output element is efficient for convolution once the number of independent output sums exceeds the core count. The authors say the library is not fully optimised and can degrade performance mildly; no benchmark numbers are given. Low-precision formats are noted as harder to support because their arithmetic is not yet standardised. — [RepDL](https://arxiv.org/html/2510.09180v1)

Library reproducibility modes:

- [SEARCH-SUMMARY] oneMKL CNR: run-to-run bitwise reproducibility for a specific instruction-set branch with a fixed thread count in one executable; branch selected by `MKL_CBWR` or `mkl_cbwr_set`, called before other MKL functions; a "compatible" branch exists because instructions such as rcpps/rsqrtps may return different results on different CPUs; Intel advises using it only when needed because of performance cost. — [oneMKL CNR guide](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-linux/2025-2/get-started-with-conditional-num-reproducibility.html)
- [DOC] oneDNN deterministic attribute: guarantees bitwise-identical results across executions of the same primitive on a given platform. — [oneDNN deterministic attribute](https://uxlfoundation.github.io/oneDNN/dev_guide_attributes_deterministic.html)

Game-engine and lockstep practice (quotations collected by Glenn Fiedler):

- [BLOG/FORUM] Fiedler's summary is that cross-machine float determinism is conditional, not a plain yes or no. A Gas Powered Games engineer reports float maths was deterministic for them given the same instruction set and compiler, with no AMD/Intel problems, and that they set FPU precision and rounding at startup and asserted them every tick because some Windows APIs change FPU mode. — [Gaffer On Games, Floating Point Determinism](https://gafferongames.com/post/floating_point_determinism/)
- [BLOG/FORUM] Other quoted views: replays stored as inputs cannot be played back across different CPU architectures, compilers or optimisation settings (Hargreaves); AMD and Intel gave slightly different results for transcendental functions (Miller); a newer compiler can change results enough to break old replays; reproducibility requires a methodology described as effectively incompatible with most forms of parallelism (Maclaren). Two quoted experts disagree on SSE: one says it is too under-specified to be deterministic, another recommends it. — [Gaffer On Games](https://gafferongames.com/post/floating_point_determinism/)
- [BLOG/FORUM] The article does not discuss fixed-point arithmetic. — [Gaffer On Games](https://gafferongames.com/post/floating_point_determinism/)

### Inferences
- [INFERENCE] The conditions in these sources line up along the same axis as Dawson's scenarios: "one fixed runtime on one machine" corresponds to his easiest case and to what PyTorch, cuDNN and oneDNN documentation offer; "CPU laptop versus cloud GPU" and "PyTorch versus ONNX Runtime" correspond to his different-binaries case, for which only integer networks (Ballé et al.) and purpose-built libraries (RepDL) claim bit-exactness.
- [INFERENCE] A convolution followed by a piecewise-linear activation uses only add and multiply, which IEEE 754 requires to be correctly rounded; by Dawson's and RepDL's account the remaining variability then comes from summation order and FMA contraction, not from the individual operations. Sigmoid, tanh, exp and log fall outside the correctly rounded set, consistent with the local finding that `torch.sigmoid` gave position-dependent bits on CPU.
- [INFERENCE] The local measurement that an int64 hash matched a Python reference exactly, and the Ballé et al. result for integer networks, are two instances of the same property: integer arithmetic has no rounding or ordering freedom.

### Gaps
- Software-float libraries (for example Berkeley SoftFloat or STREFLOP) were not researched beyond a mention of STREFLOP's documentation in the Gaffer On Games article.
- Whether PyTorch's quantised (int8) inference is bit-identical across backends or after ONNX export was not researched. Jacob et al. do not address it.
- RepDL's cross-platform validation results and overhead figures were not present in the text read.
- Fixed-point practice in lockstep games was not covered by the sources read.

---

## Open questions

1. Are PyTorch integer tensor operations (wrapping multiply, shifts, masks, floor division) bit-identical between CPU and CUDA? No documentation found; untested (no GPU).
2. Are `torch.log`, `torch.cos`, `torch.sin`, `torch.erfinv`, `torch.sigmoid` bit-identical between CPU and CUDA, and between PyTorch and ONNX Runtime? Not documented; untested.
3. With `cudnn.benchmark = False` and deterministic settings, is cuDNN forward convolution bitwise invariant to position in the tensor, tensor shape and batch size? cuDNN documents run-to-run identity only.
4. What is the measured byte-level agreement of 8-bit outputs between the CPU laptop, a cloud NVIDIA GPU and ONNX Runtime for the target network? No published measurement found; local evidence is CPU-only and on a narrow output range.
5. What are the exact BigCrush failure counts and timings for pcg, pcg2d, pcg3d, xxhash32, wang and murmur3 in the JCGT supplementary document, and the pcg2d constants?
6. Has SquirrelNoise5 or lowbias32 been tested with BigCrush or PractRand, including with nested versus linear-combination coordinate folding?
7. How does InfinityGAN index its per-layer noise so that independently generated patches agree, and what margin does its code crop per layer?
8. Which oneDNN implementation is selected for small spatial sizes (inputs of 46 pixels and below differed from large-field results in about 97% of values locally, while 64 and above matched exactly), where the threshold lies between 46 and 64, and whether the effect persists under `ONEDNN_MAX_CPU_ISA` restrictions or the oneDNN deterministic attribute. Not investigated.
9. What does ONNX Runtime's own documentation state about determinism per execution provider (CPU, CUDA, DirectML, TensorRT)? Not retrieved.
10. Is there a published closed-form halo and origin-alignment rule for generators that mix valid convolutions with upsampling? Only derived here.
