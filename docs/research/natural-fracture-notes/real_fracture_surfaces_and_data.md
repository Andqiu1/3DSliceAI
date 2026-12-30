# Real fracture surfaces of stone and wood: measurements and public data

Evidence labels used below. **[read]** = I read the figure in the paper or record itself. **[abstract]** = read in an abstract or catalogue record only. **[search summary]** = seen only in a search engine's summary of the page, because the page refused automated access; check before quoting.

Symbols: `zeta` = roughness (Hurst) exponent along the crack front, `beta` = exponent along the propagation direction, `z = zeta/beta`, `xi` = correlation length (upper cut-off), `H` = Hurst exponent when no direction is given.

## 1. Self-affine roughness: exponents, anisotropy, cut-offs, how it is measured

### Takeaway
Two regimes are reported: about 0.8 across the crack front and 0.6 along propagation at scales below the fracture process zone (granite, wood, mortar, metals, glass), and about 0.4 to 0.5 at scales above it (sandstone, sintered beads, and one calcite report). A least-energy surface through random material is predicted to give about 0.42 and to be isotropic, so the project's present simulator should be expected to land in the sandstone class, not the granite or wood class. No directly reported Hurst exponent for a mode I break in marble was found; the closest is a marble profile fractal dimension of 1.39 to 1.43.

### Cited Findings

**The general picture**
- The review by Bonamy lists reported exponents: 0.5 to 0.9 in metallic alloys, about 0.75 in porcelain, 0.8 to 0.9 in wood, 0.45 to 0.5 in sandstone, 0.7 to 0.8 in mortar, 0.4 to 0.5 in sintered glass beads, and 0.5 to 0.8 in oxide glasses [read] — [Bonamy 2009, sec. 4.1](https://arxiv.org/pdf/0907.3353)
- Direction matters. Profiles parallel to crack growth give about 0.6; profiles perpendicular to growth (parallel to the crack front) give about 0.8 [read] — [Bonamy 2009, sec. 4.2](https://arxiv.org/pdf/0907.3353)
- The two classes are separated by scale. The {0.8, 0.6} regime holds below a cut-off `xi` that is a few hundred micrometres in metallic alloys, a few millimetres in wood, and a few tens of millimetres in mortar. The {0.4, 0.5} regime is seen well above the microstructure scale, up to a cut-off set by the specimen size [read] — [Bonamy 2009, sec. 4.3](https://arxiv.org/pdf/0907.3353)
- The proposed explanation is that the cut-off of the 0.8 regime is the size of the fracture process zone (the damaged zone ahead of the crack tip). The review calls this proven for oxide glasses, quasicrystals and mortar [read] — [Bonamy 2009, sec. 4.3](https://arxiv.org/pdf/0907.3353)
- **Directly relevant to the project's simulator:** breakdown of a network of perfectly plastic fuses maps onto a minimum-energy surface in a random potential. That surface is predicted to be self-affine, **isotropic**, with exponent about **0.42 in 3D** (2/3 in 2D). Brittle 3D fuse simulations also give about 0.42, which the review says is "significantly smaller" than the roughly 0.8 observed in a wide range of materials, though close to the 0.4 to 0.5 seen in sandstone [read] — [Bonamy 2009, secs. 5.2 and 6](https://arxiv.org/pdf/0907.3353)

**Two-direction measurements (95% confidence intervals, 2D height-height correlation)** [read] — [Ponson et al. 2006, "Anisotropic self-affine properties"](https://ar5iv.labs.arxiv.org/html/cond-mat/0601086)

| Material | zeta (front) | beta (propagation) | z |
|---|---|---|---|
| Silica glass | 0.77 ± 0.03 | 0.61 ± 0.04 | 1.30 ± 0.15 |
| Aluminium alloy | 0.75 ± 0.03 | 0.58 ± 0.03 | 1.26 ± 0.07 |
| Mortar | 0.71 ± 0.06 | 0.59 ± 0.06 | 1.18 ± 0.15 |
| Wood (spruce, crack running along the grain) | 0.79 ± 0.05 | 0.58 ± 0.05 | 1.25 ± 0.15 |

**Granite and basalt**
- A granite block broken in tension, 200 × 200 mm, mechanical profilometer: exponent 0.75 ± 0.05, with only weak dependence on direction. **RMS height 3.5 mm; highest to lowest point 20 mm** [read] — [Auradou 2009, Figs. 1 and 2](https://arxiv.org/pdf/0903.4534)
- Granite profiles (211 traces of 2050 points): H = 0.81 ± 0.02 by wavelets and 0.79 ± 0.03 by Fourier spectrum; errors are regression errors only [read] — [Simonsen, Hansen and Nes](https://ar5iv.labs.arxiv.org/html/cond-mat/9707153)
- A granite block showed a local exponent of 0.79 but a global exponent of 1.2 ("anomalous scaling": roughness in a small window also depends on the sample size) [abstract] — [Lopez and Schmittbuhl 1998](https://arxiv.org/abs/cond-mat/9802265)
- The same review text cites metre-scale granite fractures (Matsuki et al. 2006) that showed no change of exponent with fracture size [read, secondary] — [Auradou 2009](https://arxiv.org/pdf/0903.4534)
- **Basalt, sources conflict.** Boffa, Allain and Hulin (1998) is summarised as giving about 0.8 for granite and basalt over the whole measured range and 0.47 ± 0.05 for sandstone [search summary; publisher returned 403] — [Boffa et al. 1998](https://epjap.epj.org/articles/epjap/abs/1998/06/ap7074/ap7074.html). Ponson et al. 2007 also groups basalt with the 0.8 materials [read] — [Ponson et al. 2007](https://ar5iv.labs.arxiv.org/html/0704.2925). But the Bonamy review lists basalt at 0.45 to 0.5 while citing one of the same sources [read] — [Bonamy 2009, sec. 4.1](https://arxiv.org/pdf/0907.3353). Most of the evidence favours 0.8, though Ponson may simply be repeating Boffa; I could not open the original to settle it.

**Sandstone (the low-exponent class)**
- Fontainebleau sandstone: 0.46 ± 0.05 along the front and 0.49 ± 0.05 along propagation, so nearly isotropic. Grain size 100 to 500 µm, mean about 270 µm. The grain size is the lower limit of the self-affine range; the upper cut-off is `xi` ≈ 0.15 × specimen width W. Beyond `xi` the correlation function flattens [read] — [Ponson et al. 2007](https://ar5iv.labs.arxiv.org/html/0704.2925)
- The authors read the low value as the mark of brittle fracture with no process zone, and 0.8 as the mark of failure by damage [read] — [Ponson et al. 2007](https://ar5iv.labs.arxiv.org/html/0704.2925)
- The exponent is not fixed by rock type: another sandstone experiment gave 0.75 ± 0.03 where a process zone was present [read, secondary, citing Nasseri et al. 2006] — [Auradou 2009](https://arxiv.org/pdf/0903.4534)
- A natural bedding-parallel tensile fracture in sandstone (point spacing 0.157 mm, height range 0 to 10.53 mm) levels off near H = 0.4 at longer lags [read] — [Quantification of fracture roughness by change probabilities and Hurst exponents](https://ar5iv.labs.arxiv.org/html/2111.08661)

**Marble and limestone (the nearest evidence to the project's marble)**
- Laboratory hydraulic (tensile) fractures in three marbles with mean calcite grain size from 0.093 to 2.55 mm, stylus tip 0.025 mm: profile **fractal dimension 1.392 to 1.425** from the power spectrum, rising slightly with grain size. **Surface roughness increased with grain size** [abstract] — [Sakaguchi et al. 1999](https://www.jstage.jst.go.jp/article/grsj1979/21/1/21_1_1/_article/-char/en)
- "Calcite" is listed among materials with an exponent near 0.5, with sandstone and sintered beads (citing Gouze et al. 2003) [read, secondary] — [Auradou 2009](https://arxiv.org/pdf/0903.4534)
- A Carrara marble study used laser profilometry and electron microscopy across the change from tensile to shear failure; the largest large-scale roughness appeared where extension fractures give way to hybrid (tension plus shear) fractures, attributed to macroscopic steps [search summary; site timed out] — [Texas A&M thesis record](https://tdl-ir.tdl.org/handle/1969.1/2587)

**Wood along the grain (the only wood roughness data found)** all [read] — [Morel et al. 1998](https://arxiv.org/pdf/cond-mat/9809329)
- Species include **maritime pine** (*Pinus pinaster*; 560 kg/m³, rings about 4 mm wide) and Norway spruce (390 kg/m³, rings 2 to 5 mm).
- Mode I crack in the radial-longitudinal plane, running along the grain. Sampled every 25 µm across the grain and every 2.5 mm along it, matching cell width and cell length.
- Local exponent across the grain: **0.88 ± 0.07 pine**, 0.87 ± 0.07 spruce. Global exponent: **1.35 ± 0.10 pine**, 1.60 ± 0.10 spruce.
- Maximum correlation length for pine: 1.40 to 1.80 mm at 11.25 mm width, 2.70 to 3.00 mm at 22.5 mm, 3.80 to 3.85 mm at 30 mm, 7.30 mm at 60 mm. It grows linearly with specimen width.
- Roughness starts at zero at the notch and grows to about 3 mm as the crack advances.
- Cell scale: tracheids about 25 µm wide with walls 2 to 10 µm; broken cells leave U-shaped profiles with rugged edges.

**How it is measured**
- Height-height correlation: `dh(r) = < [h(x+r) - h(x)]^2 >^(1/2)`, fitted as a power law separately along the front and along propagation; a 2D version covers both [read] — [Ponson et al., "Two-dimensional scaling properties"](https://ar5iv.labs.arxiv.org/html/cond-mat/0601087)
- Power spectrum of a profile: `S(k) ~ k^-(2*zeta + 1)`; example slope -2.78 for spruce gives 0.89 [read] — [Morel et al. 1998](https://arxiv.org/pdf/cond-mat/9809329)
- Four methods on the same wood profiles gave uncorrected values from 0.73 to 1.03. RMS, max-min and power-spectrum estimates run low on short profiles; a larger stylus tip biases the exponent up [read] — [Morel et al. 1998, Table I](https://arxiv.org/pdf/cond-mat/9809329)
- Wavelets beat the Fourier method "by a large margin" when only one or a few samples are available [abstract] — [Simonsen et al.](https://arxiv.org/abs/cond-mat/9707153)

### Inferences
- **Target for dark rock (basalt or granite-like):** exponent about 0.75 to 0.8, RMS height about 1.75% of the face width (3.5 / 200 mm), peak-to-valley about 10% (20 / 200 mm). This is one granite block, so treat it as a check, not a specification.
- **Target for marble:** if `H = 2 - D` is applied to the profile fractal dimension 1.392 to 1.425, then H ≈ 0.58 to 0.61. That sits between the two classes. With the calcite value near 0.5 it suggests 0.5 to 0.6 for marble, lower than granite. The conversion is mine, not the paper's.
- **Target for pine split along the grain:** strongly direction-dependent. About 0.88 across the grain; about 0.58 along it (the latter from spruce), with the correlation length across the grain about 12% of specimen width (7.3 / 60 mm).
- The current least-energy simulator, if it is close to a pure minimum-energy surface, should give about 0.42 and no anisotropy. That makes the exponent a useful test: measure it on the maps in `assets/fracture/` first. If it comes out near 0.4, the break is statistically sandstone.
- Matching the exponent alone is weak evidence. Also compare RMS height at a fixed window, correlation length, front/propagation ratio, and the slope distribution.
- Because height differences depend on sample size, compare generated and real faces at the same physical size and the same sampling step.

### Gaps
- No Hurst exponent stated for a mode I marble break, and no anisotropy figure for marble.
- No limestone tensile exponent confirmed. One paper uses a limestone fault surface, but that is a slip surface, not a break ([source](https://ar5iv.labs.arxiv.org/html/2111.08661)).
- **No roughness exponent found for wood broken across the grain.** Both wood studies crack it along the grain. A self-affine model may not suit a splintered cross-grain break at all.

## 2. Features a viewer recognises, with causes and scale

### Takeaway
Mirror, mist, hackle and Wallner lines are mainly glass features and are hard to see in coarse polycrystals. For marble the visible cue is flat reflective cleavage facets at grain size; for rock at larger scale it is plumes and arrest lines; under a hammer it is a crushed spot with cracks spreading from it; for wood it is splintering against a short brittle break.

### Cited Findings

**Glass-like features (useful for fine dark rock, weak for marble)**
- Mirror: a smooth area around the origin, formed while the crack is slow. Mist: a frosted band around the mirror. Hackle: ragged planes radiating away from the origin as the crack speeds up [read] — [Structure Magazine](https://www.structuremag.org/article/crack-patterns-tell-the-story-of-glass-breakage/)
- The mirror radius gives the breaking stress in glass: `sigma = 1950 / sqrt(R)` (check the article for units), so a higher breaking stress means a smaller mirror [read] — [Structure Magazine](https://www.structuremag.org/article/crack-patterns-tell-the-story-of-glass-breakage/)
- Wallner lines (ripples): curved ridges left when an elastic pulse briefly disturbs the crack front. Primary lines come from discontinuities, secondary lines appear as the crack nears terminal speed, tertiary lines come from an outside shock [read] — [Structure Magazine](https://www.structuremag.org/article/crack-patterns-tell-the-story-of-glass-breakage/)
- The mirror-mist and mist-hackle boundaries are usually not perceivable in polycrystalline ceramics [search summary; file too large to open] — [NPL fractography guide](https://www.npl.co.uk/getattachment/f843a26d-32d7-40f3-9afb-3598e532e514/mgpg15.pdf?lang=en-GB)

**Rock joints at hand to outcrop scale** all [read] — [Bahat and Engelder 1984](https://personal.ems.psu.edu/~jte2/references/link042.pdf)
- Plumose structure: feather-like lines (barbs) spreading from an axis. Barbs mark the local propagation direction and start at the initiation point.
- Barb relief is about 1 mm where the plume is strong, falling to smooth to the naked eye where it is weak.
- Arrest lines are curved, perpendicular to the barbs, convex towards the propagation direction; they mark where the crack slowed or stopped. Spacing between successive fans was 27 and 43 cm in one bed.
- Grain controls visibility: plumes were present on all cross-fold joints in siltstone and not visible to the naked eye in the adjacent shale.

**Cleavage facets, river lines, crack path through or around grains**
- Carrara marble extension fractures show discrete, highly reflective cleavage planes; shear surfaces are covered in calcite powder [search summary] — [Texas A&M thesis record](https://tdl-ir.tdl.org/handle/1969.1/2587)
- In Carrara marble, cracks through grains and grain-scale spalling grow common in shear fractures but are almost absent in tensile ones; microcracks are roughly one grain long [search summary] — [HKU-hosted 2018 study](https://hub.hku.hk/handle/10722/264065)
- River lines are cleavage steps that merge, notably near grain boundaries, so the pattern shows crack direction [search summary; source is about metals] — [conference paper](https://www.gruppofrattura.it/ocs/index.php/esis/ECF16/paper/download/6885/3412)
- The difference between sandstone and granite exponents was attributed to cracks running around grains in the sandstone, with no effect of grain structure seen in granite [search summary] — [Boffa et al. 1998](https://epjap.epj.org/articles/epjap/abs/1998/06/ap7074/ap7074.html)

**Hammer blow**
- Indenting rock creates a crushed zone, then a cracked zone, with median, radial and side cracks beyond it [search summary] — [SKB R-99-11](https://skb.com/publication/16307/R-99-11_OCR.pdf)
- Large chips come from radial and side cracks joining [search summary] — [Springer RMRE 2020](https://link.springer.com/article/10.1007/s00603-020-02242-9)
- In fine, glassy stone a blow sends a cone-shaped (Hertzian) crack from the contact point. It leaves a bulb below the strike, a matching hollow on the other piece, a small chip scar on the bulb, and ripples showing travel direction. Hard hammers give a clearer bulb than soft ones [read; Wikipedia, weak source, no dimensions] — [Bulb of applied force](https://en.wikipedia.org/wiki/Bulb_of_applied_force)

**Loading rate**
- In granite split by Brazilian test, slower loading gave a larger process zone and rougher fractures [abstract] — [ETH Zurich record](https://www.research-collection.ethz.ch/entities/publication/9f7a5860-3dfe-4cb8-9759-713d0b7741e1)

**Wood**
- Named failure types in tension along the grain: splintering tension, combined tension and shear, shear, brittle tension. In bending: simple tension, cross-grain tension, splintering tension, brash tension, compression, horizontal shear [read; names only, no description] — [Missouri S&T course page](https://web.mst.edu/jthomas/classes/2211/lessons/wood/failure/index.html)
- Brash (weak, degraded) wood breaks suddenly and completely with a brittle face. Normal hemlock failed with an interlocked fracture; the same species with compression wood failed flat and had 77% of the toughness [read] — [Dinwoodie 1976](https://repository.naturalis.nl/pub/508233/LBS1976003001014.pdf)
- Short spans and fast loading make even sound wood look brittle [read] — [Dinwoodie 1976](https://repository.naturalis.nl/pub/508233/LBS1976003001014.pdf)
- Thick-walled latewood cells fail by a mix of breaking through the wall and peeling within it, the latter usually at the S1-S2 wall layer boundary [search summary; which paper in the result list is unconfirmed] — [candidate: Wood Science and Technology](https://link.springer.com/content/pdf/10.1007%2Fs00226-002-0151-7.pdf)

### Inferences
- Marble: draw flat facets one grain wide, each with its own tilt and gloss, on top of a gentle large-scale undulation. Facet size should follow grain size (0.09 to 2.55 mm in the marbles above). The glint is a shading cue, so it belongs in the normal and roughness maps as much as in height.
- Dark rock: add faint radiating barbs from the start point, with relief about 1 mm or less at hand scale. Ripples suit only very fine or glassy rock.
- Hammer cuts and saw cuts should differ: a hammer cut needs a start point, a small crushed patch there, and features that radiate from it. A statistically uniform height field cannot show a start point.
- Pine across the grain needs steps and splinters following the grain, with latewood and earlywood breaking at different heights at ring spacing (about 4 mm in the pine above). The earlywood/latewood height step is my inference, not a cited measurement.

### Gaps
- No measured crushed-zone depth in millimetres for a hammer blow on marble, granite or basalt.
- No measured splinter length, fibre pull-out length or step height for pine broken across the grain. "Fibre pull-out" was not confirmed as a standard wood term; sources speak of splintering and fibre bridging.
- The best single reference, NIST SP 960-16e2 (Quinn), was too large to open here: [PDF](https://nvlpubs.nist.gov/nistpubs/specialpublications/NIST.SP.960-16e2.pdf). Worth reading by hand for feature photographs.

## 3. Rock joint roughness (JRC) and its digital measures

### Takeaway
JRC is a 0 to 20 scale from ten standard profiles. It is usually computed from Z2, the RMS slope of a profile. Z2 is easy to compute on a generated height map, but it changes with sampling step and measurement noise, so always fix the step (0.5 mm is customary).

### Cited Findings
- Barton and Choubey (1977) derived ten standard profiles from direct shear tests on 136 rock joints. The scale runs 0 to 20; the ten back-calculated values are 0.4, 2.8, 5.8, 6.7, 9.5, 10.8, 12.8, 14.5, 16.7 and 18.7 [read] — [Frontiers in Earth Science 2024](https://www.frontiersin.org/articles/10.3389/feart.2024.1367778/full)
- Most earlier JRC methods use a 0.5 mm sampling interval [read] — [Frontiers in Earth Science 2024](https://www.frontiersin.org/articles/10.3389/feart.2024.1367778/full)
- Tse and Cruden: `JRC = 32.2 + 32.47 * log10(Z2)`, Z2 being the RMS of local slopes. It can go negative for very smooth profiles [read] — [Poropat](https://papers.acg.uwa.edu.au/d/808_123_Poropat/123_Poropat.pdf)
- Noise inflates JRC. A simulated profile with true JRC 8.59 read 27.52 with noise at half the sample spacing and 11.91 with noise at a tenth of it. Noise below 10% of the spacing plus a suitable filter keeps the estimate close [read] — [Poropat, Tables 1 and 2](https://papers.acg.uwa.edu.au/d/808_123_Poropat/123_Poropat.pdf)
- Grasselli (2001) introduced the 3D measure `theta*max / C`, based on the area of facets tilted against the shear direction. A review groups 3D measures into slope, area, volume and amplitude types [search summary] — [Bulletin of Engineering Geology and the Environment review](https://link.springer.com/article/10.1007/s10064-017-1150-0)
- JRC from Z2 and JRC from fractal dimension do not agree well on the same natural surfaces [search summary] — [Marsch and Fernandez-Steeger 2020](https://link.springer.com/10.1007/s00603-020-02348-0)
- Measured Z2 on real tensile (Brazilian) breaks: 0.21, 0.30 and 0.32 for three faces in fine granite, sandstone and coarse granite. The record does not say which value belongs to which rock [read] — [figshare 30022279](https://api.figshare.com/v2/articles/30022279)

### Inferences
- Putting those three Z2 values into the Tse and Cruden formula gives JRC ≈ 10.2, 15.2 and 16.1. So a fresh tensile break is rough: roughly 10 to 16, the upper half of the scale. The sampling step for these values is not stated, so this is indicative only.
- For the project, report Z2 at 0.5 mm in both directions, and use JRC only as a label people can look up. JRC was built for shear strength, not looks.

### Gaps
- The standard profile length is widely given as 10 cm; I did not confirm it on a source page.
- Full Grasselli equations were not read.

## 4. Public datasets

### Takeaway
The best match is the TU Berlin set: six scanned **tension fractures** including granite, basalt and limestone, as PLY files under CC BY 4.0. No public scan of a fresh **marble** break or a **pine** break was found. Poly Haven has CC0 weathered marble and dark rock with displacement, good for looks but not for break statistics.

### Cited Findings

| Dataset | Content | Resolution and size | Licence |
|---|---|---|---|
| [TU Berlin, Rock Surface Roughness Determination](https://depositonce.tu-berlin.de/items/505a1f1b-236a-40f1-b826-5c5bbf239e41) (DOI 10.14279/depositonce-9592.3) | Tension fractures in basalt, granite, limestone, schist, fine and medium sandstone; over 40,000 profiles; Matlab roughness code | PLY, 60 to 86 MB each (about 420 MB); point spacing not stated on the page | CC BY 4.0 (two Matlab files restricted) [read] |
| [TU Berlin, Surface models and profiles from a shear strength study](http://dx.doi.org/10.14279/depositonce-12280) | Tensile rock fractures, 400+ stylus profiles, shear tests; rock types not listed | Structured-light scanner, accuracy better than 40 µm | CC BY 4.0 [read] |
| [figshare, Point Cloud Data of Fracture Surfaces](https://doi.org/10.6084/m9.figshare.30022279) | Three Brazilian-split faces: fine granite, sandstone, coarse granite | 15 × 7.5 cm each; 3 files of 7.4 MB; spacing not stated | CC BY 4.0 in DataCite; blank in the figshare API reply. Check the page [read] |
| [figshare 25523755](https://doi.org/10.6084/m9.figshare.25523755) | Granite mode II (shear) fracture surfaces | Not stated | CC BY 4.0 [read] |
| [GFZ, Simulated hydraulic shear stimulation](https://doi.org/10.5880/GFZ.KHAG.2025.004) | Granodiorite shear, tensile and saw-cut fractures, scanned before and after tests | Laser scanner, CSV; resolution not stated | CC BY 4.0 [read] |
| [Zenodo 14758019](https://doi.org/10.5281/zenodo.14758019) | Upper and lower faces of a fluid-driven fracture in sandstone, as point clouds in mm | 13 MB and 35 MB; derived from CT scans with 10 µm voxels | CC BY 4.0 [read] |
| [Mendeley zmw8zc766s](https://data.mendeley.com/datasets/zmw8zc766s/2) | 310 natural rock joint faces with colour, by photogrammetry | PLY and TIF; resolution not stated | CC BY-NC 3.0, non-commercial [read] |
| [Digital Rocks 273](https://doi.org/10.17612/qxsa-tk92) | Two Inada granite tensile fractures, 3D microscope | Not stated | ODC-BY 1.0 [search summary]; DataCite rights field is empty |
| [Digital Rocks 472](https://digitalrocksportal.org/projects/472) | 15 tensile fractures: 9 Aji (fine) and 6 Inada (medium) granites, 3D microscope | Not confirmed | Not confirmed [search summary]; old portal links now redirect and the new page returned 403 |
| [Iowa State, Matching ceramic fracture pairs](https://doi.org/10.25380/iastate.31244794) | Height maps of matching broken ceramic and porcelain faces | CSV, 19.8 GB total; pixel size not stated | CC BY 4.0 [read] |
| [Fantastic Breaks](https://terascale-all-sensing-research-studio.github.io/FantasticBreaks/) | 150 real broken objects paired with whole ones: 115 ceramic, 4 plaster, **3 wood**, rest plastic, glass, other ([paper](https://ar5iv.labs.arxiv.org/html/2303.14152)) | Turntable scanner; mean 566,630 vertices per broken mesh | Not stated on page or paper; ask the authors [read] |

- Breaking Bad, the common training set for fracture, is simulated, with a mean of 4,578 vertices per mesh. On a fine-scale measure of break irregularity real objects scored 0.525 against 0.066 for Breaking Bad [read] — [Fantastic Breaks paper](https://ar5iv.labs.arxiv.org/html/2303.14152)
- Poly Haven `marble_rock_03`: weathered marble with fractured blocks, 1.8 m across, up to 45.6 px/cm at 8K, with displacement, CC0 [read] — [page](https://polyhaven.com/a/marble_rock_03). `marble_rock_01`, `marble_rock_02` and `marble_cliff_01` to `06` also exist [read] — [Poly Haven API](https://api.polyhaven.com/assets?type=textures&categories=rock)
- Poly Haven `rock_face_03` (tagged cracked, chipped) has displacement up to 16K [read] — [files API](https://api.polyhaven.com/files/rock_face_03)
- Poly Haven `dark_rock` is tagged "fractured" and covers about 2.4 m [read] — [Poly Haven API](https://api.polyhaven.com/assets?type=textures&categories=rock)

### Inferences
- Suggested use: TU Berlin **basalt** or **granite** for dark rock, TU Berlin **limestone** as the nearest stand-in for marble (both calcite, but limestone is usually finer grained and lacks the sugary facets). For pine there is nothing to train on; a student scan is the realistic route.
- Poly Haven scenes are weathered outcrops at about 0.2 mm per pixel at best, and metres wide. They show erosion as well as breaking, and their height is photogrammetric. Use them for colour and general look, not for exponents.
- The amount of data is small: six TU Berlin faces plus three on figshare. Enough for validation and for patch-based training, not for a large generative model. Crops from one face are not independent samples.
- Two faces of the same break (Iowa State, Zenodo, Fantastic Breaks) could test whether generated halves fit together.

### Gaps
- No open scan of a fresh marble break, or of pine broken along or across the grain, was found in Zenodo and DataCite title searches plus general web search. Not an exhaustive search.
- No relevant NIST height-map set was found.
- The truncated Poly Haven wood list showed no broken or end-grain wood in the part read.
- I opened dataset records, not the data files. File contents, units and point spacing are unchecked.

## 5. Cheap capture of a broken face

### Takeaway
Phone photogrammetry is good enough: about 24 photos from 30 cm gave errors of 0.04 to 0.12 mm against a laser scanner on 15 cm samples, at about 0.15 mm point spacing. It slightly underestimates roughness. Photometric stereo gives fine detail as normals but its absolute height is much less reliable.

### Cited Findings

**Phone photogrammetry, 150 × 150 mm rock joints, 24 photos, 30 cm distance, reference scanner accuracy 0.03 mm** all [read] — [An et al. 2021, Sensors](https://www.mdpi.com/1424-8220/21/3/922)

| Device (natural sandstone sample) | RMSE, fixed camera at 60° | RMSE, hand-held |
|---|---|---|
| iPhone 6s (12 MP) | 0.036 mm | 0.065 mm |
| Google Pixel 2 (12 MP) | 0.038 mm | 0.080 mm |
| HTC T329t (5 MP) | 0.072 mm | 0.132 mm |
| Sony A6000 camera | not extracted | 0.048 mm |

- Across all fixed-camera models RMSE was 0.036 to 0.115 mm. Point spacing was 0.12 to 0.19 mm for the 12 MP phones.
- JRC came out low by 7.54% at 0.25 mm sampling and 5.27% at 1.0 mm.
- Three of 40 photo sets failed to align, all shot at a 30° angle.

Other results
- A study with five specimens and 24 operators also found that phone photogrammetry underestimates roughness, and works only on surfaces that are not reflective or translucent [search summary] — [Trueness and precision study, Measurement 2022](https://bohrium.dp.tech/paper/arxiv/627ce12b5aee126c0f64096c)
- A 2025 study also used 24 images and favours a fixed tripod over moving the camera by hand [read] — [Frontiers in Earth Science 2025](https://www.frontiersin.org/articles/10.3389/feart.2025.1497871/full)
- Photometric stereo with a DSLR and four LEDs: RMSE 2.76 mm on a 50 mm hemisphere (5.5%) and 15.6 mm on a 160 mm head (9.8%); errors are worst at sharp edges [read; smooth printed objects at 90 cm, not rock] — [PMC4460880](https://pmc.ncbi.nlm.nih.gov/articles/PMC4460880)

### Inferences
- Plan: break a marble tile, a basalt or granite cobble and a pine stick; put a scale bar in shot; 24 or more photos at about 60° from about 30 cm, fixed camera and turntable, diffuse light. Two or three pieces per material would already exceed the public data for marble and pine.
- Polished or sugary marble is translucent and glinting, which the study above warns about. A dusting of matte powder is the usual fix (my suggestion, not from a cited source).
- At 0.15 mm spacing the scan resolves pine growth rings (about 4 mm) and coarse marble grains, but not fine Carrara-like grain or 25 µm wood cells. Fit exponents only above about 0.5 mm.
- Photometric stereo suits the normal map. Combine it with photogrammetry for the overall shape.

### Gaps
- No study found that tests photometric stereo on broken rock or wood with an error in millimetres, or phone capture of broken wood.

## Suggested checks for a generated break (synthesis)

### Takeaway
Five numbers and one visual cue per material cover most of what the sources measure. Values marked * are my derivation.

### Cited Findings

| Check | Dark rock | Marble | Pine, along grain | Source |
|---|---|---|---|---|
| Exponent along crack front | 0.75 to 0.81 | 0.58 to 0.61*; calcite near 0.5 | 0.88 ± 0.07 | [Auradou](https://arxiv.org/pdf/0903.4534), [Simonsen](https://ar5iv.labs.arxiv.org/html/cond-mat/9707153), [Sakaguchi](https://www.jstage.jst.go.jp/article/grsj1979/21/1/21_1_1/_article/-char/en), [Morel](https://arxiv.org/pdf/cond-mat/9809329) |
| Exponent along propagation | about the same in one granite block; about 0.6 in other 0.8-class materials | unknown | 0.58 ± 0.05 (spruce) | [Auradou](https://arxiv.org/pdf/0903.4534), [Ponson](https://ar5iv.labs.arxiv.org/html/cond-mat/0601086) |
| RMS height | 3.5 mm over 200 mm | unknown; rises with grain size | up to about 3 mm roughness over 60 mm | [Auradou](https://arxiv.org/pdf/0903.4534), [Morel](https://arxiv.org/pdf/cond-mat/9809329) |
| Correlation length | not stated; power law holds over the range plotted | unknown | 7.3 mm at 60 mm width | [Morel](https://arxiv.org/pdf/cond-mat/9809329) |
| Z2 (RMS slope) | 0.21 to 0.32 (granites and sandstone) | unknown | unknown | [figshare](https://api.figshare.com/v2/articles/30022279) |
| Visible cue | start point with radiating barbs; crushed spot if struck | grain-size reflective facets | long ridges along the grain | [Bahat and Engelder](https://personal.ems.psu.edu/~jte2/references/link042.pdf), [A&M thesis](https://tdl-ir.tdl.org/handle/1969.1/2587) |

### Inferences
- First experiment worth doing: compute zeta, beta, RMS height and Z2 on the project's simulated maps and on the TU Berlin granite, basalt and limestone scans with the same code and the same sampling step. That gives a real-against-generated table without depending on literature values measured by other methods.
- If the simulator gives about 0.42, the known route to 0.8 is damage ahead of the crack tip (a process zone), or training directly on scanned faces.

### Gaps
- Nothing found that tests which of these numbers people actually notice. Passing them shows physical similarity, not that a viewer finds the break natural. A small side-by-side viewing test would be needed for that.
