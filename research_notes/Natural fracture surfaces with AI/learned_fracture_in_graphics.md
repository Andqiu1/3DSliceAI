# Learned fracture and destruction in computer graphics

Researched 2026-12-20. How each source was read matters, so it is marked where it is weaker than a full reading:

- **[read]** text of the paper itself was read.
- No mark: the page was opened and its contents extracted by a page-reading tool.
- **[abstract]** only an abstract or record page was opened.
- **[search]** only search-result excerpts were seen; the page could not be opened.

## 1. What learned fracture and destruction methods exist?

### Takeaway
Only one published graphics method clearly generates impact-conditioned 3D breaks with a neural network: DeepFracture (one network per object, trained on boundary element simulations, about 6 s per break at 128³). A 2026 master's thesis is a second, weaker case. Everything else sits nearby: precomputed modes (not learned, 1 to 2 ms), 2D crack predictors in mechanics, Gaussian-splat simulators, a video generator for tearing, and a large reassembly literature that consumes broken objects rather than making them.

### Cited Findings

#### Summary table

| Method | Learned? | Input | Output | Trained on | Speed | Main limit |
|---|---|---|---|---|---|---|
| DeepFracture (2025) | Yes | 7-number impact + random code | Voxel field of fragments, 128³ or 256³ | 200 BEM breaks per shape | 6.19 s mean at 128³ | One network per shape; one impact |
| Unsigned distance field thesis (2026) | Yes | Mesh surface and impact | Distance of each vertex to nearest crack line | Not confirmed | Not real time on large meshes | Segmentation step too slow |
| Fracture modes (2022) | No, precomputed | Mesh + contact point and normal | Which fragments separate | None | 1 to 2 ms per impact | Cuts follow tetrahedra; smooth faces |
| Microcrack-GNN (2021) | Yes | Crack tips as graph nodes | Next tip positions, 2D | 960 XFEM runs | 6 to 25x faster than XFEM | 2D, up to 19 cracks |
| Learning to Fail (2018) | Yes | Graph of cracks at t=0 | Later graphs, 2D | 145 HOSS runs | Seconds, against hours | 2D, one setup |
| MultiRes-WNet (2021) | Yes | Grid of material stiffness | Damage field image, 2D | 60,000 phase-field runs | Not collected | F1 falls on broken-up paths |
| Markov chain crack path (2021) | Fitted, not neural | Aggregate layout ahead of the tip | Random crack path, 2D | 35 simulations | 13 s per path | 2D, constant load direction |
| GaussianFluent (2026) | Interior colour only | Splat object + text prompt | Textured interior; fracture is simulated | Pretrained image models | 0.39 to 5.12 s per frame | Material numbers set by hand |
| Fracture-GS (2026) | No, simulated | Multi-view images | Rendered break | None | Not real time | Three test objects |
| FracGen (2026) | Yes | One photo + force and material settings | Video of tearing | 4,212 simulated samples, 6 objects | Not collected | Video only, tearing not shattering |

Sources for each row are in the sub-sections below.

#### DeepFracture (Huang and Kanai, Computer Graphics Forum 2025; arXiv 2023)
- Yuhang Huang and Takashi Kanai, University of Tokyo. "DeepFracture: A Generative Approach for Predicting Brittle Fractures with Neural Discrete Representation Learning." The first arXiv version used a conditional GAN; the journal version uses a decoder-only, VQ-VAE-style network. — [lab page, search](https://graphics.c.u-tokyo.ac.jp/hp/en/?p=2907), [arXiv v2](https://arxiv.org/html/2310.13344v2)
- **Input:** each impact is position (3), direction (3) and strength (1), scaled to [-1, 1] and passed through a SIREN encoder to a 128-number code. An 8-number code is added: a learned per-sample code in training, random noise at run time, which gives variety. — [arXiv v2](https://arxiv.org/html/2310.13344v2)
- **Output:** a "geometrically segmented" signed distance field on a voxel grid of 128³ or 256³. Inside the object the value is the distance to the nearest fragment boundary; outside it is the negative distance to the original surface. Fragments are then found by morphological segmentation and cut from the original mesh with a mesh Boolean. — [arXiv v2](https://arxiv.org/html/2310.13344v2)
- **Training data:** four Thingi10K shapes (pot, bunny, squirrel, base). 300 simulated ball impacts per shape with the Hahn and Wojtan boundary element solver and Bullet physics; 250 usable pairs per shape, 200 to train and 50 to test. About 2 to 4 days of simulation per shape. — [arXiv v2](https://arxiv.org/html/2310.13344v2)
- **Loss and training:** squared error between predicted and simulated fields, 1,000 epochs, batch size 1, roughly one day per shape. The paper gives two different averages: 25.88 h in the text, 23.8 h in its table. — [arXiv v2](https://arxiv.org/html/2310.13344v2)
- **Speed at 128³:** network 0.27 s, segmentation 2.03 s, mesh Boolean 3.88 s, 6.19 s in all. At 256³ the total is 28.41 s. The network is the cheap part; turning the field into meshes is the cost. — [arXiv v2](https://arxiv.org/html/2310.13344v2)
- **Compared with:** the BEM simulation (15 to 40 min), fracture modes (1 to 5 ms) and Voronoi (31 to 339 ms). — [arXiv v2](https://arxiv.org/html/2310.13344v2)
- **Evaluation:** fragment volume distribution against Mott's formula, number of fragments, and average surface normal, over 30 collisions. No numeric error is reported and there is no user study. — [arXiv v2](https://arxiv.org/html/2310.13344v2)
- **Stated limits:** one network per shape; quality drops when one network learns several shapes; not real time; a single impact only, no breaking of fragments again. Support for different materials is listed as future work. — [arXiv v2](https://arxiv.org/html/2310.13344v2)
- **Code and data:** the authors' repository is MIT licensed, with training and run-time code, weights and a four-shape dataset on Hugging Face. No licence for the dataset is stated in the README. The authors say they may not release the BEM simulator build they used, so new training data cannot be made from that repository alone. — [GitHub](https://github.com/nikoloside/TEBP-DeepFracture)
- **Browser demo:** the same author's demo runs no network in real time for the shapes. It encodes the click as the 7-number impact, looks up the nearest codebook entry, and swaps in a fragment set made ahead of time (about 212 reachable entries out of 450 per shape, about 43 MB). — [GitHub](https://github.com/nikoloside/deepfracture-live)

#### Learned distance field over the surface (Zimmerhackl, TU Delft master's thesis, 2026)
- A network predicts, for each mesh vertex, the distance to the nearest crack line; the field is then split into pieces. A plain MLP did better than a graph network (DeltaConv), and watershed was the best splitting method. The conclusion is negative: splitting a distance field is not real time on large meshes, and future work should predict piece labels directly. — [TU Delft repository, search](https://repository.tudelft.nl/record/uuid:8c741d2d-11e9-4c65-803c-3357da66f543)

#### Fracture modes, "Breaking Good" (Sellán et al., 2022): the main non-learned rival
- Silvia Sellán, Jack Luong, Leticia Mattos Da Silva, Aravind Ramakrishnan, Yuchuan Yang, Alec Jacobson. "Breaking Good: Fracture Modes for Realtime Destruction." — [arXiv via ar5iv](https://ar5iv.labs.arxiv.org/html/2111.05249), [project page, search](https://www.dgp.toronto.edu/projects/breaking-good/)
- Finds the ways a shape most easily separates, in the same spirit as vibration modes, by adding a sparse penalty on jumps across tetrahedron faces. Typically 10 to 40 modes; 0.63 to 11.6 s per mode for meshes of about 3,000 to 15,000 tetrahedra. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2111.05249)
- At run time an impact is one matrix multiply, about 1 to 2 ms on a laptop CPU. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2111.05249)
- **Anisotropy:** a weight per direction controls which faults are cheap. Weights of (10, 10, 1) favour one fault direction, which the paper uses to imitate wood. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2111.05249)
- **Stated limits:** stiff brittle materials only, no partial cracks, no secondary breaks, result depends on mesh resolution, and the impact direction has little effect on which fault appears. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2111.05249)
- Code is GPL-3.0. — [GitHub API listing](https://api.github.com/search/repositories?q=repo:Breaking-Bad-Dataset/Breaking-Bad-Dataset.github.io+repo:sgsellan/fracture-modes+repo:david-hahn/FractureBEM+repo:david-hahn/FractureRB+repo:ai4ce/GARF+repo:Terascale-All-sensing-Research-Studio/FantasticBreaks), [repository](https://github.com/sgsellan/fracture-modes)

#### Crack prediction in mechanics (2D, useful for method)
- **Mechanical MNIST Crack Path and MultiRes-WNet (Mohammadzadeh and Lejeune, 2021).** Image-to-image: a grid of material stiffness goes in, the damage field comes out. 60,000 training and 10,000 test simulations. Mean F1 0.870 overall, 0.893 on continuous cracks and 0.693 on discontinuous ones. By eye, 78.77% were correct, 9.84% were plausible alternatives and 11.39% wrong. — [arXiv via ar5iv](https://ar5iv.labs.arxiv.org/html/2108.03995)
- **Microcrack-GNN (Perera, Guzzetti, Agrawal, 2021).** Four graph networks predict stress intensity at each crack tip, which tips move, and where. 960 XFEM simulations with 5 to 19 cracks. Crack-path error at most about 2.53%; 6 to 25 times faster than the solver. Predictions show kinks where cracks join. — [arXiv via ar5iv](https://ar5iv.labs.arxiv.org/html/2107.05142)
- **Learning to Fail (Schwarzer et al., 2018).** Graph convolution plus LSTM on 145 finite-discrete element simulations of a concrete sheet. Predictions take seconds, against about 4 hours on 400 processors. Total damage within about 3%, but time to failure correlates only weakly (r = 0.46). — [arXiv via ar5iv](https://ar5iv.labs.arxiv.org/html/1810.06118)
- **Probabilistic crack path (Pele et al., arXiv December 2021).** Not a neural network. The crack grows one point at a time, with the next point drawn from a probability based on distance and angle to nearby aggregates. Fitted on only 35 simulations; tested with Fréchet distance and tortuosity (how winding the path is). One path takes about 13 s, against about 44 hours for the solver. — [arXiv via ar5iv](https://ar5iv.labs.arxiv.org/html/2112.13578)

#### Gaussian splatting and video (2026)
- **GaussianFluent (Huang et al., arXiv January 2026).** The learned part is the inside of the object: MVInpainter and SD-XL inpainting on X, Y and Z slices fill the interior with texture before it breaks. The break itself is a continuum damage material point simulation. 0.39 to 5.12 s per frame by example. Material parameters are set by hand. — [arXiv](https://arxiv.org/html/2601.09265)
- **Fracture-GS (Wang, Wu, Song, Xu, ICLR 2026).** A material point collision solver plus a geometric repair step that fills holes left in the splats when fragments separate. Tested on three objects; not real time; interior surfaces that were never seen cannot be recovered. Code listed as "to be confirmed". Read through a third-party summary because OpenReview asked for a browser check. — [third-party notes](https://en.papernotes.org/ICLR2026/3d_vision/fracture-gs_dynamic_fracture_simulation_with_physics-integrated_gaussian_splatti/)
- **FracGen (Nguyen, Zhang, Bhattad, arXiv September 2026) [read].** One photo plus loading, material and fracture settings gives a video of the object stretching and tearing. Adapts the Wan video model with LoRA, and also predicts flow, strain, stress and damage maps, with a loss that keeps them mutually consistent. Trained on 4,212 simulated samples from 6 objects; tested on 2,808 from 4 held-out objects. FVD 266 against 832 to 1,533 for fine-tuned baselines. The consistency loss cut map error from 0.0253 to 0.0175. Covers pulling apart, not impacts. — [arXiv](https://arxiv.org/pdf/2609.38152)

#### Diffusion
- No paper was found that uses diffusion to generate how a solid object breaks. Two separate searches gave the same answer.
- Diffusion is used for **putting fragments back together**, for example FragmentDiff (SIGGRAPH Asia 2024) and PuzzleFusion++ (ICLR 2025). — [FragmentDiff PDF, search](https://cg.cs.tsinghua.edu.cn/papers/SIGASIA-2024-FragmentDif.pdf), [PuzzleFusion++, search](https://www.arxiv.org/pdf/2406.00259)
- It is also used for **underground crack networks**: a VAE plus latent diffusion generates 2D and 3D binary fracture networks, conditioned on sparse borehole data. It matched 99.6% of well observations in 2D and 84.2% of well voxels in 3D (Shen, Yoon, Lee, October 2026). — [arXiv abstract](https://arxiv.org/abs/2610.14412)

#### Reinforcement learning
- No use of reinforcement learning to generate breaks was found. The nearest work steers a crack: a DDPG agent controls crack growth in a brittle material simulated in Abaqus. — [JPT, search](https://jpt.spe.org/controlling-crack-propagation-using-reinforcement-learning)

### Inferences
- The project's setup (network sees a toughness field, outputs a surface in one pass, is scored by surface energy) was not matched by anything found. The closest in input and output is MultiRes-WNet; the closest in purpose is DeepFracture. Both copy a solver's answers; neither is scored by energy.
- A surface stored as a height map avoids the step that dominates DeepFracture's time and sank the TU Delft approach (turning a voxel or distance field into pieces). The price is that overhangs, branching and more than two pieces per cut cannot be represented.
- DeepFracture's random code matters. One toughness field and one impact should allow several valid breaks, and a network trained on plain squared error without such a code would tend to average them into a smooth surface. MultiRes-WNet's 9.84% "plausible alternative" cases show the same problem when scoring.
- A single network conditioned on the toughness field has no need to be retrained per object, which is DeepFracture's main stated weakness.

### Gaps
- TU Delft thesis: training data, error numbers and code not confirmed. The record page did not respond and the PDF was too large for the tool.
- Whether DeepFracture's Hugging Face dataset has its own licence was not checked on Hugging Face.
- Physics-informed networks that minimise fracture energy directly (the "deep energy method" in mechanics) were not searched for. That is the most likely place to find prior work on energy-scored training.
- Commercial tools (Houdini, Unreal Chaos) were not covered; one search found no learned fracture tool for Houdini.

## 2. Which methods handle the fine detail of the broken face, and how do non-learned methods add it?

### Takeaway
No learned method found generates fine detail on the broken face as a goal; DeepFracture's detail is limited by its voxel grid. The graphics answer is nearly always the same: make the material's toughness vary in space and let the crack follow the weak parts. Chen et al. (2014) minimise the same kind of energy as this project, starting from a coarse cut.

### Cited Findings

#### Chen et al. 2014: the closest match to this project [read]
- Zhili Chen, Miaojun Yao, Renguo Feng, Huamin Wang, Ohio State University. "Physics-Inspired Adaptive Fracture Refinement." — [PDF](https://wanghmin.github.io/publication/chen-2014-pia/Chen-2014-PIA.pdf)
- Takes a coarse fracture surface and moves it to reduce **E(S) = the integral of ψ over the surface S**, by gradient descent with mesh refinement. ψ is a modified strength field. — [PDF](https://wanghmin.github.io/publication/chen-2014-pia/Chen-2014-PIA.pdf)
- **ψ = material strength minus estimated stress**, with the stress estimated from the distance to the coarse surface. This keeps the detailed surface near the planned one and gives an artist a single weight to tune. — [PDF](https://wanghmin.github.io/publication/chen-2014-pia/Chen-2014-PIA.pdf)
- The strength field can come from a procedural solid texture, be synthesised from example images, or be painted. Gradients are taken at several resolutions to avoid local minima. — [PDF](https://wanghmin.github.io/publication/chen-2014-pia/Chen-2014-PIA.pdf)
- **Marble:** strength is tied to the visible pattern. Blue veins are high-frequency Perlin noise (fine, hard grain); white areas are low-frequency (smooth, soft). 256 triangles became 174,000 in 11.7 s from a 50³ grid. — [PDF](https://wanghmin.github.io/publication/chen-2014-pia/Chen-2014-PIA.pdf)
- **Wood branch:** soft inside, hard outside, with Perlin noise stretched along the branch so the break favours the axis direction. 60 triangles became 123,000 in 5.0 s from a 32 x 32 x 64 grid. — [PDF](https://wanghmin.github.io/publication/chen-2014-pia/Chen-2014-PIA.pdf)
- **Brick wall:** strong bricks and mortar, weak boundary, so the break follows the joints. 204 triangles became 208,000 in 13.6 s. — [PDF](https://wanghmin.github.io/publication/chen-2014-pia/Chen-2014-PIA.pdf)
- **Stated limits:** not physically accurate; unclear whether it extends to direction-dependent strength; cannot create new cuts because the surface keeps its topology. — [PDF](https://wanghmin.github.io/publication/chen-2014-pia/Chen-2014-PIA.pdf)
- The authors say displacement maps are enough when the details are small, and that larger details need another approach. — [PDF](https://wanghmin.github.io/publication/chen-2014-pia/Chen-2014-PIA.pdf)

#### Hahn and Wojtan: high-resolution crack fronts
- David Hahn and Chris Wojtan, "High-Resolution Brittle Fracture Simulation with Boundary Elements," ACM Transactions on Graphics 34(4), article 151, 2015. Stress is solved on a coarse mesh and interpolated to a much finer crack front, so surface detail is not tied to the mesh. Toughness and strength may vary in space. — [project page](http://pub.ista.ac.at/~wojtan/projects/2015_Hahn_HRBFwBE/)
- Hahn's 2017 thesis says that letting toughness vary in space while the crack grows is what gives visually realistic, highly detailed surfaces; the fine surface is stored implicitly. — [ISTA record](https://research-explorer.ista.ac.at/record/839)
- Slides by Wojtan say the method reproduces chevrons, tongues and roughness correlations, features geologists use to describe natural breaks. — [slides, search](https://indico.oist.jp/indico/event/2/picture/38.pdf)
- Cost: 15 to 40 minutes per break as measured by the DeepFracture authors with the BEM solver. — [DeepFracture](https://arxiv.org/html/2310.13344v2)
- Code for both the 2015 method and the faster follow-up is on GitHub under GPL-2.0. — [FractureBEM](https://github.com/david-hahn/FractureBEM), [FractureRB](https://github.com/david-hahn/FractureRB)

#### Other non-learned methods
- **Material points with rigid bodies (Fan, Chitalu, Komura, ACM TOG 2022).** The time at which each particle is damaged guides small local shifts of the crack surface, under artist control. — [Fan's 2024 thesis record](https://era.ed.ac.uk/items/4382e38b-1572-4dc2-a003-345c522072de/full), [paper record, search](https://hub.hku.hk/handle/10722/320922)
- **Fracture modes:** cuts start on tetrahedron faces and are then smoothed. The authors say smooth faults suit crystal-like cleavage but that wood or clay may not break that way; they suggest adaptive refinement, vertex noise or pre-made splinters to add detail. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2111.05249)
- **Strand-based wood (Li, Schwarz, Palubicki, Pirk, Michels, Benes, SIGGRAPH 2025 conference papers).** Branches are bundles of rods with Cosserat rod physics, breaking in real time; an algorithm turns the broken strands into meshes with splinters. — [paper PDF, search](https://cs.purdue.edu/cgvlab/www/resources/papers/Li-Sigg-2025-stressful.pdf)
- **Interactive Wood Fracture (Hädrich et al., SCA 2020 poster).** Shape matching for the bulk plus Cosserat rod fibres for the grain. — [Eurographics library, search](https://diglib.eg.org/handle/10.2312/sca20201215)
- **Discrete rods for wood (Sutherland, UBC master's thesis, 2012).** Grain direction comes from the bundle structure, not from tuned parameters. — [PDF, search](https://www.cs.ubc.ca/~rbridson/docs/sutherland_msc.pdf)

#### What learned methods do about detail
- DeepFracture ties surface detail to the voxel resolution and says 128³ is already comparable with the outer mesh. It does not mention toughness noise in its training data or roughness of the broken face. It reports that fracture modes give more fragments and coarser surfaces. — [arXiv v2](https://arxiv.org/html/2310.13344v2)
- Breaking Bad's surfaces follow tetrahedron faces; smoothing is left to the user. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2210.11463)

### Inferences
- The project's energy approach has a direct precedent in Chen et al. The differences favour the project: a minimum cut finds the best surface for the whole slab, while Chen et al. move downhill from a given surface and need multi-resolution gradients to avoid getting stuck. Their "subtract a distance term" idea is easy to add and would let an impact plane guide the break.
- Three of their recipes can be copied as toughness fields: marble with grain size tied to the vein pattern, wood with noise stretched along the grain plus a hard rim, and weak layers at boundaries between parts.
- Tying toughness to the solid texture network's own colour and height would make cracks follow visible veins and grain. Chen et al. recommend exactly this link between strength and appearance.
- For wood split across the grain, a height map is a poor fit. The three wood-specific methods all use rods or strands because splinters overhang and separate. Splitting along the grain suits a height map well.
- A learned network that adds fine detail to a coarse break, trained on real scanned breaks, was not found. It looks like an open gap rather than a solved problem.

### Gaps
- Hahn and Wojtan's full paper and thesis could not be opened (file size and access limits), so how they specify the toughness noise, and their own timings, are not confirmed.
- Fan et al. 2022: only abstract-level information; no timings.
- Li et al. 2025: the splinter meshing algorithm was not read in detail.

## 3. How do methods condition on the impact?

### Takeaway
Position is always used; direction is often ignored or limited to the surface normal; energy is often reduced to a threshold that decides how many pieces separate. DeepFracture is the only learned 3D method found that takes all three.

### Cited Findings
- **DeepFracture:** position, direction and strength as 7 numbers, strength scaled by the largest recorded value. Vector quantisation picks the nearest entry in a learned codebook (200 entries in the paper, 450 per shape in the author's [browser demo](https://github.com/nikoloside/deepfracture-live)). Several impacts can be sorted by strength and joined, but the main experiments use one. — [arXiv v2](https://arxiv.org/html/2310.13344v2)
- **Fracture modes:** contact point and surface normal. The push is spread from the contact point by one implicit time step, so it follows distance through the object. Pieces whose movement differs by less than a tolerance are glued together, so scaling the impact is the same as changing the tolerance. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2111.05249)
- **Breaking Bad:** random impact points on the surface, with the threshold randomised per impact to imitate more or less brittle materials. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2210.11463)
- **Fan et al.:** a rigid-body solver finds the impact forces, which are passed back to the damage simulation. — [thesis record](https://era.ed.ac.uk/items/4382e38b-1572-4dc2-a003-345c522072de/full)
- **FracGen:** two opposing pulls drawn as moving blobs in a control video, plus stiffness and the stretch at which damage starts and completes. The last two control when tearing happens under the same force. — [arXiv, read](https://arxiv.org/pdf/2609.38152)
- **Crack-path networks in mechanics** use a fixed load. The Mechanical MNIST set has one displacement pattern and one starting notch for all 70,000 runs. — [Dryad record](https://datadryad.org/dataset/doi:10.5061/dryad.rv15dv486)

### Inferences
- Because DeepFracture snaps each impact to a codebook entry, nearby impacts can give exactly the same break.
- For a slab, the impact can be placed inside the toughness field rather than fed to the network separately: lower the toughness near the contact point and along the strike plane (Chen et al.'s distance term). The network then needs no new input, and the same energy score still applies.
- Strike energy can be mapped to roughness or number of cuts, but no source found gives a tested rule for that in graphics.

### Gaps
- No learned method found was tested on how well breaks change with impact direction or energy alone.
- No graphics source was found that checks an impact-conditioned break against a filmed or scanned real strike.

## 4. What datasets of broken objects exist?

### Takeaway
Simulated data is plentiful (Breaking Bad, over 1 million breaks) but its broken faces are too coarse and smooth to teach surface detail. Real scans are few: 150 paired objects in Fantastic Breaks, mostly thin ceramics, 41 in FRACTURA, and a small set of stone blocks and pots from Athens. No dataset found targets hammer-struck stone or split wood.

### Cited Findings

| Dataset | Real or simulated | Size | Materials | Licence |
|---|---|---|---|---|
| Breaking Bad (2022) | Simulated | 1,047,400 breaks from 10,474 shapes | One uniform brittle material | Paper says code MIT, GitHub says GPL-3.0; each shape keeps its own open licence |
| Fantastic Breaks (2023) | Real scans | 150 paired objects | 115 ceramic, 13 plastic, 7 glass, 4 plaster, 3 wood, 8 other | None stated |
| FRACTURA (2025) | Both | 41 real (292 pieces); 9,727 simulated (53,350 pieces) | Ceramic, bone, eggshell, knapped stone | None stated for the data |
| Labeled Fractured Objects (Athens) | Real scans | 16 objects, 2 to 15 pieces each | Clay, soapstone, marble, millstone | None stated |
| RePAIR (2024) | Real scans | Over 1,000 of about 16,000 fresco fragments | Painted plaster | Non-commercial research only |
| VoxelFragmentML, Iberian vessels (2024) | Simulated | Over 1 million fragments from 1,052 vessels | None (geometric) | Voxel data CC BY-SA 4.0; code MIT |
| Mechanical MNIST Crack Path (2021) | Simulated, 2D | 70,000 runs | Brittle with stiff inclusions | Data CC BY-SA 4.0; code MIT |
| DeepFracture four shapes (2025) | Simulated | 250 usable breaks per shape | One brittle material | Code MIT; data licence not stated |

- **Breaking Bad (Sellán, Chen, Wu, Garg, Jacobson, NeurIPS 2022 datasets track).** 100 breaks per shape: the first 20 fracture modes plus 80 random impacts. Pieces are cut on a coarse cage of 4,000 faces. Compressed size 7.3 GB zipped. Stated limits: brittle only, cracks appear instantly, surfaces follow the tetrahedra, and one uniform material with no preferred direction. The paper's own shape counts disagree (10,474 and 10,221). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2210.11463)
- **Licence conflict:** the paper says the Breaking Bad code is MIT, but the GitHub repository that holds the code for both fracture-modes papers is listed as GPL-3.0. Treat it as GPL-3.0 until checked. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2210.11463), [repository](https://github.com/sgsellan/fracture-modes)
- **Fantastic Breaks (Lamb et al., CVPR 2023).** Broken meshes average 566,630 vertices, against about 4,578 in Breaking Bad. Of 195 broken scans, 126 were struck with a mallet, 25 with a hammer, 26 dropped, 15 naturally damaged and 3 snapped. Most objects are thin shells. Turntable scans. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2303.14152)
- **The real-against-simulated gap, measured:** a fine-scale irregularity score (spherical occupancy at 642 directions) averages 0.525 for real breaks, 0.066 for Breaking Bad and 0.204 for Geometric Breaks. At the coarse scale (42 directions) the values are 0.747, 0.367 and 0.569. The authors say simulated breaks lack fine surface variation. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2303.14152)
- Fantastic Breaks downloads from a Google Drive folder linked on its page, with no licence given. — [project page](https://terascale-all-sensing-research-studio.github.io/FantasticBreaks)
- **FRACTURA (Li et al., GARF, ICCV 2025).** Scanned with an Artec Spider at 0.05 mm stated precision. Real part: 17 bone, 3 eggshell, 9 ceramic and 12 knapped stone objects. The knapped stone has conchoidal (shell-shaped) breaks and 192 real pieces. The simulated part uses the Breaking Bad method for bone and eggshell. — [arXiv](https://arxiv.org/html/2504.05400)
- FRACTURA is on Google Drive. The project page states a licence only for the website (CC BY-SA 4.0), not the data. The code is GPL-3.0. — [project page](https://ai4ce.github.io/GARF/), [GitHub](https://github.com/ai4ce/GARF)
- **Labeled Fractured Objects Repository (Athens University of Economics and Business).** Includes soapstone blocks and columns from Nidaros Cathedral, two millstones and a marble step. Every fragment has a mask marking which surface is broken. Scanner is mostly not stated. — [repository page](https://cgaueb.github.io/fracturedobjects/)
- **RePAIR (Tsesmelis et al., NeurIPS 2024 datasets track).** Fresco fragments from Pompeii, broken in a Second World War bombing. The licence bars commercial use. — [Zenodo, search](https://zenodo.org/records/13993089)
- **VoxelFragmentML (López-Ruiz et al., Computers & Graphics 2024).** Splits voxel models by growing seeds and eroding, at up to 128³. The method is geometric, with no material physics. — [project page](https://alfonsolrz.github.io/VoxelFragmentML), [Zenodo](https://zenodo.org/records/13899699)
- **Mechanical MNIST Crack Path licence and size.** — [GitHub](https://github.com/saeedmhz/Mechanical-MNIST-Crack-Path). The extended version on Dryad is 148 GB, with damage fields on a 256 x 256 grid. — [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.rv15dv486)

### Inferences
- Breaking Bad should not be used to teach what a broken face looks like. Its pieces are useful only for fragment shapes.
- The best candidates for real stone faces are the soapstone, marble and millstone pieces in the Athens repository, because the broken surface is already masked, and the knapped stone in FRACTURA. Both sets are small, so they suit measuring statistics (roughness, slope, spectrum) or patch-based training on random crops more than whole-object training.
- Patch training fits the project's existing method: sliced Wasserstein loss on random crops needs one good surface, not thousands.
- Every real-scan set except RePAIR lacks a stated data licence. Ask the authors before using them in anything published, or limit use to measurements.
- Fantastic Breaks' fine-scale score, or a simpler roughness measure, could serve as the project's test of "does it look natural" in place of energy alone.

### Gaps
- Scan resolution for the Athens stone pieces is not stated, so whether grain-scale detail survives is unknown without opening the files. No files were downloaded.
- No dataset of scanned split wood was found; Fantastic Breaks has only 3 wooden objects.
- The full RePAIR licence text was seen only in excerpts.

## 5. What do the sources say fails?

### Takeaway
Five problems recur: networks tied to one shape, broken faces that are too smooth, slow conversion from a field to separate pieces, uniform materials, and weak evaluation with no real breaks to compare against.

### Cited Findings
- **One shape per network.** DeepFracture's quality falls as more shapes are trained together. — [arXiv v2](https://arxiv.org/html/2310.13344v2)
- **Too smooth.** Breaking Bad and fracture modes follow the mesh; real breaks measure about eight times higher on fine-scale irregularity (0.525 against 0.066). — [Fantastic Breaks](https://ar5iv.labs.arxiv.org/html/2303.14152)
- **Field to pieces is slow.** 5.9 of DeepFracture's 6.19 seconds go to segmentation and mesh cutting. — [arXiv v2](https://arxiv.org/html/2310.13344v2). The TU Delft thesis stopped at the same step. — [search](https://repository.tudelft.nl/record/uuid:8c741d2d-11e9-4c65-803c-3357da66f543)
- **Uniform material.** Breaking Bad assumes one material with no preferred direction; DeepFracture leaves materials to future work. — [Breaking Bad](https://ar5iv.labs.arxiv.org/html/2210.11463), [DeepFracture](https://arxiv.org/html/2310.13344v2)
- **Discontinuous or joining cracks.** F1 falls from 0.893 to 0.693 on discontinuous paths; graph networks show kinks where cracks meet. — [MultiRes-WNet](https://ar5iv.labs.arxiv.org/html/2108.03995), [Microcrack-GNN](https://ar5iv.labs.arxiv.org/html/2107.05142)
- **Weak evaluation.** DeepFracture reports plots but no error numbers or user study. Fracture-GS has no ground truth and scores against itself on three objects. — [DeepFracture](https://arxiv.org/html/2310.13344v2), [Fracture-GS notes](https://en.papernotes.org/ICLR2026/3d_vision/fracture-gs_dynamic_fracture_simulation_with_physics-integrated_gaussian_splatti/)

### Inferences
- The project avoids the first, third and fourth problems by design: it works on a slab's toughness field, outputs a height map, and allows toughness to vary.
- The second and fifth are where it is exposed. Low surface energy does not prove that a break looks natural; a minimum-energy surface tends to be smoother than a real one unless the toughness field itself carries the right grain. A comparison with real scanned surfaces would test this directly.

### Gaps
- No source was found that compares learned breaks with real scanned breaks on roughness.
