# Neural surrogates for fracture physics and neural generators of rough surfaces

Notes gathered 2026-12-20. How far each source was checked is marked where it matters:

- No mark: the abstract page, HTML text or extracted PDF text was read.
- "(search extract only)": only a search-engine extract was seen. Confirm before quoting.

## Surrogates for crack propagation and phase-field fracture

### Takeaway
Image-to-image U-Nets and conditional diffusion models draw the sharpest crack fields. FNO and DeepONet smear localized cracks. Training a network only on the fracture energy (deep Ritz) works on simple cases, but it costs more than finite elements and failed on every multi-crack case in one independent test. Errors concentrate where the crack localizes and near bifurcations, where a probabilistic output is the recommended answer.

### Cited Findings

**Benchmarks**
- *Fracture-Bench* (Krishnan U., Hakimzadeh, Saha, Rashid, Graham-Brady, Goswami, arXiv, Nov 2026) compares FNO, DeepONet, Latent DeepONet, UNet and a conditional diffusion model on identical splits of 1,000 and 4,000 2D simulations — [arXiv 2611.03473](https://arxiv.org/pdf/2611.03473)
- Its Dataset 2 is the closest analogue to this project: predict the final crack from a material map (a plate with two inclusions ten times stiffer or ten times more compliant). Results on one A100 — [arXiv 2611.03473, Table 4](https://arxiv.org/pdf/2611.03473)

| | FNO | DeepONet | UNet | Diffusion (cDDPM) |
|---|---|---|---|---|
| Mean test MSE (x10^-4) | 3.85 | 17.2 | 2.93 | 0.45 |
| Training time (h) | 2.48 | 18.60 | 0.87 | 23.02 |
| Inference per sample (s) | 0.16 | 0.00062 | 0.0059 | 706 |
| Parameters (millions) | 37.80 | 6.10 | 124.40 | 31.79 |

- On sharpness, the authors say the diffusion model and the UNet "generate the sharpest crack representations", while DeepONet gives noticeably more diffuse damage — [arXiv 2611.03473](https://arxiv.org/pdf/2611.03473)
- The ranking flips on the space-time task (Dataset 1). FNO and Latent DeepONet reach test MSE of order 10^-6, and the diffusion model converged only at the coarsest time resolution — [arXiv 2611.03473](https://arxiv.org/pdf/2611.03473)
- For every architecture the error concentrates in the final load steps and near bifurcations. Initial cracks less than one grid cell apart can end in different paths, and the authors call a probabilistic prediction "more appropriate than a single field" there — [arXiv 2611.03473](https://arxiv.org/pdf/2611.03473)
- Their audit of eleven public sources (about 700,000 simulations) found more than 99.7% are 2D, brittle, quasi-static and tensile. None has physically grown 3D cracks or a matching experiment — [arXiv 2611.03473](https://arxiv.org/pdf/2611.03473)
- *Towards Robust Surrogate Models* (Hamdi and Lejeune, 2025) uses 6,000 2D simulations on a 128x128 grid. Mean Dice (overlap, 1 is perfect) was 0.6208 for an FNO with 465,557 parameters and 0.6804 for a UNet with 1,926,689 parameters. Stacked ensembles reached 0.7333 and 0.7325 — [arXiv 2507.07237](https://arxiv.org/html/2507.07237v2)
- The same paper reports FNO fields smoother and less sharply defined than the solver's, attributed to spectral bias, and strong sensitivity to initialization — [arXiv 2507.07237](https://arxiv.org/html/2507.07237v2)
- It also says MSE pushes the network toward averaged predictions, and that because cracks cover about 2% of pixels MSE is dominated by undamaged background — [arXiv 2507.07237](https://arxiv.org/html/2507.07237v2)

**Training on the fracture energy**
- Manav, Molinaro, Mishra and De Lorenzis (2024) minimize the phase-field energy directly with a network (deep Ritz). The loss is the logarithm of the total energy, the 2D networks have 8 hidden layers of 400 units, and each problem is trained separately — [arXiv 2404.13154](https://arxiv.org/html/2404.13154v1)
- Training took up to an order of magnitude longer than the finite-element solution — [arXiv 2404.13154](https://arxiv.org/html/2404.13154v1)
- Smooth tanh activations gave oscillating gradients and could send the crack the wrong way. A ReLU variant with learnable coefficients, the RPROP optimizer (L-BFGS failed, Adam was worse) and warm starts from the previous load step fixed most of this — [arXiv 2404.13154](https://arxiv.org/html/2404.13154v1)
- Results still varied by seed: 1 of 8 networks failed the branching case, 2 of 8 the coalescence case. Curved paths gave higher damage energy than finite elements — [arXiv 2404.13154](https://arxiv.org/html/2404.13154v1)
- In Hamdi and Lejeune's harder test (10 to 20 starting cracks), none of 12 such networks converged to the correct pattern. Each took about 24 hours on a V100, against 2.74 to 5.42 hours per simulation on a 16-core CPU — [arXiv 2507.07237](https://arxiv.org/html/2507.07237v2)
- Goswami, Yin, Yu and Karniadakis (2021) combine the two routes in V-DeepONet: governing equations in variational form plus some labelled data, so one network covers many initial cracks. The abstract gives no error numbers — [arXiv 2108.06905](https://arxiv.org/abs/2108.06905)
- Later work extends deep Ritz to anisotropic, higher-order phase-field fracture (Plungė, Brommer, Edwards, Kakouris, 2026; search extract only), which is relevant to wood grain — [arXiv 2603.20120](https://arxiv.org/abs/2603.20120)

**Graph networks**
- ADAPT-GNN (Perera and Agrawal, 2022) predicts displacement and crack fields on the adaptive mesh. Maximum test errors were 1.98%, 2.74% and 0.19% for the two displacements and the phase field — [arXiv 2208.14364](https://ar5iv.labs.arxiv.org/html/2208.14364)
- Its headline speed-up is 15x to 36x, measured on a GPU against a serial MATLAB solver. The authors say a solver on 16 to 32 processors might match it. It does not handle shear, centre cracks or dynamic effects — [arXiv 2208.14364](https://ar5iv.labs.arxiv.org/html/2208.14364)

**Pretraining across materials**
- Marcato et al. (Los Alamos, 2025) pretrain a transformer of about 20M parameters on cheap rule-based fracture data, then on phase-field data. Pretraining improved validation performance by 72% when only 5,000 phase-field samples were available — [arXiv 2507.23077](https://arxiv.org/html/2507.23077v1)
- A new material needed one fine-tuning sample (titanium) to about 20 (concrete). Pretraining used 64 H100 GPUs for about eight days. The paper gives both "over 400,000" and "2 million" for its simulation count without reconciling them — [arXiv 2507.23077](https://arxiv.org/html/2507.23077v1)

### Inferences
- The project's hybrid (solved examples, plus the energy of the network's own answer, plus polishing) is a sensible place to be. Energy-only training is the fragile option in this literature, and labels or warm starts are what stabilize it.
- A conv net or U-Net is the right family for a toughness-slab-to-height-field map. The benchmark evidence points away from FNO and DeepONet when the target is one sharp, localized field.
- The benchmark diffusion model wins on accuracy but takes 706 s per sample, so few-step sampling is a requirement here, not an optimization.
- Speed-up figures mix baselines (serial MATLAB, 16-core CPU) and should not be compared across papers.

### Gaps
- No surrogate was found that predicts a 3D break as a height field from a toughness volume. The published work is almost all 2D crack paths.
- No benchmark reports roughness statistics (power spectrum, Hurst exponent) of predicted cracks.
- Quek, Yong and Guilleminot study phase-field fracture with random toughness fields ([NSF PAR 10539884](https://par.nsf.gov/servlets/purl/10539884), search extract only). This is the closest match to a random toughness input and was not read in full.

## Why regression losses blur, and what gives sharp, varied outcomes

### Takeaway
A pixel-wise loss returns an average over plausible answers, which is smooth and is not itself a valid break. Two remedies are well supported: change the loss so missing fine detail costs something (spectral amplitude losses, distribution losses), or add a random input and train a generator. Predicting the mean with the existing network and generating only the residual is the cheapest generative step from where the project is.

### Cited Findings

**Why it blurs**
- Koda and Mallikarjunaiah (2026) describe this for cracks: at a bifurcation a deterministic model averages the permissible paths, and the averages "do not represent realizable fracture states" — [arXiv 2607.11971](https://arxiv.org/pdf/2607.11971)
- Subich, Husain, Separovic and Yang (ICML 2025) describe the "double penalty": a sharp feature in slightly the wrong place is punished twice, so MSE rewards reducing the amplitude of unpredictable scales (explanation from search extract) — [arXiv 2501.19374](https://arxiv.org/html/2501.19374v2)

**Sharper without a generative model**
- Subich et al. separate the loss from lost amplitude from the loss from decorrelation. Fine-tuning GraphCast this way improved its effective resolution from 1,250 km to 160 km — [PMLR v267](https://proceedings.mlr.press/v267/subich25a.html)
- Yan et al. (NeurIPS 2024) replace MSE with two Fourier terms. One matches spectral amplitude, the other matches image structure through correlation. Training starts on the correlation term and shifts toward the amplitude term — [NeurIPS 2024 paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/b54532b0e57eb963b19e00583376cda3-Paper-Conference.pdf)
- For a ConvLSTM on their synthetic dataset, perceptual error (LPIPS) fell from 0.2538 to 0.1092 and MAE also fell, from 196.4 to 180.1. The abstract notes a small trade-off in pixel-wise accuracy across the wider tests — [NeurIPS 2024 paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/b54532b0e57eb963b19e00583376cda3-Paper-Conference.pdf)
- Amplitude matching alone is not enough because it ignores phase, so the authors say a second term is required — [NeurIPS 2024 paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/b54532b0e57eb963b19e00583376cda3-Paper-Conference.pdf)
- The sliced Wasserstein texture loss (Heitz et al., CVPR 2021) projects features on random directions, sorts them and compares the sorted lists. It captures the full feature distribution, where a Gram matrix does not (search extract only) — [arXiv 2006.07229](https://arxiv.org/pdf/2006.07229)

**Mean plus generated residual**
- CorrDiff (Mardani et al., NVIDIA, v4 2024) predicts the mean with a UNet, then generates the residual with a diffusion model. The residual has lower variance than the full target, so it is easier to learn — [arXiv 2309.15214](https://arxiv.org/html/2309.15214v4)
- Generating the full field directly converged slowly and gave poor images with incoherent structure — [arXiv 2309.15214](https://arxiv.org/html/2309.15214v4)
- CorrDiff restored variance the UNet lacked, most strongly for radar, at a small cost in MAE (2.54 against 2.51 for radar). It had a better probabilistic score (CRPS) than the UNet at all 205 test times. It trained on 24,154 images and samples in 18 steps — [arXiv 2309.15214](https://arxiv.org/html/2309.15214v4)

**Diffusion applied to cracks**
- Koda and Mallikarjunaiah's diffusion model (36.3M parameters) kept Dice 0.929 after 50 self-fed steps against 0.423 for a U-Net trained the same way. Sample variance concentrated at branching junctions — [arXiv 2607.11971](https://arxiv.org/pdf/2607.11971)
- **Treat that headline with caution.** In the same table, predicting no change at all scored 0.987, better than both models, because the cracks moved only 0.50 pixels on average over the 50 steps. On a single step the U-Net also beat the diffusion model (0.9970 against 0.9945) — [arXiv 2607.11971, Tables 7 and 8](https://arxiv.org/pdf/2607.11971)
- It needs 3.6 s per step on an H100 against 4.2 ms for the U-Net. Cutting 1,000 denoising steps to 100 without retraining dropped Dice from 0.995 to 0.160 — [arXiv 2607.11971](https://arxiv.org/pdf/2607.11971)

**Sampling from an energy, without example data**
- DiffUCO (Sanokowski, Hochreiter, Lehner, ICML 2024) trains a diffusion model from an energy function alone. Its loss combines expected energy with an entropy term scaled by a temperature that is annealed to zero, which keeps samples varied early on — [arXiv 2406.01661](https://arxiv.org/html/2406.01661v3)
- It is tested on graph problems of up to 800 to 1,200 nodes, including Maximum Cut. The authors say the learned distribution always keeps some bias and that large dense graphs are costly in memory and time — [arXiv 2406.01661](https://arxiv.org/html/2406.01661v3)

### Inferences
- The project's L1 loss on height and slope has the same problem as MSE. It returns roughly a median, so wherever two breaks cost nearly the same the network settles between them.
- The solver gives one answer per toughness volume, so the outcome is not truly random. It behaves as if it were, because tiny changes in toughness can switch the path. More network capacity alone is unlikely to remove the smoothing near those switches.
- The 50 polishing steps on the energy cannot restore lost roughness reliably. They move to a nearby local minimum, and an averaged surface is a poor start.
- Suggested order of trial: (1) add a spectral amplitude term and a sliced Wasserstein term on height and slope to the current training, which needs no new model; (2) add a random input and a small residual generator, following CorrDiff; (3) distil the sampler to one or two steps; (4) try energy-based sampling only as an experiment.
- The project already has a sliced Wasserstein loss for textures, so step 1 is low risk.
- A residual generator that reads hashed noise at each lattice cell, with a bounded neighbourhood, would keep the seam and determinism rules.

### Gaps
- No paper was found that applies spectral or sliced Wasserstein losses to fracture surfaces. The evidence is from weather and texture work.
- No flow-matching surrogate for brittle fracture mechanics was found. One 2026 paper uses flow matching for fracture network geometry, not for surfaces ([arXiv 2611.40168](https://arxiv.org/pdf/2611.40168), search extract only).

## Generative models for rough natural surfaces

### Takeaway
Searches found no GAN or diffusion model that generates 3D rock or wood fracture surfaces as height maps with a controlled roughness exponent. That appears to be an open gap. The nearest working examples are a GAN for metal surface topography, which had a measurable spectrum error, and a terrain diffusion model that already has the seam-free, seed-consistent, random-access behaviour this project requires.

### Cited Findings

**Surface topography GAN**
- Seo, Rao and Raeymaekers (*Friction*, 2023) train a progressively growing GAN on 512x512 height maps of 3D-printed metal. The 18,000 training maps are random crops of only 36 measured areas — [NSF PAR 10497532](https://par.nsf.gov/servlets/purl/10497532)
- Its spectrum was wrong in a consistent way: low frequencies too weak, high frequencies too strong. Median average roughness (Sa) was 34.7% lower than measured. Asperity density, radius and height spread differed by 17%, 36% and 29% — [NSF PAR 10497532](https://par.nsf.gov/servlets/purl/10497532)
- Each map was normalized before training, so the absolute height range has to be put back afterwards. The authors tie variation in the roughness parameters to that rescaling — [NSF PAR 10497532](https://par.nsf.gov/servlets/purl/10497532)

**Terrain**
- Terrain Diffusion (Goslin, 2025, v3 Jan 2026) generates unbounded height fields where the same seed and region always return the same values in any query order, at bounded cost per region — [arXiv 2512.08309](https://arxiv.org/html/2512.08309v3)
- It averages overlapping windows with a linear weight and uses a consistency-distilled core model with 2 steps. FID was 14.78, against 12.72 for the same model without tiling, 74.44 for naive tiling and 196.70 for blended Perlin noise — [arXiv 2512.08309](https://arxiv.org/html/2512.08309v3)
- A 512x512 region takes 0.66 s in steady state on an RTX 3090 Ti — [arXiv 2512.08309](https://arxiv.org/html/2512.08309v3)
- It predicts height as a low-frequency channel plus a residual about 30 times smaller. Without that split, small model errors show up as about 25 m of noise on the terrain — [arXiv 2512.08309](https://arxiv.org/html/2512.08309v3)

**Real breaks against simulated ones**
- Fantastic Breaks (Lamb et al., CVPR 2023) pairs 150 real broken objects with intact versions, scanned in 3D. Of 195 broken items collected, 155 are ceramic and 4 are wood — [arXiv 2303.14152](https://www.arxiv.org/pdf/2303.14152v4)
- It measures how many surface directions a fracture face covers ("spherical occupancy"). At fine scale the mean is 0.525 for real breaks and 0.066 for the simulated Breaking Bad dataset. At coarse scale it is 0.747 against 0.367 — [arXiv 2303.14152](https://www.arxiv.org/pdf/2303.14152v4)

**Rock fracture work that is not a surface generator**
- A DDPM preprint for rock fracture networks models dip, trace length, aperture and roughness as parameters, with fractal dimension and NURBS for roughness (search extract only) — [Research Square rs-6333508](https://sciety.org/articles/activity/10.21203/rs.3.rs-6333508/v1)
- STGAN combines StyleGAN and a transformer to rebuild 3D digital rock (pores and grains) in shale, not fracture surfaces (search extract only) — [Int. J. Coal Sci. Technol. 2025](https://link.springer.com/article/10.1007/s40789-025-00746-9)

**Controlling the roughness exponent**
- The established way to set roughness is not neural. Spectral synthesis takes the Hurst exponent, roughness and anisotropy as direct inputs, for example in the Python library PySimFrac (search extract only) — [arXiv 2309.13849](https://arxiv.org/pdf/2309.13849)
- Measured Hurst exponents depend on both the generation algorithm and the analysis method, so the measured value can differ from the one requested (search extract only) — [arXiv cond-mat/0110031](https://arxiv.org/pdf/cond-mat/0110031)
- Generative Fractional Diffusion Models (Nobis et al., NeurIPS 2024) use a Hurst index, but it controls the noise process over diffusion time, not the roughness of the generated surface (search extract only) — [arXiv 2310.17638](https://arxiv.org/abs/2310.17638)

### Inferences
- Split the break into two bands. Let the physics model set the large-scale shape, and let a generator or a spectral method add the fine scale, with its target spectrum set per material. This gives direct control of the roughness exponent, which none of the neural methods found offer.
- The Seo result is a warning: a surface GAN can look right and still have the wrong spectrum. Check the radially averaged power spectrum, not only images.
- Spherical occupancy is easy to compute from a height map's normals and gives published reference values for real breaks. A single height field cannot cover directions that face backwards, so its maximum is about half, and it should be compared with that in mind.
- Predicting a coarse channel plus a small residual, as in Terrain Diffusion, suits the project's 32-voxel height range and fits the residual-generator plan.
- Training data is the real constraint. The GAN example shows 36 scans can be stretched to 18,000 crops, so a few dozen scans of real breaks may be enough to start.

### Gaps
- No learned generator of rock joint, concrete or wood fracture height maps was found, and no published result shows a neural model hitting a requested Hurst exponent. This comes from about five searches, so it is not proof that none exists.
- Wood is almost absent: no learned model of splintered or fibrous breaks was found.

## Dynamic fracture effects and hammer blows

### Takeaway
Nothing ready to use was found for the surface a hammer blow leaves. Learned impact models exist in computer graphics and decide where an object splits, not what the broken face looks like. Learned models of dynamic branching exist at atomic scale or in 2D.

### Cited Findings
- DeepFracture (Huang and Kanai, arXiv 2023, revised 2025) maps an impact's position, direction and strength to a segmented signed distance field of the fragments. It trains on 200 boundary-element simulations per shape — [arXiv 2310.13344](https://arxiv.org/html/2310.13344v2)
- It takes 6.19 s at 128^3 and 28.41 s at 256^3, against 18.7 minutes for the simulation — [arXiv 2310.13344](https://arxiv.org/html/2310.13344v2)
- Each shape needs its own model, at about 24 to 26 hours of training. It handles single collisions only, and the paper does not evaluate how smooth its fracture faces are — [arXiv 2310.13344](https://arxiv.org/html/2310.13344v2)
- Breaking Good / Fracture Modes (Sellán et al., SIGGRAPH Asia 2022) is not a neural method. It precomputes an object's natural ways of breaking and projects an impact onto them in 1 to 2 ms — [ar5iv 2111.05249](https://ar5iv.labs.arxiv.org/html/2111.05249), venue from the [project page](https://www.dgp.toronto.edu/projects/breaking-good/)
- Its authors state that wood and clay do not necessarily break along smooth faults like theirs, and that the fault does not depend on impact direction — [ar5iv 2111.05249](https://ar5iv.labs.arxiv.org/html/2111.05249)
- Lu and Yang (2026) train a diffusion model on molecular dynamics of aluminium nitride. It reproduces crack initiation and branching from the starting microstructure and extends to unseen multi-crack cases. The abstract gives no speed-up figure — [arXiv 2603.13445](https://arxiv.org/abs/2603.13445)
- Buehler (*J. Appl. Mech.*, 2022) did similar work with a transformer diffusion model on a small atomistic dataset, covering crack dynamics, instabilities and initiation (search extract only) — [MIT DSpace](https://dspace.mit.edu/handle/1721.1/148574)
- The Los Alamos foundation model uses a dynamic phase-field formulation, but only constant-velocity stretching in 2D. Impact is not covered — [arXiv 2507.23077](https://arxiv.org/html/2507.23077v1)
- Crack speed does change the surface. Hull (1996) links the change from smooth "mirror" to rougher "mist" to crack velocity, at about 0.1 of the shear wave speed for a decelerating crack (search extract only) — [Springer BF00372198](https://link.springer.com/doi/10.1007/BF00372198)

### Inferences
- For a hammer break, a hand-built rule on top of the learned surface is the practical choice: raise roughness with distance from the impact point and with blow strength, following the mirror, mist and hackle sequence. It would be an approximation informed by the physics and should be described that way.
- If a residual generator is built, "roughness level" can be one of its conditioning inputs, so saw, slow split and hammer blow share one model.
- Fracture Modes could decide where a whole object splits, with this project's network supplying the face.

### Gaps
- No dataset was found that pairs impact conditions with measured fracture surfaces.
- Mirror, mist and hackle are described mainly for glassy brittle solids. Whether the sequence is visible in coarse-grained stone was not checked, and it should not be assumed for wood.

## Differentiable solvers that could sit inside a network

### Takeaway
All the needed pieces exist: a layer that outputs a relaxed minimum cut, a fast total-variation layer, and surface-finding layers from eye-scan segmentation. The last group is the closest match, because it solves the same problem (one height per column through a cost volume, with a smoothness limit) with learned costs. Cost and scale are the limits. The published versions run on 2D slices, not large 3D slabs.

### Cited Findings

**Surface-finding layers (closest match)**
- Xie et al. (2020) have a network predict the cost of each surface position per column, then solve for the globally best surfaces with an interior-point layer that passes gradients back, using the OptNet technique — [arXiv 2007.01259](https://arxiv.org/pdf/2007.01259)
- The solver converges in fewer than 10 iterations in their setting. All experiments are 2D slices. The 3D version is formulated, but they describe it as computationally demanding — [arXiv 2007.01259](https://arxiv.org/pdf/2007.01259)
- Xie, Xu, Wang and Wu (*Biomed. Opt. Express*, 2023) use differentiable dynamic programming instead. The maximum is replaced by a smooth version (LogSumExp), and neighbouring columns may differ by at most a set amount — [PMC10368040](https://pmc.ncbi.nlm.nih.gov/articles/PMC10368040)
- On clean data the layer barely changed the error (1.88 against 1.90 micrometres). With added noise it nearly halved it (4.05 against 7.83). Training became about 3 to 4 times slower, and the method works along one 2D slice at a time — [PMC10368040](https://pmc.ncbi.nlm.nih.gov/articles/PMC10368040)

**Minimum-cut layer**
- Djolonga and Krause (NeurIPS 2017) relax the cut to a continuous output, recover the exact cut by thresholding, and give an approximate Jacobian. The backward pass takes time linear in nodes plus edges, in about 10 lines of PyTorch — [NeurIPS 2017 paper](https://proceedings.neurips.cc/paper/2017/file/192fc044e74dffea144f9ac5dc9f3395-Paper.pdf)
- Adding it to a small network for segmentation with 0.1% of labels revealed raised mean accuracy from 0.8103 to 0.9121 — [NeurIPS 2017 paper](https://proceedings.neurips.cc/paper/2017/file/192fc044e74dffea144f9ac5dc9f3395-Paper.pdf)

**Total-variation layer**
- Yeh, Hu, Ren and Schwing (2022) give a GPU layer that solves total-variation smoothing exactly in 1D, and in 2D by alternating rows and columns, with a trainable strength. It was 1,770 times faster than a generic convex-optimization layer and 37 times faster than a specialized CPU solver, on batches of 256 signals of 32x32 — [arXiv 2204.03643](https://ar5iv.labs.arxiv.org/html/2204.03643)
- It also has a sharpening mode, which returns twice the input minus the smoothed version. Accuracy gains in their vision tasks were small — [arXiv 2204.03643](https://ar5iv.labs.arxiv.org/html/2204.03643)

**Keeping the existing solver**
- Berthet et al. (2020) make any discrete solver differentiable by adding random noise to its inputs and averaging the results. The amount of noise controls the smoothness, and existing solvers can be used unchanged — [arXiv 2002.08676](https://arxiv.org/abs/2002.08676)

### Inferences
- **The simplest use of the exact solver is at the end, not inside.** Let the network choose the costs (or add a learned, random change to the toughness), then run the project's existing least-energy solver once. The result is exactly a least-energy surface, so it is as sharp as the solver's own.
- Perturbing the toughness with hashed random noise and re-solving gives varied, physically consistent breaks with no training at all. This is the natural baseline for any generator to beat.
- That baseline also makes training data: many solved breaks for one coarse toughness map are exactly the multi-answer examples a residual generator needs.
- The Berthet averaging gives useful gradients, but its averaged output is blurred for the reason given above. Use it for training only, and take one unaveraged solve at inference.
- A global solve is a risk for the project's seam rule, since a minimum cut can depend on the whole slab. A conv net with a bounded neighbourhood does not have this problem. If the solver runs at inference, do it once per object face rather than per tile.

### Gaps
- No example was found of any of these layers applied to fracture surfaces or to a full 3D minimum surface inside a network.
- Run times on a slab of this project's size (32 voxels thick) were not found and would have to be measured.
- Generic differentiable fracture simulators were not covered, for lack of time.
