# Losses and training practice for exemplar-based neural texture synthesis (sliced Wasserstein and Gram losses)

Research date: 19 December 2026. These notes record what each source says; they make no recommendation about how the project should be built.

How sources were read (affects how far to trust exact wording):
- Read directly as text by the researcher: the Heitz et al. paper PDF and its official code and README, the Texture NCA PyTorch notebook, the Guided Correspondence paper, the Sendik and Cohen-Or paper, and the metrics section of the Neural FFT paper.
- Read through an automated page summariser (ar5iv HTML renderings of arXiv papers, documentation pages, forum pages): all other papers. Numbers from these are reported as the summariser returned them and should be re-checked against the PDF before being quoted in a final report.
- "Not stated" means the source text that was read does not give the value.

## 1. Sliced Wasserstein texture loss (Heitz, Vanhoey, Chambon, Belcour, CVPR 2021)

### Takeaway
The loss is the sum, over the first 12 convolution layers of a modified VGG-19, of the mean squared difference between sorted 1D projections of the feature vectors onto random unit directions, with as many directions as the layer has channels and directions redrawn at every evaluation. The paper reports only visual comparisons against the Gram loss and gives no hyperparameters for its generator-training experiments; the official PyTorch repository has no licence file.

### Cited Findings

Definition in the paper
- Total loss is a sum over layers: L_SW(I, Ĩ) = Σ_{l=1..L} L_SW(p^l, p̃^l) (Eq. 10), where p^l is the distribution of feature vectors of layer l — [Heitz et al. 2021, arXiv 2006.07229](https://arxiv.org/abs/2006.07229)
- Per-layer loss is an expectation over random directions on the unit hypersphere of feature space: L_SW(p^l, p̃^l) = E_V[ L_SW1D(p^l_V, p̃^l_V) ] (Eq. 11), where p^l_V = {⟨F^l_m, V⟩ for all pixels m} is the unordered set of projections — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- The 1D loss is L_SW1D(S, S̃) = (1/|S|) · ‖sort(S) − sort(S̃)‖² (Eq. 12) — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- The paper's Listing 1 (pseudo-code) projects features with `dot(F, Vs)`, reshapes to [H·W, N], sorts along the pixel axis and returns `mean(square(diff))`. The caption says Vs is "a matrix whose columns are normalized random directions in feature space. Random directions are redrawn for each batch." — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- Layers: "we use the first L = 12 convolutional layers of a pretrained VGG-19 with normalized weights, following Gatys et al." — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- Number of directions: "In practice, we use N_l random directions, i.e. as many as there are features in layer l. In this setting, we note an increased computational cost of ≈ 1.7 − 2.8× over L_Gram." — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- Effect of the number of directions: the paper says the number "has an effect analogous to the batch size for stochastic gradient descent: it influences the noise in the gradient"; a low number "is faster to compute and uses less memory but is slower to converge due to noisy gradients"; a high number "requires more computation and memory but generates less noisy gradients thus converges faster." Figure 4 compares 1, 8, 16 and 512 directions, monitored with 2048 directions — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- Different sample counts: "To create images n times larger than the example, we simply repeat each entry n times in the latter's sorted list when evaluating the loss." The paper does not describe non-integer size ratios — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- The Gram loss the paper compares against is written L_Gram = Σ_l (1/N_l²) ‖G^l − G̃^l‖² (Eq. 3) with G^l_ij = (1/M_l) Σ_m F^l_m[i] F^l_m[j] (Eq. 4) — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)

Claims versus the Gram loss and other losses
- Completeness: citing Pitié et al., the paper states L_SW(p^l, p̃^l) = 0 ⇒ p^l = p̃^l (Eq. 13), and that L_SW = 0 implies L_Gram = 0, L_Hist = 0, L_CX = 0 and L_REMD = 0 (Eqs. 15–18). Figure 3 is described as showing that "minimizing L_SW minimizes L_Gram but the opposite is not true." — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- The paper notes the method "is approximate in the sense that the optimized transport map is not optimal but the optimized distribution is proven to converge towards the target distribution", and that it "scales in O(n log n)". — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- Quality: "We observe that L_Gram produces artifacts such as oscillating contrasts and is inconsistent w.r.t. different input sizes (last row), making it less predictable... In contrast, L_SW generates uniformly sharp textures consistent w.r.t. different input sizes." Evidence is figures only (128×128 and 256×256 inputs, 512×512 outputs); no quantitative quality metric and no user study are reported — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- On the contextual loss and relaxed EMD: the paper says L_CX "has a quadratic complexity, severely limiting its usability", that L_REMD "requires several regularization terms with fine-tuned weights", and that both "achieve textural quality even inferior to a vanilla L_Gram"; its Figure 13 states L_CX results "are limited to a resolution of 100×100 and are of low quality." — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- Optimisation setting for Figure 4: SciPy L-BFGS-B (maxfun = 64, pgtol = 0.0, factr = 0.0), TensorFlow 2.3, Intel Core i5 and NVIDIA Titan Xp; runtimes are plotted for texture sizes 64 to 512 over 10 steps, with values only readable from the figure — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)

Generator training in the paper
- "In Figure 7 and 8 we use L_SW for sole loss function to train a mono-texture [Ulyanov et al.] and a multi-texture [Li et al.] generative architecture, respectively. They are capable of producing arbitrarily-large texture at inference time, with variation (no verbatim copying of the exemplar) and interpolation. This experiment validates that there are a priori no obstacles to using L_SW as a drop-in replacement for L_Gram for training." The multi-texture model was trained for 32 textures. Batch size, crop size, learning rate, optimiser, iteration count, hardware and training time are not stated — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- The paper states that direct optimisation is its main test bed: "the results reflect the performance and expressiveness of the loss without being hindered by a generative architecture." — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)

Spatial tags
- Statement of the limitation the tags address: L_SW "captures all the stationary, i.e. position-agnostic, statistics. Like the Gram loss, it means that one has no spatial control over the synthesized textures". The paper's Figure 9 states that L_SW "cannot reproduce a checker pattern in image space" without a tag — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- Mechanism: "we concatenate spatial tags to the feature vectors (F[1], .., F[N_l], tag), concatenate 1 to the normalized projection direction in feature space (V_1, .., V_{N_l}, 1), and optimize for L_SW without further modifications. We use spatial tags that are strictly larger than the other dimensions in feature space such that the sorting in L_SW groups the pixels in clusters that have the same tag. As a result, the tags only change the sorting order and vanish after subtraction in Equation (12)." The paper says this is "equivalent to solving separate nD histogram losses for each cluster." — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- Constraints: "the spatial tags are fixed, i.e. they cannot be optimized, and they need to have the same distribution in the input and the output." — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- Experiments: tags were "concatenated only to the first two layers of VGG-19" with L-BFGS-B optimisation. Uses shown: painting by texture (user masks) and pseudo-periodic textures where "the tag is the pixel coordinates modulo the period", the period being supplied by the user. The paper says results "are comparable to Sendik and Cohen-Or for this class of textures" and adds "we do not aim at comparing the visual quality with competitor works." — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- A later paper reports that with user annotation maps "SWD cannot control the spatial distribution as expected. The reason is SWD enforces a strong bi-directional similarity, which may conflict with the requirements of user annotations as the element portions could be very different between the source and target label maps." — [Zhou et al. 2023, Guided Correspondence, CVPR](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_Neural_Texture_Synthesis_With_Guided_Correspondence_CVPR_2023_paper.html)

Official code (read directly: `texture_optimization_slicing.py` and README)
- Repository: PyTorch, described as "the official implementation"; files are `README.md`, `input.png`, `output.png`, `texture_optimization_slicing.py`, `vgg19.pth`; last push 17 August 2022 — [tchambon/A-Sliced-Wasserstein-Loss-for-Neural-Texture-Synthesis](https://github.com/tchambon/A-Sliced-Wasserstein-Loss-for-Neural-Texture-Synthesis)
- Licence: the repository has no LICENSE file and the GitHub API reports `"license": null`. The README states no usage terms — [GitHub API record for the repository](https://api.github.com/repos/tchambon/A-Sliced-Wasserstein-Loss-for-Neural-Texture-Synthesis)
- VGG as implemented: 12 convolutions (block1_conv1 through block4_conv4), each 3×3 with `padding=(1,1), padding_mode='reflect'`, ReLU after each, `AvgPool2d((2,2))` between blocks. The loss uses the 12 post-ReLU activations. Weights load from the repository's `vgg19.pth` — [official script](https://github.com/tchambon/A-Sliced-Wasserstein-Loss-for-Neural-Texture-Synthesis/blob/main/texture_optimization_slicing.py)
- Input pre-processing inside the VGG forward pass: image in [0, 1] RGB is reordered to BGR, multiplied by 255, and the per-channel means 103.939, 116.779, 123.68 are subtracted. The example is cropped so height and width are multiples of 8 — [official script](https://github.com/tchambon/A-Sliced-Wasserstein-Loss-for-Neural-Texture-Synthesis/blob/main/texture_optimization_slicing.py)
- README description of the custom VGG: "inputs are preprocessed (including normalization with imagenet stats)", "activations are scaled", "max pooling layers are replaced with average pooling layers", "zero padding is remplaced with reflect padding", "as explained in the supplementals" — [official README](https://github.com/tchambon/A-Sliced-Wasserstein-Loss-for-Neural-Texture-Synthesis)
- Loss as implemented, per layer: `Ndirection = dim` (the channel count); `directions = torch.randn(Ndirection, dim)` divided by each row's L2 norm; projections by `einsum('bdn,md->bmn')`; `torch.sort(..., dim=2)`; `loss += torch.mean((sorted_example − sorted_generated)**2)`. Directions are drawn inside the loss function, so they change on every loss evaluation. There are no per-layer weights — [official script](https://github.com/tchambon/A-Sliced-Wasserstein-Loss-for-Neural-Texture-Synthesis/blob/main/texture_optimization_slicing.py)
- Different sizes as implemented: the example's activations are tiled with `.repeat(1, 1, SCALING_FACTOR*SCALING_FACTOR)` before projection and sorting, so only integer scale factors of the whole image are handled — [official script](https://github.com/tchambon/A-Sliced-Wasserstein-Loss-for-Neural-Texture-Synthesis/blob/main/texture_optimization_slicing.py)
- Optimisation as implemented: image initialised to the example's mean colour plus 0.01 × Gaussian noise; `torch.optim.LBFGS(lr=1, max_iter=64, tolerance_grad=0.0)`; 64 outer steps — [official script](https://github.com/tchambon/A-Sliced-Wasserstein-Loss-for-Neural-Texture-Synthesis/blob/main/texture_optimization_slicing.py)
- Timing given in the README: "Timing reference for 10 iterations on 256x256 resolution: NVIDIA Titan RTX: 1min05." — [official README](https://github.com/tchambon/A-Sliced-Wasserstein-Loss-for-Neural-Texture-Synthesis)

A second public implementation of a sliced loss on VGG features
- The Texture NCA PyTorch notebook (Apache 2.0, Google) changed on 2022-06-23: "Switched to sliced optmial transport VGG style loss". Its `ot_loss(source, target, proj_n=32)` draws `F.normalize(torch.randn(ch, proj_n), dim=0)`, sorts the projections, resizes the sorted target with `F.interpolate(target_proj, n, mode='nearest')` to the source's sample count, and returns the sum of squared differences. Features are torchvision VGG-16 (`IMAGENET1K_V1`) outputs at `features` indices 1, 6, 11, 18, 25, plus the normalised RGB image itself as an extra feature set — [texture_nca_pytorch.ipynb](https://github.com/google-research/self-organising-systems/blob/master/notebooks/texture_nca_pytorch.ipynb)

Later papers' reports about this loss
- Zhou et al. 2023: "While SWD deals well with stochastic textures, it struggles for textures with structures or large-scale texture elements; e.g., we may notice many broken lines and distorted patterns... This is because SWD does not consider the local coherence between target samples." They also state: "When an exemplar has large-scale structures or non-stationary changes in the spatial domain, matching global statistics will cause discontinuities or incoherent color distributions." — [Zhou et al. 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_Neural_Texture_Synthesis_With_Guided_Correspondence_CVPR_2023_paper.html)
- Zhou et al. 2023 trained TextureNets on a stationary texture with L_SW and with their own loss: "The network learns to generate textures of size 256×256 during training and produces 512×512p images for inference. Visually comparable results are produced by the two losses." — [Zhou et al. 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_Neural_Texture_Synthesis_With_Guided_Correspondence_CVPR_2023_paper.html)
- In Zhou et al.'s user study (40 participants, 50 questions each), the share preferring the SWD result over theirs was 31.5% ("50% means comparable"); their Average Color Distance metric gave SWD 24.21 against 9.40 for their method and 2.65 for Self-tuning — [Zhou et al. 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_Neural_Texture_Synthesis_With_Guided_Correspondence_CVPR_2023_paper.html)
- Houdard et al. describe the sliced approximation as requiring equal sample counts with uniform weights, needing more directions as the feature dimension grows, and relying on sorting; in their generator experiments the sliced-Wasserstein VGG variant "shows blur, color inconsistencies, and high-frequency artifacts" (summariser's wording of their Figure 9 discussion) — [Houdard et al., arXiv 2007.03408](https://arxiv.org/abs/2007.03408)

### Inferences
- The paper's Eq. 12 normalises by |S| per direction, while Listing 1 and the official script take the mean over directions and pixels together; with N_l directions these differ by a constant factor of N_l per layer, which changes the relative weight of layers (64 to 512 channels). The paper does not comment on this.
- The paper's wording "repeat each entry n times" and the code's tiling of activations by `SCALING_FACTOR²` are the same operation for integer scale factors. The NCA notebook's nearest-neighbour interpolation of the sorted target list is a different mechanism that accepts any pair of sample counts.
- The paper says "normalized weights, following Gatys et al."; the code shows BGR, 0–255, mean-subtracted input, which is the Caffe VGG convention used by the Gatys weights, not torchvision's [0,1] mean/std convention. The README's phrase "normalization with imagenet stats" refers to this mean subtraction.
- The README timing (10 outer steps in 65 s) covers up to 64 L-BFGS inner iterations per outer step, so it corresponds to at most roughly 640 inner iterations, i.e. on the order of 0.1 s or more per loss-and-gradient evaluation at 256×256 on a Titan RTX. The exact number of evaluations is not stated.

### Gaps
- The CVPR supplementary material, which the README says explains the custom VGG (including how "activations are scaled"), could not be retrieved; the provenance and licence of `vgg19.pth` are not stated in the repository.
- No hyperparameters for the paper's generator-training experiments were found in the paper or the repository.
- No statement was found in the paper about how to compare a generated patch and an exemplar crop of unrelated sizes (non-integer ratio).
- A Unity Labs project page for the paper was not located or read.

## 2. Gram-matrix loss (Gatys, Ecker, Bethge, NeurIPS 2015) and its documented weaknesses

### Takeaway
Gatys et al. match Gram matrices of VGG-19 feature maps at conv1_1 and pool1–pool4 with equal weights, using a VGG-19 with average pooling and weights rescaled so each filter's mean activation is 1, optimised with L-BFGS from white noise. Later papers document instability of brightness and contrast, loss of long-range and regular structure, and add histogram, shifted-correlation, autocorrelation or Fourier-spectrum terms.

### Cited Findings

Definition and settings
- Gram matrix G^l_ij = Σ_k F^l_ik F^l_jk (Eq. 1), with F^l of size N_l × M_l (N_l filters, M_l positions); layer loss E_l = 1/(4 N_l² M_l²) Σ_ij (G^l_ij − Ĝ^l_ij)² (Eq. 2); total L = Σ_l w_l E_l (Eq. 3) — [Gatys et al. 2015, arXiv 1505.07376](https://arxiv.org/abs/1505.07376)
- Layers and weights: figure rows constrain cumulative layer sets up to pool4; w_l = 1 for included layers and 0 above. Matching up to pool4 gave textures described as almost indistinguishable from the originals; layers above pool4 "did not improve the quality". The reduced set conv1_1 + pool1–pool4 is used in the parameter-count experiments — [Gatys et al. 2015](https://arxiv.org/abs/1505.07376)
- Parameter counts: N_l(N_l+1)/2 per layer; about 852k for all layers up to pool4; about 177k for conv1_1 and pool1–4 — [Gatys et al. 2015](https://arxiv.org/abs/1505.07376)
- VGG modifications: 16 convolution and 5 pooling layers, no fully connected layers; max pooling replaced by average pooling, which "improved the gradient flow" and gave slightly cleaner results; weights rescaled so that the mean activation of each filter over images and positions equals one — [Gatys et al. 2015](https://arxiv.org/abs/1505.07376)
- Optimiser: L-BFGS from a white-noise image. Iteration count and image size are not stated in the text that was read — [Gatys et al. 2015](https://arxiv.org/abs/1505.07376)
- Reported failures and controls: the model fails on some very regular man-made structures such as brick walls; with the Caffe reference network textures are worse and a grid artefact appears; with random VGG weights synthesis fails; evaluation is by human inspection, with no quantitative texture-quality metric — [Gatys et al. 2015](https://arxiv.org/abs/1505.07376)
- Released code: Caffe; the normalised network `vgg_normalised.caffemodel` is described as "scaled such that the mean activation of each filter over images and positions is equal to 1"; the repository's disclaimer reads "This software is published for academic and non-commercial use only." The GitHub API reports no licence — [leongatys/DeepTextures](https://github.com/leongatys/DeepTextures)

Risser, Wilmot, Barnes 2017 (histogram losses)
- Diagnosis: a Gram matrix estimates non-central second moments, so for one feature it constrains σ² + μ² and different mean/variance pairs share a Gram matrix. Worked example: μ₁ = 1/√2, σ₁ = 0 and μ₂ = 1/2, σ₂ = 1/2 both give second moment 1/2. Reported symptoms: brightness and contrast drift across larger outputs, and ghosting — [Risser et al. 2017, arXiv 1701.08893](https://arxiv.org/abs/1701.08893)
- Histogram loss: L_hist = Σ_l γ_l ‖O_l − R(O_l)‖²_F, where R(O_l) is the activation map histogram-matched per feature to the exemplar and treated as constant in back-propagation. Gram terms at relu1_1, relu2_1, relu3_1, relu4_1; histogram terms at relu1_1 and relu4_1; plus total-variation loss; three-level coarse-to-fine pyramid; circular convolution in place of zero padding. Loss weights are adjusted automatically by gradient-magnitude clipping — [Risser et al. 2017](https://arxiv.org/abs/1701.08893)
- Evaluation is qualitative; no user study or metric — [Risser et al. 2017](https://arxiv.org/abs/1701.08893)

Berger and Memisevic 2017 (long-range consistency)
- Diagnosis: Gram matrices average co-occurrences over the image and are blind to global arrangement; even with layers up to pool5 "the reconstruction remains mainly unstructured and the method fails to produce spatial regularities." — [Berger & Memisevic, arXiv 1606.01286](https://arxiv.org/abs/1606.01286)
- Shifted Gram matrices: G^l_{x,δ,ij} = (1/M^l) ⟨T_{x,+δ}(F^l_i), T_{x,−δ}(F^l_j)⟩ for horizontal and vertical shifts δ; L = L_style + L_cc. Shifts for about 384×384 images: pool1 {2,4,8,16,32,64}, pool2 {2,4,8,16,32}, pool3 {2,4,8,16}, pool4 {2,4,8}; not applied at conv1_1 for cost. Generation time rose by roughly 80% — [Berger & Memisevic](https://arxiv.org/abs/1606.01286)
- Reported effect: improvement for regular and near-regular textures (e.g. brick walls); no clear benefit and no harm for unstructured textures. Evidence is visual — [Berger & Memisevic](https://arxiv.org/abs/1606.01286)

Sendik and Cohen-Or 2017 (deep correlations)
- Motivation: "the Gram matrix only makes use of inter-feature correlations whereas image structures are represented by the intra-feature correlations." — [Sendik & Cohen-Or 2017, ACM TOG](https://www.cs.tau.ac.il/~dcor/articles/2017/Deep.Correlations.pdf)
- Deep correlation matrix of feature map n in layer l: R^{l,n}_{i,j} = Σ_{q,m} w_{i,j} f^{l,n}_{q,m} f^{l,n}_{q−i,m−j} for shifts i ∈ [−Q/2, Q/2], j ∈ [−M/2, M/2], with overlap weights w_{i,j} = [(Q − |i|)(M − |j|)]⁻¹; layer loss E^l_DCor = ¼ Σ_{i,j,n} (R^{l,n}_{i,j} − R̃^{l,n}_{i,j})². The total energy is a weighted sum of four terms: deep correlation, Gram, diversity and smoothness (their Eq. 12) — [Sendik & Cohen-Or 2017](https://www.cs.tau.ac.il/~dcor/articles/2017/Deep.Correlations.pdf)
- Settings (their Table I): Gram at pool1–pool4 with layer weights 0.25 each; deep-correlation and diversity losses at pool2 only; smoothness at conv1. Loss weights as listed per term in Table I: Gram 0.5, deep correlation 0.5×10⁻⁴, diversity −1×10⁻⁴, smoothness −0.75×10⁻³ (the Greek symbols did not survive text extraction, so the pairing is taken from the table rows). MatConvNet VGG-19 with average pooling; BFGS with bounds; white Gaussian noise initialisation — [Sendik & Cohen-Or 2017](https://www.cs.tau.ac.il/~dcor/articles/2017/Deep.Correlations.pdf)
- Diversity: "Optimization has a tendency to reproduce the input texture when the texture representation is over-complete"; they add "an additional loss function that penalizes for synthesizing deep features which are similar to those of the exemplar", E^l_Div = ½ Σ_{q,m,n} (f^{l,n}_{q,m} − f̃^{l,n}_{q,m})², which enters the total with the negative weight above; a second mechanism extends the correlation matrix so the output is larger than the input — [Sendik & Cohen-Or 2017](https://www.cs.tau.ac.il/~dcor/articles/2017/Deep.Correlations.pdf)
- Cost and limitations: "about 15 minutes to generate a 224 × 224 output image using unoptimized Matlab code on an NVIDIA GeForce GTX 780"; "the synthesis is rather slow"; results "typically suffer from a quality degradation along the image boundaries", attributed to convolution padding or mirroring at image borders — [Sendik & Cohen-Or 2017](https://www.cs.tau.ac.il/~dcor/articles/2017/Deep.Correlations.pdf)
- Heitz et al. characterise this method as making "the optimisation at least an order of magnitude slower" and using "L_Gram in addition to three other losses whose weights need to be fine-tuned." — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)

Liu, Gousseau, Xia 2016 (spectrum constraint)
- Diagnosis: difficulty "to accurately reproduce regularity at large scales, typically low-frequency structures"; larger filters (VGG-M, 7×7) or more layers did not fix it in their tests — [Liu et al. 2016, arXiv 1605.01141](https://arxiv.org/abs/1605.01141)
- Loss: L = L_CNN + β L_spe, with L_spe = ½ d(Î, E_I)², where E_I is the set of images with the exemplar's Fourier modulus; projection Ĩ = F⁻¹( F(Î)·F(I)* / |F(Î)·F(I)*| · F(I) ); gradient Î − Ĩ. Weights w_1..w_5 = 10⁹ for conv1_1 and pool1–4, β = 10⁵. L-BFGS from white noise, VGG-19 with average pooling — [Liu et al. 2016](https://arxiv.org/abs/1605.01141)
- Results: improvement on quasi-periodic textures (checkerboard, brick walls); a failure on ornate tiles; evaluation is visual only — [Liu et al. 2016](https://arxiv.org/abs/1605.01141)

Other reports
- The Texture NCA article: "Existing work with style transfer suggests that using a loss on Gram matrices in VGG can introduce instabilities", offered as a hypothesis for colour failures — [Niklasson et al. 2021, Distill](https://distill.pub/selforg/2021/textures/)
- Houdard et al. argue the Gram loss is not a distance between distributions and gives poor interpolation between textures — [Houdard et al.](https://arxiv.org/abs/2007.03408)

### Inferences
- Papers normalise the Gram matrix differently: Gatys (no division inside G, 1/(4N²M²) on the loss), Heitz (G divided by M_l, loss divided by N_l²), Johnson (G divided by C·H·W), Ulyanov (unnormalised inner products), Gutierrez (G divided by N^l). Loss values and layer weights are therefore not comparable across papers without conversion.
- All four "weakness" papers evaluate only visually; none reports a quantitative measure of how often the Gram loss fails.

### Gaps
- Gatys et al.'s iteration counts and image sizes were not found in the text read.
- The exact pairing of Sendik and Cohen-Or's weight symbols with loss terms should be re-read from the PDF's Table I.
- Whether the "academic and non-commercial" disclaimer in DeepTextures covers the downloadable normalised weights is not stated on the page.

## 3. Other statistical texture losses and adversarial patch discriminators

### Takeaway
The literature offers mean/standard-deviation matching, covariance (CORAL) matching, MMD with several kernels, relaxed EMD, contextual and guided-correspondence losses, true optimal transport via a semi-dual formulation, and patch GANs. Sources report linear or n·log n cost for moment and sliced losses, pairwise (quadratic) cost for contextual-type losses, and convergence difficulties for single-image GANs; direct quantitative comparisons between them are rare.

### Cited Findings

Moment matching
- Li et al. 2017 show Gram matching equals minimising MMD with the second-order polynomial kernel k(x, y) = (xᵀy)²: L^l_style = (1/(4N_l²)) MMD²[F^l, S^l]. They also test linear, polynomial and Gaussian kernels (Gaussian using a linear-complexity unbiased estimator) and a BN-statistics loss L^l = (1/N_l) Σ_i [(μ^i_F − μ^i_S)² + (σ^i_F − σ^i_S)²], on VGG-19 relu1_1…relu5_1. The paper says the methods "all yield promising transfer results" and gives no ranking — [Li et al. 2017, Demystifying Neural Style Transfer, arXiv 1701.01036](https://arxiv.org/abs/1701.01036)
- AdaIN style loss: L_s = Σ_i ‖μ(φ_i(g(t))) − μ(φ_i(s))‖₂ + Σ_i ‖σ(φ_i(g(t))) − σ(φ_i(s))‖₂ on VGG-19 relu1_1, relu2_1, relu3_1, relu4_1 with equal weights; the paper says the Gram loss "can produce similar results". Training: Adam, batch of 8 content–style pairs, random 256×256 crops; "We use reflection padding in both f and g to avoid border artifacts." — [Huang & Belongie 2017, arXiv 1703.06868](https://arxiv.org/abs/1703.06868)
- CORAL: ℓ_CORAL = (1/(4d²)) ‖C_S − C_T‖²_F with mean-centred covariances C = (1/(n−1)) (DᵀD − (1/n)(1ᵀD)ᵀ(1ᵀD)) — [Sun & Saenko 2016, Deep CORAL, arXiv 1607.01719](https://arxiv.org/abs/1607.01719)
- STROTSS moment term: ℓ_m = (1/d)‖μ_A − μ_B‖₁ + (1/d²)‖Σ_A − Σ_B‖₁ — [Kolkin et al. 2019, arXiv 1904.12785](https://arxiv.org/abs/1904.12785)

Relaxed EMD (STROTSS)
- ℓ_r = max( (1/n) Σ_i min_j C_ij , (1/m) Σ_j min_i C_ij ) with cosine cost C_ij = 1 − A_i·B_j/(‖A_i‖‖B_j‖); Euclidean cost gave "significantly worse" results. Used with the moment term and a colour-palette REMD term. 1024 feature locations are sampled per step from hypercolumns of VGG-16 (all conv layers except 9, 10, 12, 13). Optimisation: RMSprop, 4 resolutions, 200 updates per scale — [Kolkin et al. 2019](https://arxiv.org/abs/1904.12785)
- Timings on a GTX 1080 for 64/128/256/512/1024 px: STROTSS 20/38/60/95/154 s; Gatys 8/10/14/33/116 s; CNNMRF 3/8/27/117 s and out of memory at 1024; Contextual 13/40/189/277 s and out of memory at 1024 — [Kolkin et al. 2019](https://arxiv.org/abs/1904.12785)

Contextual loss
- d_ij = cosine distance after subtracting the target mean; d̃_ij = d_ij/(min_k d_ik + ε); w_ij = exp((1 − d̃_ij)/h); CX_ij = w_ij/Σ_k w_ik; CX(X, Y) = (1/N) Σ_j max_i CX_ij; L_CX = −log CX. ε = 1e-5, h = 0.5 by default. Layers conv2_2–conv4_2 of VGG-19 depending on task. Memory was reduced "by random sampling of layer conv2_2 into 65×65 features". Used to train feed-forward CRN generators without a GAN — [Mechrez et al. 2018, arXiv 1803.02077](https://arxiv.org/abs/1803.02077)

Guided Correspondence loss
- Patches of size 7, stride 3, on VGG-19 relu1_1, relu2_1, relu3_1, relu4_1. Distance d_ij = d^VGG_ij + λ_GC d^GC_ij + λ_occ d^occ_j, with cosine feature distance, an occurrence penalty d^occ_j = (number of target patches matched to source patch j)/(n_t/n_s) with weight 0.05 by default, then contextual normalisation (ε = 1e-5, h = 0.5) and L_GC = (1/n_t) Σ_i −log CX_{i,NN(i)} — [Zhou et al. 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_Neural_Texture_Synthesis_With_Guided_Correspondence_CVPR_2023_paper.html)
- Optimisation: 4 resolutions [0.25, 0.5, 0.75, 1], 500 iterations each; "about 5 minutes to optimize a texture of 512 × 512 pixels with an Nvidia Titan Xp GPU"; relu1_1 is dropped in controlled synthesis "to save the memory cost" — [Zhou et al. 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_Neural_Texture_Synthesis_With_Guided_Correspondence_CVPR_2023_paper.html)
- Reported comparison (50 textures, 256 px short side): Average Color Distance Self-tuning 2.65, CNNMRF 23.16, SWD 24.21, SinGAN 15.72, TexExp 25.32, theirs 9.40; user preference for the competitor 47.3%, 33.1%, 31.5%, 9.57%, 33.0% respectively. For TextureNets training on stationary textures their loss "performs comparable with the Sliced Wasserstein loss"; for a conditional SPADE generator they report degraded results with L_SW in place of L_GC, and that L_GC alone (no discriminator) "suffers from degeneration of fine details" — [Zhou et al. 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_Neural_Texture_Synthesis_With_Guided_Correspondence_CVPR_2023_paper.html)

Optimal transport without slicing (Houdard, Leclaire, Papadakis, Rabin)
- arXiv 2007.03408 v1 is titled "Wasserstein Generative Models for Patch-based Texture Synthesis" (SSVM 2021); v2 of the same arXiv ID is retitled "A Generative Model for Texture Synthesis based on Optimal Transport between Feature Distributions" (GOTEX) — [arXiv 2007.03408](https://arxiv.org/abs/2007.03408)
- Loss: semi-dual optimal transport with quadratic cost between the generated and exemplar feature distributions; features are 4×4 pixel patches at 4 Gaussian-pyramid scales and/or VGG-19 features at five layers (first conv and first conv after pool1–pool4, average pooling). Dual variables are updated by averaged stochastic gradient ascent (100 inner iterations) — [Houdard et al.](https://arxiv.org/abs/2007.03408)
- Generator training: Ulyanov's TexNet (about 65K parameters), Adam; patch version 10,000 iterations at learning rate 0.01; VGG version with batch of 1; "10 hours are required to train each generator with a GPU Nvidia K40m" — [Houdard et al.](https://arxiv.org/abs/2007.03408)
- Reported observations: patch-only results are "slightly over-smoothed"; the sliced-Wasserstein patch version (d = 48 random directions plus the canonical basis, 5,000 Adam iterations) is "much more noisier" with high-frequency artefacts especially on regular textures; TexNet with Gram loss shows pseudo-periodic patterns linked to overfitting with VGG features; SinGAN copies the example's border; PSGAN and GANs "struggle to train on small samples (here 256×256 pixels)". No quantitative metric is reported; the conclusion says "a quality measure for texture synthesis" still needs development — [Houdard et al.](https://arxiv.org/abs/2007.03408)

Adversarial patch discriminators
- SGAN: fully convolutional DCGAN-style generator and discriminator, 5×5 kernels, stride ½ / 2, batch norm; spatial noise tensor with d = 20/50/100 channels per location, uniform in [−1, 1]; receptive fields 61/125/253 px for 4/5/6 layers; batch 32; Adam with DCGAN settings; Tesla K80; training judged complete after about 10 minutes (simple textures) to 30 minutes (complex). Stated limits: "It is not possible to learn statistical dependencies that exceed the projective field size"; regular non-mixing textures such as a chess grid cannot be learned; "overtraining may lead to degeneracy or image quality degradation" — [Jetchev et al. 2016, arXiv 1611.08207](https://arxiv.org/abs/1611.08207)
- PSGAN: adds a global vector and periodic sinusoid channels to the local noise; typical crop 160×160, batch 25, Adam lr 0.0002, Tesla K80; no quantitative evaluation. Stated limits: convergence "can be sometimes tricky"; "mode dropping" with many textures — [Bergmann et al. 2017, arXiv 1705.06566](https://arxiv.org/abs/1705.06566)
- Zhou et al. 2023 on single-image GANs: they "always suffer from visual artifacts, especially near the border areas" and "GANs have no explicit measure about the synthesis quality with respect to the exemplar. We may not know when to stop training to prevent overfitting." — [Zhou et al. 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_Neural_Texture_Synthesis_With_Guided_Correspondence_CVPR_2023_paper.html)

### Inferences
- Cost classes stated or implied by the sources: Gram, mean/std, CORAL and linear-kernel MMD are linear in the number of feature vectors; sliced Wasserstein is O(n log n) per direction (Heitz); contextual, REMD and guided-correspondence losses build an n × m distance matrix, and the sources handle this by sampling (1024 locations in STROTSS, 65×65 in Mechrez et al.) or strided patches (stride 3 in Zhou et al.).
- Each paper that proposes a loss reports that its own loss is best in its own figures; the only cross-paper quantitative comparison found that includes L_SW is Zhou et al.'s Table 2.

### Gaps
- No source was found that compares training stability of these losses for feed-forward generators under one protocol.
- Section 5.3 onward of the GOTEX paper was read only through the summariser; its figures were not inspected.

## 4. Pretrained feature extractor: variants, pre-processing, padding, random networks, licences

### Takeaway
Sources use VGG-19 (Gatys normalised weights with average pooling in the optimisation literature) or VGG-16 (Johnson, STROTSS, Texture NCA with torchvision weights), with either Caffe-style BGR 0–255 mean subtraction or torchvision [0,1] mean/std normalisation. Findings on random-weight extractors conflict between papers. The original Oxford VGG weights are CC BY 4.0; torchvision's code is BSD-3-Clause with a notice that weights may carry their own terms; the Gatys repository is marked academic and non-commercial.

### Cited Findings

What each source uses
- Gatys: VGG-19, 16 conv + 5 pool layers, average pooling, rescaled weights — [Gatys et al. 2015](https://arxiv.org/abs/1505.07376)
- Heitz official code: VGG-19 first 12 conv layers, reflect padding, average pooling, BGR 0–255 mean-subtracted input — [official script](https://github.com/tchambon/A-Sliced-Wasserstein-Loss-for-Neural-Texture-Synthesis/blob/main/texture_optimization_slicing.py)
- Ulyanov Texture Networks: VGG-19 relu1_1, relu2_1, relu3_1, relu4_1, relu5_1 — [Ulyanov et al. 2016, arXiv 1603.03417](https://arxiv.org/abs/1603.03417)
- Johnson: VGG-16 relu1_2, relu2_2, relu3_3, relu4_3 for style, relu2_2 for content — [Johnson et al. 2016, arXiv 1603.08155](https://arxiv.org/abs/1603.08155)
- Texture NCA: the article says VGG "block[1...5]_conv1" Gram matrices; the current PyTorch notebook uses torchvision `vgg16(weights='IMAGENET1K_V1').features` with mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225], unchanged pooling and padding — [Distill article](https://distill.pub/selforg/2021/textures/); [notebook](https://github.com/google-research/self-organising-systems/blob/master/notebooks/texture_nca_pytorch.ipynb)
- Gutierrez et al.: "truncated VGG-19 with padded convolutions and average pooling", weights from the Bethge lab — [Gutierrez et al. 2020, arXiv 2001.04528](https://arxiv.org/abs/2001.04528)
- Risser et al. replace zero padding with circular convolution; AdaIN uses reflection padding in the VGG encoder — [Risser et al. 2017](https://arxiv.org/abs/1701.08893); [Huang & Belongie 2017](https://arxiv.org/abs/1703.06868)
- Improved Texture Networks: for texture synthesis the texture-loss gradient is normalised as it passes back through VGG-19 — [Ulyanov et al. 2017, arXiv 1701.02096](https://arxiv.org/abs/1701.02096)

torchvision VGG-19
- Only `VGG19_Weights.IMAGENET1K_V1` exists (also `DEFAULT`); 143,667,240 parameters; 19.63 GFLOPS; 548.1 MB file; minimum input 32×32; acc@1 72.376. Inference transform: resize 256, centre crop 224, rescale to [0, 1], normalise with mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225]. The page says the weights were "trained from scratch by using a simplified training recipe" — [torchvision vgg19 documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vgg19.html)

Random, untrained and alternative networks
- Ustyuzhaninov et al.: "the feature space of random shallow convolutional neural networks (CNNs) can serve as a surprisingly good model of natural textures." Single conv layer, ReLU, stride 1, no pooling mentioned, random uniform (Glorot) filters; multi-scale model with filter sizes 3, 5, 7, 11, 15, 23, 37, 55 and 128 feature maps per size (1024 total); Gram loss; L-BFGS-B up to 2000 iterations. It "often rivals and sometimes even outperforms the current state of the art", especially on regular structures; samples "still exhibit large perceptual differences"; the naive synthesis "favors images that are perceptually similar to the reference texture and thus looses variability"; anecdotally deeper random CNNs sometimes reconstructed the reference exactly — [Ustyuzhaninov et al., arXiv 1606.00021](https://arxiv.org/abs/1606.00021) (the ar5iv page shows the v1 title "Texture Synthesis Using Shallow Convolutional Networks with Random Filters"; the ICLR 2017 title is "What does it take to generate natural textures?")
- Gatys et al. report that synthesis fails with random VGG weights and is worse with the Caffe reference network — [Gatys et al. 2015](https://arxiv.org/abs/1505.07376); contradicted in part by [Wang et al. 2021, arXiv 2104.05623](https://arxiv.org/abs/2104.05623), who state (citing prior work) that "a VGG model with random weights performs comparably to a pre-trained model" for style transfer and that "the architecture used for feature extraction is more important than the use of learned weights."
- Wang et al. 2021: replacing VGG with ResNet, Inception or DenseNet makes "stylization performance degrades significantly"; they attribute ResNet's failure to residual connections that "produce feature maps of small entropy", and propose softmax smoothing of activations (SWAG) — [Wang et al. 2021](https://arxiv.org/abs/2104.05623)
- Texture NCA also used ImageNet-trained Inception v1 neurons as targets; the authors say it is "difficult to determine whether these failure cases have their roots in the parametrization" or in the gradients from VGG or Inception — [Niklasson et al. 2021](https://distill.pub/selforg/2021/textures/)
- LPIPS paper (perceptual metric, not a texture loss): SqueezeNet, AlexNet and VGG were evaluated; "a randomly initialized network achieves much lower performance"; self-supervised networks "perform on par with classification networks" — [Zhang et al. 2018, arXiv 1801.03924](https://arxiv.org/abs/1801.03924)

Licences
- Oxford VGG-16 and VGG-19 weights: the page says the models are released under the Creative Commons Attribution License (CC BY 4.0) and asks users to cite the technical report — [VGG "Very Deep" page](https://www.robots.ox.ac.uk/~vgg/research/very_deep/)
- torchvision: code is BSD-3-Clause; README: "The pre-trained models provided in this library may have their own licenses or terms and conditions derived from the dataset used for training. It is your responsibility to determine whether you have permission to use the models for your use case." — [pytorch/vision](https://github.com/pytorch/vision)
- Gatys DeepTextures: "This software is published for academic and non-commercial use only." — [leongatys/DeepTextures](https://github.com/leongatys/DeepTextures)
- Heitz repository (includes `vgg19.pth`): no licence — [GitHub API record](https://api.github.com/repos/tchambon/A-Sliced-Wasserstein-Loss-for-Neural-Texture-Synthesis)
- Ulyanov `texture_nets` and Google `self-organising-systems`: Apache-2.0 — [texture_nets](https://github.com/DmitryUlyanov/texture_nets); [self-organising-systems](https://github.com/google-research/self-organising-systems)

### Inferences
- The disagreement on random weights is between different settings: Gatys (random weights in the deep VGG-19, texture synthesis), Ustyuzhaninov (random single-layer multi-scale networks, texture synthesis), Wang et al. (random VGG, style transfer), Zhang et al. (random networks as a perceptual metric). No source read tests all of these under one protocol.
- The torchvision VGG-19 weights are a separate training run from the Oxford Caffe weights, so the Gatys "mean activation = 1" normalisation is not built into them; the sources that use torchvision weights (Texture NCA notebook) apply no such rescaling.

### Gaps
- No source was found that computes VGG texture features with unpadded ("valid") convolutions and reports the effect; the `-vgg_no_pad` option was not found in the texture_nets README.
- No study was found on lighter pretrained networks (MobileNet, EfficientNet, SqueezeNet) as texture-loss extractors.
- ImageNet's terms of access, which the torchvision notice points toward, were not read.
- No direct comparison of VGG-16 against VGG-19, or of torchvision against Gatys-normalised weights, for texture losses was found.

## 5. Feed-forward generators: reported training settings and the diversity problem

### Takeaway
Reported settings vary widely: batch 1 to 16, 2,000 to 40,000 iterations, learning rates from 1e-3 to 0.1, and training times from about an hour to more than twelve hours on GPUs of the K40 to 1080 Ti class. Loss of diversity (near-identical outputs for different noise) is documented by Ulyanov et al. and Li et al., who add an entropy term and a feature-space diversity loss respectively; other papers attribute their diversity to large spatial noise inputs.

### Cited Findings

Reported settings

| Source | Generator | Loss / extractor | Batch | Size | Optimiser, LR | Iterations | Hardware, time |
|---|---|---|---|---|---|---|---|
| [Ulyanov et al. 2016](https://arxiv.org/abs/1603.03417) | multi-scale, ~65K params, 5 noise scales, uniform noise, batch norm, nearest upsampling, circular convolution | Gram, VGG-19 relu1_1…relu5_1 | 16 | 256×256 reference | Adam, 0.1, ×0.7 at iteration 1000 then every 200 | 2000 | Tesla K40, "just two hours" |
| [Ulyanov et al. 2017](https://arxiv.org/abs/1701.02096) | TextureNetV1; TextureNetV2 (256-d noise, 2 FC layers, 4×4, fractionally-strided convs) | Gram + entropy term | not stated | not stated | not stated | not stated | not stated |
| [Johnson et al. 2016](https://arxiv.org/abs/1603.08155) | residual image-transform net (style transfer) | Gram G = ψψᵀ/(CHW), VGG-16, + TV 1e-6 to 1e-4 | 4 | 256×256 | Adam, 1e-3 | 40,000 | GTX Titan X, about 4 hours |
| [Heitz et al. 2021](https://arxiv.org/abs/2006.07229) | Ulyanov mono-texture; Li et al. multi-texture (32 textures) | L_SW only | not stated | not stated | not stated | not stated | not stated |
| [Zhou et al. 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_Neural_Texture_Synthesis_With_Guided_Correspondence_CVPR_2023_paper.html) | TextureNets | L_SW or L_GC | not stated in main paper | 256×256 training, 512×512 inference | not stated | not stated | not stated |
| [Houdard et al.](https://arxiv.org/abs/2007.03408) | TexNet ~65K params | semi-dual OT on patches / VGG | 1 (VGG version) | 256×256 texture | Adam, 0.01 (patch version) | 10,000 | K40m, 10 hours |
| [Gutierrez et al. 2020](https://arxiv.org/abs/2001.04528) | 3D multi-scale, ~8.5×10⁴ params, unpadded convs, uniform multi-scale noise | slice-wise Gram, VGG-19 relu1_1…relu5_1 | 10 per slicing direction | 128² / 256² / 512² slices | Adam, 0.1 | 3000 (visual convergence around 1000) | GTX 1080 Ti: about 1 h / 3.5 h / 12.5 h |
| [Li et al. 2017](https://arxiv.org/abs/1703.01664) | noise vector + selection unit, upsampling convs | L1 on Gram + diversity loss, VGG-19 conv1_1…conv5_1 | not stated | 256×256 | not stated | 1000 per texture phase, then until convergence | not stated |
| [Texture NCA PyTorch notebook](https://github.com/google-research/self-organising-systems/blob/master/notebooks/texture_nca_pytorch.ipynb) | NCA, 12 channels, hidden 96 | sliced OT, VGG-16, 32 projections | 4, from a pool of 256 | 128×128 grid and target | Adam 1e-3, ×0.3 at 1000 and 2000, per-parameter gradient normalisation | 5000; 32–95 CA steps each | not stated |
| [Henzler et al. 2021](https://arxiv.org/abs/2102.11861) | encoder + noise-conditioned decoder to BRDF maps | L1 on VGG Gram + 1e-3 × power spectrum of rendered crops | 4 | not stated | Adam 1e-4, weight decay 1e-5 | not stated | Tesla V100, 4 days |

- Texture Networks inference: about 20 ms and about 170 MB for a 256×256 sample, against about 1100 MB for Gatys et al.; reference Gram matrices are constant during training — [Ulyanov et al. 2016](https://arxiv.org/abs/1603.03417)
- Texture Networks receptive-field limit: the generator cannot capture texture elements larger than its receptive field — [Ulyanov et al. 2016](https://arxiv.org/abs/1603.03417)
- texture_nets README (stylisation): `-batch_size 4`, `-learning_rate 1e-2`, `-image_size 512`; "Do not hesitate to set -batch_size to one, but remember the larger -batch_size the larger -learning_rate you can use."; tested on a 12 GB Titan X. The texture-generation section says only "soon" — [texture_nets](https://github.com/DmitryUlyanov/texture_nets)
- The Distill article gives for the NCA: 12 channels (3 RGB), 32 to 64 steps per run, Adam; batch size, pool size, learning rate, grid size and training time are not stated there — [Niklasson et al. 2021](https://distill.pub/selforg/2021/textures/)
- Instance versus batch normalisation: for stylisation instance normalisation converges faster and gives better results; "for texture synthesis, IN and BN perform equally well" (summariser's wording) — [Ulyanov et al. 2017](https://arxiv.org/abs/1701.02096)

The diversity problem
- Texture Networks supplementary: a lower texture loss does not necessarily mean a better model because the generator may produce samples with little variation; an overfitted generator shows common structure across samples; the paper says there is "no obvious way to control it" — [Ulyanov et al. 2016](https://arxiv.org/abs/1603.03417)
- Improved Texture Networks: with λ = 0 TextureNetV2 produces nearly identical outputs; TextureNetV1 is diverse but sometimes low quality. The objective is derived from KL(q‖p) = (1/T)·E_q[L(x)] − H(q) + const with a Kozachenko–Leonenko entropy estimate: ρ_i = min_{j≠i} ‖x_i − x_j‖, H ≈ (D/N) Σ_i ln ρ_i + const, giving the batch objective E(g) = (1/N) Σ_i [ (1/T)·L(g(z_i)) − λ·ln min_{j≠i} ‖g(z_i) − g(z_j)‖ ]. λ = 1 is assumed and T ∈ {5, 10, 20} for textures (T = 10000 for style transfer). Too large an entropy weight produces local brightness "spotting" artefacts. No numerical diversity metric is reported — [Ulyanov et al. 2017](https://arxiv.org/abs/1701.02096)
- Li et al.: with texture loss alone, outputs for different noise are "nearly identical with subtle and unnoticeable difference in pixel values". Diversity loss L_diversity = (1/N) Σ_i ‖Φ(P_i) − Φ(Q_i)‖₁, where Q is a random reordering of the batch outputs P with P_i ≠ Q_i and Φ is VGG conv4_2; total L = α L_texture + β L_diversity with α = 1, β = −1. Their texture loss uses mean-subtracted Gram matrices in one formulation. Batch size is not stated — [Li et al. 2017, arXiv 1703.01664](https://arxiv.org/abs/1703.01664)
- Gutierrez et al. use no diversity term and report no repetition among samples; they attribute this to input noise amounting to about 1.14× the output size, against 0.0025% (Li et al.) and 0.13% (Improved Texture Networks) — [Gutierrez et al. 2020](https://arxiv.org/abs/2001.04528)
- SGAN and PSGAN draw independent noise per spatial location; PSGAN reports "mode dropping" when many textures are learned — [Jetchev et al. 2016](https://arxiv.org/abs/1611.08207); [Bergmann et al. 2017](https://arxiv.org/abs/1705.06566)
- Heitz et al. state their L_SW-trained generators produce "variation (no verbatim copying of the exemplar)" — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- Henzler et al. measure diversity as the mean pairwise VGG L1 distance across realisations (reported 2.08 for their method) — [Henzler et al. 2021](https://arxiv.org/abs/2102.11861)
- SinGAN and GPDM measure diversity as the per-pixel standard deviation over 100 (SinGAN) or 50 (GPDM) generated images, normalised by the training image's standard deviation — [Shaham et al. 2019, arXiv 1905.01164](https://arxiv.org/abs/1905.01164); [Elnekave & Weiss 2022, arXiv 2203.11862](https://arxiv.org/abs/2203.11862)

### Inferences
- From the reported totals: Ulyanov 2016 is about 3.6 s per iteration (2 h / 2000 iterations, batch 16, K40); Johnson about 0.36 s per iteration (4 h / 40,000, batch 4, Titan X); Gutierrez about 4.2 s per iteration at 256² (3.5 h / 3000, 30 slices per step, 1080 Ti); Houdard about 3.6 s per iteration (10 h / 10,000, K40m). These are arithmetic on the papers' own figures, on older GPUs.
- The NCA in the PyTorch notebook has 5,856 parameters by count from its code (48→96 with bias, 96→12 without bias); the notebook prints the count but the value is not stored in the file read.
- The two documented collapses (TextureNetV2 with λ = 0; Li et al.) both involve a low-dimensional noise vector expanded by fully connected or up-convolution layers; the sources reporting no collapse without a diversity term (Texture Networks V1, Gutierrez, SGAN) feed spatial noise at one or more resolutions. No source states this as a rule.

### Gaps
- Batch size, learning rate and iteration count for Improved Texture Networks, Li et al. and both L_SW generator experiments (Heitz; Zhou) were not found; they may be in supplementary material not read.
- No paper read reports training a feed-forward generator by comparing random generated patches against random crops of a larger (1024×1024) exemplar with L_SW; Ulyanov treats the exemplar as one 256×256 image, and Henzler samples crops at random positions and scales.
- No source read quantifies how the number of projections affects generator training (as opposed to image optimisation).

## 6. Sliced Wasserstein directly on pixels or patches, without VGG

### Takeaway
Two generative uses were found: GPDM optimises images by sliced Wasserstein distance between 7×7 pixel-patch distributions using 64 random convolution filters in a coarse-to-fine pyramid, and Houdard et al. tested a sliced approximation on 4×4 patches as a baseline and described its results as noisy. Karras et al. use patch SWD on a Laplacian pyramid as an evaluation metric.

### Cited Findings
- GPDM: for each of k random filters ω (drawn from a Gaussian then normalised), both images are convolved with ω, the outputs flattened and sorted, and the loss accumulates (1/k)·|sort(p) − sort(q)| (L1). Patch size 7 and 64 projections "for all experiments"; images in [−1, 1]; Adam; 300 gradient steps per pyramid level. Complexity O(M log M) per evaluation with memory linear in the number of patches. For unequal patch counts: "we duplicate randomly selected patches from the smaller image so that we compute SWD on two equaly large sets of patches." — [Elnekave & Weiss 2022, arXiv 2203.11862](https://arxiv.org/abs/2203.11862)
- GPDM timing (seconds per SWD computation, 64 projections, NVIDIA Titan X): 0.002 at 64², 0.006 at 128², 0.021 at 256², 0.086 at 512², 0.335 at 1024²; exact nearest-neighbour search takes 0.086 to 73.23 s over the same sizes — [Elnekave & Weiss 2022](https://arxiv.org/abs/2203.11862)
- GPDM results: SIFID/diversity on Places50 0.068/0.56 (GPNN 0.065/0.5, SinGAN 0.082/0.5) and on SIGD16 0.069/0.67 (GPNN 0.122/0.52, SinGAN 0.172/0.49). Texture synthesis is shown only qualitatively, "done similarly to retargeting but the initial condition is a noise image". Stated limitation: "it is not guaranteed to find a good local minima" — [Elnekave & Weiss 2022](https://arxiv.org/abs/2203.11862)
- Houdard et al.'s sliced baseline on 4×4 patches of a 256×256 texture (d = 48 random directions plus the canonical basis, 5,000 Adam iterations, batch of 1) is described as "much more noisier" than their semi-dual OT patch model, with high-frequency artefacts especially on regular textures. Their own conclusion: "using multiscale patch distributions is sufficient to synthesize a wide class of textures", with patch-only results "slightly over-smoothed" — [Houdard et al.](https://arxiv.org/abs/2007.03408)
- Heitz et al. note that the sliced Wasserstein distance "has also been successfully used for texture synthesis by gradient descent using wavelets as a feature extractor" — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- The Texture NCA notebook's sliced loss includes the normalised RGB pixels (3 channels, no spatial neighbourhood) as one feature set alongside the VGG layers — [notebook](https://github.com/google-research/self-organising-systems/blob/master/notebooks/texture_nca_pytorch.ipynb)
- Karras et al. metric: Laplacian pyramid from 16×16 upward; 16,384 images; 128 descriptors per level per image (2²¹ per level); each a 7×7×3 patch (147 dimensions) normalised per colour channel by mean and standard deviation; 512 projections. The coarsest level reflects large-scale structure and the finest reflects pixel-level properties such as sharpness and noise — [Karras et al. 2018, arXiv 1710.10196](https://arxiv.org/abs/1710.10196)

### Inferences
- The pixel-patch formulations above operate on patch vectors of any channel count (GPDM's filter spans the image's channels; Karras uses 7×7×3), so nothing in the definitions ties them to three channels. No source read applies them to multi-channel material maps.
- GPDM uses an L1 difference of sorted projections; Heitz uses squared L2. Both are called sliced Wasserstein in their papers.

### Gaps
- No quantitative evidence was found on the quality of pixel-patch sliced Wasserstein for stationary textures specifically, nor on its use to train a feed-forward texture generator, beyond Houdard et al.'s visual baseline.
- GPDM's learning rate and pyramid ratio are in its supplementary material, not read.

## 7. Quantitative measurement of texture synthesis quality and repetition

### Takeaway
Several sources say there is no accepted metric: papers report the training losses themselves (Gram or VGG distance), single-image or crop-based Fréchet distances, pairwise LPIPS/SSIM (described by their own users as poorly suited), nearest-patch colour distance, diversity as pixel or feature variance, and user studies. No standard numeric repetition score was found; periodicity is shown through autocorrelation or spectrum plots, and one learned tileability classifier exists.

### Cited Findings

Statements about the lack of a metric
- Zhou et al. 2023: "there's no canonical metric to evaluate the synthesis quality" — [Zhou et al. 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_Neural_Texture_Synthesis_With_Guided_Correspondence_CVPR_2023_paper.html)
- Houdard et al. list "a quality measure for texture synthesis" as future work and report no numbers — [Houdard et al.](https://arxiv.org/abs/2007.03408)
- Heitz, Gatys, Risser, Berger, Liu, SGAN and PSGAN report visual comparisons only — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229); [Gatys et al. 2015](https://arxiv.org/abs/1505.07376); [Risser et al. 2017](https://arxiv.org/abs/1701.08893)

Feature-statistic distances
- Ustyuzhaninov et al. report a "VGG loss" (relative Gram-matrix cost averaged over five VGG-19 layers after pooling) above each sample and note it "fails to capture the perceptual advantage of the multi-scale synthesis" for some regular textures — [Ustyuzhaninov et al.](https://arxiv.org/abs/1606.00021)
- Heitz et al. monitor L_SW estimated with 2048 directions as the convergence measure in Figure 4, and plot L_Gram and L_SW during optimisation in Figure 3 — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- Henzler et al. report "style" error as the L1 difference of VGG Gram matrices of renderings (0.597 flash / 0.439 relit for their method) — [Henzler et al. 2021](https://arxiv.org/abs/2102.11861)
- Neural FFT paper: "Gram matrix score (GMS) ... the normalized difference between gram matrix of output and targets"; they note "Texture CNN returns the best FID and GMS as it directly minimizes GMS." — [Mardani et al. 2020, NeurIPS](https://proceedings.neurips.cc/paper/2020/file/a23156abfd4a114c35b930b836064e8b-Paper.pdf)

Fréchet distances
- SIFID: uses "the internal distribution of deep features at the output of the convolutional layer just before the second pooling layer" of Inception, "one vector per location in the map"; "Our SIFID is the FID between the statistics of those features in the real image and in the generated sample." Reported averages 0.09 (scale N) and 0.05 (scale N−1) over 50 images; correlation with paired AMT confusion −0.55 and −0.56 — [Shaham et al. 2019, SinGAN](https://arxiv.org/abs/1905.01164)
- Neural FFT paper: FID between Inception statistics of 200 synthesised and 200 ground-truth 256×256 images; "c-FID computes the distance between 64 random crops of the output set and ground-truth set. c-GMS and c-LPIPS also average out the distance between the input patch and 8 random crops from the output." — [Mardani et al. 2020](https://proceedings.neurips.cc/paper/2020/file/a23156abfd4a114c35b930b836064e8b-Paper.pdf)

Pairwise metrics
- LPIPS: d(x, x₀) = Σ_l (1/(H_l W_l)) Σ_{h,w} ‖w_l ⊙ (ŷ^l_hw − ŷ^l_0hw)‖²₂ on unit-normalised features, compared at the same spatial index in both images; calibrated on 64×64 patches — [Zhang et al. 2018](https://arxiv.org/abs/1801.03924)
- A NeurIPS reviewer of the Neural FFT paper is reported (search summary) as arguing there is no reason a better SSIM and lower LPIPS would yield a better texture, and the paper's supplement is reported as saying such pairwise metrics "are not the best metrics for this task" — [NeurIPS 2020 review page](https://papers.neurips.cc/paper_files/paper/2020/file/a23156abfd4a114c35b930b836064e8b-Review.html)

Patch-based measures
- Zhou et al.'s Average Color Distance: the output is divided into 10×10 pixel tiles; each tile's nearest neighbour in the source is found exhaustively by sum of squared colour distance; the average distance is reported. They note Self-tuning scores lowest "since it directly copies source patches" — [Zhou et al. 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_Neural_Texture_Synthesis_With_Guided_Correspondence_CVPR_2023_paper.html)
- Karras et al.'s multi-scale patch SWD (see section 6) — [Karras et al. 2018](https://arxiv.org/abs/1710.10196)

Repetition, periodicity and copying
- Sendik and Cohen-Or show autocorrelation matrices computed on grey-scale pixel values to illustrate that crops with similar structure "have very similar autocorrelation matrices" — [Sendik & Cohen-Or 2017](https://www.cs.tau.ac.il/~dcor/articles/2017/Deep.Correlations.pdf)
- The PSGAN paper is reported (search summary) to use autocorrelation plots in which periodicity appears as a grid of intensity peaks, as a qualitative check — [Bergmann et al. 2017](https://arxiv.org/abs/1705.06566)
- Liu et al. and Henzler et al. use the Fourier modulus / power spectrum as a constraint or loss term, not as a reported metric — [Liu et al. 2016](https://arxiv.org/abs/1605.01141); [Henzler et al. 2021](https://arxiv.org/abs/2102.11861)
- Gutierrez et al. use correspondence maps to the exemplar to check for copied arrangements and describe them as noisy — [Gutierrez et al. 2020](https://arxiv.org/abs/2001.04528)
- Zhou et al. count how often each source patch is matched (their occurrence penalty) and show "severe repetitions" when it is removed — [Zhou et al. 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_Neural_Texture_Synthesis_With_Guided_Correspondence_CVPR_2023_paper.html)
- TexTile (CVPR 2024) is a learned, differentiable, no-reference tileability metric formulated as a binary classifier trained on human-annotated textures; its authors say the existing mix of metrics "produces uncorrelated scores which heavily hinders progress in the field" (search summary of the abstract) — [Rodriguez-Pardo et al. 2024, arXiv 2403.12961](https://arxiv.org/abs/2403.12961)

User studies
- Zhou et al. 2023: 40 participants, 50 two-alternative questions each (10 per competitor, "comparable" allowed), against Self-tuning, CNNMRF, SWD, SinGAN and TexExp — [Zhou et al. 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_Neural_Texture_Synthesis_With_Guided_Correspondence_CVPR_2023_paper.html)
- Neural FFT: Amazon Mechanical Turk AB tests, preference score from 15 readers on 200 test images, against Self-tuning, Non-stationary, SinGAN, pix2pix, Texture Mixer, WCT, Texture CNN and naive tiling — [Mardani et al. 2020](https://proceedings.neurips.cc/paper/2020/file/a23156abfd4a114c35b930b836064e8b-Paper.pdf)
- Henzler et al. 2021: 39 participants, 10 trials each, six methods; theirs chosen 314 of 390 times (80.5%), χ² p < 0.0001 — [Henzler et al. 2021](https://arxiv.org/abs/2102.11861)
- SinGAN: AMT real/fake tests, 50 participants per test, 1-second exposure; confusion 21.45% ± 1.5% (paired) and 42.9% ± 0.9% (unpaired) at scale N — [Shaham et al. 2019](https://arxiv.org/abs/1905.01164)
- STROTSS: AMT, 662 workers, 90 content/style pairings, against Gatys, Reshuffle, CNNMRF and Contextual — [Kolkin et al. 2019](https://arxiv.org/abs/1904.12785)
- Heitz et al., Gatys et al., Ulyanov et al., Risser et al. and Gutierrez et al. report no user study — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)

### Inferences
- A metric identical to the training loss favours the method trained on it, as the Neural FFT authors observe for Gram score and Texture CNN; the same would apply to reporting L_SW for an L_SW-trained model.
- LPIPS and SSIM compare images position by position, while two samples of a stationary texture are not aligned; the crop-averaged variants (c-LPIPS, c-GMS) are the Neural FFT authors' response to this.
- Fréchet statistics from a single image or from 64 crops are estimated from few, correlated samples; none of the sources read reports the variance of SIFID or c-FID.

### Gaps
- No source was found that defines a numeric repetition or tiling-artefact score from autocorrelation or power-spectrum peaks and validates it against human judgement; the items found by search (a sonar-texture autocorrelation score, a patent on spectral peak energy ratio) were not read and are outside texture synthesis.
- The Neural FFT results table could not be read reliably from extracted text; only values quoted in its prose are trustworthy from this pass (for example FID 128.1 for WCT against 71.82 for their method).
- TexTile was not read beyond its abstract.

## 8. Compute cost and free cloud GPU tiers

### Takeaway
No published benchmark was found for VGG-19 texture-loss training throughput on an NVIDIA T4; the figures available are per-paper totals on other GPUs, hardware specifications, and vendor statements about mixed precision. Google's Colab FAQ, read on 19 December 2026, publishes no fixed limits beyond "at most 12 hours"; Kaggle's documentation page could not be read, and its quota and GPU line-up are reported only by third-party sites.

### Cited Findings

Published timings relevant to VGG-based texture losses
- Heitz official code: 10 outer L-BFGS steps at 256×256 in 1 min 05 s on an NVIDIA Titan RTX (12 layers, N_l directions per layer) — [official README](https://github.com/tchambon/A-Sliced-Wasserstein-Loss-for-Neural-Texture-Synthesis)
- Heitz paper: L_SW with N_l directions costs about 1.7–2.8× L_Gram; fewer directions use less time and memory — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)
- Gatys-style optimisation memory: about 1100 MB for a 256×256 sample, against about 170 MB for a Texture Networks forward pass — [Ulyanov et al. 2016](https://arxiv.org/abs/1603.03417)
- Gutierrez et al.: a 512×512×32 output through VGG-19 "would need over 12 GB" (summariser's wording), motivating single-slice training — [Gutierrez et al. 2020](https://arxiv.org/abs/2001.04528)
- Sendik and Cohen-Or: VGG-19 "required roughly 1GB of RAM" in MatConvNet — [Sendik & Cohen-Or 2017](https://www.cs.tau.ac.il/~dcor/articles/2017/Deep.Correlations.pdf)
- Per-paper training totals are listed in the table in section 5; STROTSS, Guided Correspondence and GPDM timings are in sections 3 and 6.
- torchvision VGG-19 as a whole (224×224, including classifier): 19.63 GFLOPS, 143.7 M parameters, 548.1 MB weights file — [torchvision documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vgg19.html)

NVIDIA T4
- 16 GB GDDR6; 2,560 CUDA cores; 320 Turing Tensor Cores; 8.1 TFLOPS single precision; 65 FP16 TFLOPS mixed precision; 70 W — [NVIDIA T4 page](https://www.nvidia.com/en-us/data-center/tesla-t4/)
- A Dell MLPerf study is reported (search summary) as finding the V100-PCIe 2.2× to 3.6× faster than the T4 for training, depending on the benchmark — [Dell knowledge base](https://www.dell.com/support/kbdoc/vi-vn/000132094)

Speed-up techniques as described by their documentation
- PyTorch tuning guide: "Mixed precision leverages Tensor Cores and offers up to 3x overall speedup on Volta and newer GPU architectures"; Tensor Cores need AMP enabled and suitable tensor dimensions ("set sizes to multiples of 8"); "Support for channels_last is experimental, but it's expected to work for standard computer vision models"; `torch.backends.cudnn.benchmark = True` enables the auto-tuner, with the caveat that for "highly variable input sizes, it's better to run convolutional networks with autotuner disabled"; disabling gradients where not needed "accelerates execution and reduces the amount of required memory"; `OMP_NUM_THREADS` is "the easiest switch" on CPU — [PyTorch Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- A third-party blog is reported (search summary) as measuring mixed-precision training on a T4 at almost twice the speed of single precision with less memory, on a Wide-ResNet, and noting that at large batch size time was dominated by waiting on the CPU — [Medium: Mixed Precision Training on Tesla T4 and P100](https://medium.com/the-artificial-impostor/mixed-precision-training-on-tesla-t4-and-p100-d82e5d3b987d)
- A PyTorch forum thread reports a VGG perceptual loss under `torch.cuda.amp.autocast()` that "still produces noise and fail to converge"; a PyTorch developer replied he had "not seen these failures before"; no fix was confirmed in the thread — [PyTorch forums thread 88704](https://discuss.pytorch.org/t/vggperceptualloss-in-mixed-precision-mode/88704)
- Caching exemplar statistics: Texture Networks keeps the reference Gram matrices constant during training, and the Texture NCA notebook computes the target's VGG features once under `torch.no_grad()` and reuses them (sorting them again with new projections at each step) — [Ulyanov et al. 2016](https://arxiv.org/abs/1603.03417); [notebook](https://github.com/google-research/self-organising-systems/blob/master/notebooks/texture_nca_pytorch.ipynb)
- Fewer layers and sampled features appear in several sources: Texture NCA uses 5 VGG-16 layers and 32 projections; STROTSS samples 1024 locations; Zhou et al. drop relu1_1 to save memory; the NCA notebook offers gradient checkpointing "in case of OOM problems" — [notebook](https://github.com/google-research/self-organising-systems/blob/master/notebooks/texture_nca_pytorch.ipynb); [Kolkin et al. 2019](https://arxiv.org/abs/1904.12785); [Zhou et al. 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_Neural_Texture_Synthesis_With_Guided_Correspondence_CVPR_2023_paper.html)

Free tiers as of 19 December 2026
- Colab (official FAQ, read 19 December 2026): Colab offers "free of charge access to computing resources, including GPUs and TPUs"; GPU and TPU types "vary over time"; free notebooks "can run for at most 12 hours, depending on availability and your usage patterns"; "Colab does not publish these limits, in part because they can vary over time"; free-tier access to GPUs is "heavily restricted"; runtimes "will time out if you are idle"; free runtimes without compute units "may be terminated at any time without warning" for restricted activities (SSH or remote desktop, bypassing the notebook UI, distributed computing workers, among others). The FAQ names no GPU model and no prices — [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- Colab (third-party, not confirmed officially): the T4 is described as the usual free GPU; one 2026 comparison reports disconnection after roughly 90 minutes of inactivity; a March 2026 benchmark lists the T4 at 1.19 compute units per hour; a 2026 blog lists Pro+ at $49.99 per month for 600 units — [spheron.network comparison](https://www.spheron.network/blog/google-colab-alternatives-8-gpu-clouds-compared-2026/); [hivenet guide](https://www.hivenet.com/post/google-colaboratory-gpu-complete-guide-to-free-cloud-gpu-access-and-limitations)
- Kaggle (third-party only; the official documentation page returned no readable text): a weekly GPU quota of about 30 hours resetting Saturday 00:00 UTC (one source says 30 to 41 hours); 12-hour sessions (one source says 9 hours); "GPU T4 x2" (2 × 16 GB) for phone-verified accounts; two sites state Kaggle retired its single P100 option on 15 September 2026 citing a staff announcement that neither links; a 21 September 2026 review says the quota size is not in Kaggle's documentation and the account settings page is the authoritative source — [aiagentskit comparison](https://aiagentskit.com/blog/google-colab-vs-kaggle-notebooks-free-gpu/); [gpuperhour review](https://gpuperhour.com/blog/free-cloud-gpus-and-credits); [aicreditmart guide](https://aicreditmart.com/ai-credits-providers/kaggle-free-gpu-tpu-30-hours-week-access-guide-2026/)
- Google Cloud documentation lists NVIDIA P100 GPUs on Compute Engine as reaching End of Support on 15 September 2026, the same date as the unconfirmed Kaggle claim — [Google Cloud P100 end of support](https://docs.cloud.google.com/compute/docs/eol/p100-eos)

### Inferences
- The Heitz README timing implies on the order of 0.1 s per loss-and-gradient evaluation for one 256×256 image on a Titan RTX with 12 layers and N_l directions (see section 1). No source read gives a measured T4 figure for this workload, and the Titan RTX's specifications were not looked up for comparison.
- The convolutional part of VGG-19 scales with pixel count, so the 19.63 GFLOPS figure at 224×224 corresponds to roughly 6.4 GFLOPs per 128×128 image and 25.6 GFLOPs per 256×256 image for the full conv stack; the first 12 conv layers used by Heitz omit block 5 and the last pooling stage. This is arithmetic on the documented figure, not a measurement.
- The paper's 1.7–2.8× figure is the only published quantification found of the extra cost of L_SW over L_Gram.
- Researcher's own measurement, not from a published source (19 December 2026, the project's development laptop: PyTorch 2.13.0+cpu, 12 threads, Intel CPU with 16 logical cores, other processes running at the same time). Network: the 12 convolution layers of VGG-19 up to block4_conv4 with average pooling and zero padding, random weights (timing only, not quality). One step = forward of one exemplar image without gradients, forward of one generated image, loss over all 12 layers, backward to the generated image; mean of 2 steps after one warm-up step:

  | Image size (batch 1) | Gram loss | Sliced loss, 32 directions per layer | Sliced loss, N_l directions per layer |
  |---|---|---|---|
  | 128×128 | 0.77 s | 1.33 s | 2.51 s |
  | 256×256 | 2.78 s | 4.41 s | 7.94 s |

  On this machine the N_l-direction sliced loss took 3.3× (128²) and 2.9× (256²) the time of the Gram loss, and the 32-direction version 1.7× and 1.6×. A first attempt that also covered batch 4 did not finish in about ten minutes and was stopped. No GPU measurement was made.

### Gaps
- No published iterations-per-second or memory figure for VGG-19 forward and backward on batches of 128 to 256 pixel patches on a T4 was found, and none was measured here; memory use was not measured on the laptop either.
- Kaggle's current GPU types, weekly quota and session limits could not be confirmed from an official Kaggle page on 19 December 2026.
- Colab's current free GPU model and idle timeout are not published officially.
- Whether automatic mixed precision is numerically safe for Gram or sliced Wasserstein losses on VGG features is not answered by any source read; the one forum report is unresolved.

## 9. Losses for multi-channel material maps when VGG expects three channels

### Takeaway
The material papers read avoid feeding material maps to VGG: they render the maps to an RGB image with a differentiable renderer and apply VGG Gram or perceptual losses to the rendering, or they train a GAN whose discriminator takes the stacked maps as channels.

### Cited Findings
- Henzler et al. 2021: the decoder outputs diffuse albedo, specular albedo, roughness and height; these go through a differentiable renderer under flash illumination and the rendering is compared with the input flash photo using an L1 distance between P = gram(V) + λ·powerSpectrum(V), V = VGG(resample(crop(L, x, s))), λ = 1e-3, with crops at random positions x and scales s ∈ (0.1, 8). VGG layers are not stated. Batch 4, Adam 1e-4, 4 days on a Tesla V100; fine-tuning 1000 steps in about 5 minutes — [Henzler et al. 2021, arXiv 2102.11861](https://arxiv.org/abs/2102.11861)
- MaterialGAN: generator outputs maps "stacked in 9 channels (3 for albedo, 2 for normals, 1 for roughness, and 3 for specular albedo)", trained with StyleGAN2 losses (about 5 days on 8 Tesla V100). The capture optimisation compares rendered and captured images with L = λ₁ L_pixel + λ₂ L_percept, where L_percept sums weighted squared differences of VGG-19 features at conv1_1, conv1_2, conv3_2 and conv4_2 — [Guo et al. 2020, arXiv 2010.00114](https://arxiv.org/abs/2010.00114)
- TileGen: generator outputs albedo, height and roughness (plus metallic for metals); normals are derived from height by finite differences in the renderer; the StyleGAN2 discriminator is given "more channels ... representing our parameter texture maps". For capture, the main term is a Gram-matrix style loss on VGG features of rendered images plus an L1 loss on 16×16 downsampled images. Tileability comes from replacing convolution and resampling operations with "wrap-around versions". No quantitative metrics are reported — [Zhou et al. 2022, TileGen, arXiv 2206.05649](https://arxiv.org/abs/2206.05649)
- Sliced and patch-based losses defined on arbitrary feature vectors: the Texture NCA notebook applies its sliced loss to the 3-channel image as one feature set; GPDM and Karras et al. apply sliced Wasserstein to pixel patches — [notebook](https://github.com/google-research/self-organising-systems/blob/master/notebooks/texture_nca_pytorch.ipynb); [Elnekave & Weiss 2022](https://arxiv.org/abs/2203.11862); [Karras et al. 2018](https://arxiv.org/abs/1710.10196)
- Heitz et al.'s spatial-tag construction shows extra dimensions being concatenated to VGG feature vectors before slicing — [Heitz et al. 2021](https://arxiv.org/abs/2006.07229)

### Inferences
- In all three material papers, cross-map consistency (for example albedo features lining up with height features) is enforced only through the rendered image or through a discriminator that sees all maps together; none computes a separate VGG loss per map.
- The project's assets (8-bit RGB colour, 16-bit grey height, 16-bit RGB normals) differ from the inputs of these papers, which have photographs or rendered images as targets rather than ground-truth map exemplars.

### Gaps
- No source was found that applies a VGG statistical loss separately to each material map (for example by replicating a grey height map to three channels) or to random three-channel projections of a map stack, and reports results.
- MaterialGAN's discriminator input format and Henzler et al.'s VGG layers are not stated in the text read.
- Other material-generation papers (for example SeamlessGAN, and diffusion-based material generators) were not read.

## Open questions

- What the Heitz et al. supplementary material says about the custom VGG (activation scaling, source of `vgg19.pth`) and whether it gives generator-training hyperparameters.
- Under what terms the Heitz repository's code and bundled weights may be used, given that no licence is declared.
- Measured throughput and memory of VGG-19 (or VGG-16) texture losses on a T4 for batches of 128 to 256 pixel patches, with and without mixed precision.
- Whether mixed precision changes the behaviour of sliced Wasserstein or Gram losses on VGG features.
- How the sliced Wasserstein loss behaves when the generated patch and exemplar crop have different sizes or when a batch of patches is pooled into one sample set; the paper and code cover only integer whole-image scale factors.
- How many projections are needed for generator training; the paper studies this only for image optimisation, and the NCA notebook uses 32 without comment.
- Current, officially confirmed Kaggle and Colab free-tier limits and GPU models.
- Whether any published work trains a statistical texture loss directly on multi-channel material maps without a renderer or discriminator.
- Whether a validated numeric repetition metric based on autocorrelation or spectrum peaks exists in the texture synthesis literature.
