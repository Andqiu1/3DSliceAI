# Infinite Texture Synthesis: Project Spec

2026-12-19

## Summary

We are building a texture generator that produces any region of an unbounded texture on demand, with no tiling, the same output every time, and the same cost whether the region sits at coordinate 0 or 1,000,000. A small neural network turns a hashed random field into texture, so neighboring regions agree at their edges without stitching or shared state.

One model covers many textures, selected by a learned code. The core deliverable is a model that generates seamless, deterministic textures for a fixed set of materials. Stretch goals extend it to unseen textures, full material maps for Unreal Engine, and 3D solid textures.

## Problem and motivation

Games and simulators cover large surfaces such as terrain, roads, and cliffs with a few small textures. The usual options each cost something: tiling shows visible repetition, storing huge unique textures takes gigabytes, and classic procedural noise is cheap but does not by itself reproduce the look of a specific photographed material.

Random-access synthesis fills that gap. Any chunk can be generated independently, in any order, on any machine, and the chunks join exactly. That makes streaming, reproducible test worlds, and small asset sizes possible.

## Approach

The texture is a learned function of a deterministic random field. Building it takes six steps:

1. **Hashed noise field.** An integer hash of each lattice cell (x, y) and a world seed gives a random vector per cell. Using 64-bit integer coordinates keeps results exact at any distance.
2. **Fully convolutional generator.** A small network (about 6 to 8 convolution layers, roughly 1 to 1.5 million parameters for one texture) maps a window of noise to material maps: diffuse (color), displacement (height), and a normal map computed from the displacement. It has no normalization layers, attention, or global pooling, so each output pixel depends only on a bounded neighborhood of noise.
3. **Multi-scale noise.** Coarser hashed lattices feed the deeper layers, so large-scale structure appears without a larger receptive field. Cost per pixel does not grow with distance.
4. **Texture conditioning.** A learned embedding per texture modulates the generator, so one network covers many materials.
5. **Training.** Random generated patches are compared with random crops of the exemplar using a sliced Wasserstein loss on the stacked diffuse and displacement channels, so the maps stay aligned, with a Gram-matrix loss as a fallback. No paired data is needed.
6. **Region generation.** To render a region, hash the noise for the region plus a halo equal to the receptive field, run the network, and crop. Region origins align to the network's total stride.

## Guarantees

The design is meant to give four properties, each with a test.

- **Deterministic.** The same seed and coordinates give the same output. Integer hashing and 8-bit output quantization reduce floating-point drift, but bitwise equality across different GPUs and CPUs is not guaranteed. We will test it and run the demo on one fixed runtime.
- **Random access.** Cost depends on the region size plus a fixed halo, not on how far the region is from the origin.
- **Seamless.** Overlapping regions generated independently are identical, because they use the same noise and the same weights. The seam test checks this on every change.
- **Not tiled.** There is no repeating tile. All variation comes from the noise field.

## Scope

The guaranteed core is finished by the end of Day 2. Stretch goals come after it, in priority order, and none of them is allowed to put the core at risk.

**Guaranteed core**

- Hash noise, the 2D generator, and a passing seam test.
- Diffuse, displacement, and normal maps trained jointly, first on one texture, then in one shared model for 5 to 10 or more textures using learned embeddings.
- An infinite-pan viewer, plus measured model size and speed against the source textures.

**Stretch goals, in priority order**

1. Fit a new embedding for an unseen texture with the generator frozen (seconds to minutes).
2. Paint-a-map terrain: blend textures smoothly across a user-drawn layout.
3. Real-time generation inside Unreal Engine through NNE, instead of exported tiles.
4. Exemplar encoder that produces a texture code from an image with no fitting.
5. 3D solid textures, starting with an isotropic material such as marble and trained with a slice-based loss. Wood needs one exemplar per axis.

The encoder and the 3D work are decided at the end of Day 3, based on results so far.

## Evaluation

Every claim gets a measurement, compared against a tiled-exemplar baseline. Targets are set only where a hard answer exists. The other metrics are reported as measured.

| Metric | What it checks | Target |
| --- | --- | --- |
| Seam test | Overlapping regions generated independently match, on every map | Exact, within float tolerance |
| Determinism | Repeated runs and far offsets (around 10^6) give the same output | Identical output |
| Texture fidelity | Sliced Wasserstein or Gram distance to exemplar crops, plus side-by-side visuals | Report values against the baseline |
| Map consistency | Normals computed from the generated displacement match the exemplar's normals, and lit renders look right as the light moves | Report the error and check visually |
| Repetition | Autocorrelation of a large render shows no periodic peaks | No peaks, unlike the tiled baseline |
| Size | Model size against total size of the source textures | Report |
| Speed | Time to generate a 1024 by 1024 region on the target GPU | Report |
| Generalization (stretch) | Quality on textures held out from training | Report honestly against per-texture fitting |

## Tech stack and Unreal Engine

The research core stays in Python so that it can be tested and iterated quickly. Unreal Engine is the showcase, added after the core works.

- **Training and tests:** Python with PyTorch. Exemplars come from CC0 material libraries such as ambientCG and Poly Haven, which provide full sets of maps (color, normal, roughness, displacement), of which this project uses the diffuse, displacement, and normal maps.
- **Viewer:** an infinite-pan viewer that requests regions on demand.
- **Nanite:** Nanite handles geometry, not textures. It connects to this project through tessellation, which displaces a Nanite mesh using a displacement map or procedural material. The generator outputs a displacement map, so the same deterministic field drives displaced terrain.
- **Offline route (planned):** generate tiles in Python, export them as images, and import them into Unreal as textures for a landscape material.
- **In-engine route (stretch):** export the trained model to ONNX and run it through Unreal's Neural Network Engine (NNE). NNE runs inference only, so training stays in PyTorch. Check that every operator in the model is supported by the chosen runtime before committing to this route.

Nanite tessellation has been marked experimental in some engine versions and has reported bugs on terrain in recent ones, so it will be tested on the exact engine version on the first day of Unreal work. A normal-map-only fallback is kept ready.

Further reading, from Epic's documentation: [Neural Network Engine](https://dev.epicgames.com/documentation/unreal-engine/neural-network-engine-overview-in-unreal-engine), [Nanite](https://dev.epicgames.com/documentation/unreal-engine/nanite-virtualized-geometry-in-unreal-engine), [Runtime Virtual Texturing](https://dev.epicgames.com/documentation/unreal-engine/runtime-virtual-texturing-in-unreal-engine).

## Roadmap

Each day ends with a check that must pass. The three material maps (diffuse, displacement, normal) are part of the core from Day 2, and an Unreal check on Day 1 shows early whether Nanite displacement works on the installed engine version.

Gates: the seam test must pass on one texture after Day 1. The guaranteed result, with all three maps, must work end to end after Day 2. After Day 3 there is a go or no-go on the encoder and the 3D work.

| Day | Goal | Main tasks | Exit check |
| --- | --- | --- | --- |
| 1 | Foundation | Pick 8 to 10 CC0 materials with diffuse, displacement, and normal maps, and note the normal-map convention. Build the hash noise and the generator with halo and stride alignment. Train one texture on diffuse. In parallel, install Unreal and test Nanite displacement on one downloaded material. | Seam test exact. One texture looks right. Nanite displacement works, or the fallback is chosen. |
| 2 | Maps and many textures | Add displacement as an output and compute normals from it. Train the maps jointly. Add multi-scale noise and per-texture embeddings for 5 to 10 textures. Build a pan viewer with lighting. Measure size and speed. | Seam test passes on all maps. Lit render looks right. The guaranteed result works end to end. |
| 3 | Extend | Fit a new embedding for an unseen texture. Build the paint-a-map blending demo. Start the encoder. | New-texture fit works. The go or no-go on the encoder and 3D is recorded. |
| 4 | Integrate and evaluate | Evaluate held-out textures against the tiled baseline and compute the repetition metric. Export tiles to Unreal and apply diffuse, normal, and displacement on a landscape or plane with Nanite tessellation. Check chunk borders inside the engine. Optional, only if on track: in-engine NNE or 3D. | Unreal demo shows a large patch with displacement and no visible seams. Metrics table is filled. |
| 5 | Ship | Polish the demo, record a backup video, finalize metrics, write the report, and prepare the pitch. | Demo runs from a clean start. Backup recording exists. |

## Risks and mitigations

The main risk is the generalization of the encoder, not the core. The core is built first so that every other risk has a fallback.

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Encoder generalizes poorly to unseen textures | Unseen textures look wrong | Fall back to fast embedding fitting, and report held-out results honestly |
| Too little GPU time | Training is unfinished | Use small models and few textures first, and use free cloud GPU tiers if needed |
| Normalization layers or stride misalignment | Seams appear and the core guarantee breaks | No normalization layers, and the seam test runs on every change |
| Floating-point differences across devices | Tiny edge mismatches between machines | Quantize output and use one fixed runtime for the demo |
| No large-scale structure | Large renders look like plain noise | Add coarse noise lattices at several scales |
| Unreal setup takes too long | Integration is unfinished | Export images first, and attempt in-engine NNE only if time remains |
| Nanite tessellation is unstable | Displacement demo fails | Test it first on the exact engine version, and keep a normal-map fallback |
| 3D solid textures prove too hard | No volumetric demo | Decide at the end of Day 3, and the 2D project stays complete |

## Applications

The strongest fit is large surfaces where repetition is the visible problem. Each benefit below is a hypothesis until the matching metric is measured.

- **Open-world games and engines:** terrain, roads, and cliffs with no visible tiling, and a small model in place of large texture libraries.
- **Simulators for robotics and autonomy:** endless varied ground appearance, with any test world reproducible exactly from its seed.
- **Surface inspection:** a model of a normal material can flag where a real photo deviates from it, which suits fabric, wood, and metal.
- **Streaming worlds:** chunks that can be generated in any order and still match at their borders.
