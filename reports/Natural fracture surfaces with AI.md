# Natural fracture surfaces with AI

Further reading done on 2026-12-20 for the breaking part of the project: how others make or predict broken surfaces with neural networks, what real broken stone and wood measure like, and what we should try next. Sources and how far each was checked are in [the notes](../research_notes/Natural%20fracture%20surfaces%20with%20AI/). Numbers about our own breaks were measured here.

## Short answer

1. Our route (a physics solver for labels, the fracture energy as a second loss, a short descent at the end) holds up against the literature. Training on energy alone does not.
2. What our breaks lack is realism, not energy. They have only been compared with our own solver, never with a real break. That comparison is the next step, and free scans exist for granite, basalt and limestone.
3. To get sharper and more varied breaks, change the loss first (match the spectrum), then add a small generator for the fine detail that reads hashed noise. A bigger version of the same network will probably not fix it.
4. Wood needs its own work. No public scan of a pine break and no learned model of splintered wood turned up.

## What others do

**Learned breaks of whole objects.** The one clear published method is [DeepFracture](https://arxiv.org/html/2310.13344v2). It takes the position, direction and strength of an impact and outputs the fragments, as a voxel field. It needs one network per shape, about a day of training each, and about 6 seconds per break at 128³. It decides where an object splits, not what the broken face looks like.

**Predicting cracks from a material map.** [Fracture-Bench](https://arxiv.org/pdf/2611.03473) compares five networks on 2D cracks. On its closest task to ours, the conditional diffusion model had the lowest error (0.45, against 2.93 for a U-Net, 3.85 for a Fourier neural operator and 17.2 for DeepONet, all ×10⁻⁴), but took 706 seconds per sample against 6 ms for the U-Net. Errors sit where the crack could go either way, and the authors recommend predicting a distribution there instead of one answer.

**Training on energy alone.** This is fragile. In [one independent test](https://arxiv.org/html/2507.07237v2) none of 12 such networks found the right pattern once there were many starting cracks.

**Detail on the broken face.** We found no learned method that aims at it. Graphics gets it by making toughness vary in space. The closest precedent is [Chen et al. 2014](https://wanghmin.github.io/publication/chen-2014-pia/Chen-2014-PIA.pdf), which is not a neural method: it starts from a rough cut and slides the surface downhill in almost the same energy as ours. It ties marble strength to the visible veins, stretches the noise along the grain for wood, and makes brick joints weak.

**Simulated breaks are too smooth.** [Fantastic Breaks](https://www.arxiv.org/pdf/2303.14152v4) scores how many directions a broken face covers at fine scale: 0.525 for real scans, 0.066 for the simulated Breaking Bad dataset. Breaking Bad should not be used to teach what a broken face looks like.

## Real breaks against ours

Roughness is usually described by an exponent: how fast height differences grow with distance. Higher means smoother at small scale.

| | Exponent | Average slope (RMS) |
| --- | --- | --- |
| Granite | [0.75 to 0.81](https://arxiv.org/pdf/0903.4534) | 0.21 to 0.32, [three faces of granite and sandstone](https://api.figshare.com/v2/articles/30022279) |
| Marble | 0.58 to 0.61, converted from a fractal dimension, so a weak number | not found |
| Pine, across the grain | [0.88 ± 0.07](https://arxiv.org/pdf/cond-mat/9809329) | not found |
| Our solver, stone | 0.87 over 1 to 8 px, 0.61 over 8 to 32 px | 0.59 |
| Our network with the polish, stone | 0.80 and 0.58 | 0.73 |
| Our stored pine break | across the grain 0.91 and 0.71, along it 1.00 and 0.97 | 0.38 across, 0.02 along |

What this says:

- The theory predicts an exponent of [about 0.42](https://arxiv.org/pdf/0907.3353) for a least-energy surface in random material, which would be wrong for granite. Our maps do not show that at the scales we can measure. A likely reason is our grains, which put flat facets up to 64 px wide into the surface.
- Our stone is probably too steep: about twice the slope of the three real faces. Slope depends on the sampling step, the source does not state its step, and our pixels have no fixed size in millimetres, so this is a warning sign, not a result.
- The polish makes the surface rougher than the solver's (slope 0.73 against 0.59). The solver's surface becomes about as rough when it gets the same polish.
- Our pine is nearly flat along the grain. Spruce has been measured at 0.58 ± 0.05 in that direction, so real wood is rougher there than ours.

## How good the network is now

Measured on four slabs kept out of training (two marble, two dark rock), energies relative to the solver's surface:

| Surface | Energy | Distance from the solver | Time, 256 px face on an H100 |
| --- | --- | --- | --- |
| Solver | 1.00 | 0 | 3.2 s |
| Solver with the same polish | 0.91 | not measured | |
| Network alone | 1.03 | 1.8 voxels | 0.003 s |
| Network with the polish | 0.92 | 1.8 voxels | 0.19 s |
| Flat cut | 1.30 | | |
| Flat cut with the polish | 1.15 | | |

The network with the polish scores below the raw solver only because the polish helps any surface. Given the same polish, the solver is still about 2% better. The polish alone, from a flat start, does not find a good break, so the network is doing the useful part.

## What to try, in order

1. **Compare with real scans.** [TU Berlin](https://depositonce.tu-berlin.de/items/505a1f1b-236a-40f1-b826-5c5bbf239e41) has six scanned tension fractures, including granite, basalt and limestone (CC BY 4.0, about 420 MB). Run one script for exponent, slope and height on those and on ours, at the same step. Then set grain size, slab depth and disorder to match.
2. **Scan our own.** Break a piece of marble and a piece of pine and photograph them. [About 24 phone photos from 30 cm](https://www.mdpi.com/1424-8220/21/3/922) gave errors of 0.04 to 0.12 mm on 15 cm rock samples. For marble and pine we found nothing public.
3. **Add a loss on the spectrum.** Our L1 loss averages between breaks that cost nearly the same, which smooths them. Losses that match the strength of each spatial frequency fixed this in weather models ([Subich et al.](https://arxiv.org/html/2501.19374v2), [Yan et al.](https://proceedings.neurips.cc/paper_files/paper/2024/file/b54532b0e57eb963b19e00583376cda3-Paper-Conference.pdf)). Our sliced Wasserstein loss on height and slope is the other candidate.
4. **Generate only the fine part.** Keep the network for the large shape and let a small generator add the rest from hashed noise, as [CorrDiff](https://arxiv.org/html/2309.15214v4) does for weather. [Terrain Diffusion](https://arxiv.org/html/2512.08309v3) shows that a diffusion model can stay seamless and repeatable at any coordinate, which is our rule too.
5. **Make the blow matter more.** No learned model gives the face a hammer leaves. A practical rule is a crushed spot that gets rougher outward with the strength of the blow. Describe it as a rule, not as simulated dynamics.

Steps 3 to 5 are our own inference from work in other fields. None of them has been shown on stone or wood fracture surfaces.

## Limits of this reading

- Statements that nothing was found rest on a handful of searches each.
- Several sources were read as abstracts or extracts. The notes mark which, so check there before quoting.
- No dataset was downloaded. Licences come from the record pages, and the figshare record shows its licence in one place and not in another.
- Whether people notice these statistics is untested. A small side by side viewing test would answer that.
