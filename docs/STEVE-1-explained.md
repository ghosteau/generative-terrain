# STEVE-1, explained

How the GenerativeTerrain model works, why each piece is there, and where it falls short.

Every section starts with the intuition in plain words, then gives the precise version with the numbers and the code it lives in. You can stop reading at any "precise version" and still have the whole picture.

---

## The 30-second version

STEVE-1 learned what Minecraft terrain looks like by studying 2,040 real chunks. To make a new chunk you give it a biome and a handful of random numbers (think of it as a dice roll). It turns those into a full 16 x 384 x 16 chunk in a single pass, in about half a second on a normal CPU. A different dice roll gives different terrain. It also has a style dial: the default style is vanilla terrain, and it can learn a new style from a few dozen chunks of someone's own world without being retrained from scratch.

## The 2-minute version (for explaining it out loud)

> Generating terrain isn't prediction, because there are millions of correct answers to "make me a forest chunk". So STEVE-1 is a *generative* model: a variational autoencoder.
>
> During training, one network (the encoder) looks at a real chunk and squeezes it into a short description: 2,048 numbers laid out as a small 3-D grid, so different parts of the chunk get different numbers. A second network (the decoder) rebuilds the chunk from that description plus the biome. Both are trained together to make the rebuild match the original. At the same time, the descriptions are pushed to look like plain random noise. That's the trick: once descriptions look like noise, noise looks like a description, so at generation time we skip the encoder, roll random numbers, and the decoder builds a chunk from them.
>
> The decoder works in two steps: first it decides where the ground surface is in each column, then it fills in all 98,304 blocks knowing which side of the surface each one is on. Ores are sprinkled in afterwards by rules, the same way Minecraft itself does it.
>
> Finally, every layer of the decoder has small volume knobs controlled by a style vector. Teaching it a new style means learning a new setting of those knobs, about 2% of the model, while the part that knows how terrain works stays frozen. That's what makes it a pretrained base people can fine-tune on their own servers.

---

## 1. The task

A chunk is 16 x 384 x 16 = **98,304 voxels**, from Y = -64 to Y = 319. The raw data has about 180 distinct block types, most of them rare, so they are collapsed into **27 block groups**: all the stone variants become `STONE`, each wood type's log and leaves become one group (`OAK_WOOD`), each ore and its deepslate variant become one group (`IRON_ORE`), and so on ([`blocks.py`](../ml/gt_terrain/blocks.py)). The model's job is to pick one of the 27 groups for every voxel. The plugin turns groups back into exact blocks afterwards (section 12).

The important mental shift is that **this is generation, not prediction.** "Predict tomorrow's temperature" has one right answer. "Make me a forest chunk" has millions. A model trained to be *right* will learn the safest, most average answer. A model trained to *generate* has to be able to produce many different answers that all look real.

## 2. Lesson one: the model must not see the answer

### Intuition

The first models in this project used each block's neighbours, its light level and whether it was on the surface as inputs, and they scored 95%+ accuracy. They were useless for generation. Those inputs *describe the terrain you are trying to create*. When there is no terrain yet there are no neighbours to look at. It is like a student who aces a test by reading the answers of the people sitting next to them, and then sits the exam alone.

### Precise version

This is **data leakage**: a training input that would not exist at inference time. The rule the whole pipeline is built around: the model may only condition on things that exist *before* the terrain does:

- **position** (x, y, z inside the chunk),
- **biome** (one label per chunk),
- the **latent** `z` (random numbers at generation time),
- the **style** id.

The CSV export still contains the neighbour/light/surface columns for analysis, but [`data.py`](../ml/gt_terrain/data.py) reads only `x, y, z, ChunkBiome, Block_ID`, and a test enforces it.

## 3. Lesson two: averaging fails (the baseline)

### Intuition

The simplest honest model takes (position, biome) and outputs a block. It is called `BaselineVoxelNet`, and it learns the most likely block at each height in each biome. The result is a perfect layer cake: deepslate, stone, dirt, a grass line, then air. It is correct on average and has zero variety, because nothing in its input varies between two forest chunks. If you average a hundred drawings of a forest, you get grey mush.

The baseline is still worth keeping. It proves the data pipeline is correct and sets an accuracy floor that the real model must beat. But to get hills, valleys and caves, the model needs a source of randomness that it has *learned to use meaningfully*. That is the latent.

## 4. The variational autoencoder (VAE)

### Intuition

Two networks, trained together:

- the **encoder** (the describer) looks at a real chunk and writes a short description: 2,048 numbers;
- the **decoder** (the builder) reads the description, plus the biome and style, and rebuilds the chunk.

Training shows the describer a real chunk, has the builder rebuild it, measures how wrong the rebuild is, and nudges both networks to do better. The description is much smaller than the chunk, so the describer has to keep what is *specific* to this chunk (where the hill is, where the cave runs) and the builder has to learn everything that is *general* (what a hill is made of, that grass sits on dirt).

The catch: when generating, there is no real chunk to describe. So training adds a second pressure: **descriptions must look like standard random numbers** (each one roughly bell-curve distributed around 0, with spread 1). If every real description looks like noise, then noise looks like a description, and the builder can build from a random roll. That pressure is the **KL term**.

```mermaid
flowchart LR
    subgraph Training
        X[real chunk] --> E[encoder]
        E -->|"mean, spread"| S(("z = mean + spread x noise"))
        S --> D[decoder]
        B1[biome + style] --> D
        D --> R[rebuilt chunk]
        R -.->|"how wrong? (reconstruction)"| X
        S -.->|"how far from noise? (KL)"| N[(standard noise)]
    end
    subgraph Generation
        N2[(random noise z)] --> D2[decoder]
        B2[biome + style] --> D2
        D2 --> C[new chunk]
    end
```

### Precise version

For each training chunk *x* the loss is

```
L = CE_w(x, x̂)  +  β · KL( q(z|x) ‖ N(0, I) )  +  λ_h · |h − ĥ|₁
```

- **CE_w**: class-weighted cross-entropy, averaged over all voxels. "How wrong is the rebuild" (section 8 explains the weights).
- **KL**: for Gaussians it has a closed form: `½ (μ² + σ² − log σ² − 1)` per latent number. It is zero exactly when the encoder outputs μ = 0, σ = 1, i.e. pure noise.
- **λ_h · |h − ĥ|₁**: supervision for the heightmap stage (section 6), with λ_h = 1.
- The first two terms are the standard VAE objective, the negative **ELBO** (evidence lower bound).

The encoder does not output *z* directly. It outputs a mean μ and a log-variance log σ², and training samples `z = μ + σ·ε` with ε ~ N(0, 1). This **reparameterization trick** keeps the sampling differentiable. It also forces nearby descriptions to decode to similar chunks, which is what makes the latent space smooth enough to sample from.

### Three knobs that make or break a VAE

1. **The scale of the KL (the all-air bug).** The first VAE generated chunks that were 100% air. The KL was *summed* over all latent numbers while the reconstruction was *averaged* per voxel, so the KL term was orders of magnitude louder. The cheapest way for the network to satisfy it was to make descriptions carry no information at all and always output the single most common class: air. The fix was to average the KL per latent number so both terms live on the same per-element scale ([`train.py`, `_kl_with_free_bits`](../ml/gt_terrain/train.py)). The general lesson: in a sum of losses, their relative scale is a hyperparameter whether or not you chose it.
2. **KL annealing.** β ramps from 0 to 1 over the first 10 epochs. The builder first learns to *read* descriptions; only then is the describer pushed to make them look like noise. Validation always uses the final β, so epochs stay comparable.
3. **Free bits (0.02 nats per latent number).** This guards against the opposite failure, **posterior collapse**: the decoder gets good at average terrain, starts ignoring *z*, the KL then pushes every description to exactly pure noise, and every sample comes out identical. With free bits, the first 0.02 nats of KL per number cost nothing, so there is no reward for erasing information completely.

## 5. Why the description is a 3-D grid (the spatial latent)

### Intuition

If the description were one list of numbers copied to every voxel, it could only say things about the chunk *as a whole*, and every column would get the same instructions. You get flat terrain again. Making the description a small 3-D grid lets one corner say "hill" while another says "valley".

### Precise version

`z` has shape **[8, 4, 16, 4]**: 8 channels on a 4 x 16 x 4 grid, which is **2,048 numbers**. Each cell covers a 4 x 24 x 4-block region of the chunk. The Y axis is kept comparatively fine (16 cells) so the model can say *where the surface sits* in each region.

The encoder (training only, 0.76M parameters) embeds each voxel's group as a 32-number vector, adds the biome embedding, runs three stride-2 convolutions (down 8x), pools to the 4 x 16 x 4 grid and outputs μ and log σ². The log-variance is clamped to ±8 so `exp()` stays finite in half precision.

## 6. The decoder, step 1: commit to a surface (the heightmap stage)

### Intuition

An early VAE kept "digging out air": hillsides with holes carved into them. Near the surface, the model is unsure whether a voxel is ground or air, and each voxel made that call on its own, so the boundary came out ragged. The fix is to make the model **decide where the surface is first**, then fill in the blocks knowing which side of that line each one is on. An architect draws the skyline before the builders start.

### Precise version

Inside the decoder, a small heightmap head (about 20k parameters, [`models.py`, `_HeightmapHead`](../ml/gt_terrain/models.py)) averages *z* over its Y axis, adds the biome embedding and style, runs two 2-D convolutions and outputs one height per column. The output is a sigmoid in [0, 1], upsampled to 16 x 16. It is trained directly against the real surface height (the highest non-air block in each column) with an L1 loss.

The voxel stage then receives a **signed distance to the surface** for every voxel: its normalised height minus the predicted surface height. The value is negative underground and positive in the air. Both stages live in one graph, so generation is still a single pass.

## 7. The decoder, step 2: the 3-D U-Net

### Intuition

To place a block well, the network needs two things at once: the **big picture** ("this is the side of a mountain") and the **local detail** ("this exact block is the top of the grass layer"). A U-Net gets both. It shrinks the chunk step by step to see the big picture, grows it back to full size to place details, and passes fine detail straight across from each shrinking step to the matching growing step (the skip connections), so nothing is lost in the squeeze.

### Precise version

Each voxel starts with **28 input channels**:

| Channels | What |
|---|---|
| 3 | normalised x, y, z position (height is the single most informative feature for terrain) |
| 8 | the latent *z*, trilinearly upsampled from 4 x 16 x 4 to full size |
| 16 | the biome embedding, broadcast everywhere |
| 1 | signed distance to the predicted surface |

```mermaid
flowchart TB
    IN["28 x 16 x 384 x 16 conditioning volume"] --> L0["level 0: 32 ch, 16 x 384 x 16"]
    L0 -->|max-pool| L1["level 1: 64 ch, 8 x 192 x 8"]
    L1 -->|max-pool| L2["level 2: 128 ch, 4 x 96 x 4"]
    L2 -->|max-pool| BN["bottleneck: 128 ch, 2 x 48 x 2"]
    BN -->|upsample| U2["128 ch, 4 x 96 x 4"]
    L2 -. skip .-> U2
    U2 -->|upsample| U1["64 ch, 8 x 192 x 8"]
    L1 -. skip .-> U1
    U1 -->|upsample| U0["32 ch, 16 x 384 x 16"]
    L0 -. skip .-> U0
    U0 --> OUT["27 logits per voxel"]
    STYLE["style vector (64)"] -. "FiLM (in every block)" .-> BN
```

Every block is two 3 x 3 x 3 convolutions with GroupNorm, GELU, a residual connection and FiLM style modulation (section 10). The **receptive field** (how far away a voxel's decision can "see") is about 100 voxels: the whole chunk horizontally and roughly ±50 blocks vertically. Information from further away still arrives through *z* and the heightmap. The output is 27 **logits** per voxel: unnormalised scores that a softmax turns into probabilities.

The decoder is about **3.9M parameters**, and it is the only part exported to ONNX.

## 8. Fighting imbalance

Most voxels are air or stone. A model that only ever says "air above 64, stone below" is already right most of the time, and would never bother learning grass, sand, water or trees. Four measures push back:

- **Class weights.** Each group's loss is weighted by `1 / √frequency`, clipped to [0.1, 5] and normalised to a mean of 1. The square root is a compromise: full inverse frequency would make one emerald voxel worth thousands of stone voxels, and the model would spray ores everywhere.
- **Biome-balanced sampling.** Chunks are drawn with probability proportional to `1 / (chunks of its biome)`, so every biome is seen about equally often per epoch, even if the dataset has 400 forests and 12 savannas.
- **Augmentation.** Each chunk is randomly rotated by 0/90/180/270 degrees and mirrored horizontally, so the model sees 8 variants of every chunk. **Y is never flipped**: gravity isn't symmetric, and an upside-down chunk is not a valid example.
- **Ores are deliberately not learned well.** They are placed by rules afterwards (section 12).

## 9. Biomes as learned vectors, and the UNKNOWN biome

Each biome is represented by 16 learned numbers (an **embedding**). Training places similar biomes near each other in that 16-number space, so the model can share what it learns between, say, `FOREST` and `BIRCH_FOREST`.

There is one extra row called `UNKNOWN`. In 5% of training chunks the real biome label is hidden and replaced by `UNKNOWN` (**biome dropout**), so that row learns "generic terrain, biome not specified". At generation time any biome the model never saw (a datapack biome, or a rare vanilla one) falls back to it instead of failing. It's the same idea as the "empty prompt" row that text-to-image models train for classifier-free guidance.

## 10. Styles and fine-tuning (the transfer-learning hook)

### Intuition: FiLM is a mixing desk

Picture a mixing desk with a volume knob and an offset knob on every channel of every U-Net layer. A **style** is one setting of all those knobs. The style itself is 64 numbers, and a small learned projection turns those 64 numbers into the full knob setting for each layer:

```
h  ←  h · (1 + scale) + shift          (scale, shift = projection(style))
```

This is **FiLM** (feature-wise linear modulation). Every projection starts at exactly zero, so an untrained style leaves every knob neutral and the network behaves as if styles didn't exist.

There are 9 style rows: `BASE` plus 8 reserved slots. During base training only `BASE` is used, with a little Gaussian noise added (σ = 0.1). The network therefore learns to behave sensibly in a small *neighbourhood* around `BASE`, so a new style that starts there isn't dropped into untrained territory.

### Fine-tuning

`train.fine_tune(base_dir, data_dir, style_name)`:

1. rebuilds the exact base architecture from `base_v1/manifest.json` and loads its weights;
2. copies the `BASE` row into a free style slot, so the new style starts as vanilla and moves from there;
3. freezes everything except, depending on `ft_unfreeze`:
   - `"style"`: just the new style row (64 numbers);
   - `"film"` (default): plus the FiLM projections, about **84k parameters, 1.8% of the model**;
   - `"decoder"`: plus the whole decoder, for large custom datasets;
4. trains on the user's chunks. The encoder always stays frozen, so the latent space keeps matching the N(0, I) noise the plugin samples.

Why this works with little data: the frozen base already knows how terrain works (what a cave is, what a hill is made of, that grass sits on dirt). A style only has to express "more of this, less of that", and that is a small, low-dimensional change.

**The weight-decay story.** An early fine-tune slowly changed the `BASE` row even though it never received a gradient. AdamW's weight decay shrinks *every* parameter in the optimiser on every step, gradient or not, and the style table is one tensor. The fix was to apply no weight decay to embeddings, norms and biases.

### A flaw found while writing this document

The FiLM projections are **shared by all styles**. In the default `"film"` mode, fine-tuning trains them, so the knob settings for `BASE` (and for any earlier custom style) move too. The test suite checks that the convolution weights and the `BASE` style row come out bit-identical, and they do, but the *output* of `BASE` inside a fine-tuned export is not identical to the original base model. Nothing is lost: `base_v1/` on disk is never modified, and `ft_unfreeze="style"` keeps `BASE` exact.

The fix is cheap. Give each style its own **FiLM offset table**: 1,280 numbers per style (one scale and one shift per channel across all FiLM layers), zero-initialised and added to the shared projection's output. Fine-tuning then trains only the new style's row and offsets while the shared projection stays frozen. For the new style this is exactly as expressive as today's `"film"` mode, because the shared projection's bias alone could already reach any knob setting. It also cannot touch any other style. It's a good first item for the next version.

## 11. Training hygiene

These don't change *what* the model learns, but they make training stable and the final weights better:

- **AdamW**, learning rate 2e-4, batch 8, gradients clipped to norm 1.
- **Warmup + cosine schedule**: the learning rate climbs linearly for 5 epochs (large early steps on random weights are unstable), then decays smoothly towards zero along a cosine curve.
- **EMA weights**: alongside the live weights, training keeps an exponential moving average (decay 0.999, warmed up). The exported model is the average, which is smoother and generalises better than any single snapshot, much like averaging several photos to remove noise.
- **Mixed precision** on the GPU (16-bit floats where safe) for speed.
- **Early stopping**: up to 200 epochs, stopping after 20 without improvement in the EMA model's validation loss.
- **Split**: 70% train, 15% validation, 15% test, by chunk.

## 12. From probabilities to blocks

1. **Argmax**: each voxel takes its highest-scoring group.
2. **Post-processing** ([`postprocess.py`](../ml/gt_terrain/postprocess.py), mirrored in the plugin's `TerrainPostProcessor` and verified voxel-for-voxel identical):
   - *despeckle*: a solid voxel with no solid neighbour becomes air;
   - *fill pinholes*: an air voxel enclosed on all six faces becomes stone (deepslate below Y = 0);
   - *scatter ores*: each stone or deepslate voxel can become an ore with a small probability inside that ore's depth band (diamonds: Y -64 to 16, 0.18% per eligible voxel). Ores are rare, scattered and nearly independent of their surroundings, which is exactly what a smoothing generative model is bad at. Vanilla Minecraft also places ores by rule after shaping the terrain.
3. **Group to block** (plugin's `BlockPalette`): deepslate ore variants below Y = 0; wood becomes a log where it stands on a trunk that reaches the ground, and persistent leaves elsewhere; vegetation becomes short grass on dirt or seagrass under water.

Only the decoder is exported (`terrain_vae_decoder.onnx`, 16.7 MB): `(z, biome_id, style_id) -> logits [1, 27, 16, 384, 16]`. The plugin runs it with ONNX Runtime in about **0.5 s per chunk on 2 CPU threads**.

---

## 13. What STEVE-1 can't do, and why

These are the theoretical limits of the current design. Each one points at a direction for the next version.

1. **The prior hole.** The KL term pulls descriptions *towards* pure noise but never all the way. Taken together, the real descriptions fill some regions of the 2,048-number space densely and leave others nearly empty. A random roll can land in an empty region the builder never trained on, and the result is mushy or implausible. *Direction:* learn where real descriptions actually live (a small diffusion or flow model over the latent) and sample from that instead of raw noise. This is the core idea behind latent diffusion models like Stable Diffusion.
2. **Independent per-voxel choices.** Given *z*, the decoder outputs a probability for every voxel, and the final choice is made voxel by voxel. When the model is unsure between two coherent options (a tree here, or no tree), each voxel picks its own favourite. Uncertain structures come out averaged or broken, and thin features vanish. *Direction:* put more information in *z* so less uncertainty is left, or refine in a few passes where later choices see earlier ones.
3. **Chunks are islands.** Each chunk is generated without knowing its neighbours, so there are seams at chunk borders. *Direction:* condition on neighbouring chunks' latents or edge blocks (outpainting).
4. **Data before parameters.** 2,040 chunks over 22 biomes, some with only a handful of chunks. 4.6M parameters is small, but adding parameters without adding data mostly buys memorisation. Vanilla terrain is effectively unlimited, though: an automated pregeneration and export pipeline can produce as much as training can use.
5. **The style space has no structure yet.** Base training saw exactly one style, so directions in style space mean nothing; each fine-tuned style is a lone point. *Direction:* pretrain on several world types at once (amplified, large biomes, worldgen datapacks), each as its own style, so the space is organised before anyone fine-tunes into it.
6. **Fixed geometry**: the overworld's 384-block height only.
7. **We can't yet score realism.** Accuracy and height profiles show the model is reasonable, not that its chunks are indistinguishable from real ones. *Direction:* a distribution-level metric (in the spirit of FID for images) computed on chunk features.

---

## Numbers at a glance

| | |
|---|---|
| Training data | 2,040 chunks, 22 biomes (+ `UNKNOWN`) |
| Voxels per chunk | 98,304 (16 x 384 x 16) |
| Classes | 27 block groups |
| Latent | 8 x 4 x 16 x 4 = 2,048 numbers |
| Parameters | 4.62M total: 3.87M decoder (exported), 0.76M encoder (training only) |
| Default fine-tune | ~84k trainable (1.8%) |
| Loss | weighted CE + β·KL (β = 1, annealed, free bits 0.02) + 1.0·heightmap L1 |
| Optimiser | AdamW 2e-4, batch 8, warmup 5 + cosine, EMA 0.999, ≤ 200 epochs |
| Export | ONNX decoder, 16.7 MB, ~0.5 s/chunk on 2 CPU threads |

## Glossary

- **Latent (z)**: the compressed description of a chunk. At generation time it is random noise.
- **Prior**: the distribution we sample *z* from at generation time, here standard noise N(0, I).
- **Posterior, q(z|x)**: the distribution of descriptions the encoder gives a real chunk *x*.
- **KL divergence**: a measure of how different two distributions are. Here, how far a chunk's description is from pure noise.
- **ELBO**: the quantity a VAE maximises. Its negative is the reconstruction loss plus the KL term.
- **Reparameterization**: writing a random sample as `μ + σ·ε` so gradients can flow through it.
- **Posterior collapse**: the decoder ignores *z* and every sample looks the same.
- **Free bits**: a KL allowance per latent number that prevents collapse.
- **Embedding**: a learned list of numbers representing a category (a biome, a block group, a style).
- **FiLM**: feature-wise scale and shift of a layer's channels, controlled by a conditioning vector.
- **U-Net**: an encoder/decoder network with skip connections between matching resolutions.
- **Receptive field**: how far away an input can be and still influence one output voxel.
- **Logits**: unnormalised class scores. Softmax turns them into probabilities.
- **EMA**: an exponential moving average of the weights during training.
- **ONNX**: a portable model format. The Java plugin runs it with ONNX Runtime, no Python needed.
