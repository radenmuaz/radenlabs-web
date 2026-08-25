---
title: On Multimodal Models
description: 
date: 2026-08-25
tags: multimodal, representation-learning, world-models, VLA, AI
---


# What Should a Universal Multimodal Representation Look Like?
Multimodal AI is converging on a deceptively simple idea: text, images, audio, video, and actions should somehow live inside the same model.

But “the same model” and “the same representation” are very different things.

The current frontier is increasingly capable of processing multiple modalities natively. Yet most systems still rely on architectural mechanisms to make fundamentally different kinds of information compatible: projectors, modality-specific encoders, language as a universal intermediary, discrete tokenizers, contrastive alignment, temporal pooling, and specialized action heads.

The deeper question is therefore not simply:

> **Can every modality be put into one space?**

It is:

> **What information should actually be shared, at what precision, and in what representation?**

A plausible answer is neither “everything becomes tokens” nor “everything becomes one giant float vector.” A more useful architecture would combine a **shared world latent, discrete semantic events, continuous state, and modality-specific residual information**.

---






## 1. The Multimodal Frontier

There are several different races happening under the umbrella of “multimodal AI.”

### Unified Embedding Space
![Gemini](gemini2.png)

The goal is straightforward:

```text
text
image
audio
video
document
   ↓
one vector space
```

One prominent example is **Gemini Embedding 2**, which maps text, images, video, audio, and documents into a shared embedding space for cross-modal retrieval and similarity.

This is a relatively clean form of multimodal unification.

But an important distinction remains:

> **Shared embedding space ≠ shared reasoning space**

If a video of someone playing guitar and the sentence “someone is playing guitar” are close in embedding space, that demonstrates semantic alignment. It does not imply that the model reasons over the video using the same representation it uses for language.

---

## 2. Native Omni Models
![Qwen Omni](qwen3_omni.png)

The next step is processing multiple modalities inside one generative model.

Models such as **Qwen3-Omni** represent this direction. Text, images, audio, and video can enter a common system, while the model can also produce speech.

The architecture is more interesting than simply concatenating inputs. Modern omni models increasingly contain modality-specific components while sharing substantial computation.

Conceptually:

```text
                 ┌── image
                 │
                 ├── video
WORLD ───────────┼── audio
                 │
                 └── text
                       ↓
              multimodal model
                       ↓
             reasoning / generation
```

This is closer to true multimodality, but the modalities are still not necessarily represented identically.

---

## 3. Latent Multimodal Reasoning

An important research direction asks whether a model should reason directly over sensory representations rather than first translating everything into language.

A common pipeline looks like this:

```text
audio ──→ transcript ──┐
video ──→ description ─┼──→ LLM reasoning
image ──→ caption ────┘
```

This is effective because language is a powerful abstraction.

It also creates an information bottleneck.

Consider:

> “The glass starts falling.”

versus the actual physical trajectory:

$
[x(t), y(t), z(t), v(t), a(t)]
$

The sentence captures the event. It does not preserve the metric dynamics.

Recent work such as **LatentOmni** explores reasoning with audio-visual latent representations rather than forcing sensory information through textual chain-of-thought.

This suggests an important principle:

> **Language is an excellent interface to thought, but it may not be the optimal substrate for every form of multimodal reasoning.**

---

## 4. VLA Makes the Problem Harder

![Pi](pi.png)

Vision-language-action models expose the limitations of language-centric multimodality even more clearly.

A command such as:

> “Pick up the cup.”

is easy to represent linguistically.

A robot needs considerably more information:

* object pose
* camera geometry
* joint positions
* velocity
* contact state
* grasp configuration
* forces
* trajectory
* uncertainty
* physical dynamics

The relevant state looks more like:

$
[q(t), \dot q(t), \tau(t), x_{\text{object}}(t)]
$

than a sequence of words.

This is why systems such as **π0/π0.5** and **Gemini Robotics** retain specialized machinery for action generation.

Robotics therefore forces multimodal AI to address a harder question:

> **Can a representation connect semantics to physical state and dynamics?**

That is substantially harder than making images and text semantically similar.

---

# 5. Floats or Bits?

One of the central representation questions is whether everything should become:

$
z \in \mathbb{R}^d
$

or:

$
[t_1,t_2,\ldots,t_n]
$

The first gives continuous vectors.

The second gives discrete tokens.

Neither is sufficient on its own.

---

## 5.1 Continuous Representations

Continuous latent vectors are useful for semantic geometry.

A representation can be structured so that:

```text
dog image
dog video
dog bark
"dog"
```

all occupy nearby regions of a latent manifold.

This is particularly useful for:

* retrieval
* semantic similarity
* alignment
* interpolation
* differentiable computation
* multimodal fusion

But continuous semantic representations have a fundamental weakness:

### They are usually intentionally lossy.

A good embedding should treat many different observations as equivalent.

The following should be close:

```text
dog #1
dog #2
dog #3
```

A generative representation, however, may need to preserve exactly how those dogs differ.

The representation required for retrieval is therefore not necessarily the representation required for reconstruction.

---

## 5.2 Discrete Tokens
![Emu3](emu3.png)

The alternative is to tokenize everything:

```text
TEXT    → text tokens
IMAGE   → visual tokens
AUDIO   → audio tokens
VIDEO   → video tokens
ACTION  → action tokens
```

Now a Transformer gets one universal interface.

This is attractive because the model can process:

```text
[text][image][audio][video][action]
```

using largely the same autoregressive machinery.

But there is a fundamental problem:

> **A token is a serialization format, not necessarily a natural representation of the underlying phenomenon.**

Audio is a clear example.

A semantic audio representation might say:

```text
[SPEECH]
[HELLO]
[CAR_PASSING]
[LAUGHTER]
```

But this loses information about:

* pitch
* timbre
* phase
* speaker identity
* room acoustics
* precise timing
* spatial structure
* subtle prosody

Increasing the token rate can recover more information, but eventually the “universal token representation” becomes an extremely expensive codec.

---

# 6. The Better Answer: Hybrid Representation

The more plausible architecture is:

$
\boxed{
\text{continuous latent}
+
\text{discrete events}
+
\text{modality-specific residual}
}
$

A world representation can be thought of as having different information rates.

### Semantic Layer

Discrete:

```text
DOG
BALL
SPEECH
GRASP
DOOR_OPEN
PERSON_WALKING
```

### State Layer

Continuous:

```text
position
velocity
orientation
depth
pose
speaker state
robot joint state
```

### Residual Layer

High-bandwidth:

```text
pixel texture
waveform detail
fine motion
timbre
lighting
sensor noise
```

The semantic layer is highly compressible.

Physical state requires continuous precision.

The residual preserves information that should not be discarded merely to achieve cross-modal alignment.

---

# 7. A Possible Universal Representation

Rather than forcing every modality into one vector, consider:

$
z_m =
[
z_{\text{world}},
z_{\text{task}},
z_{\text{modal},m},
z_{\text{residual},m}
]
$

where:

### `z_world`

Shared across modalities:

* entities
* objects
* events
* relationships
* concepts
* spatial structure
* causal structure

### `z_task`

Shared enough for:

* reasoning
* planning
* retrieval
* instruction following

### `z_modal`

Modality-specific information:

* acoustic phase
* optical texture
* phonetic detail
* optical flow
* tactile patterns
* motor dynamics

### `z_residual`

High-bandwidth information needed for faithful reconstruction.

This gives a more useful definition of “unified representation.”

The modalities do not need to become identical.

They need to become **different observations of a shared latent world**.

---

# 8. The Crutches Current Models Use

Current multimodal models are impressive, but many rely on shortcuts to make different modalities compatible.

These shortcuts are not necessarily weaknesses. Most are effective engineering choices.

They are nevertheless useful to identify because they reveal which parts of the representation problem remain unresolved.

---

## 8.1 The Projector Crutch

A classic architecture is:

```text
image
  ↓
vision encoder
  ↓
visual features
  ↓
MLP / projector
  ↓
LLM embedding space
  ↓
Transformer
```

The projector learns to translate the output of one model into coordinates that another model can consume.

This provides:

> **Interface compatibility**

rather than necessarily:

> **Representation unification**

The vision encoder and language model may still have radically different internal representations.

---

## 8.2 The “Everything Is Language” Crutch

This is probably the most powerful shortcut.

```text
image ──→ description ──┐
audio ──→ transcript ───┼──→ LLM
video ──→ caption ──────┘
```

The problem becomes easier because language acts as a universal intermediary:

$
\text{image}
\rightarrow
\text{language}
\rightarrow
\text{reasoning}
$

and:

$
\text{audio}
\rightarrow
\text{language}
\rightarrow
\text{reasoning}
$

This works because language is exceptionally information-dense.

It also means the model is limited by what language can conveniently express.

Exact temporal, spatial, acoustic, and physical information can disappear in translation.

---

## 8.3 Contrastive Alignment

Another major technique is bringing representations from different modalities closer together.

Conceptually:

```text
             "dog"
            /  |  \
           /   |   \
       image audio video
```

The model learns:

$
z_{\text{image}}
\approx
z_{\text{text}}
\approx
z_{\text{audio}}
\approx
z_{\text{video}}
$

This is highly effective for semantic retrieval.

But the training objective usually says:

> These things should be semantically similar.

It does not necessarily say:

> These representations should have identical computational structure.

That distinction is important.

---

## 8.4 The Discretization Crutch

Another elegant approach is to convert every modality into tokens.

```text
image → visual tokens
audio → audio tokens
video → video tokens
action → action tokens
```

Then one Transformer processes everything.

The architecture becomes:

```text
[text]
[image]
[audio]
[video]
[action]
   ↓
Transformer
```

But tokenization imposes an artificial vocabulary and granularity on the underlying signal.

An image is not naturally a sequence of vocabulary IDs.

Neither is a waveform.

Tokens are useful because Transformers require a convenient serialized interface—not because reality itself is discrete.

---

# 9. The Specialist-Encoder Crutch

The opposite strategy is to preserve separate experts:

```text
          ┌── vision encoder
          │
          ├── audio encoder
          │
WORLD ────┼── video encoder
          │
          ├── language model
          │
          └── action expert
```

Adapters and cross-attention connect them.

This is often the correct engineering decision.

Different modalities genuinely have different statistical structures.

A waveform does not have the same local structure as a sentence.

A robot trajectory does not have the same structure as either.

Forcing everything through an identical representation may therefore be worse than preserving specialized representations.

The more interesting problem is not:

> How can modality-specific experts be eliminated?

It is:

> **How can specialized representations communicate through a shared latent world model?**

---

# 10. Temporal Pooling Is Another Compression Trick

Video exposes another limitation.

At 30 FPS, one minute contains:

$
30 \times 60 = 1800
$

frames.

At useful resolution, processing all of them is expensive.

Systems therefore compress:

```text
1800 frames
     ↓
vision encoder
     ↓
temporal pooling
     ↓
hundreds of tokens
     ↓
LLM
```

The model is effectively asked:

> “Keep the important information and discard the rest.”

This works well for semantic questions.

It is less satisfactory for:

* exact timing
* subtle motion
* physical dynamics
* causality
* long-horizon interaction
* precise action

This is why multimodal token compression and long-video modeling remain active research problems.

---

# 11. Language as a Universal Hub

There is an even subtler shortcut.

Suppose direct image-to-audio alignment is difficult.

Instead:

$
\text{image} \rightarrow \text{language}
$

and:

$
\text{audio} \rightarrow \text{language}
$

Then:

$
\text{image}
\leftrightarrow
\text{language}
\leftrightarrow
\text{audio}
$

Language becomes the hub through which modalities communicate.

This is highly effective.

But it introduces a strong inductive bias:

> **Modalities are treated as equivalent insofar as language can describe their equivalence.**

That may be sufficient for assistants.

It is probably not sufficient for a complete model of the physical world.

---

# 12. What VLA Reveals

Robotics makes the distinction particularly clear.

A language representation might encode:

```text
PICK_UP(cup)
```

But the robot needs something closer to:

```text
cup_pose
arm_pose
joint_velocity
gripper_state
contact_state
trajectory
force
uncertainty
```

The first is semantic.

The second is physical.

Representing both as ordinary language tokens is possible, but unnatural.

This explains why modern VLA systems often retain specialized action policies or action experts.

The architecture is effectively admitting something important:

> **Action is not just another modality of language. It is a modality of dynamics.**

---

# 13. What Does “Unified” Actually Mean?

It helps to distinguish four levels.

### Level 0 — Separate Models

```text
vision model
audio model
language model
robot model
```

### Level 1 — Shared Semantic Embedding

```text
image ─┐
audio ─┼──→ R^d
text ──┤
video ─┘
```

Excellent for retrieval and alignment.

### Level 2 — Shared Latent Reasoning

```text
image
audio
video
text
  ↓
shared latent state
  ↓
reasoning
```

The model can reason without forcing every observation through language.

### Level 3 — Shared World Model

```text
                 WORLD
                   ↓
            latent dynamics
                   ↓
       ┌───────────┼───────────┐
       ↓           ↓           ↓
     speech       video       action
```

This is the difficult goal.

The representation needs to capture:

* state
* dynamics
* causality
* uncertainty
* geometry
* temporal structure
* affordances

The field is much closer to Level 1 than Level 3.

---

# 14. Why One Euclidean Space May Be the Wrong Goal

Suppose every modality is required to produce:

$
z_{\text{text}},
z_{\text{image}},
z_{\text{audio}},
z_{\text{video}},
z_{\text{action}}
\in \mathbb{R}^{d}
$

What should coordinate 173 mean?

Is it:

* redness?
* phoneme intensity?
* semantic importance?
* robot torque?
* spatial depth?

Trying to make every dimension universal is suspicious.

A better formulation is:

$
z_m =
[
\underbrace{z_{\text{shared}}}*{\text{world}},
\underbrace{z*{\text{private},m}}_{\text{modality}}
]
$

The shared space represents what different modalities have in common.

The private space preserves what they fundamentally do not.

This resembles the relationship between sensors and the world.

A camera, microphone, tactile sensor, and robot joint encoder observe different projections of the same underlying reality.

They should not produce identical observations.

They should allow inference of a common latent state.

---

# 15. The Representation Worth Betting On

A future multimodal foundation model could use something like:

```text
                    WORLD
                      │
       ┌──────────────┼──────────────┐
       ↓              ↓              ↓
     vision         audio          sensors
       │              │              │
       └──────────────┼──────────────┘
                      ↓
              modality encoders
                      ↓
          ┌─────────────────────┐
          │    SHARED WORLD     │
          │        LATENT       │
          │                     │
          │ semantic state      │
          │ geometry            │
          │ dynamics            │
          │ uncertainty         │
          └──────────┬──────────┘
                     │
             ┌───────┴───────┐
             ↓               ↓
       discrete events   continuous state
             │               │
             └───────┬───────┘
                     ↓
                WORLD MODEL
                     │
        ┌────────────┼────────────┐
        ↓            ↓            ↓
      text         speech       action
```

The central model would not need to preserve the fact that every piece of information originated as a pixel, waveform, word, or motor command.

It would reason over a latent description of the world.

---

# 16. The Fundamental Unit May Be an Event

There is an even more interesting possibility.

The universal primitive may not be a token or a vector at all.

It may be an **event or state transition**.

For example:

```text
ENTITY

    cup_17

STATE

    position = (x, y, z)
    orientation = (...)
    velocity = (...)

RELATION

    cup_17 in_front_of person_2

EVENT

    person_2 grasps cup_17

UNCERTAINTY

    0.93
```

That structure can be:

* seen
* heard
* described
* touched
* manipulated
* predicted
* remembered

The modalities do not have to become identical.

They become **different sensors and actuators around the same latent world model**.

That is a stronger definition of multimodal unification.

---

# 17. Bytes Are Making a Comeback
![EvaByte](evabytes.png)

The two obvious extremes are:

### Everything becomes text tokens

Too lossy.

### Everything becomes one giant float vector

Too invariant and insufficiently expressive for high-fidelity generation and physical action.

A more plausible future is:

$
\boxed{
\text{shared latent world state}
+
\text{discrete semantic events}
+
\text{continuous state}
+
\text{modality-specific residuals}
}
$

The roles become distinct:

| Representation                 | Role                                                                      |
| ------------------------------ | ------------------------------------------------------------------------- |
| **Continuous latent**          | World state, geometry, dynamics, semantic geometry                        |
| **Discrete tokens/events**     | Communication, symbolic structure, compression, autoregressive generation |
| **Modality-specific residual** | High-bandwidth sensory detail                                             |
| **Specialized heads/experts**  | Interfaces to speech, images, video, robots, and other modalities         |

The key insight is that **serialization should not be confused with representation**.

A byte stream is a way to communicate information.

A token sequence is a convenient way to feed information into an autoregressive model.

Neither necessarily describes the natural structure of the underlying information.

For years, the dominant interface between raw data and language models has been the tokenizer.

Text is converted into BPE, SentencePiece, WordPiece, or another learned vocabulary:

```text
"multimodal"
      ↓
[token_...][token_...]
      ↓
Transformer
```

This is efficient. Instead of processing every character or byte independently, the model operates on units that capture recurring patterns.

But tokenization is also a form of learned compression.

The tokenizer determines what the model receives, how long the sequence becomes, where boundaries appear, and which patterns are treated as atomic.

This raises a provocative question:

> **What if the model operated directly on bytes instead?**

## EvaByte: Modeling the Raw Byte Stream

EvaByte is one of the clearest recent attempts to make this practical.

Instead of starting with a learned subword vocabulary, EvaByte operates directly on bytes. The model is designed around two ideas:

* **EVA attention**, which makes byte-level processing computationally manageable
* **multibyte prediction**, which allows the model to predict multiple bytes rather than requiring one autoregressive step per byte

Conceptually:

```text
raw bytes
    ↓
byte embeddings
    ↓
EVA attention
    ↓
latent computation
    ↓
multibyte prediction
    ↓
raw bytes
```

EvaByte is a 6.5B-parameter byte-level model trained on roughly 1.5T bytes of text, mathematics, and code.

The interesting part is not simply that it avoids tokenization.

It is that the architecture treats the byte as a first-class computational unit.

---

# 18. Where the Frontier Is Heading

The trajectory of multimodal research increasingly looks like:

```text
separate modality models
          ↓
shared embeddings
          ↓
LLM + modality adapters
          ↓
native omni models
          ↓
latent multimodal reasoning
          ↓
shared world representations
          ↓
world model + action
```

The first half is already relatively mature.

The last two stages are where the deeper problem begins.

The central challenge is no longer:

> **“How can an image encoder communicate with an LLM?”**

That problem has largely been solved.

The harder question is:

> **“How can a latent state simultaneously explain what is seen, heard, said, remembered, predicted, and physically done without collapsing everything into language or destroying modality-specific information?”**

That is the representation problem worth solving.

The answer is unlikely to be **floats vs. bits**.

A more plausible direction is **floats + bits + structure**, organized around a shared model of the world rather than a single universal coordinate system.
