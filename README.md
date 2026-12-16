# Boid Simulation

A pure Python boids flocking simulation built for undergraduate research on
emergent behavior in dynamic multi agent systems. The longer term goal is to
learn these local interaction rules with a Graph Neural Network.

Work is organized by research meeting date. Each meeting folder holds that
week's simulation source and a short slide deck describing what the
deliverables do.

## Layout

```
meetings/<month>/<day>/sim/               the simulation source (boids rules, predator,
                               metrics, world, rendering, and runners)
meetings/<month>/<day>/presentation/  the progress deck (progress-deck.pptx)
meetings/<month>/<day>/ml/            the learning code (August 2026 onward)
meetings/<month>/<day>/identify/      the inverse problem code (September 2026 onward)
discover/                             LLM proposed rule discovery (October 2026)
```

Generated artifacts (animations, metric plots, snapshots, and datasets) are
written into a local `deliverables/` folder when you run the code and are not
checked into the repository.

## Instructions

Run every command from inside the meeting folder you want, so the `sim` package
resolves. Each meeting is self contained.

### June 9

From `meetings/june/09`:

```
python3 -m sim.boids.live    # live animated window: flock, obstacles, predator
python3 -m sim.boids.run     # writes the animation, metric plots, and snapshots to deliverables/
```

### June 19

From `meetings/june/19`:

```
python3 -m sim.boids.live    # live animated window: flock, obstacles, predator
python3 -m sim.boids.run     # writes the June 9 artifacts plus the trajectory data
```

In June 19, `python3 -m sim.boids.run` additionally writes `trajectory.csv`, a
standalone `preplanned_debug.csv`, `preplanned_debug.gif`, and
`snapshot_preplanned.png` (the preplanned figure 8 and line path shapes) into
`deliverables/`.

### June 26

June 26 covered the move to the UTA high performance computing cluster: getting
GPU access through Dr. Patino and learning the Slurm workflow that shares the
GPUs fairly. There is no new simulation code for this week. The deliverable is
the progress deck in `meetings/june/26/presentation/`.

### June 30

June 30 delivered a batch data generator that turns the simulation into a
parameter diverse dataset for training the Graph Neural Network. It reruns the
simulation many times, randomizing the physics parameters within set ranges
from a single seed, and saves every run in two forms plus a manifest.

From `meetings/june/30`:

```
python3 -m sim.boids.collect --runs 8 --frames 300   # writes the dataset to deliverables/dataset/
python3 -m sim.boids.live                            # live animated window
python3 -m sim.boids.run                             # single run: animation, plots, trajectory
```

`collect.py` accepts `--runs`, `--frames`, `--dt`, `--seed`, `--world-size`,
and `--out`. Each run writes a readable `run_XXXX.csv` (the per agent
trajectory) and a compact compressed `run_XXXX.npz` (positions, velocities, the
preplanned mask, and the run parameters) into `deliverables/dataset/`, together
with a `manifest.csv` that ties every run back to the exact parameters that
produced it. The whole dataset is reproducible from the single `--seed` value
under the same run settings.

### July 21

July 21 adds the Leader-Follower behavior and a configuration file.

A configurable number of leaders wander on a drifting heading while every
other boid steers toward its nearest leader within the follow radius. Leaders
and followers alike still run separation, alignment, and cohesion. The
recorder logs `is_leader` and `leader_id` alongside the three neighbor lists,
so the follower to leader link is stored as a fourth graph.

From `meetings/july/21`:

```
python3 -m sim.boids.live      # live animated window
python3 -m sim.boids.run       # writes the animations, plots, snapshots, and trajectories
python3 -m sim.boids.collect   # batch parameter sweep into deliverables/dataset/
```

All three entry points read `sim/config.yaml`, which holds every tunable value
and gives each rule its own radius and its own `enabled` flag. Setting a rule
to `enabled: false` removes it from the simulation entirely rather than
weighting it to zero. Point any entry point at a different file with
`--config <path>`:

```
python3 -m sim.boids.run --config my-experiment.yaml
```

A config that names an unknown key, an invalid bounds mode, or more leaders
than boids is rejected at load time with a message naming the offending key.

### July 28

July 28 adds food foraging and a truly infinite world.

A configurable number of depleting food sources sit in the world. A boid
steers toward the nearest non empty source once it falls inside the sensing
radius, drains that source by one unit per step while inside the much smaller
eat radius, and an exhausted source respawns at full amount at a new seeded
location. Separation, alignment, and cohesion all stay active alongside the
food seek term. The recorder logs a `food_id` column after `leader_id`, the
targeted source index or -1, recomputed from the logged positions each step so
the stored graph matches the stored state.

A third bounds mode, `none`, removes the world boundary entirely: positions
and velocities pass through unchanged, and the renderer switches to a follow
camera that pans a fixed size window centered on the flock without ever
zooming. Food respawns near the flock centroid in this mode so foraging keeps
working however far the flock travels.

From `meetings/july/28`:

```
python3 -m sim.boids.live      # live animated window
python3 -m sim.boids.run       # writes the animations, plots, snapshots, and trajectories
python3 -m sim.boids.collect   # batch parameter sweep into deliverables/dataset/
```

The shipped `sim/config.yaml` is the foraging scenario: three food sources
and obstacles, with no leaders and no predator, so the plain commands show
the new behavior without any extra arguments. Add leaders with
`leaders.count`, bring back the predator with `scenario.predator`, or switch
foraging off with `food.count: 0`. `sim/foraging.yaml` is the same scenario
with the obstacles removed as well.

Obstacles are enforced as a hard constraint rather than by steering alone.
Steering forces grow with distance, so a strong enough pull toward food or
toward the flock center could otherwise drag a boid straight through an
obstacle; anything that ends a step inside one is now placed back on the
surface and loses only the part of its velocity driving it deeper. Food is
never placed inside an obstacle either.

### August 11

August 11 is the first machine learning work, and it lives in `ml/` rather
than `sim/` because it consumes the recorded simulations instead of producing
them.

The task is the one the simulation was built to support: given the recorded
trajectories alone, decide for every pair of agents whether they are connected
under separation, under cohesion, and under alignment. A single GRU, its
weights shared across every agent, encodes each agent's recent motion history
into a vector. One round of message passing then runs over those vectors, and
a symmetric head scores each pair with three independent outputs, because the
three relations overlap rather than exclude one another.

Edge labels are recomputed from the positions stored in each run's npz file
together with the radii stored beside them, so training never reads the large
trajectory CSVs. Node features are velocity, speed, and centroid relative
position, which keeps them translation invariant and therefore valid in the
unbounded `none` world. Splits hold out whole runs, never single frames.

`baselines.py` is the part worth reading first. Because the ground truth edges
are defined by a distance threshold, a model handed the pairwise distance can
score very well while learning nothing about interaction. It therefore reports
two references beside every result: ranking pairs by distance alone, and the
best distance threshold chosen per run using that run's own test labels, which
is an oracle and is labeled as one. `report.py` adds an ablation that withholds
distance, and `seed_sweep.py` repeats the whole comparison across seeds so the
numbers carry a spread.

Layout:

```
ml/data/     labels, motion features, candidate pairs, the windowed dataset
ml/models/   the shared GRU encoder, message passing, and the edge head
ml/          metrics, baselines, splits, training, reporting, seed sweep
```

Needs PyTorch and PyTorch Geometric, which the simulation does not. Install
them separately from the simulation's dependencies, CPU builds being
sufficient.

### September 28

September 28 approaches the same system from the other direction, and the code
lives in `identify/` rather than `ml/` because it fits the interaction rules
directly instead of learning them. `sim/` and `ml/` are carried forward with
additions: `sim/boids/sweep.py` plans, runs in shards, and verifies a
parameter sweep (`plan`, `run`, `verify`), and `ml/arms.py` defines thirteen
architecture arms for the edge classifier, a reference model plus twelve that
each change exactly one thing against it.

The simulation records every generating parameter of every run, which makes it
an exact verifier and not only a data source. The acceleration is linear in
the three rule weights once the three radii are fixed, so the weights are
profiled out in closed form by ordinary least squares at each candidate radius
triple and only the radii are searched. The search is a deterministic coarse to
fine coordinate descent, since a radius enters the model only through which
pairs fall inside it and the residual is therefore piecewise smooth with kinks
where a pair crosses.

`tripwires.py` is the part worth reading first. It holds three checks that must
pass before any number is emitted: that the reimplemented step reproduces the
recorded trajectory, that with clean data at the true radii the residual sits
at machine precision, and that the estimator handed a different system's
trajectory reports that other system's parameters rather than the target's.
Without them, a null result and a broken estimator are the same observation.

`estimator.identified_interval` reports the set of radii the data cannot
distinguish, because a radius is only ever identified up to the gap between
neighbouring pair distances, and a point estimate would quote precision the
data does not carry. `observe.py` holds the observation model: positions are
observed with noise and velocities are differenced from them, since a tracker
records positions and not velocities, and its docstring writes out the index
arithmetic that relates the two.

`manifest.py` writes controlled sweeps without touching the simulator, by
emitting a manifest that `sim.boids.sweep run` executes. Every field that
subcommand consumes is a manifest column, including the frame count, the
timestep, the world size and the bounds mode, so an experiment that varies any
of them needs no simulation changes.

Layout:

```
identify/basis.py       the three rules as design matrix columns
identify/observe.py     noisy positions in, regression windows out
identify/estimator.py   profile least squares over the radii
identify/tripwires.py   the checks that gate every result
identify/manifest.py    controlled sweeps, written without touching sim/
identify/experiment.py  the sampling rate experiment and its aggregation
identify/eiv.py         attributes the weight bias to the noise that causes it
identify/weak.py        the integral formulation, which never differentiates
identify/plan_dt_sweep.py  plans the sampling rate sweep
identify/threerule.yaml    the base config, with only the three classic rules on
```

`weak.py` is the one to read after `tripwires.py`. Differencing positions to
get velocities amplifies noise, so the integral formulation multiplies the
exact discrete relation by a test function that vanishes with its first
difference at both ends of a window and sums by parts, moving both
differences onto the test function. The target is then a smooth weighted sum
of positions rather than a difference of them. `eiv.py` is what motivated it:
it measures the bias three ways, with noise in the design matrix alone, with
noise in the target alone, and with both, so the part that comes from the two
being correlated can be separated from the part that does not.

Needs numpy, scipy and PyYAML, and never PyTorch, so it runs on the same plain
Python installation the simulation does.

## discover/ (October 2026)

`discover/` asks whether a large language model can propose the interaction
rule behind a group's motion. Claude (Sonnet 5.5, with Haiku 4.5 and Opus 5.5
in a comparison run) is shown only that agents move in three dimensions, plus
neutral facts about the data's scale, and writes candidate rules as short
Python feature functions. The prompt never says what the agents are.

Each candidate runs in a separate, resource limited process with an import
allowlist (`sandbox.py`, `child.py`). Its weights are fitted by least squares
on the integral (weak) form of the motion in 3D (`weak3d.py`), its distance
parameters by a coarse to fine search on fit windows only, and it is scored on
held apart validation windows with a small penalty per term and parameter
(`verify.py`). An island search sends one batch of proposals per generation
(`search.py`, `llm.py`), and every batch passes through a spend ledger with a
hard cap before it is sent (`ledger.py`). A WSINDy style sparse regression with
the same radius search is the baseline (`baseline.py`).

The pipeline was gated on two simulated systems with known rules (`truth.py`),
where the true features recover the true weights to about 1e-15, and then run
on the laboratory midge swarm trajectories of Sinhuber et al., Scientific Data
2019 (`midges.py`), with four swarms held out for a single final test. In that
October 2 pilot, run with Claude models only, the model's best rule and the
baseline tied on the held out swarms, and on simulated boids no model
recovered the true rule, which a fixed library does easily.

A later benchmark, finished October 10, compared models from Anthropic, OpenAI
and Google (`claude-sonnet-5-5`, `gpt-6.1-sol` and `gemini-3.1-pro-preview`)
over 4,320 candidates, asking each either for a whole rule or for a library of
candidate terms that the regression selects from. Whole rules stayed far below
the free sparse regression baseline on simulated boids, validation R^2 0.41 to
0.63 against 0.994. One library run in six recovered the exact boids rule, its
terms, weights and radii, blind, at validation R^2 0.999. On the real midges no
model beat the baseline on the one time held out test by more than 0.004 R^2.
In a follow up on October 11, where each model inspects the data with code and
calls the verifier itself, three of six runs, from two of the three models,
reached validation R^2 1.000. The benchmark code is not part of this public
copy. Every outcome is reported as found.

Run from the repository root, for example
`python -m discover.cli prepare-sim --system well` and
`python -m discover.cli baseline --task sim-well`. Searching needs the
`anthropic` package and an API key.

## Dependencies

Python 3, numpy, scipy, matplotlib, and Pillow (with ImageTk for the live
window). The configuration file, introduced July 21, also needs PyYAML. The
August 11 machine learning code in `ml/` additionally needs PyTorch and
PyTorch Geometric; nothing under `sim/` or `identify/` imports them.
`discover/` needs numpy, plus the `anthropic` package for searching.

## Note

The model is built and validated in pure Python. NVIDIA Isaac Sim is a planned
next step on a machine with a GPU.
