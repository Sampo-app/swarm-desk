# Proposal: a live 500-drone show, choreographed by a frontier model behind a safety layer it cannot bypass

Robotics' First Exam, drone swarms track, "Live show" challenge.

## Short version (about 150 words)

We answer the track's question directly: yes, a frontier LLM can run a 500-drone show live, if it
is never allowed to fly a drone. Our model writes a small scene description every few seconds
(shapes, colours, motion, timing). A deterministic layer turns that into positions for 500 drones,
assigns them optimally, plans collision-free transitions, and weakens or refuses anything that
breaks separation, speed, acceleration or the geofence. If the model is late or wrong, the swarm
keeps flying what it has. The audience can ask for things mid-show and the next scene answers.
This already runs in simulation: Claude Opus 5.5 flew a 193-second, 500-drone show, answered three
audience requests in 14 s on average, with zero separation or geofence violations, and the same
trajectories held up when all 500 drones were replayed through quadrotor physics. We want the
event hardware to find out what breaks when the drones are real.

## The question

The track asks whether a frontier LLM can control 500 drones for a show, and how that compares to
a preprogrammed one. Published work plans the show before take-off: SwarmGPT reports 200 drones
in simulation and 20 real, SWAN 2,000 in simulation and 49 real. We put the model in the loop
during flight, at 500 drones, and measure it against the same show preprogrammed.

## How it works

1. **The model writes scenes, not trajectories.** One schema-constrained object per request: up to
   8 parts (ring, sphere, text, heart, polygon, spiral and so on), colours, one whole-formation
   motion, timing. It also receives what the planner changed last time, in plain words, and adapts.
2. **Layout.** Code places exactly 500 drones on the picture with every pair at least 2.2 m apart
   and inside the geofence, thickening thin shapes and parking spare drones dark.
3. **Transitions.** Sum-of-squared-distance optimal assignment plus synchronised straight-line
   flight gives in-flight clearance of at least spacing / sqrt(2) = 1.56 m (Turpin et al., CAPT).
   We do not rely on the theorem: every transition's minimum clearance is computed exactly.
4. **Motions.** Spin, sway, pulse, wave and bob are verified by simulating them, including leaving
   at any moment. Too fast means slowed first, then reduced, then dropped.
5. **Live loop.** The next scene is requested as the current one departs. A new audience request
   replaces a scene that has not departed yet. Late or unusable answer: the swarm holds.
6. **Preflight.** Measured wind reduces the acceleration the choreography may use, or grounds the show.

## What already works (simulation, 500 drones)

Live show, Claude Opus 5.5 writing every scene while the show clock runs:

- 192.6 s show. 10 scenes requested, 6 flown, 4 replaced mid-flight by audience requests, 0 refused.
- Model latency: mean 7.4 s, 95th percentile 10.6 s, worst 11.8 s.
- 3 of 3 audience requests answered ("make a giant heart", "write HELLO", "can you do a rocket?").
  Request to first drone motion: mean 13.9 s, worst 17.2 s.
- Minimum separation 1.56 m planned and flown, against a 1.50 m floor. No geofence violations.
- Peak speed 4.95 m/s (limit 5), peak acceleration 2.97 m/s² (limit 3).
- The safety layer changed timing or motion on 2 of the 6 flown scenes.

Against the same six scenes preprogrammed (zero model latency):

- Show length 185.1 s preprogrammed, 192.6 s live. The live show waited 6 s on the ground for its
  first scene and held 10 s longer in total while the model was thinking, partly offset by holds
  cut short to answer requests.
- Separation, speed and tracking are identical. The preprogrammed show answered 0 of 3 requests.

Show mode, one sentence in, a whole show out ("a journey through space: a rocket launch, a ringed
planet, a comet, and a welcome home"):

- The model wrote a four-scene storyboard, the four scenes were written in parallel, and every
  scene and transition was checked on the ground: 21 s to design, 1 s to check.
- The show was fitted to the 120 s asked for and flew in 123 s, take-off to touchdown, with zero
  violations and minimum separation 1.56 m.
- Scenes arrive by four verified transitions: morph, burst, ripple and blackout. A request from
  the audience during a designed show is flown next, then the storyboard resumes.

Physics check, all 500 drones of the live show replayed through Crazyflow (Crazyflie 2.1,
first-principles quadrotor dynamics, Mellinger controller, 500 Hz):

- Tracking error mean 8.5 cm, 95th percentile 12.1 cm, worst 16.0 cm. Minimum separation 1.55 m.

Wind, point-mass model with tracking controller, on a preprogrammed show:

- 4 m/s wind with 1.5 m/s gusts and 5 cm position error: preflight cut planned acceleration from
  3.0 to 2.71 m/s². Flown separation fell to 1.31 m (tracking error used half of the 0.5 m budget
  above the 1.0 m hard floor). Tracking error mean 13 cm, worst 48 cm.
- 7 m/s wind with 3 m/s gusts: preflight refuses to take off.

Planner, 400 random pairs of 500-drone formations: worst clearance 1.64 m. Planning a transition
takes 60 to 70 ms, laying out a scene about 25 ms, on a laptop. 310 automated tests.

Shows export to Skybrush's `.skyc` format (trajectories, light programs, validation limits).

## What we do not know yet

- The simulators are not the event's drones. No downwash, radio loss, battery sag or positioning
  drift is modelled, and Crazyflow's vehicle is a 27 g indoor quadrotor, not a show drone.
- Every limit (2.2 m spacing, 5 m/s, 3 m/s², geofence) is a placeholder until we see the hardware.
- The live numbers above came through the Claude Code command line, which adds about a second of
  start-up to each request. Direct API latency is not measured yet.
- The `.skyc` export matches Skybrush's open-source loader and its test files by inspection. It has
  not been opened in Skybrush Viewer or Live.
- If the event fleet only accepts trajectories uploaded before take-off, "live" becomes uploading
  short segments during flight, and request-to-motion time grows by the upload time.

## What we would do with the hardware

- Before the event: write the adapter from our 20 Hz reference to the provided API, and set the
  limits from the real drone's numbers.
- Day 1: 20 drones, preprogrammed, to measure real tracking error and set the separation budget.
- Day 2: 100 drones live, then 500 if the measured margins allow it.
- Day 3: the audience drives the show. We publish the same metrics as above, real against
  simulated, live against preprogrammed, including every time the safety layer stepped in.

## Fit with the track

Runs on a frontier LLM today and takes a robotics foundation model as a second choreographer
through the same scene interface. The safety layer is model-agnostic, so the comparison the track
asks for (model against model, live against preprogrammed) is one command.

## Team

To be written by the applicant: who you are, what you have built before, and whether you apply
alone or with others.

## Material

- Video of the live show: `out/live.mp4`. Preprogrammed baseline: `out/scripted.mp4`.
  Show designed from one sentence: `out/homeward.mp4`.
- Metrics: `out/live.metrics.md`, `out/replay_vs_live.md`, `out/live.tier2.json`.
- Code and spec: this repository, `README.md` and `docs/PLAN.md`.
