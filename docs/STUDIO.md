# Studio: design a show, scrub it, steer it by talking

`uv run swarmdesk live` opens the studio at `/`. The older request-only page stays at `/live.html`.

Every show is its own session, the way a conversation is in a chat app. The list on the left holds
them, newest first; "New show" starts a blank one and never touches the others; each keeps its own
versions and its own conversation. Claude can still be designing one show while another is on screen.

A person describes a show; the model designs it (version A). The whole show is flown in simulation
straight away, so it can be played and scrubbed on a timeline with one block per scene, each showing
its real picture. Messages typed in the conversation tell the model what to change: one scene or
the whole show. Each note the model acts on produces a new lettered version, and any earlier version
can be opened again. "Fly it live" hands the version on screen to the real-time engine.

## How the page is meant to be read

The show is the stage, in the middle, and the page is dark throughout: the sky is dark, and
anything bright beside it is all the eye sees. Three columns, left to right: the list of shows, the
stage (the sky, with the timeline of scenes under it), and the direction (what was asked and what
Claude changed, with the box to type in at the bottom). A blank show has no sky and no direction
yet: it is one question ("What should the sky show?") over a field of dots, the fleet on the ground.

The look is the studio's own, a night desk: cold blue-black, hairlines, square corners, IBM Plex
Sans for words and IBM Plex Mono for figures (clock, times, gaps, version letters, who is
speaking), one lime signal colour, and dots (drones) as the one motif (the mark, the field).

Earlier builds are why the rules below exist. The first had two tabs (Design, Fly live), a
drawing-office vocabulary (cue, Q3, Rev B, redline) and a second button to start the flight; people
got lost. The second (a light "drawing sheet" around the sky) was liked but had too much on screen
at once, and its white columns glared beside the dark sky. The third was dark and laid out like a
chat, which was right, but it borrowed Claude's own colours, serif and rounded shapes wholesale and
read as a copy of that app: similar in spirit was asked for, not the same skin.

- **A new show never replaces an old one.** Each is kept, as its own file, until it is deleted.
- **No modes to choose.** The page follows the swarm. On the ground it shows the simulated preview;
  in the air it shows the real-time flight. The server says which (see `/api/studio/version`).
- **One button for the one big action.** Above the sky, on the right: "Fly it live" on the ground, "Land now" in the
  air. Its tooltip says what it does, or why it cannot yet.
- **Plain words.** On screen it is *scene* and *version*, never cue, Q3, rev or redline. The JSON
  keeps its field names (`cues`, `rev`); only what people read changed, including the model's replies.
- **Say a thing once.** What Claude is doing is said in the conversation; the safety figure sits
  beside the clock; details (flight and hold times, scenes and versions of a show, what a button
  does) are in tooltips. The status line under the sky speaks only when there is something to do
  or something went wrong, and is otherwise empty.
- **Colour means something.** Light text for what is simply there, brightest for where you are
  (playhead, picked scene, open show, version on screen); lime for the thing to press next (send
  once something is typed, fly) and for what Claude is doing or has changed; red only for live;
  amber only for trouble (the safety check failed, an older version is open).

Files: `viewer/studio.html` (markup and ALL styling, owned by the lead: the visual design is
settled there), `viewer/studio.js` (behaviour), `src/swarmdesk/studio.py` and `live_server.py` (lead).

## Protocol

Server on 127.0.0.1, same server as the live API in docs/LIVE_APP.md (`/api/frame`, `/api/config`,
`/api/prompt`, `/api/land` still exist and are used in Fly mode).

### GET /api/studio/version  ->  {"version": 31, "live": false, "state": "ground"}
Cheap. Poll about 4 times a second; fetch /api/studio when the number changes. The number covers
every show, so a show finishing in the background and a switch to another show both move it. `live` is true while
the swarm is up, and from the moment a flight is asked for (before take-off): the page shows the
live flight while it is true and the preview while it is false. `state` is the engine's:
"ground" | "transition" | "hold" | "landing".

### GET /api/studio
Describes the show that is open, and lists all of them.

    {
      "id": "2814bc24b1",         the open show. When it changes, drop everything held for the last one.
      "shows": [                  every show, newest change first. A blank show is not listed.
        {"id": "2814bc24b1", "title": "One Life", "brief": "...", "scenes": 8, "versions": 3,
         "updated": 1798000000.0,  seconds since the epoch
         "status": "ready"}        "saved" = on disk, not flown yet since the server started; else as below
      ],
      "version": 31,
      "status": "ready",          "empty" | "drafting" | "revising" | "restoring" | "ready" | "failed"
                                  restoring = a saved show being flown in simulation again after a restart
      "busy": "designing the scenes: 3 of 5 done",   phase text while drafting or revising, else ""
      "busy_s": 6.2,              seconds the current job has run (not counted in version; tick it locally)
      "error": "",                why the last job failed, when status is "failed"
      "title": "Homeward Bound",
      "brief": "a journey through space ...",
      "asked_s": 120,
      "length_s": 123.4,          take-off to touchdown of this revision; null until the preview exists
      "n_drones": 500,
      "rev": {"index": 2, "letter": "C", "count": 3},     index is 0-based; null when there is no show
      "safety": {"floor": 1.5, "min_sep": 1.56, "min_sep_t": 86.4, "frames_below": 0,
                 "max_speed": 4.95, "max_accel": 2.97},   null until the preview exists
      "cues": [
        {"n": 1, "name": "Rocket Launch", "caption": "Ignition... and liftoff!",
         "picture": "A tall white rocket outline about 70 m high ...", "mood": "white and red, flickering flame",
         "style": "morph",        how the swarm arrives: "morph" | "burst" | "ripple" | "blackout"
         "status": "ready",       "drafting" | "ready" | "dropped"
         "changed": false,        true when this revision added, redrew, moved, retimed or restyled this cue
         "t_depart": 0.05, "t_arrive": 17.7, "t_leave": 26.2,   seconds on the show clock; null until the preview exists
         "flight_s": 17.6, "hold_s": 5.5, "clearance": 1.56, "notes": ["transition stretched ..."]}
      ],
      "landing": {"t_depart": 98.2, "t_arrive": 121.9},   null until the preview exists
      "preview": {"id": "2814bc24b1-p3", "hz": 10, "n_frames": 1234, "n_drones": 500},   null until it exists;
                                  ids are unique across shows
      "chat": [
        {"who": "director", "text": "make the comet twice as long", "target": 3, "at": "21:14"},
        {"who": "claude", "text": "Lengthened the tail to about 90 m and ...", "changes": ["Scene 3 · Blazing Comet: redrawn"], "at": "21:14"},
        {"who": "rev", "rev": "C", "text": "2:01.3 · closest gap 1.56 m"},
        {"who": "system", "text": "revision failed: ..."}
      ],
      "flying": false             the real-time engine is flying this show
    }

While a revision is being made, `cues`, `preview` and the rest keep describing the revision the
director is looking at; only `status`, `busy` and `chat` move. While the very first draft is being
made, `cues` fills in progressively with status "drafting" then "ready" and no times.

### GET /api/studio/preview/<id>/pos.bin | rgb.bin | sep.bin
The whole show, flown in simulation. Little-endian. Frame i is at i / hz seconds.
`pos.bin`: float32, n_frames * n_drones * 3 (x, y, z metres; x = audience's right, y = away, z = up).
`rgb.bin`: uint8, n_frames * n_drones * 3. `sep.bin`: float32, n_frames: smallest distance between
two drones in that frame, NaN while everything is on the ground.

### POST /api/studio/new                                                 -> {"ok": true, "id": "..."}
Opens a blank show. If the open one is already blank it stays. The others are untouched.

### POST /api/studio/open       {"id": "..."}                            -> {"ok": true}
Opens another show. One on disk is flown in simulation again first (status "restoring", a few
seconds per version); one already in memory opens at once. 404 for an unknown id.

### POST /api/studio/delete     {"id": "..."}                            -> {"ok": true}
Removes a show and its file for good. If it was open, the newest remaining one opens. 409 while
Claude is working on that show.

new, open and delete answer 409 while the swarm is in the air: the timeline on screen is the one
being flown.

### POST /api/studio/draft      {"brief": "...", "duration_s": 120}     -> {"ok": true}
Designs the open show from a brief (version A). The page only calls it on a blank show.

### POST /api/studio/redline    {"text": "make it bigger", "target": 3}  -> {"ok": true}
A director's note. `target` is a cue number or null for the whole show. 409 while a job is running.

The fleet belongs to the version. `n_drones` in the state is the number of drones of the revision on
screen. A note that asks for another number ("the same show with 1000 drones") comes back from the
model as `EditPlan.drones`; the studio then rebuilds every scene for that fleet (`refit_scene`) and
files it as a new revision. Drones keep the same spacing whatever their number, so twice the drones
draw the same picture about 41% larger; a picture that would leave the airspace or lose its motion
grows less and gets thicker strokes instead, and the change list says which. Allowed: 50 to 1000. A
brief can set it too ("... with 800 drones"). Flying a revision live swaps the real-time engine for
one with that many drones, on the ground only; frames then carry that many positions.

### POST /api/studio/rev        {"index": 1}                             -> {"ok": true}
Switch to another revision.

### GET  /api/studio/export.skyc                                         -> the file
The revision on screen as a Skybrush compiled show (`.skyc`), sent as a download named
`<title>-<letter>.skyc`. The server flies the revision in simulation again to get every drone's
planned path (a few seconds for 500 drones; the last export is kept, so asking twice is instant).
409 when there is nothing to export or the swarm is in the air. On the page this is the **Export**
button beside the version; the status line says when the file is saved. Open the file in Skybrush
Viewer (drag it onto the window) to watch it with Skybrush's own altitude, speed and distance charts.

### POST /api/studio/fly                                                 -> {"ok": true}
Hands the current revision to the real-time engine. Then use `/api/frame` as in docs/LIVE_APP.md.
`/api/land` ends it. For the studio the frame's JSON also carries what is needed to put the live
show on the timeline:

    "cue": 2,            the scene of this show in the air, or null (before take-off, during an
                         audience request, while landing)
    "next_cue": 3,       the scene of this show that flies next, or null
    "u": 0.42,           progress through the current move, 0..1, when state is "transition" or "landing"
    "held": 3.1          seconds into the current hold, when state is "hold"

The live position on the timeline is t_depart + u * (t_arrive - t_depart) during a move, t_arrive +
held (stopped at the next scene's t_depart) during a hold, and the same along the landing block.
While an audience request is in the air (`cue` null) it waits at `next_cue`'s t_depart.

## Behaviour of the page (viewer/studio.js)

The markup, ids, classes and templates in studio.html are the contract. Do not restyle. If a state
has no styling yet, add the smallest rule that matches the existing language (cold blue-black,
hairlines, square corners, one lime accent, Plex Mono for figures) and say so.

`body[data-blank]` picks what is on screen: `"true"` a blank show (`#welcome`), `"false"` a show
(`#chat` and `#panel`), `"wait"` before the server has answered (`#boot`).

Shows (`#shows`, the left column)
- `#show-list`: one `.show` per entry of `shows`, title only; scenes, versions, date and brief are
  in its tooltip. A lime dot pulses beside one Claude is working on. The open one has
  `aria-current="true"`. Clicking another posts /api/studio/open. The bin appears on hover and asks
  before posting /api/studio/delete.
- `#new-show` posts /api/studio/new and puts the cursor in the brief. While a blank show is open the
  button itself is the current item.
- When `id` changes the page drops the last show's preview, selection, playhead and half-written
  message, and puts the swarm back on the ground until the new preview is in.
- `#rail-toggle` hides the column and `#rail-open` (fixed, top left) brings it back; the choice is
  kept in localStorage.
- In the air the list and "New show" are disabled.

A blank show (`#welcome`)
- `#new`: the brief (`#brief`), the length (`#length`, 1/2/3 min) and the "Design the show" button (`#draft`).
  Enter sends, Shift+Enter starts a new line. `#ideas` fill the brief from `data-brief`.
- `#welcome-status` says what went wrong (a failed design, the server unreachable), since the
  status line is not on screen here.

The direction (`#chat`, the right column)
- `#thread`: the brief as the person's first note, then `chat` (director -> a raised block labelled
  "You", or "You · Scene 3" when it was about one scene; claude -> plain text labelled "Claude" with
  the list of changes; system -> small grey text). The server's "Drafted from the brief" line is
  not shown: the brief note says it. Each version is a card that opens that version; the one on
  screen says "on screen". While a job runs the last line says what Claude is doing and for how long.
- `#markup`: the box to type in. `#scope` inside it says what a message acts on ("Whole show",
  "Scene 3 · Comet" with a cross to go back to the whole show, or "Audience request" in the air).
  Enter sends (/api/studio/redline, or /api/prompt in the air), Shift+Enter starts a new line;
  disabled while a job runs or there is no show. `#note-help` above it warns when the version on
  screen is not the newest.

The show (`#panel`)
- Head: the show's title (`#show-title`), version stepper `#rev` (letter, arrows hidden while there is one version, "2 of 3", amber
  when it is not the newest; locked while a job runs and while flying), `#export`, and `#go`, the
  one button: "Fly it live" on the ground, "Land now" then "Landing" in the air.
- three.js sky in `#gl` ((x, y, z) -> (x, z, -y), points of light with a core and halo, ground
  grid). "Audience" by default, "Free camera" orbits, "Airspace" shows the geofence box and the
  altitude ticks (`#alt`, every 20 m); both are off until asked for.
- `#card`: "Scene 3 of 5" (plus "drones moving into place" during its flight), name, caption.
  `#sky-note`: "Preview · 1,000 drones", or the drone count alone in the air.
- `#transport`: `#play` (Space toggles; Left/Right seek 1 s; `[` and `]` jump a scene), `#clock`,
  `#status`, and `#sep-cell` ("Closest gap 1.51 m" with a green tick, amber when the check failed;
  the sentence is its tooltip). Hidden until there is something to play.
- `#status`: empty unless there is something to say: the first-visit hint ("Play to watch · drag
  the timeline to scrub · click a scene to change it", gone for good after the first play, drag or
  click: localStorage `swarmdesk.knows`), scenes left out, loading the preview, what to do in the
  air, a short confirmation (export saved, landed) or what went wrong.

On the ground (preview)
- Playback from the preview arrays with linear interpolation.
- The sky is never left on the dark, grounded swarm of 0:00: when a preview arrives the page parks
  on the first scene's picture (Play then starts from 0:00), or on the first changed scene of a new
  version. A show this page just asked for plays from the start by itself. At the end it parks again.
- Timeline: x = t / length_s across `#track`. One `.cue` per scene from its t_depart to the next
  scene's t_depart (the landing's for the last): its picture, a thin bar (dim while the drones are
  on the move, bright while the picture is held), number and name. Times are in the tooltip. Scenes
  that could not be flown have no times: they are not drawn and the status line says how many were
  left out. A dashed `.cue.land` block for the landing.
- Each scene's canvas shows its real picture: the preview frame a little into its hold, as the
  audience sees it, framed on the lit drones. Until the preview exists it shows a moving stripe
  (`data-picture="pending"`). Before the storyboard is
  written the track is empty and shows one long stripe (`#track:empty`).
- `data-changed="true"` on scenes this version added, redrew, moved, retimed or restyled: a lime dot.
- Drag anywhere on the timeline (pictures, ruler, safety trace) to move through the show. A press
  on a scene that does not move is a click: it selects the scene (bright outline), seeks to its
  picture, and aims the box in the conversation at it; clicking it again, or the cross, clears it.
- `#sep`: the gap between the two closest drones over the same time axis, 0.5 to 3.0 m. Dashed line
  at the limit; a dot at the minimum; any span under the limit filled amber under hatching.

In the air (live)
- The sky shows live frames from /api/frame, interpolated. `#live-flag` ("Live", "Live · taking
  off", "Live · landing"). The Play button is hidden.
- The playhead turns red and follows the real show along the timeline (see `u`, `held`, `next_cue`
  above); the clock shows show time out of the show's length. The scene in the air is outlined in
  red (`data-now`). Scrubbing, scene selection, the version stepper and "New show" are off.
- The box in the conversation becomes "Audience request" and posts to /api/prompt. While a request
  has not flown yet a red line over the sky says so: "Audience asked for "..." · Claude is drawing
  it · 4 s", then "it flies next". When it flies the card reads "Audience request · "..."".
- When the engine is back on the ground the page returns to the preview by itself.
