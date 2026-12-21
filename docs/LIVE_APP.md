# Live app: type a request, watch the swarm fly it

`uv run swarmshow live` starts a local server and opens a page. The swarm sits on the ground,
lights off. The user types a request ("make a giant heart"). The model writes a scene, the safety
layer plans it, and the drones fly it in real time (20 Hz, wall clock). Further requests change
the picture. "Land" brings the swarm home; a new request takes off again.

Backend: `src/swarmshow/live_server.py` (lead). Front end: `viewer/live.html`, `viewer/live.js`.

## HTTP protocol (server on 127.0.0.1, default port 8770)

All JSON is UTF-8. No authentication: the server binds to localhost only.

### GET /  and  GET /live.js
The page and its script.

### GET /api/config
    {
      "n_drones": 500,
      "fps": 20,
      "backend": "claude-code",
      "model": "opus",
      "limits": {
        "fence_min": [-80, -40, 8], "fence_max": [80, 40, 120],
        "show_center": [0, 0, 60], "audience": [0, -170, 1.7],
        "min_separation": 1.5, "formation_spacing": 2.2, "v_max": 5.0, "a_max": 3.0
      }
    }

### GET /api/frame
The latest frame, binary, little-endian:

    uint32   json_len                 length in bytes of the JSON block that follows
    bytes    json (json_len bytes)    padded with spaces so that 4 + json_len is a multiple of 4
    float32  positions[n_drones * 3]  x, y, z in metres, drone order
    uint8    rgb[n_drones * 3]        LED colour per drone; 0,0,0 = dark

World frame: x = audience's right, y = away from the audience, z = up.

The JSON block:

    {
      "seq": 1234,                    frame counter, increases by 1 per frame (20 per second)
      "t": 61.7,                      show clock, seconds
      "state": "hold",                "ground" | "transition" | "hold" | "landing"
      "scene": {"name": "Giant Heart", "caption": "A heart for our visitors", "responds_to": "make a giant heart"} or null,
      "thinking": true,               a request to the model is in flight
      "thinking_s": 3.2,              how long it has been in flight
      "waiting": ["write HELLO"],     requests received but not yet flying
      "min_sep": 2.21,                current smallest distance between two drones, metres; null on the ground
      "auto": false,                  whether the model keeps inventing scenes without being asked
      "log_len": 17                   number of log entries available at /api/log
    }

### GET /api/log?since=K
Log entries with index >= K, oldest first:

    [{"i": 17, "t": 61.7, "kind": "planner", "text": "spin slowed from 14 s to 38 s per turn (limits 5 m/s, 3 m/s^2)"}]

Kinds: "prompt" (a request from the user), "request" (asked the model), "scene" (a scene started
flying; text has its name, flight time and clearance), "planner" (what the safety layer changed),
"refused" (the safety layer refused a scene), "dropped" (a scene was replaced before it flew),
"landing", "error".

### POST /api/prompt      body {"text": "make a giant heart"}
Queues a request. Returns {"ok": true}. Empty text returns 400.

### POST /api/land
Lands the swarm. Returns {"ok": true}. Landing also drops every request that has not flown yet
(waiting, being drawn, or drawn and waiting its turn), and any that arrive while the swarm is on its
way down: otherwise the picture would arrive after touchdown and take the swarm back up on its own.
A request made once it is on the ground takes off as before.

### POST /api/auto        body {"on": true}
Turns autonomous scene-writing on or off. Returns {"ok": true, "auto": true}.

## Front end requirements

- three.js from a CDN import map, no build step, same visual language as `viewer/viewer.js`
  (reuse its approach: additive round point sprites, near-black background, geofence wireframe,
  ground grid, orbit controls, "audience view" button; data (x, y, z) maps to three.js (x, z, -y)).
- Poll /api/frame about 20 times a second. Render with requestAnimationFrame, interpolating
  between the two most recent frames so motion is smooth. Skip frames whose seq did not change.
  If the server stops answering, show "disconnected" and keep retrying.
- A text box and Send button at the bottom (Enter sends). A few one-click example requests.
  A Land button. An "auto" toggle.
- Status area: current scene name and caption; a clear "model is thinking, 3.2 s" indicator while
  `thinking`; the queued requests; the show clock; current minimum separation, red if below
  limits.min_separation.
- A log panel fed from /api/log (poll once a second with since=known length), newest at the bottom,
  auto-scrolling, with the kinds visually distinct. "planner" and "refused" entries matter most:
  they show the safety layer at work.
- Start in the audience view. Must stay usable at 1280x720.

## Show mode: one brief, a whole show

The user gives a brief ("a two-minute show about the ocean") and a length. The model writes a
storyboard, each scene is designed in detail, the safety layer checks every scene and transition
on the ground, and then the swarm flies the show and lands. Single requests still work during a
show: the answer is flown next and the storyboard resumes after it.

### POST /api/show        body {"brief": "a show about the ocean", "duration_s": 120}
Starts designing. Replaces any show that is being designed or flown. Returns {"ok": true}.
Empty brief returns 400.

### POST /api/show/cancel
Stops designing, or drops the scenes of the show that have not flown yet. Returns {"ok": true}.

### GET /api/show
    {
      "version": 12,              increases whenever anything in this object changes
      "status": "flying",         "idle" | "outlining" | "designing" | "checking" | "flying" | "finished" | "failed"
      "brief": "a show about the ocean",
      "title": "Tides",           "" until the outline exists
      "duration_s": 120,          what the user asked for
      "estimate_s": 131.5,        what the checked show will take, take-off to touchdown; null until checked
      "elapsed_s": 14.2,          seconds spent designing (keeps counting until the show is ready)
      "error": "",                why it failed, when status is "failed"
      "items": [
        {
          "name": "First Wave",
          "picture": "A wide blue wave across the lower sky",
          "mood": "deep blue to white, slow travelling ripple",
          "transition_style": "ripple",     "morph" | "burst" | "ripple" | "blackout"
          "status": "flown",                "outline" | "designing" | "ready" | "flying" | "flown" | "dropped"
          "flight_s": 17.6,                 checked flight time into this scene; null until checked
          "hold_s": 9.0,
          "clearance": 1.62,                smallest planned distance between two drones on the way in; null until checked
          "notes": ["wave slowed from 6 s to 9 s per cycle (limits 5 m/s, 3 m/s^2)"]
        }
      ]
    }

The frame JSON gains two fields: "show_version" (same number as above, so the page knows when to
fetch /api/show again) and "show_status". The log gains the kind "show".

### Front end for show mode
- A clear way to choose between "one picture" (the existing request box) and "whole show": a brief
  box, a length choice (1, 2 or 3 minutes) and a "Design show" button. A "Cancel show" control
  while one is being designed or flown.
- A storyboard panel: the title, one card per scene in order with name, picture, mood, arrival
  style and status. While designing, it must be obvious that work is happening and how far it is:
  outline arrives first, then scenes turn from "designing" to "ready" one by one, then "checking".
  Show elapsed seconds. Once checked, show flight time, hold time, clearance and the safety notes
  per scene, and the estimated total against what was asked for.
- While flying, highlight the scene in the air and mark flown and dropped ones.
