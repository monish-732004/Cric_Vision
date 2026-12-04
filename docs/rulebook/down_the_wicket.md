# Down the wicket

`rules.yaml`: `down_the_wicket` (**inactive**, awaiting a coach), family **footwork**.
Camera mode: **side-on** ([../camera_modes.md](../camera_modes.md)).

**Label warning:** CoachMe coaches this as *advancing down the pitch to the ball*, usually against spin. The
CricShot10k class of the same name looks like a *direction* label (a lofted hit straight down the ground; see
the label audit in docs/experiments.md). So classifier hints and CricShot10k clips don't represent this
footwork, and the shot needs its own footage. No research found. Descriptions are to be confirmed by a coach.

### 1. Definition and objective
The batter leaves the crease, moves towards the pitch of the ball and hits it on the full or half volley. The
aim is to turn a good-length spinner into a hittable ball and to unsettle the bowler.
- **Side-on measurable:** no (not a movement).
- **CoachMe checks:** none.
- **Evidence:** none needed.

### 2. Ball line and length
Good-length or flighted balls from spinners. Usually from the stumps or slightly outside off.
- **Side-on measurable:** no.
- **CoachMe checks:** none.
- **Evidence:** none found.

### 3. Ball speed, bounce and movement
Slower bowling with flight. Reading the turn early matters. Hard against pace.
- **Side-on measurable:** no. The delivery type is recorded; a spinning bowler is needed (see
  docs/data_collection.md).
- **CoachMe checks:** delivery type per session.
- **Evidence:** none found.

### 4. Stance and initial position
A normal stance, ready to move early.
- **Sub-point, head and eyes in the stance:** level, picking up the flight early.
- **Side-on measurable:** partly.
- **CoachMe checks:** none.
- **Evidence:** none found.

### 5. Footwork and movement
Quick, short steps (or a skip) towards the ball. Feet don't cross, and the body stays side-on.
- **Sub-point, trigger or preparatory movement:** an early decision, often as the ball is released.
- **Sub-point, foot-movement timing:** reach the pitch of the ball before it lands.
- **Side-on measurable:** partly. Distance along the pitch is visible, but the batter may leave the frame;
  the filming protocol needs a wider shot.
- **CoachMe checks:** `advance` (inactive).
- **Evidence:** none found.

### 6. Head and body positioning
The head level while moving (no bobbing) and over the ball at contact.
- **Sub-point, head and eyes:** level through the advance.
- **Side-on measurable:** yes.
- **CoachMe checks:** `head_still` and `head_over_knee` (inactive).
- **Evidence:** none found.

### 7. Shoulder and hip rotation
Side-on through the advance, then rotation through the hit.
- **Side-on measurable:** partly.
- **CoachMe checks:** none.
- **Evidence:** none found.

### 8. Bat swing and bat path
A straight swing, often lofted; the backlift held during the advance.
- **Sub-point, backlift:** held high while moving.
- **Side-on measurable:** partly (wrists).
- **CoachMe checks:** none.
- **Evidence:** none found.

### 9. Grip, wrist and elbow positioning
The usual grip, with a high front elbow for the lofted version.
- **Sub-point, grip:** usual.
- **Side-on measurable:** elbow partly; grip no.
- **CoachMe checks:** none.
- **Evidence:** none found.

### 10. Contact point and bat-face angle
On the full or the half volley, under the eyes, with the full face.
- **Side-on measurable:** partly.
- **CoachMe checks:** none.
- **Evidence:** none found.

### 11. Timing and power generation
Momentum from the advance adds to the power.
- **Sub-point, foot-movement timing:** see point 5.
- **Side-on measurable:** partly.
- **CoachMe checks:** none.
- **Evidence:** none found.

### 12. Shot direction and field placement
Usually straight or over mid-on and mid-off. It can also be a single pushed into a gap.
- **Side-on measurable:** no.
- **CoachMe checks:** none.
- **Evidence:** none found.

### 13. Shot selection and match situation
Against spinners who flight the ball, or to disrupt a bowler's length. Risky against quick or darted
deliveries.
- **Side-on measurable:** no.
- **CoachMe checks:** none.
- **Evidence:** none found.

### 14. Common mistakes and dismissal risks
- Committing too early or being "read" by the bowler (stumped).
- Not reaching the pitch (caught).
- Head bobbing.
- Crossing the feet.
- **Side-on measurable:** partly.
- **CoachMe checks:** `advance`, `head_still` and `balanced_finish` (inactive).
- **Evidence:** none found.

### 15. Variations, drills and famous examples
- **Variations:** advancing to defend, advancing to loft, and the shuffle versus the full skip.
- **Drills:** placeholders.
- **Examples (to be confirmed):** Sachin Tendulkar and Brian Lara against spin.
- **Side-on measurable:** no.
- **CoachMe checks:** none.
- **Evidence:** none found.
