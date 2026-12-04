# CricVision filming protocol (MVP)

Following this setup closely is what makes the technique numbers comparable from week to week. The measurements
assume one fixed camera angle. A clip filmed from anywhere else will still produce numbers, but they won't mean
the same thing.

## Setup at a glance

| Setting | Requirement |
|---------|-------------|
| Support | Tripod or a stable surface. Not hand-held. |
| Angle | **Side-on** to the batter, camera on the batter's **off side**, level with the batting crease (square of the crease) |
| Height | Lens at about the batter's **hip height** (roughly 0.9–1.1 m) |
| Distance | **5–10 m** from the batter. 5–6 m is fine (often all a net lane allows); 8–10 m if there's room |
| Orientation | **Landscape** |
| Frame rate | **30 fps or higher; 60 fps preferred** |
| Framing | **Top priority: the whole body in frame** from stance to the end of the follow-through, including the bat at full backlift and both feet. Move the phone back rather than lose the feet or the bat |
| Netting | **Phone outside the netting**, lens up against the mesh (or at a gap) so the mesh doesn't sit in front of the lens |
| Content | **One shot per clip.** Start in stance, before the bowler releases. Stop after the follow-through finishes. |

## Diagram (view from above, right-handed batter)

```
                         BOWLER'S END
                              ^
                              |   ball comes this way
                              |
      LEG SIDE                |                OFF SIDE
                              |
                  ----------[===]-----------||-- batting crease
                            batter    <- 5-10 m ->||  [CAM]
                          (faces off side,        ||  phone on tripod, OUTSIDE the
                           front shoulder         ||  side netting, lens against the
                           to bowler)          netting mesh, hip height, landscape,
                              |                       square of the crease
                            stumps
                              |
                         KEEPER'S END
```

For a **left-handed** batter the off side is the other side. Mirror the setup and put the camera on the left of
the diagram.

What the camera should see: the batter side-on, chest roughly towards the lens, bowler's end at one edge of the
frame and the stumps at the other.

```
 +-------------------------------------------------------------+
 |  (bowler's end)                                (stumps)      |
 |                                                              |
 |                    o   <- head                               |
 |                   /|\_/  <- bat at full backlift fits in     |
 |                    |                                         |
 |                   / \   <- both feet visible                 |
 |  ____________________________________________________ ground |
 +-------------------------------------------------------------+
   Leave space in the direction of the stride and above the backlift.
```

## Checklist before each session

1. Put the phone outside the side netting, at hip height, level, and square of the batting crease on the off side.
2. Ask the batter to take stance, lift the bat fully, stride, and hold a follow-through. Check that the head, bat
   and both feet stay in frame the whole time. This matters more than the exact distance: if anything leaves the
   frame, move the phone further back.
3. Set 60 fps if the phone allows it, otherwise at least 30 fps. Lock focus and exposure on the batter if you can.
4. Record one shot per clip. If the phone records continuously, trim each shot to its own clip, from stance to
   the end of the follow-through.
5. **Safety:** keep the camera, and anyone filming, well out of the line of the ball. Use the side netting or
   a protected position.

## Bad examples (re-film these)

- Filmed from **behind the bowler or behind the stumps** (front-on or back-on). Stride length and the
  head-over-knee position can't be measured.
- Filmed from the **leg side**. The batter's back faces the camera, and the front arm and knee are hidden.
- **Hand-held or moving camera**, or zooming during the clip.
- **Portrait** orientation, which usually cuts off the bat or the feet.
- **Feet, head or bat out of frame** at any point, especially at full backlift or in the follow-through.
- **Too close** (under about 5 m, the body is distorted and leaves the frame) or **too far** (over about 15 m,
  the batter is too small for reliable pose detection).
- **Phone inside the net lane.** Besides the safety risk, it is usually too close to get the whole body in.
- **Camera much higher or lower than the hips**, for example on the ground or held overhead.
- **Mesh a little way in front of the lens.** Netting in the foreground confuses pose detection. Put the lens
  right against the mesh, or film through a gap.
- **Other people moving between the camera and the batter**, or a bowler or coach standing in front.
- **Strong backlight**, such as the sun or floodlights behind the batter, or very low light, which blurs fast
  movement at 30 fps.
- **Several shots in one clip**, or a clip that starts mid-shot.
- **Slow-motion edits, filters or screen recordings** of the original video.

## Notes for the MVP

- Only two shots are supported: **front-foot drive** and **forward defensive**. Tell the app which shot was
  played if it can't tag it confidently. It can't tag drives at all yet, so drives always need the shot chosen
  by hand.
- Every pass/fail threshold is a placeholder until a coach sets it. See `coaching/rules.yaml`.
- A side-on camera can't see the head falling sideways (to the off or leg side). That needs a front-on camera,
  planned for a future version.
- The app rejects clips it can't analyse (shot starting mid-clip, no front-foot stride visible, moving camera,
  someone else in frame, or the batter hard to see) and asks you to re-film, with a tip.
