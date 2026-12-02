#import "style.typ": *
#import "values.typ": joints, methods, postures, references
#show: setup

// The joint labels (src/process/kinematics.py, scripts/kinematic_baseline.py): every dataset's glove corrected towards
// the reference gloves, then every joint mapped by one range. The postures, fits and methods are the real ones
// (values.typ); the trace of d is synthetic.

#let note(position, body, anchor: "north") = cetz.draw.content(position, anchor: anchor, align(center, text(
  size: 6.5pt,
  fill: muted,
  body,
)))
#let small(body, fill: muted) = text(size: 5.5pt, fill: fill, body)
#let method-colors = ("gain": green, "offset": blue.lighten(45%), "none": white, "drop": orange)

// Scatter of a dataset's postures (x) against the templates (y), degrees, with the identity and the fitted line
#let fit-plot(area, fit, lim) = {
  import cetz.draw: *
  let ((x0, y0), (x1, y1)) = area
  let ((xa, xb), (ya, yb)) = lim
  let px(v) = x0 + (x1 - x0) * (v - xa) / (xb - xa)
  let py(v) = y0 + (y1 - y0) * (v - ya) / (yb - ya)
  rect((x0, y0), (x1, y1), stroke: 0.4pt + muted)
  let (lo, hi) = (calc.max(xa, ya), calc.min(xb, yb))
  line((px(lo), py(lo)), (px(hi), py(hi)), stroke: (paint: muted, thickness: 0.4pt, dash: "dashed"))
  for (a, b) in fit.points { circle((px(a), py(b)), radius: 0.04, fill: orange, stroke: none) }
  let y-of(x) = fit.gain * x + fit.offset
  let xs = (xa, xb).map(x => calc.clamp(x, (ya - fit.offset) / fit.gain, (yb - fit.offset) / fit.gain))
  line((px(xs.at(0)), py(y-of(xs.at(0)))), (px(xs.at(1)), py(y-of(xs.at(1)))), stroke: 0.7pt + ink)
  content((px(xa), y0 - 0.03), anchor: "north", small[#xa°])
  content((px(xb), y0 - 0.03), anchor: "north", small[#xb°])
  content((x0 - 0.04, py(ya)), anchor: "east", small[#ya°])
  content((x0 - 0.04, py(yb)), anchor: "east", small[#yb°])
}

#cetz.canvas({
  import cetz.draw: *
  let (fw, fh) = (18.4, 8.7)
  frame(fw, fh)
  let db7 = postures.ninapro_db7

  // a: a gain and an offset
  row-label((0.3, fh - 0.3), [a], [NinaPro DB7, middle MCP: gain and offset], color: blue)
  let m = db7.middle_mcp_flex
  fit-plot(((1.0, 5.15), (4.4, 7.95)), m, ((-40, 100), (-40, 100)))
  content((1.1, 7.9), anchor: "north-west", small(fill: ink)[$y = #calc.round(m.gain, digits: 2) x + #calc.round(m.offset, digits: 1)°$])
  content((1.1, 7.6), anchor: "north-west", small[#m.points.len() shared gestures])
  note((2.7, 4.85))[x: the dataset's median posture of a gesture \ y: the template · gain = sd(y) / sd(x)]

  // b: an offset only
  row-label((5.2, fh - 0.3), [b], [DB7, wrist flexion: offset only], color: blue)
  let w = db7.wrist_flex
  fit-plot(((5.9, 5.15), (9.3, 7.95)), w, ((-90, 40), (-40, 40)))
  content((6.0, 7.9), anchor: "north-west", small(fill: ink)[$y = x + #calc.round(w.offset, digits: 1)°$])
  content((6.0, 7.6), anchor: "north-west", small[x and y hardly correlate: no gain])
  note((7.6, 4.85))[its wrist sensor reads ≈ −65° at neutral \ median(y − x) moves it to the reference]

  // c: the rules per joint
  row-label((10.2, fh - 0.3), [c], [Per dataset and joint, from its shared gestures], color: blue)
  let rules = (
    ("drop", [its sessions span > 270°: a raw sensor, no angle]),
    ("gain", [≥ 2 gestures spread ≥ 15°, r ≥ 0.8, gain in [0.6, 1.6]: gain and offset]),
    ("offset", [else the offset only: median(y − x)]),
    ("drop", [the correction moves its postures > ½ of the joint's range]),
    ("none", [the reference datasets (#references.map(r => r.replace("ninapro_db", "DB")).join(", ")): identity]),
  )
  for (i, (method, body)) in rules.enumerate() {
    let y = 7.75 - i * 0.48
    rect((10.5, y - 0.12), (10.74, y + 0.12), fill: method-colors.at(method), stroke: 0.5pt + muted, radius: 0.03)
    content((10.9, y), anchor: "west", text(size: 6.5pt, body))
  }
  note((14.2, 5.25))[only intact train subjects fit · repeated 3 times: templates from the reference, \ then from every dataset fitted so far (gestures the reference lacks: fist, hand open)]

  // d: angle -> label
  row-label((0.3, 4.15), [d], [One scale: corrected angle → label by the joint's range], color: blue)
  let (dx0, dx1, dy0, dy1) = (1.0, 8.6, 0.95, 3.45)
  let n = 120
  let glove = samples(n).zip(noise(n, 70)).map(((t, z)) => -15 + 115 * flexion(t, shift: 0.1) * (0.6 + 0.4 * bump(t, 0.6, width: 0.25)) + 2 * z)
  let corrected = glove.map(v => m.gain * v + m.offset)
  let (lo, hi) = (-30.0, 110.0)
  let py(v) = dy0 + (dy1 - dy0) * (v - lo) / (hi - lo)
  let (r0, r1) = m.range
  rect((dx0, py(r0)), (dx1, py(r1)), fill: green.transparentize(88%), stroke: none)
  for (v, label) in ((r0, [label 0 · #r0°]), (r1, [label 1 · #r1°])) {
    line((dx0, py(v)), (dx1, py(v)), stroke: (paint: green, thickness: 0.4pt, dash: "dashed"))
    content((dx1 + 0.05, py(v)), anchor: "west", small(fill: green, label))
  }
  line((dx0, dy1), (dx0, dy0), (dx1, dy0), stroke: 0.5pt + muted)
  let px(i) = dx0 + (dx1 - dx0) * i / (n - 1)
  line(..glove.enumerate().map(((i, v)) => (px(i), py(v))), stroke: 0.6pt + muted)
  line(..corrected.enumerate().map(((i, v)) => (px(i), py(v))), stroke: 0.7pt + blue)
  content((dx0 + 0.1, dy1), anchor: "north-west", small[#text(fill: muted)[glove, as recorded] #h(4pt) #text(fill: blue)[corrected]])
  note(((dx0 + dx1) / 2, dy0 - 0.06))[label $= (theta' - theta_0) \/ (theta_1 - theta_0)$: one range per joint for every dataset \ (thumb, DIP, abductions, palm arch: the reference gloves' typical extent)]

  // e: every dataset's methods
  row-label((10.2, 4.15), [e], [What each dataset's labels keep], color: green)
  let datasets = methods.keys()
  let (ex0, ey1, cell) = (12.0, 3.45, 0.255)
  for (r, name) in datasets.enumerate() {
    let y = ey1 - (r + 1) * cell
    content((ex0 - 0.06, y + cell / 2), anchor: "east", small(fill: ink, name.replace("ninapro_", "")))
    for (j, method) in methods.at(name).enumerate() {
      rect((ex0 + j * cell, y), (ex0 + (j + 1) * cell, y + cell), fill: method-colors.at(method), stroke: 0.3pt + rgb("#dddcd7"))
    }
  }
  let groups = (([thumb], 0, 4), ([index], 4, 7), ([middle], 7, 10), ([ring], 10, 13), ([pinky], 13, 16), ([abd.], 16, 19), ([], 19, 20), ([wrist], 20, 22))
  let yb = ey1 - datasets.len() * cell
  for (label, a, b) in groups {
    line((ex0 + a * cell + 0.03, yb - 0.08), (ex0 + b * cell - 0.03, yb - 0.08), stroke: 0.4pt + muted)
    content((ex0 + (a + b) * cell / 2, yb - 0.11), anchor: "north", small(label))
  }
  content((ex0 + 19.5 * cell, ey1 + 0.03), anchor: "south", small[arch])
  let legend = (("gain", [gain + offset]), ("offset", [offset]), ("none", [identity]), ("drop", [dropped: NaN]))
  for (i, (method, label)) in legend.enumerate() {
    let x = ex0 - 1.3 + i * 1.55
    rect((x, 0.55), (x + 0.2, 0.75), fill: method-colors.at(method), stroke: 0.4pt + muted)
    content((x + 0.27, 0.65), anchor: "west", small(label))
  }
  note((ex0 + 11 * cell, 1.25))[22 joints · DB8's thumb CMC is also left out in training (#raw("exclude_joints"))]
})
