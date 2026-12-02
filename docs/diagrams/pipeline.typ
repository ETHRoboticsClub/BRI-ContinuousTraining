#import "style.typ": *
#import "values.typ": baseline, postures, shares
#show: setup

// The whole pipeline, from the downloaded datasets to a tested model. Sketches are synthetic, except the calibration
// baseline, the glove fit (NinaPro DB7, middle MCP) and the index shares (values.typ, from the built data).

#let note(position, body, anchor: "north") = cetz.draw.content(position, anchor: anchor, align(center, text(
  size: 6.5pt,
  fill: muted,
  body,
)))
#let small(body, fill: muted) = text(size: 5.5pt, fill: fill, body)

#let box(x0, y0, x1, y1, kind: "step", title: none) = {
  import cetz.draw: *
  let style = kinds.at(kind)
  rect((x0, y0), (x1, y1), radius: 0.08, fill: style.fill, stroke: 0.6pt + style.stroke)
  if title != none { content(((x0 + x1) / 2, y1 - 0.2), text(size: 7pt, title)) }
}

#let short(name) = name.replace("ninapro_", "").replace("emg_epn612", "epn612").replace("capgmyo_dba", "capgmyo")
#let hours(index) = shares.at(index).values().map(v => v.hours).sum()

// Bars of the index shares: one row per dataset, longest first
#let bars(x0, y1, w, index, color) = {
  import cetz.draw: *
  let rows = shares.at(index).pairs().sorted(key: ((_, v)) => -v.share)
  let top = calc.max(..rows.map(((_, v)) => v.share))
  let dy = 0.155
  for (i, (name, v)) in rows.enumerate() {
    let y = y1 - (i + 0.5) * dy
    content((x0 - 0.05, y), anchor: "east", small(short(name), fill: ink))
    rect((x0, y - dy * 0.36), (x0 + w * v.share / top, y + dy * 0.36), fill: color, stroke: none)
  }
}

// Synthetic signals
#let ring-distance(i, c) = calc.min(calc.rem-euclid(i - c, 8), calc.rem-euclid(c - i, 8))
#let pickup(i, c) = calc.exp(-0.5 * calc.pow(ring-distance(i, c), 2))
#let band(n, seed) = range(8).map(i => samples(n).zip(noise(n, seed + i)).map(((t, z)) => (
  pickup(i, 1) * bump(t, 0.3, width: 0.1) + pickup(i, 5) * bump(t, 0.7, width: 0.1) + 0.05
) * z))
#let sigmoid(t) = 1 / (1 + calc.exp(-t))
#let joint = samples(100).map(t => sigmoid((t - 0.3) / 0.04) - sigmoid((t - 0.72) / 0.04))
#let guess = joint.zip(noise(100, 7)).enumerate().map(((i, (j, z))) => 0.08 + 0.85 * joint.at(calc.max(0, i - 3)) + 0.03 * z)

#cetz.canvas({
  import cetz.draw: *
  let (fw, fh) = (18.4, 9.6)
  frame(fw, fh)
  let (y0, y1) = (5.45, 7.95) // row a cards

  // a: the data
  row-label((0.3, fh - 0.3), [a], [Data: every dataset onto one virtual band and one joint scale], color: blue)

  group({
  translate((0, 0.6))
  // raw datasets
  box(0.4, y0, 2.9, y1, kind: "data", title: [raw recordings])
  let devices = (([Myo · 200 Hz], 40, 3), ([Trigno · 2 kHz], 160, 4), ([HD grid · 1 kHz], 100, 5))
  for (i, (label, n, seed)) in devices.enumerate() {
    let top = y1 - 0.45 - i * 0.62
    content((0.55, top), anchor: "north-west", small(label))
    sparkline(((0.55, top - 0.5), (2.75, top - 0.15)), (trace(emg(n, seed: seed)),))
  }
  note((1.65, y0 - 0.08))[12 datasets · 8 setups \ cues, glove or camera \ #raw("pull_data.py")]

  // interim
  arrow((2.95, 6.7), (3.45, 6.7))
  box(3.5, y0, 6.0, y1, title: [interim session])
  content((3.65, y1 - 0.45), anchor: "north-west", small[EMG · 200 Hz])
  sparkline(((3.65, 6.55), (5.85, 7.25)), (trace(emg(120, seed: 9)),))
  content((3.65, 6.4), anchor: "north-west", small[joints · rad · 100 Hz])
  sparkline(((3.65, 5.6), (5.85, 6.15)), (trace(samples(80).map(t => flexion(t)), color: green),))
  note((4.75, y0 - 0.08))[causal high-pass, notch · aligned \ EMG anchors: floor, active level \ #raw("build_dataset.py") (1)]

  // the two baselines, fitted on the interim train sessions
  arrow((6.05, 7.25), (6.55, 7.25))
  arrow((6.05, 6.0), (6.55, 6.0))
  box(6.6, 6.8, 9.4, y1, kind: "stats")
  content((6.72, y1 - 0.08), anchor: "north-west", small(fill: ink)[band placement])
  heatmap(((6.72, 6.9), (8.2, 7.6)), baseline.slice(1), top: 1.5)
  content((8.3, 7.25), anchor: "west", small[ring z, \ rotation, \ mirror])
  box(6.6, y0, 9.4, 6.65, kind: "stats")
  content((6.72, 6.57), anchor: "north-west", small(fill: ink)[glove correction])
  let fit = postures.ninapro_db7.middle_mcp_flex
  let (sx0, sy0, sx1, sy1) = (6.75, 5.55, 8.2, 6.2)
  let px(v) = sx0 + (sx1 - sx0) * (v + 40) / 140
  let py(v) = sy0 + (sy1 - sy0) * (v + 40) / 140
  line((px(-40), py(-40)), (px(100), py(100)), stroke: (paint: muted, thickness: 0.4pt, dash: "dashed"))
  for (a, b) in fit.points { circle((px(a), py(b)), radius: 0.025, fill: orange, stroke: none) }
  line((px(-40), py(fit.gain * -40 + fit.offset)), (px(100), py(fit.gain * 100 + fit.offset)), stroke: 0.6pt + ink)
  content((8.3, 5.95), anchor: "west", small[gain, offset \ per joint])
  note((8.0, y0 - 0.08))[#raw("calibration_baseline.py") \ #raw("kinematic_baseline.py")]

  // pooled
  arrow((9.45, 6.7), (9.95, 6.7))
  box(10.0, y0, 12.5, y1, kind: "data", title: [pooled session])
  let rows = band(90, 30)
  sparkline(((10.15, 5.95), (12.35, y1 - 0.4)), rows.enumerate().map(((i, r)) => trace(r.map(v => v * 1.6 - 1.2 * i))))
  content((10.15, 5.9), anchor: "north-west", small[8 virtual electrodes · 0–315°])
  note((11.25, y0 - 0.08))[each / its active level · joints 0–1 \ train / test by subject \ #raw("build_dataset.py") (2)]

  // the two indexes
  arrow((12.55, 6.7), (13.05, 6.7))
  box(13.1, y0, 18.0, y1, kind: "result")
  content((14.35, y1 - 0.1), anchor: "north", small(fill: ink)[#raw("pretrain.parquet") · #calc.round(hours("pretrain")) h])
  content((16.75, y1 - 0.1), anchor: "north", small(fill: ink)[#raw("regression.parquet") · #calc.round(hours("regression")) h])
  bars(13.9, y1 - 0.52, 1.25, "pretrain", blue)
  bars(16.3, y1 - 0.52, 1.25, "regression", green)
  content((16.85, 6.25), anchor: "north", small[share p of the draws: \ setup, dataset by hours#super[0.5], \ subjects alike])
  content((14.35, y1 - 0.3), anchor: "north", small[every train session])
  content((16.75, y1 - 0.3), anchor: "north", small[with joints, train + test])
  })

  // b: learning
  row-label((0.3, 4.65), [b], [Learning: pretrain on all the EMG, then regress the joints], color: blue)
  let (b0, b1) = (1.05, 3.5)

  // pretraining
  line((14.35, y0 + 0.6 - 0.62), (14.35, 4.12), (3.95, 4.12), stroke: 0.6pt + muted)
  arrow((3.95, 4.12), (3.95, b1 + 0.03))
  line((16.75, y0 + 0.6 - 0.62), (16.75, 3.9), (12.9, 3.9), stroke: 0.6pt + muted)
  arrow((12.9, 3.9), (12.9, b1 + 0.03))
  box(0.4, b0, 4.2, b1, title: [pretraining (self-supervised)])
  let clean = band(90, 50)
  let corrupted = clean.enumerate().map(((i, r)) => r.enumerate().map(((t, v)) => if i == 2 or (t > 40 and t < 55) { 0 } else { v }))
  content((0.55, b1 - 0.4), anchor: "north-west", small[corrupted input])
  sparkline(((0.55, 1.5), (2.2, b1 - 0.55)), corrupted.enumerate().map(((i, r)) => trace(r.map(v => v * 1.6 - 1.2 * i), color: muted)))
  content((2.45, b1 - 0.4), anchor: "north-west", small[clean envelope])
  let env(r) = moving-rms(r, 6).map(v => calc.ln(1 + 8 * v))
  sparkline(((2.45, 1.5), (4.05, b1 - 0.55)), clean.enumerate().map(((i, r)) => trace(env(r).map(v => v - 0.9 * i), color: orange)))
  note((2.3, 1.43))[predict it now, +50, +100, +200 ms]
  note((2.3, b0 - 0.08))[channels and spans zeroed, gain, noise \ #raw("pretrain.py") → front-end + S5 weights]

  // the model
  arrow((4.25, 2.3), (4.85, 2.3), label: [init])
  let parts = (([SpatialConv], "data"), ([S5Block × 2], "data"), ([norm · linear head], "step"))
  let (mx, mw, mg) = (4.9, 1.8, 0.25)
  for (i, (body, kind)) in parts.enumerate() {
    let x = mx + i * (mw + mg)
    rect((x, 1.95), (x + mw, 2.65), radius: 0.06, fill: kinds.at(kind).fill, stroke: 0.6pt + blue)
    content((x + mw / 2, 2.3), text(size: 6.5pt, body))
    if i > 0 { arrow((x - mg + 0.03, 2.3), (x - 0.03, 2.3)) }
  }
  note((mx + mw + mg / 2, 1.88))[pretrained, then fine-tuned]
  note((mx + 2.5 * mw + 2 * mg, 1.88))[new: 128 → 22 joints]
  note((mx + 1.5 * mw + mg, 3.05), anchor: "south")[EMG 200 Hz → joints 100 Hz, causal]

  // training
  let tx = mx + 3 * mw + 2 * mg
  arrow((tx + 0.03, 2.3), (11.25, 2.3))
  box(11.3, b0, 14.5, b1, title: [regression])
  rect((11.45, 1.5), (11.7, b1 - 0.45), fill: rgb("#efeeea"), stroke: none)
  content((11.575, 1.45), anchor: "north", small[burn-in])
  sparkline(((11.45, 1.5), (14.35, b1 - 0.45)), (trace(joint, color: ink), trace(guess, color: orange)))
  note((12.9, b0 - 0.08))[8 s windows drawn by p, masked MSE \ best epoch by val finger r · #raw("train.py")]

  // test
  arrow((14.55, 2.3), (15.05, 2.3))
  box(15.1, b0, 18.0, b1, kind: "result", title: [test])
  content((16.55, 2.25), align(center, text(size: 6.5pt)[
    whole recordings, streamed \
    r and RMSE (deg) per joint \
    per subject, dataset, \
    intact vs amputee
  ]))
  note((16.55, b0 - 0.08))[20 % of each dataset's subjects \ + NinaPro DB8 s11 (amputee)]
  note((8.3, 4.15), anchor: "south")[EMG only]
  note((14.83, 3.85))[with joints]
})
