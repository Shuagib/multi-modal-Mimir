// Wall-clock training time, 5 epochs, 3:1 data (count 300, rest 3:1), 256 image tokens.
// Mimir: log csv start (file name) -> last write. HRM: start of the run -> start of the next run
// (test crashed immediately), 1k: start -> last write of run_hrm.out.
#figure(
  table(
    columns: (auto, 1fr, 1fr),
    align: (left, right, right),
    stroke: none,
    inset: (x: 10pt, y: 6pt),
    table.hline(),
    table.header([*Training samples*], [*Mimir*], [*HRM*]),
    table.hline(stroke: 0.5pt),
    [1k],  [20 min],     [16 min],
    [3k],  [45 min],     [33 min],
    [6k],  [1 h 17 min], [57 min],
    [10k], [2 h 06 min], [1 h 32 min],
    table.hline(),
  ),
  caption: [Wall-clock training time for 5 epochs on the 3:1 data mix, including
    validation and image-gap evaluation after each epoch.],
) <tab:training-time>
