// Judge accuracy (Acc.) and coverage (Cov.), 1-10, on the 300-sample test set (100 per task),
// Mimir, 256 image tokens. From task_scores.csv (task_breakdown.py); regenerate with the
// snippet in this session rather than editing numbers by hand.
#let delta(s) = text(
  fill: if s.starts-with("+") { rgb("#15803d") } else if s.starts-with("−") { rgb("#b91c1c") } else { luma(120) }, s)

#figure(
  {
    set text(number-type: "lining", number-width: "tabular")
    table(
      columns: 9,
      align: (left,) + (right,) * 8,
      stroke: none,
      inset: (x: 5pt, y: 4.5pt),
      column-gutter: (0pt, 0pt, 12pt, 0pt, 12pt, 0pt, 12pt, 0pt),
      table.hline(),
      table.header(
        [], table.cell(colspan: 2, align: center)[*1k*], table.cell(colspan: 2, align: center)[*3k*], table.cell(colspan: 2, align: center)[*6k*], table.cell(colspan: 2, align: center)[*10k*],
        table.hline(start: 1, end: 3, stroke: 0.4pt), table.hline(start: 3, end: 5, stroke: 0.4pt), table.hline(start: 5, end: 7, stroke: 0.4pt), table.hline(start: 7, end: 9, stroke: 0.4pt),
        [*Training mix*], [Acc.], [Cov.], [Acc.], [Cov.], [Acc.], [Cov.], [Acc.], [Cov.],
      ),
      table.hline(stroke: 0.5pt),
      [Even (33/33/33)], [*5.38*], [#text(fill: luma(130))[5.36]], [*5.64*], [#text(fill: luma(130))[5.67]], [5.53], [#text(fill: luma(130))[5.59]], [6.53], [#text(fill: luma(130))[6.73]],
      [Balanced (60/10/30)], [4.86], [#text(fill: luma(130))[4.85]], [5.33], [#text(fill: luma(130))[5.43]], [6.15], [#text(fill: luma(130))[6.33]], [6.79], [#text(fill: luma(130))[6.99]],
      [Count fixed, rest 2:1], [5.08], [#text(fill: luma(130))[5.04]], [5.30], [#text(fill: luma(130))[5.36]], [*6.62*], [#text(fill: luma(130))[6.73]], [6.73], [#text(fill: luma(130))[6.85]],
      [Count fixed, rest 3:1], [4.36], [#text(fill: luma(130))[4.40]], [5.23], [#text(fill: luma(130))[5.29]], [6.47], [#text(fill: luma(130))[6.75]], [*6.86*], [#text(fill: luma(130))[7.03]],
      table.hline(),
    )
  },
  caption: [Mean judge accuracy and coverage (1–10) on the test set for each training mix and size. Bold marks the best mix for each size.],
) <tab:mix-sizes>

  #figure(
    {
      set text(number-type: "lining", number-width: "tabular")
      table(
        columns: 9,
        align: (left,) + (right,) * 8,
        stroke: none,
        inset: (x: 5pt, y: 4.5pt),
        column-gutter: (0pt, 0pt, 12pt, 0pt, 12pt, 0pt, 12pt, 0pt),
        table.hline(),
        table.header(
          [], table.cell(colspan: 2, align: center)[*Caption*], table.cell(colspan: 2, align: center)[*Count*], table.cell(colspan: 2, align: center)[*QA*], table.cell(colspan: 2, align: center)[*Mean*],
          table.hline(start: 1, end: 3, stroke: 0.4pt), table.hline(start: 3, end: 5, stroke: 0.4pt), table.hline(start: 5, end: 7, stroke: 0.4pt), table.hline(start: 7, end: 9, stroke: 0.4pt),
          [*Training mix*], [Acc.], [Cov.], [Acc.], [Cov.], [Acc.], [Cov.], [Acc.], [Cov.],
        ),
        table.hline(stroke: 0.5pt),
        [Even (33/33/33)], [3.80], [#text(fill: luma(130))[4.23]], [9.73], [#text(fill: luma(130))[9.63]], [6.07], [#text(fill: luma(130))[6.32]], [6.53], [#text(fill: luma(130))[6.73]],
        table.hline(stroke: 0.3pt),
        [Balanced (60/10/30)], [#delta("+0.42")], [#delta("+0.51")], [#delta("−0.13")], [#delta("−0.19")], [#delta("+0.47")], [#delta("+0.48")], [#delta("+0.25")], [#delta("+0.27")],
        [Count fixed, rest 2:1], [#delta("+0.88")], [#delta("+0.89")], [#delta("−0.33")], [#delta("−0.46")], [#delta("+0.05")], [#delta("−0.05")], [#delta("+0.20")], [#delta("+0.13")],
        [Count fixed, rest 3:1], [#delta("+0.78")], [#delta("+0.85")], [#delta("−0.24")], [#delta("−0.32")], [#delta("+0.43")], [#delta("+0.37")], [#delta("+0.32")], [#delta("+0.30")],
        table.hline(),
      )
    },
    caption: [Judge accuracy and coverage (1–10) per task at 10k training samples. The even split shows absolute scores; the other mixes show the difference from it.],
  ) <tab:mix-tasks>
