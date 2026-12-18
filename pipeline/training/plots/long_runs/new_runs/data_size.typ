// Judge accuracy (1-10) per task vs. training size. Mimir, even split (33/33/33),
// 256 image tokens, 100 test samples per task. From task_scores.csv (proj = 256).
// Mean matches the "Even" row of task_splits.typ.
#figure(
  {
    set text(number-type: "lining", number-width: "tabular")
    table(
      columns: 5,
      align: (left,) + (right,) * 4,
      stroke: none,
      inset: (x: 10pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      table.header([*Samples*], [*Caption*], [*Count*], [*QA*], [*Mean*]),
      table.hline(stroke: 0.4pt),
      [1k],  [1.92], [8.57], [5.66], [5.38],
      [3k],  [2.12], [9.12], [5.67], [5.64],
      [6k],  [2.11], [9.16], [5.31], [5.53],
      [10k], [3.80], [9.73], [6.07], [6.53],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [Mimir's judge accuracy (1–10) on the test set for each training size,
    with the training data split evenly between the three tasks.],
) <tab:data-size>
