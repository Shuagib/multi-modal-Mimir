// Validation loss per epoch, 3:1 data, 256 image tokens. From the log csvs
// (hrm_vs_mimir.val_per_epoch). Best epoch in bold (= the saved, tested model).
// HRM epoch 5: the run crashed after training, its epoch-5 value came from a reload and is left out.
// Qwen3-4B: log_20261203-120256 (10k), -133438 (6k), log_20261206-202550 (3k), -210435 (1k).
// Absolute losses are not comparable across models (different tokenizers); the drop is.
#let na = text(fill: luma(150))[–]

#figure(
  {
    set text(number-type: "lining", number-width: "tabular")
    table(
      columns: 8,
      align: (left, left) + (right,) * 6,
      stroke: none,
      inset: (x: 8pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      table.header(
        [Samples], [Model], [Ep. 1], [Ep. 2], [Ep. 3], [Ep. 4], [Ep. 5], [Drop],
      ),
      table.hline(stroke: 0.4pt),
      table.cell(rowspan: 3)[1k], [Mimir], [2.161], [*2.124*], [2.137], [2.145], [2.133], [−1.7%],
      [HRM], [2.952], [2.888], [2.828], [*2.819*], na, [−4.5%],
      [Qwen3-4B], [1.886], [*1.861*], [1.905], [1.948], [1.986], [−1.3%],
      table.hline(stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 3)[3k], [Mimir], [2.080], [2.043], [2.030], [2.055], [*1.997*], [−4.0%],
      [HRM], [2.828], [2.765], [2.688], [*2.679*], na, [−5.3%],
      [Qwen3-4B], [1.869], [*1.773*], [1.837], [1.870], [1.883], [−5.1%],
      table.hline(stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 3)[6k], [Mimir], [1.995], [1.906], [1.942], [*1.904*], [1.912], [−4.6%],
      [HRM], [2.764], [2.682], [*2.629*], [2.678], na, [−4.9%],
      [Qwen3-4B], [1.750], [*1.706*], [1.707], [1.743], [1.757], [−2.5%],
      table.hline(stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 3)[10k], [Mimir], [1.923], [1.837], [*1.821*], [1.833], [1.827], [−5.3%],
      [HRM], [2.683], [2.631], [*2.561*], [2.578], na, [−4.5%],
      [Qwen3-4B], [1.710], [1.640], [*1.637*], [1.670], [1.673], [−4.3%],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [Validation loss per epoch; the best epoch (bold) is the saved and tested model.
    Drop is from epoch 1 to the best epoch. Absolute values are not comparable between the
    models, as they use different tokenizers.],
) <tab:loss-drop>
