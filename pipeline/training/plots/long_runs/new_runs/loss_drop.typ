// Validation loss per epoch, 3:1 data, 256 image tokens. From the log csvs
// (hrm_vs_mimir.val_per_epoch). Best epoch in bold (= the saved, tested model).
// HRM epoch 5: the run crashed after training, its epoch-5 value came from a reload and is left out.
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
      table.cell(rowspan: 2)[1k], [Mimir], [2.161], [*2.124*], [2.137], [2.145], [2.133], [−1.7%],
      [HRM], [2.952], [2.888], [2.828], [*2.819*], na, [−4.5%],
      table.hline(stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 2)[3k], [Mimir], [2.080], [2.043], [2.030], [2.055], [*1.997*], [−4.0%],
      [HRM], [2.828], [2.765], [2.688], [*2.679*], na, [−5.3%],
      table.hline(stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 2)[6k], [Mimir], [1.995], [1.906], [1.942], [*1.904*], [1.912], [−4.6%],
      [HRM], [2.764], [2.682], [*2.629*], [2.678], na, [−4.9%],
      table.hline(stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 2)[10k], [Mimir], [1.923], [1.837], [*1.821*], [1.833], [1.827], [−5.3%],
      [HRM], [2.683], [2.631], [*2.561*], [2.578], na, [−4.5%],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [Validation loss per epoch; the best epoch (bold) is the saved and tested model.
    Drop is from epoch 1 to the best epoch. Absolute values are not comparable between the
    models, as they use different tokenizers.],
) <tab:loss-drop>
