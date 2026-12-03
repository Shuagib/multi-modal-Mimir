// Training loss per epoch (mean of the logged step averages), 3:1 data, 256 image tokens.
// From the log csvs listed in hrm_vs_mimir.LOGS. All 5 epochs exist for both models.
// Absolute losses are not comparable across models (different tokenizers); the drop is.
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
      table.cell(rowspan: 2)[1k], [Mimir], [2.531], [2.251], [2.125], [2.070], [2.014], [−20.4%],
      [HRM], [3.152], [2.795], [2.739], [2.625], [2.542], [−19.4%],
      table.hline(stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 2)[3k], [Mimir], [2.530], [2.342], [2.234], [2.167], [2.136], [−15.6%],
      [HRM], [2.577], [2.416], [2.361], [2.332], [2.307], [−10.5%],
      table.hline(stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 2)[6k], [Mimir], [2.491], [2.295], [2.176], [2.119], [2.082], [−16.4%],
      [HRM], [2.474], [2.335], [2.267], [2.244], [2.220], [−10.3%],
      table.hline(stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 2)[10k], [Mimir], [2.437], [2.221], [2.095], [2.022], [1.986], [−18.5%],
      [HRM], [2.408], [2.255], [2.187], [2.146], [2.106], [−12.5%],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [Mean training loss per epoch. Drop is from epoch 1 to epoch 5. Absolute values are
    not comparable between the models, as they use different tokenizers.],
) <tab:train-loss>
