// Final test of the best (saved) model, 300 test samples, 3:1 data, 256 image tokens.
// Mimir: printed by train.py (count300_3to1_data/run_everything.out, run_small.out on UCloud).
// HRM: finish_runs.py, reloaded from the saved checkpoint (finish_hrm_*.out on UCloud).
// Absolute losses are not comparable across models (different tokenizers).
#figure(
  {
    set text(number-type: "lining", number-width: "tabular")
    table(
      columns: 6,
      align: (left, left) + (right,) * 4,
      stroke: none,
      inset: (x: 8pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      table.header(
        [Samples], [Model], [Test loss], [Image gap], [Judge acc.], [Judge cov.],
      ),
      table.hline(stroke: 0.4pt),
      table.cell(rowspan: 2)[1k], [Mimir], [1.831], [+0.001], [*4.36*], [*4.40*],
      [HRM], [3.294], [+0.448], [3.75], [3.94],
      table.hline(stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 2)[3k], [Mimir], [1.704], [+0.227], [*5.23*], [*5.29*],
      [HRM], [3.152], [+0.561], [4.13], [4.40],
      table.hline(stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 2)[6k], [Mimir], [1.537], [+0.872], [*6.47*], [*6.75*],
      [HRM], [3.079], [+0.653], [4.42], [4.71],
      table.hline(stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 2)[10k], [Mimir], [1.453], [+1.035], [*6.86*], [*7.03*],
      [HRM], [3.020], [+0.699], [5.21], [5.43],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [Test results of the best model per run (300 test samples). Image gap is the
    increase in test loss when each sample gets another sample's image. Judge scores are
    1–10. Losses are not comparable between the models, as they use different tokenizers.],
) <tab:test-results>
