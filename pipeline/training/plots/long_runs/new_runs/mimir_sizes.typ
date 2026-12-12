// Mimir, training-set size: 3:1 data, 256 image tokens, final test of the best model
// (300 test samples). Same numbers as the Mimir rows of test_results.typ.

#figure(
  {
    set text(number-type: "lining", number-width: "tabular")
    table(
      columns: 5,
      align: (right,) * 5,
      stroke: none,
      table.hline(stroke: 0.8pt),
      table.header(
        [Samples], [Test loss], [Image gap], [Judge acc.], [Judge cov.],
      ),
      table.hline(stroke: 0.4pt),
      [1k], [1.831], [+0.001], [4.36], [4.40],
      [3k], [1.704], [+0.227], [5.23], [5.29],
      [6k], [1.537], [+0.872], [6.47], [6.75],
      [10k], [*1.453*], [*+1.035*], [*6.86*], [*7.03*],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [Mimir trained on 1k–10k samples (3:1 data, 256 image tokens). Image gap is the
    increase in test loss when each sample gets another sample's image. Judge scores are
    1–10. Bold marks the best value per column.],
) <mimir-sizes>
