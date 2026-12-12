// Token ablation, Mimir vs HRM per token count. 10k, 3:1 data, best model, 300 test samples.
// 256: main runs (test_results.typ, 10k rows).
// 128/64/16: projector/two_layer_mlp_new_shuffle.py: neighbouring patches concatenated before the MLP (run_shuffle.out).
// Absolute losses are not comparable across models (different tokenizers).

#figure(
  {
    set text(number-type: "lining", number-width: "tabular")
    table(
      columns: 7,
      align: (left, right, left) + (right,) * 4,
      stroke: none,
      table.hline(stroke: 0.8pt),
      table.header(
        [], [Tokens], [Model], [Test loss], [Image gap], [Judge acc.], [Judge cov.],
      ),
      table.hline(stroke: 0.4pt),
      table.cell(rowspan: 2)[Baseline \ (no merging)], table.cell(rowspan: 2)[256], [Mimir], [1.453], [+1.035], [*6.86*], [*7.03*],
      [HRM], [3.020], [+0.699], [5.21], [5.43],
      table.hline(stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 6)[Concatenated], table.cell(rowspan: 2)[128], [Mimir], [1.553], [+0.837], [*6.60*], [*6.78*],
      [HRM], [3.116], [+0.658], [4.95], [5.18],
      table.hline(start: 1, stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 2)[64], [Mimir], [1.631], [+0.944], [*6.37*], [*6.58*],
      [HRM], [3.151], [+0.632], [4.86], [5.08],
      table.hline(start: 1, stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 2)[16], [Mimir], [1.733], [+0.742], [*6.14*], [*6.29*],
      [HRM], [3.177], [+0.440], [4.57], [4.88],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [Mimir and HRM with fewer image tokens, made by concatenating neighbouring patches of the 16×16 grid before the projector (10k samples,
    3:1 data). The 256-token baseline is the unchanged projector, with no patches merged. Image gap is the increase in test loss when each sample gets another
    sample's image. Judge scores are 1–10; bold marks the better model per token count.
    Losses are not comparable between the models, as they use different tokenizers.],
) <token-concat>
