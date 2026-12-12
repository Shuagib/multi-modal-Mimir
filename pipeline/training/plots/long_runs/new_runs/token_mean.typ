// Token ablation, Mimir vs HRM per token count. 10k, 3:1 data, best model, 300 test samples.
// 256: main runs (test_results.typ, 10k rows).
// 128/64/16: projector/two_layer_mlp_new.py: old MLP, then 2D average pooling of the 16x16 grid (run_tokens.out).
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
      table.cell(rowspan: 6)[Mean-pooled], table.cell(rowspan: 2)[128], [Mimir], [1.710], [+0.187], [*5.36*], [*5.45*],
      [HRM], [3.267], [+0.143], [3.90], [4.06],
      table.hline(start: 1, stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 2)[64], [Mimir], [1.686], [+0.145], [*5.25*], [*5.34*],
      [HRM], [3.324], [+0.092], [4.44], [4.59],
      table.hline(start: 1, stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 2)[16], [Mimir], [1.681], [+0.260], [*5.48*], [*5.60*],
      [HRM], [3.386], [+0.107], [4.71], [4.82],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [Mimir and HRM with fewer image tokens, made by averaging neighbouring patches of the 16×16 grid after the projector (10k samples,
    3:1 data). The 256-token baseline is the unchanged projector, with no patches merged. Image gap is the increase in test loss when each sample gets another
    sample's image. Judge scores are 1–10; bold marks the better model per token count.
    Losses are not comparable between the models, as they use different tokenizers.],
) <token-mean>
