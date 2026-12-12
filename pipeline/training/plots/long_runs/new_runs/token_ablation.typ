// Image-token ablation: 10k, 3:1 data, final test of the best model (300 test samples).
// 256: the main runs (same as test_results.typ, 10k rows).
// mean:   projector/two_layer_mlp_new.py = old MLP, then 2D average pooling of the
//         16x16 patch grid to 16x8, 8x8, 4x4 (count300_3to1_data/run_tokens.out).
// concat: projector/two_layer_mlp_new_shuffle.py = neighbouring patches concatenated
//         (1x2, 2x2, 4x4) before the MLP (count300_3to1_data/run_shuffle.out).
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
        [Model], [Tokens], [Merge], [Test loss], [Image gap], [Judge acc.], [Judge cov.],
      ),
      table.hline(stroke: 0.4pt),
      table.cell(rowspan: 7)[Mimir], [256], [none], [*1.453*], [*+1.035*], [*6.86*], [*7.03*],
      table.cell(rowspan: 2)[128], [mean], [1.710], [+0.187], [5.36], [5.45],
      [concat], [1.553], [+0.837], [6.60], [6.78],
      table.cell(rowspan: 2)[64], [mean], [1.686], [+0.145], [5.25], [5.34],
      [concat], [1.631], [+0.944], [6.37], [6.58],
      table.cell(rowspan: 2)[16], [mean], [1.681], [+0.260], [5.48], [5.60],
      [concat], [1.733], [+0.742], [6.14], [6.29],
      table.hline(stroke: 0.2pt + luma(200)),
      table.cell(rowspan: 7)[HRM], [256], [none], [*3.020*], [*+0.699*], [*5.21*], [*5.43*],
      table.cell(rowspan: 2)[128], [mean], [3.267], [+0.143], [3.90], [4.06],
      [concat], [3.116], [+0.658], [4.95], [5.18],
      table.cell(rowspan: 2)[64], [mean], [3.324], [+0.092], [4.44], [4.59],
      [concat], [3.151], [+0.632], [4.86], [5.08],
      table.cell(rowspan: 2)[16], [mean], [3.386], [+0.107], [4.71], [4.82],
      [concat], [3.177], [+0.440], [4.57], [4.88],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [Number of image tokens, 10k samples, 3:1 data. Fewer tokens are made by
    merging neighbouring patches of the 16×16 grid, either by averaging them (mean) or by
    concatenating them before the projector (concat). Image gap is the
    increase in test loss when each sample gets another sample's image. Judge scores are
    1–10. Bold marks the best per model.],
) <token-ablation>
