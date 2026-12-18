// Training and validation loss vs. training size. Same runs as data_size.typ:
// Mimir, even split (33/33/33), 256 image tokens, 5 epochs (model_saves/256-tokens_best/logs).
// 1k = log_20261128-041022, 3k = -030242, 6k = -012111, 10k = log_20261127-225109
// (log_20261127-224544 is an aborted start). Train loss = mean of the logged step
// averages in epoch 5; val loss = best epoch (the saved, tested model).
#figure(
  {
    set text(number-type: "lining", number-width: "tabular")
    table(
      columns: 4,
      align: (left,) + (right,) * 3,
      stroke: none,
      inset: (x: 10pt, y: 4.5pt),
      table.hline(stroke: 0.8pt),
      table.header([*Samples*], [*Train loss*], [*Val loss*], [*Best epoch*]),
      table.hline(stroke: 0.4pt),
      [1k],  [1.673], [2.084], [4],
      [3k],  [1.651], [2.009], [3],
      [6k],  [1.661], [1.951], [2],
      [10k], [1.561], [1.893], [3],
      table.hline(stroke: 0.8pt),
    )
  },
  caption: [Mimir's training loss (mean over the last epoch) and lowest validation loss for
    each training size, with the training data split evenly between the three tasks.
    The model from the best epoch is the one tested.],
) <tab:data-size-loss>
