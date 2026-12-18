

if PROJECTOR == "new":
    from projector.two_layer_mlp_new import MLP              # out_tokens tokens
elif PROJECTOR == "shuffle_16":
    from projector.two_layer_mlp_unshuffle_16 import MLP     # 16 tokens
elif PROJECTOR == "shuffle_64":
    from projector.two_layer_mlp_unshuffle_64 import MLP     # 64 tokens
else:
    from projector.two_layer_mlp_old import MLP              # 256 tokens
from pipeline.training.judge import judge_val
