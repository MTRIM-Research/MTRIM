# Text supervision

The training split contains 2,000 tasks. For each task, pair the canonical switch and rejection with a second pair of replies. Pair members stay adjacent in the training order. The target instruction is the corresponding direct command from the task. The loss covers the answer and its end token.

The language adapter uses rank 8 and scale 2 on the query, key, value and output projections in all 24 layers. The optimizer is AdamW with weight decay 0.01, peak learning rate 0.00035, 12 warmup steps, cosine decay to 15% and gradient norm clipping at 1. The training seed is 173. A batch of 24 sequences over four epochs gives 1,336 updates.

For each epoch, greedily decode up to 48 new tokens for each of 400 validation conversations. Select by exact matches on pairs of canonical replies, then on pairs of held-out replies, then on canonical rejections and finally all examples. Break ties in favor of the earlier epoch. Freeze the selected adapter before decoding the 100 test dialogues. No fallback substitutes the first instruction for a failed rewrite.
