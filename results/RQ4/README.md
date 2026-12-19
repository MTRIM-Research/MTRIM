# RQ4 · Transfer to real observations

This evaluation asks whether rewriting and visual intervention help localize a retained target on images from an SO-101 setup. A fixed front camera and a wrist camera observed the same pair of objects. We exchanged the positions of a green and a yellow box between layouts A and B. For each of 25 paired captures per layout we tested both color requests. The 100 decisions per configuration reuse 50 captures.

The real-image version uses the frozen language adapter and [two camera-specific heads](../../method/real/) adapted to the new objects. Eight development photographs provided the source for 1,600 augmented examples per view. Seven additional photographs served for validation. The real-image evaluation makes no motion, contact, lifting or placement measurements.

## Scoring

For each model we used the original dialogue and photographs (`dialogue`), a single rewritten command and the original photographs (`rewrite`), or the rewritten command and processed photographs (`mtrim`). Each view is queried separately. The models are [MolmoAct2-SO100_101](https://huggingface.co/allenai/MolmoAct2-SO100_101/tree/152569fe57914d97be91055800035f54e250d009) and [Embodied-R1.5](https://huggingface.co/IffYuan/Embodied-R1.5/tree/c6765aae9ff10325b1764d45b8682e6cccaacad8).

[points.csv](records/points.csv) holds the 1,200 single-view predictions, prompts, decoder prefixes and continuations, pixel coordinates, checksums and recorded labels. [point_cost.csv](records/point_cost.csv) records the model revisions and run costs. See the [camera archive](../../replication/real/) for the 100 original evaluation photographs, paired frame index, processed pixels and masks. The separate [development manifest](../../replication/real/development.csv) indexes eight training and seven validation photographs. The recorded points and [reference polygons](../../analysis/reference.py) suffice to recompute the results.

1. [Decode](../../analysis/readout.py) the point from each recorded response and check the pixel coordinates.
2. [Score](../../analysis/pointing.py) the point against the reference region for that view and layout. `G` denotes green and `Y` yellow. A hit requires the requested object. A point on the other box counts as `other`. A point on neither box is background.
3. Join the front and wrist predictions. `both` requires two hits. `wrong` means at least one point lies on the other box. Every remaining failure is `background_only`. The three categories sum to 100 per model and configuration.
4. Recheck both hits after eroding or dilating the target by a five-pixel radius with an 11-by-11 elliptical kernel. `both_goals_per_pair` counts image pairs for which the two different color requests each yielded two hits.

[decisions.csv](decisions.csv) holds the 600 joined decisions. [summary.csv](summary.csv) reports counts by model, input, camera, layout and requested color. MolmoAct2 improved from 0 to 50 dual hits per 100 under MTRIM. Its remaining 50 decisions had a background miss. Embodied-R1.5 hit both views in all 100 decisions under each input condition. These measurements cover two layouts and the two adapted object classes.
