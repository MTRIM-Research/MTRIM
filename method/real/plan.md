# Adaptation for real observations

The two target classes are yellow and green boxes. Keep the original 19-class front and wrist networks fixed. An additional head per view consumes image features and color to separate the two boxes from background. Development uses annotated foreground polygons, empty backgrounds and geometric and photometric augmentation. Use the development split in labels21.py for fitting and its separate validation split for checkpoint selection. Exclude the two evaluation layouts from those development images.

Use the selected heads on paired external and wrist RGB observations. Only the front and wrist image transforms and the frozen language adapter run in this evaluation. The point predictors do not receive reference polygons. Score one point per camera after decoding. No physical commands are sent.
