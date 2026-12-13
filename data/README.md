# Dataset storage

Download datasets from their official source pages and keep raw data outside Git whenever possible. Recommended layout: data/raw/phenobench, data/raw/sorghum, data/raw/ewis1, data/raw/weedmap and data/processed.

Manifests require image_path, mask_path, source_id and split. source_id must denote original capture image / flight / orthomosaic, not an artificial patch identifier. Split source groups before tiling. Inspect mask unique values and image-mask overlays before training. Do not infer undocumented mappings.
