# Public datasets and roles

| Dataset | Task | Role | License |
|---|---|---|---|
| [PhenoBench v1.1.0](https://www.phenobench.org/dataset.html) | RGB pixel segmentation | Primary benchmark; official page lists 1,407 train and 772 validation images at 1024² | Current official web page says CC BY-SA 4.0; bundled ZIP README has also been reported as CC BY-NC-SA 4.0. Clarify with authors before commercial use.
| [SorghumWeedDataset](https://data.mendeley.com/datasets/y9bmtf4xmr/1) | RGB pixel segmentation | External crop / Indian-field transfer; 252 original images; 5,555 segments are derived annotations | CC BY 4.0 |
| [EWIS1](https://data.mendeley.com/datasets/6j5pxgf437/1) | RGB pixel segmentation | External maize/sorghum flight validation; 88 manually annotated images | CC BY 4.0 |
| [CWF788](https://huggingface.co/datasets/Project-AgML/CWF788_weed_segmentation) | RGB pixel segmentation | 788 images, official train/val/test metadata preserved, MIT license | Label IDs must be inspected in raw masks before explicit mapping. |
| [WeedMap](https://projects.asl.ethz.ch/datasets/weedmap-2018/) | Multispectral semantic mapping | Cross-sensor study; 18,746 tiled images reported by official page | ETH record states non-commercial use permitted |
| [DeepWeeds](https://github.com/AlexOlsen/DeepWeeds) | 9-class classification | Optional separate classification benchmark only | HF mirror lists CC BY 4.0 |

**Core four RGB segmentation benchmarks for this project:** PhenoBench, SorghumWeedDataset, EWIS1 and CWF788. WeedMap is a separately labelled multispectral option with non-commercial restrictions; DeepWeeds is a classification-only auxiliary dataset.\n\n## Label mapping
PhenoBench IDs: 0 background, 1 crop, 2 weed, 3 partial crop, 4 partial weed. Primary run maps 3 and 4 to ignore label 255; run merge (3→crop, 4→weed) as an ablation.
Sorghum IDs: 0 background, 1 sorghum/crop, 2 grass/weed, 3 broadleaf weed. Merge both weed categories into canonical class 2.
CWF788: inspect `mask_inspection.json`; the dataset card confirms paired `image`/`mask` columns and preserved train/val/test metadata, but its card does not specify pixel IDs. Use the HF exporter and explicit `harmonize_hf_manifest.py` mapping only after viewing the mask IDs and overlays.
EWIS1 masks: crop RGB (31,119,180), weed RGB (255,127,14), transparent background. Unknown visible colors must raise an error.
WeedMap indexed iMap: 0 background, 1 crop, 2 weed, 10000 ignore. Keep its multispectral channels in a separate model configuration.
DeepWeeds is image classification, not semantic segmentation; never combine its accuracy with segmentation metrics.

## Licensing

**PhenoBench licence discrepancy:** the current official dataset webpage states CC BY-SA 4.0, while an inspection of the bundled ZIP README has reported CC BY-NC-SA 4.0. Until the authors clarify which terms apply to the distributed archive, follow the more restrictive non-commercial interpretation and contact the authors before commercial use or redistribution.

No raw datasets are committed. Use `src/data/export_hf_dataset.py` for Sorghum and CWF788, then explicitly harmonise the exported masks. Respect attribution and share-alike conditions for PhenoBench. WeedMap's ETH Research Collection record says “In Copyright - Non-Commercial Use Permitted”; do not use it for commercial derivatives without permission. Code license and dataset licenses are independent.

## References
Weyler et al., PhenoBench, IEEE TPAMI 46(12), 9583–9594, 2024.
Justina & Thenmozhi, SorghumWeedDataset, Data in Brief 52, 109935, 2024.
Genze et al., EWIS1, Mendeley Data v1, 2026, DOI 10.17632/6j5pxgf437.1.
Li et al., Real-time crop recognition in transplanted fields with prominent weed growth: a visual-attention-based approach, IEEE Access 7, 185310–185321, 2019 (CWF788 source citation).
Sa et al., WeedMap, Remote Sensing 10(9), 1423, 2018.
Olsen et al., DeepWeeds, Scientific Reports 9, 2058, 2019.
