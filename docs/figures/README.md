# Figures

Three scenes with a Sentinel-2 overpass: 2023-07-05 11:17, 2023-07-23 11:27 and 2023-09-23 11:17 UTC.
Each volume is 5 × 5 × 4 km. VIP-CT uses the 0.15 g/m³ floor unless the name says otherwise.

| Folder | Content |
|---|---|
| `lwc_comparison/` | Cloud4D, VIP-CT and FM-R side by side. `*_with_raw.png` adds VIP-CT without a floor. |
| `satellite_comparison/` | renders without display enhancement, and footprints against the Sentinel-2 cloud mask |
| `vipct_thresholds/` | VIP-CT at floors 0.05, 0.075, 0.10, 0.15 and 0.20 g/m³ |
| `previews/` | reduced JPEG copies used in the main README |

Every panel is also stored on its own in the `single/` folder of each set.

| Panel | Meaning |
|---|---|
| `render` | view from the Sentinel-2 direction, north up; thin cloud brightened for display; cyan outline = LWC > 0 along the viewing ray |
| `clean` | the same image without the outline |
| `physical` (in `satellite_comparison/`: `render`) | Cycles render without the display enhancement |
| `footprint` | model footprint (LWC > 0) and Sentinel-2 cloud mask (scene classes 8 and 9) inside the common comparison area |
| `agreement` | overlap, missed and extra cloud against the same mask |
| `volume` | oblique 3D view, same opacity and lighting for all models |
| `top`, `side` | maximum LWC along z and along y |
| `section` | vertical slice at y = +12.5 m |

`top`, `side` and `section` show the stored LWC values on one fixed colour scale. The enhanced and oblique views are
illustrations: brightness there is not a measure of LWC.

CSV files: `coverage.csv` (cloud coverage and water mass per scene), `footprint_scores.csv` (Dice), `by_scene.csv`,
`satellite_means.csv` and `les_validation.csv` (threshold sweep).

Contains modified Copernicus Sentinel data [2023].
