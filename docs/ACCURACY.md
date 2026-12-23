# What has been measured, and what has not

| Metric | Result |
|--------|--------|
| Area in cm², A4 photos | median error 13.0%, 9 in 10 under 42%, over 24 holes (21 distinct photos), against a hand-drawn outline and sheet; 5.0% for the 6 rated holes up to 1.5 m away (6 photos); 20.2% for the other 18, which get no cost |
| Holes found in A4 photos | 26 of 48 (33 distinct photos), with 14 marks that match no labelled hole; 8 of 11 in photos from up to 1.5 m, 18 of 37 in the rest |
| Holes found at PothRGBD places held out from training | 163 of 177 (169 photos), 10 false marks; same camera as most training photos |
| Holes found in another person's phone photos | 226 of 552 (330 photos), 111 false marks; neither the camera nor the places were trained on |
| Outline alone, held-out PothRGBD places | median error 7.7% of its area, 9 in 10 under 29%, 163 holes |
| Bare road marked as a hole | 17 of 78 crops of held-out photos |
| Scale from an A4 sheet | median error 5.2% of the area, 29 distinct photos (29 of 29 found). The other 4 test photos have no usable sheet label; the app found a sheet in 2 of them |
| Volume from a true depth | median error 12%, 9 in 10 under 44%, 515 PothRGBD holes against the depth sensor, with the share below taken from the other half of the photos |
| Shape of a hole's floor | model against a depth sensor, 125 holes: median correlation (Pearson) 0.55, a plain bowl 0.68, so the 3D view uses half of each and calls it an estimate |
| YOLO validation mAP@50, mask | 0.748 (mAP@50-95: 0.510) for `pothole_outline_v2.pt`; 0.995 for the sheet in `reference_seg_v7.pt` |
| Road surface | Picked by the user. A classifier was tried and removed: the guess it showed was wrong on 53.9% of 323 asphalt potholes |
| Depth axis direction | 56 of 60 held-out PothRGBD photos agree that smaller depth values are farther away |
| CPU latency | median 1.0 s per 1280 px photo (1.8 s first photo), 7.0 s cold load of all three models; 12 runs over 4 photos on an Intel Core i5-13450HX, 2026-12-23 |
| Resident memory | 691 MB with all three models loaded, 1171 MB peak on a 1280 px photo (same runs) |
| A sheet partly covered inside the photo | not noticed: in a simulation a half-covered sheet doubled the area, and the hole still got a cost |
| Area against a tape measure | not measured |
| Cost against a real repair | not measured |

The hand-drawn outline is turned into cm² with the same road-plane method and lens as the app. None of the
A4 photos kept its lens data, so both sides assume 26 mm.
A mistake there does not show in the area figures.

With only 24 holes the median itself is uncertain: drawing them again at random gives 7% to 23%. The worst
two, 22% and 87%, are in one photo taken from 1 m (`Pothole_74`) whose road plane could not be read, so
the app gives them no cost. Two photos, `Pothole_87` and `Pothole_88`, show the same hole; leaving
one out moves the median to 12.2% or 13.8%. `Pothole_30` shows a place that is also in the training photos;
without it the median is 12.2%.

The A4 and PothRGBD rows come from `python scripts/evaluate_area.py`, with the per-hole and per-photo
tables committed in `docs/evaluation/`. The script needs the weights, which are not published yet, and the
data from [TRAINING.md](TRAINING.md); without them `python tests/test_metrics_csv.py` recomputes these rows from
the tables. The other rows were measured with scripts that are not in this repository. Repeated photographs across Roboflow exports are dropped when
two 16x16 average hashes differ in at most 20 bits (keeping the first sorted file per cluster), and
labelled holes are matched greedy one-to-one on box IoU >= 0.5. Switching between box IoU >= 0.5, mask
IoU >= 0.5 and the other export label of repeated photos moves the script's median between 12.4% and
13.0% and its 9-in-10 bound between 40.2% and 41.5%, which the table rounds up. A mark that overlaps its hole by less than half
counts as a hole not found, not as an area error, so the area figures say nothing about those. The other
person's photos come from a set whose licence is in doubt, so they were used to test and are not
published.

On an unfamiliar camera the app misses about 6 holes in 10. Check the photo, not only the list.

## Why the photo gives no depth

Until 2026-12-20 the app read a depth from Depth Anything V2: the road around the hole against the
deepest pixels inside it. Nothing took the road's slope out, so the camera's tilt read as depth.

| How the deepest point was found | Median error on 838 PothRGBD holes |
|---|---|
| As the app did it | 4.5 cm |
| With the road's slope removed | 1.6 cm |
| Calling every hole 3.7 cm deep | 1.6 cm |
| From the hole's width alone, no depth model | 0.9 cm |
| Width and depth model together | 0.8 cm |

On 49 holes it had outlined in real A4 photos, the app read a median 11.4 cm, and a flat road under the same outlines
reads 10.6 cm. An error of 1.6 to 1.9 cm, given here before 2026-12-20, was wrong: the sensor depth it was
compared with still had the same slope in it. `tests/test_no_photo_depth.py` fails if a depth from the
photo ever reaches the page again.

## How area and volume are calculated

1. A detected reference that reaches the photo's edge is refused before scaling, since a cut-off
   sheet would inflate every measurement. Otherwise, the four corners of the A4 sheet give
   the road plane (`cv2.solvePnP`, with the focal length from EXIF, or 26 mm when there is none).
2. The depth model is the second opinion: its slope over the road has to point the way the plane
   does. When the camera looks almost straight down, counting pixels still gives a class and cost.
   When the plane fails (missing corners or the depth model disagrees), the app counts pixels for
   a rough area only, with no class or cost.
3. The outline is laid on that plane to get its area, so a hole behind the sheet is not read as
   smaller than it is. On 2000 simulated photos counting pixels was off by a median 32%, the plane
   by 2.5%.
4. Past 1.5 m the app gives a rough area at most, with no class or cost. When the road plane is
   agreed, both the reference's distance and each hole's distance come from that plane; otherwise
   the photo falls back to the pixel-area distance estimate.
5. Volume is area x typed depth x 0.58, the share a hole fills in PothRGBD (median of 1005 holes).
6. Cost and damage class are for asphalt only. The cost is the smallest rectangle around the hole times the
   rate, with no extra margin. The default rate (Gresik 2025) includes an asphalt overlay and leaves out VAT, and it is
   used for a shallow hole too. Use it to choose which holes to inspect first, not for a budget (RAB).
7. The class comes from Pd 01-2016-B, Tabel 3, with the diameter of a circle of the same area; under 1.3 cm deep or
   10 cm across there is none. A hole over 75 cm across counts as its area divided by 0.5 m² (clause 9.15.2 b). The
   repair method is from the 1992 Bina Marga guide: levelling (P6) under 2 cm deep, patching (P5) from 2 cm.

Depth Anything V2 emits inverse depth, so a smaller value sits farther from the camera. The 3D view's
floor relies on it. Re-check the direction after any change to the depth model:

```bash
python scripts/probe_depth_convention.py --limit 12
```
