# UJ AQA CricketVision sample frames

**These are not frames from scored clips.** The local `Videos.zip` holds 203 MP4 files that are all zero bytes,
so they are placeholders that can't be decoded. The real videos are only on the authors' Dropbox (linked in
`data/uj-aqa-cricketvision-main/uj-aqa-cricketvision-main/CricketVision_dataset_release/Readme.md`).

The six images here are the worked examples cut from the authors' scoring guideline (the WACV 2025 supplemental
PDF, pages 1, 2, 3, 5, 9 and 13). They show the camera angle that the annotators scored. They carry no
numeric score; each guideline page only shows a made-up example (Head 10, Shoulders 4, Hands 10, Hips 6,
Feet 10).

| File | Shot |
|------|------|
| guideline_p01_ff_off_drive.png | front-foot off drive |
| guideline_p02_ff_on_drive.png | front-foot on drive |
| guideline_p03_ff_square_drive.png | front-foot square drive |
| guideline_p05_ff_hook.png | front-foot hook |
| guideline_p09_ff_block_williamson.png | front-foot block (Kane Williamson) |
| guideline_p13_bf_cut.png | back-foot cut |

To get 3 high-scored and 3 low-scored frames, download the real videos. These clips are the extremes in the JSON
annotations (execution score = mean of the five 0–9 body-part values):

- Lowest (0.0): P1_V21 @ 1176.1 s (cut), P1_V25 @ 660.9 s (block), P1_V25 @ 1195.3 s (block)
- Highest (9.0): P7_V2 @ 502.8 s (glance), P7_V5 @ 201.7 s (block), P7_V9 @ 127.3 s (cut)

The images are broadcast TV frames whose copyright stays with the rights holders. They are for internal
evaluation notes only. Don't ship them in the app.
