# FrameForge

[![Open in Colab](assets/colab-badge.svg)](https://colab.research.google.com/github/AlamandaCathartica/FrameForge/blob/main/GUI_FrameForge.ipynb)

A simple web interface for building **character datasets from anime videos**. It runs in Google Colab or on your own machine, and it keeps your whole workflow in one page: add your references, add your videos, extract, and clean up the result.

![FrameForge dataset tab](assets/gui-dataset.png)

## What it does

**Set up**
- Upload a few reference images of your character and one or more videos (`.mp4`, `.mkv`, `.avi`, `.webm`, `.mov`).
- Choose any combination of crop framings (whole character, half body, head), saving either the largest per character or every one.
- Sensible defaults for sharpness, minimum size, crop margin and output size, all editable.

**Extract**
- Every frame is read, frames showing the same drawing are grouped, and only the sharpest one of each group is used.
- Characters are detected and matched against your references, so other characters are filtered out.
- Images get a standard ratio (1:1, 3:4, 4:3, 2:3, 3:2, 9:16, 16:9), 800 px or more on the short side and up to 2048 px on the long side.
- After extracting and deleting what you don't want, open **Upscale image** and press **Upscale and resize**. Small crops are upscaled with 2xNomosUni or 4xTextures GTAV, in 512 px tiles.
- Progress bar, live log and a **Stop** button.

**Clean up**
- Browse the results in **Dataset** and download everything as a ZIP.
- In **Sort by similarity**, look-alikes are grouped with CLIP and the sharpest is pre-ticked. Tap the ones to keep; the rest move to `FrameForge/trash`.

## How to use it

1. Open the Colab link at the top and choose a **GPU** runtime.
2. Run the cell, allow access to Google Drive, and open the private link it prints.
3. Add your reference images and videos. For large videos, copy them into `FrameForge/videos` on your Google Drive instead.
4. Press **Start**. Your images are saved in `FrameForge/dataset`.
5. Delete the look-alikes, then download the ZIP.

You do not need to upload any code. It is downloaded automatically each time you run the cell, and the link is protected by a private token. The detection and matching models download on first use.

## Run it locally

```
pip install -r requirements.txt
python gui/frameforge_gui.py
```

Then open `http://127.0.0.1:7860`. Files are kept in `~/FrameForge` (change it with `--root`). To look around without any models, run `python gui/frameforge_gui.py --demo`, which simulates an extraction (add any reference image and video first).

## Credits and license

Character detection, matching (CCIP) come from [dghs-imgutils](https://github.com/deepghs/imgutils). Upscaling uses [image_gen_aux](https://github.com/asomoza/image_gen_aux) with [Phips](https://github.com/Phhofm/models) models. The server layout is reused from [EasyTrainer](https://github.com/AlamandaCathartica/EasyTrainer). Released under the GNU General Public License v3.0.
