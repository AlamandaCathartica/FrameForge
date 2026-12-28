# FrameForge

[![Open in Colab](assets/colab-badge.svg)](https://colab.research.google.com/github/AlamandaCathartica/FrameForge/blob/main/GUI_FrameForge.ipynb)

A simple web interface for building **character datasets from anime videos**. It runs in Google Colab or on your own machine, and it keeps your whole workflow in one page: add your references, add your videos, extract, and clean up the result.

![FrameForge dataset tab](assets/gui-dataset.png)

## What it does

**Set up**
- Upload a few reference images of your character and one or more videos (`.mp4`, `.mkv`, `.avi`, `.webm`, `.mov`).
- Choose the crop: any framing, whole character, half body or head only.
- Sensible defaults for sharpness, minimum size, crop margin and output size, all editable.

**Extract**
- Every frame is read, frames showing the same drawing are grouped, and only the sharpest one of each group is used.
- Characters are detected and matched against your references, so other characters are filtered out.
- Small crops can be upscaled automatically.
- Progress bar, live log and a **Stop** button.

**Clean up**
- Browse the results in the **Dataset** tab, delete the ones you don't want, and download everything as a ZIP.
- The **Duplicates** tab groups look-alike images and marks the sharpest. Keep it and delete the rest in one click. Nothing is removed until you say so.

![Duplicates tab](assets/gui-duplicates.png)

## How to use it

1. Open the Colab link at the top and choose a **GPU** runtime.
2. Run the cell, allow access to Google Drive, and open the private link it prints.
3. Add your reference images and videos. For large videos, copy them into `FrameForge/videos` on your Google Drive instead.
4. Press **Start**. Your images are saved in `FrameForge/dataset`.
5. Check the **Duplicates** tab, then download the ZIP.

You do not need to upload any code. It is downloaded automatically each time you run the cell, and the link is protected by a private token. The detection and matching models download on first use.

## Run it locally

```
pip install -r requirements.txt
python gui/frameforge_gui.py
```

Then open `http://127.0.0.1:7860`. Files are kept in `~/FrameForge` (change it with `--root`). To look around without any models, run `python gui/frameforge_gui.py --demo`, which simulates an extraction (add any reference image and video first).

## Credits and license

Character detection, matching (CCIP) and upscaling come from [dghs-imgutils](https://github.com/deepghs/imgutils). The server layout is reused from [EasyTrainer](https://github.com/AlamandaCathartica/EasyTrainer). Released under the GNU General Public License v3.0.
