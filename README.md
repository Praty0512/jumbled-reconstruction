# 🎞️ Jumbled Video Reconstruction

This project reconstructs a **shuffled video sequence** back into its correct chronological order using **optical flow**, **SSIM (structural similarity)**, and **motion-based heuristics**.

It was created as part of the **TECDIA Project** to explore multiple visual reordering techniques — evolving from CNN-based feature matching to a stable hybrid SSIM + optical flow approach that achieved near-perfect reconstruction accuracy.

---

## 🧠 Overview

### Problem

Given a folder of shuffled video frames (e.g., extracted from a jumbled video), the task is to **reorder them back** into their original temporal sequence.

### Core Idea

We estimate the **temporal continuity** between every pair of frames using:

- **Optical Flow** → motion consistency
- **SSIM** → perceptual similarity
- **Centroid Motion** → frame-level object drift tracking  
  These signals are combined into a weighted similarity graph.  
  Then a **beam search** algorithm finds the most probable sequence.

---

## ⚙️ Features

✅ Automatically detects and corrects reversed motion direction  
✅ Handles missing or duplicated frames  
✅ Detects bad starting prefixes and fixes them  
✅ Repairs discontinuities in the final tail  
✅ Provides detailed diagnostics with SSIM plots and thumbnails

---

## 📂 Project Structure

```
TECDIA PROJECT/
│
├── jumbled-reconstruction/
│   ├── data/frames/                 # input frames (shuffled)
│   ├── ordered_flow_final/          # output ordered frames
│   ├── diagnostics/                 # continuity plots and contact sheets
│   ├── all_approaches/              # earlier attempts (ResNet, CLIP, basic SSIM)
│   ├── flow_ssim_reorder.py         # final refined algorithm
│   ├── extract_frames.py            # extract frames from input video
│   ├── diagnostics_worst.py         # continuity diagnostics tool
│   ├── requirements.txt
│   └── README.md
│
└── docs/
    └── Algorithm_Explanation.txt    # detailed writeup of all 4 approaches
```

---

## 🧩 Installation

Make sure you have **Python 3.9+** and `pip` installed.

```bash
git clone https://github.com/<yourusername>/jumbled-video-reconstruction.git
cd jumbled-video-reconstruction/jumbled-reconstruction
python -m venv .venv
.venv\Scripts\activate      # (Windows)
# or
source .venv/bin/activate   # (Mac/Linux)
pip install -r requirements.txt
```

Dependencies:

```
opencv-python
numpy
scikit-image
tqdm
matplotlib
```

---

## ▶️ How to Use

### 1️⃣ Extract frames from your input video

```bash
python extract_frames.py
```

This saves frames to `data/frames/`.

---

### 2️⃣ Run the reconstruction

```bash
python flow_ssim_reorder.py
```

It will:

- Load shuffled frames
- Compute SSIM + optical flow similarity
- Perform beam search ordering
- Fix reversed motion and discontinuities
- Save results to `ordered_flow_final/`
- Automatically generate a video:
  ```
  reconstructed_flow_final.mp4
  ```

---

### 3️⃣ Check results visually

Open the output video inside VS Code or any video player.  
Smooth motion = correct ordering.

---

## 🧪 Diagnostics and Evaluation

To evaluate temporal smoothness between consecutive frames:

```bash
python diagnostics_worst.py
```

It produces:

- `diagnostics_plot.png` — SSIM continuity graph
- `diagnostics_worst.jpg` — visual contact sheet of worst transitions
- Prints average SSIMs across start, mid, and tail sections

A good reconstruction should show:

- **Average SSIM ≥ 0.98**
- **Start SSIM slightly lower**
- **Tail SSIM stable (≈ mid)**

---

## 📈 Example Diagnostic Output

```
Total transitions: 299
Average SSIM overall: 0.9865
Start avg (first 30): 0.9723
Mid avg (middle third): 0.9893
Tail avg (last 30): 0.9877
```

📊 The SSIM plot visually confirms the video’s smooth progression — any sharp dips indicate localized misordering.

---

## 🧩 Earlier Approaches

Detailed explanations for all four methods (ResNet-based, CLIP-based, SSIM-only, and Hybrid Flow+SSIM) are available in  
[`docs/Algorithm_Explanation.txt`](../docs/Algorithm_Explanation.txt).

---

## 🏁 Credits

Developed by **Pratyaksh Gupta**.  
This work builds upon concepts from optical flow estimation, structural similarity metrics, and graph-based search optimization.

---

## 🧰 Future Improvements

- Integrate GPU-accelerated optical flow (e.g., RAFT or DeepFlow)
- Add adaptive SSIM weighting for different motion intensities
- Extend to multi-shot video stitching
- Introduce self-supervised learning for frame embedding ordering

---

## 🖼️ Example

![Continuity Diagnostics](diagnostics/diagnostics_plot.png)

---

> _“When frames fall apart, flow brings them back together.”_
