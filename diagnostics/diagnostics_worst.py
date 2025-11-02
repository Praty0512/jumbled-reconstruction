# diagnostics_worst.py — extended version with SSIM stats + graph
import os, cv2, numpy as np, matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

ordered_dir = "ordered_flow_final"  # or your output folder
files = sorted(os.listdir(ordered_dir))
if not files:
    raise RuntimeError(f"No files found in {ordered_dir}")

def img(i):
    p = os.path.join(ordered_dir, files[i])
    im = cv2.imread(p)
    if im is None:
        raise RuntimeError(f"Failed to read {p}")
    return im

scores = []
for i in range(len(files) - 1):
    a = cv2.resize(img(i), (320, 180))
    b = cv2.resize(img(i + 1), (320, 180))
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    s = ssim(a, b, data_range=255)
    scores.append(float(s))

scores = np.array(scores)
avg_ssim = np.mean(scores)
start_avg = np.mean(scores[:30]) if len(scores) > 30 else np.mean(scores)
tail_avg = np.mean(scores[-30:]) if len(scores) > 30 else np.mean(scores)
mid_avg = np.mean(scores[len(scores)//3:2*len(scores)//3])

print(f"\nTotal transitions: {len(scores)}")
print(f"Average SSIM overall: {avg_ssim:.4f}")
print(f"Start avg (first 30): {start_avg:.4f}")
print(f"Mid avg (middle third): {mid_avg:.4f}")
print(f"Tail avg (last 30): {tail_avg:.4f}")

# --- Worst transitions ---
worst_idx = np.argsort(scores)[:20]
print("\nWorst 20 transitions (index, ssim) — lower is worse:")
for i in worst_idx:
    print(f"{i:4d} {scores[i]:.6f} {files[i]} -> {files[i+1]}")

# --- Contact sheet of worst 12 ---
out_contact = "diagnostics_worst.jpg"
h, w = 180, 320
pairs = worst_idx[:12]
cols = 3
rows = (len(pairs) + cols - 1) // cols
canvas = 255 * np.ones((rows * h, cols * 2 * w, 3), dtype=np.uint8)
for k, i in enumerate(pairs):
    r, c = k // cols, k % cols
    A = cv2.resize(img(i), (w, h))
    B = cv2.resize(img(i + 1), (w, h))
    canvas[r * h:(r + 1) * h, c * 2 * w:c * 2 * w + w] = A
    canvas[r * h:(r + 1) * h, c * 2 * w + w:(c + 1) * 2 * w] = B
cv2.imwrite(out_contact, canvas)
print("Saved contact sheet:", out_contact)

# --- Plot SSIM continuity ---
plt.figure(figsize=(10, 4))
plt.plot(scores, label="Frame-to-frame SSIM", color="dodgerblue")
plt.axhline(y=start_avg, color="green", linestyle="--", label="Start avg")
plt.axhline(y=mid_avg, color="orange", linestyle="--", label="Mid avg")
plt.axhline(y=tail_avg, color="red", linestyle="--", label="Tail avg")
plt.xlabel("Frame index")
plt.ylabel("SSIM")
plt.title("Frame Transition SSIM Continuity")
plt.legend()
plt.tight_layout()
plt.savefig("diagnostics_plot.png", dpi=150)
plt.close()
print("Saved SSIM plot: diagnostics_plot.png\n")
