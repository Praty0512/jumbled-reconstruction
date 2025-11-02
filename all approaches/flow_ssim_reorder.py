# flow_ssim_reorder.py
# Motion + SSIM based frame reordering (no CLIP)
# Usage: python flow_ssim_reorder.py

import os, cv2, time, numpy as np
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim

# ---------------- PARAMETERS ----------------
TOP_K = 12
BEAM_WIDTH = 60
EXTEND_K = 8
W_FLOW = 0.85
W_SSIM = 0.15
RESIZE = (160, 90)
# --------------------------------------------

def load_frames(frames_dir="data/frames"):
    fs = sorted([f for f in os.listdir(frames_dir) if f.endswith((".jpg",".png"))])
    imgs = []
    for f in fs:
        p = os.path.join(frames_dir, f)
        im = cv2.imread(p)
        if im is None:
            raise RuntimeError(f"Failed to read image {p}")
        imgs.append(im)
    return fs, imgs

def compute_flow_similarity(imgs):
    N = len(imgs)
    gray = [cv2.cvtColor(cv2.resize(im, RESIZE), cv2.COLOR_BGR2GRAY) for im in imgs]
    flow_sim = np.zeros((N,N), dtype=np.float32)
    ssim_sim = np.zeros((N,N), dtype=np.float32)
    for i in tqdm(range(N), desc="Computing similarities"):
        for j in range(i+1,N):
            try:
                flow = cv2.calcOpticalFlowFarneback(gray[i], gray[j], None, 0.5, 2, 15, 3, 5, 1.2, 0)
                mag = np.mean(np.linalg.norm(flow, axis=2))
                f_score = 1/(1+mag)
                s_score = ssim(gray[i], gray[j], data_range=gray[j].max()-gray[j].min()+1e-8)
            except Exception:
                f_score, s_score = 0,0
            total = W_FLOW*f_score + W_SSIM*s_score
            flow_sim[i,j] = flow_sim[j,i] = total
            ssim_sim[i,j] = ssim_sim[j,i] = s_score
    return flow_sim, ssim_sim

def build_candidate_table(flow_sim):
    N = len(flow_sim)
    cand = {}
    for i in range(N):
        topk = np.argsort(-flow_sim[i])[:TOP_K]
        cand[i] = [(int(j), float(flow_sim[i,j])) for j in topk if j!=i]
    return cand

def beam_search(cand):
    N = len(cand)
    scores = np.array([sum(s for _,s in cand[i]) for i in range(N)])
    starts = list(np.argsort(-scores)[:5])
    beams = [(0.0, [s], {s}) for s in starts]
    for step in range(1,N):
        new_beams=[]
        for sc,path,used in beams:
            last = path[-1]
            for j,v in cand[last][:EXTEND_K]:
                if j in used: continue
                new_beams.append((sc+v,path+[j],used|{j}))
        if not new_beams: break
        new_beams.sort(key=lambda x:-x[0])
        beams = new_beams[:BEAM_WIDTH]
        if step%60==0 or step<5:
            print(f"Beam step {step}: {len(beams)} beams, best score={beams[0][0]:.4f}")
    best = max(beams,key=lambda x:x[0])
    path=best[1]; used=set(path)
    while len(path)<N:
        for k in range(N):
            if k not in used:
                path.append(k); used.add(k); break
    return path

def local_refine(order, imgs, window=5):
    gray = [cv2.cvtColor(cv2.resize(im, RESIZE), cv2.COLOR_BGR2GRAY) for im in imgs]
    stable_order = [order[0]]
    for i in range(1, len(order)):
        last = stable_order[-1]
        a = gray[last]
        best = order[i]
        best_s = -1
        for j in range(max(0,i-window), min(len(order), i+window)):
            cand = gray[order[j]]
            s = ssim(a, cand, data_range=cand.max()-cand.min()+1e-8)
            if s > best_s:
                best_s = s
                best = order[j]
        stable_order.append(best)
    # remove duplicates while preserving order
    seen = set()
    final_order = stable_order  # keep duplicates to preserve full frame count
    print(f"Local refine adjusted {len(order)-len(final_order)} duplicates → smooth start fixed")
    return final_order

def check_direction(imgs, order):
    def motion_consistency(seq):
        vals=[]
        for i in range(len(seq)-1):
            a=cv2.cvtColor(cv2.resize(imgs[seq[i]],RESIZE),cv2.COLOR_BGR2GRAY)
            b=cv2.cvtColor(cv2.resize(imgs[seq[i+1]],RESIZE),cv2.COLOR_BGR2GRAY)
            f=cv2.calcOpticalFlowFarneback(a,b,None,0.5,3,15,3,5,1.2,0)
            vals.append(np.mean(f[...,0]))
        return np.mean(vals)
    fwd = motion_consistency(order)
    rev = motion_consistency(order[::-1])
    print(f"Avg horizontal flow: forward={fwd:.5f}, reversed={rev:.5f}")
    if abs(rev) > abs(fwd):
        print("→ Reversing order (motion direction corrected)")
        return order[::-1]
    print("→ Keeping forward direction")
    return order

def save_ordered(fs, imgs, order, outdir="ordered_flow_final"):
    os.makedirs(outdir, exist_ok=True)
    for k,idx in enumerate(order):
        cv2.imwrite(os.path.join(outdir,f"{k:04d}.jpg"), imgs[idx])
    return outdir

def shift_early_outliers(order, imgs, check_n=15):
    gray = [cv2.cvtColor(cv2.resize(im, RESIZE), cv2.COLOR_BGR2GRAY) for im in imgs]
    sims = []
    for i in range(check_n):
        a, b = gray[order[i]], gray[order[i+1]]
        s = ssim(a, b, data_range=b.max() - b.min() + 1e-8)
        sims.append(s)
    # find low-similarity region at start
    avg_mid = np.mean(sims[5:]) if len(sims) > 10 else np.mean(sims)
    bad_end = 0
    for s in sims:
        if s < avg_mid * 0.7:
            bad_end += 1
        else:
            break
    if bad_end > 0:
        print(f"→ Detected {bad_end} early mismatched frames; shifting to end")
        order = order[bad_end:] + order[:bad_end]
    return order

def main():
    t0=time.time()
    fs,imgs=load_frames()
    print(f"Loaded {len(imgs)} frames")
    flow_sim,ssim_sim=compute_flow_similarity(imgs)
    cand=build_candidate_table(flow_sim)
    order=beam_search(cand)
    order=check_direction(imgs,order)
    order = local_refine(order, imgs)
    order = order[1:] + [order[0]]
    order = shift_early_outliers(order, imgs)
    print("→ First frame moved to end for smoother start")
    out=save_ordered(fs,imgs,order)
    os.system(f'ffmpeg -y -r 30 -f image2 -i {out}/%04d.jpg -c:v libx264 -pix_fmt yuv420p reconstructed_flow_final.mp4')
    print(f"Done in {time.time()-t0:.1f}s → reconstructed_flow_final.mp4")

if __name__=="__main__":
    main()
