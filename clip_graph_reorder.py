# clip_graph_reorder.py
# CLIP embeddings + optical flow correlation + beam search + 2-opt
# Usage: python clip_graph_reorder.py

import os, time, cv2, numpy as np, torch
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from skimage.metrics import structural_similarity as ssim

# ---------------- PARAMETERS ----------------
TOP_K = 12         # prune candidates by top-K CLIP similarity
BEAM_WIDTH = 80    # beam width
EXTEND_K = 6       # extend each partial path by top-k successors
W_CLIP = 0.55      # weight for CLIP similarity
W_FLOW = 0.35      # weight for motion (flow correlation)
W_SSIM = 0.10      # weight for SSIM (optional)
RESIZE_FLOW = (160, 90)  # small size for fast flow computation
# --------------------------------------------

def load_frames(frames_dir="data/frames"):
    frames = sorted([f for f in os.listdir(frames_dir) if f.endswith((".jpg",".png"))])
    imgs = [cv2.imread(os.path.join(frames_dir, f)) for f in frames]
    return frames, imgs

def get_clip_model():
    import clip
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    return model, preprocess, device

def compute_clip_embeddings(imgs, model, preprocess, device, batch=16):
    # imgs are BGR numpy arrays; preprocess expects PIL
    from PIL import Image
    all_emb = []
    n = len(imgs)
    for i in tqdm(range(0, n, batch), desc="CLIP embed"):
        batch_imgs = imgs[i:i+batch]
        pil_batch = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in batch_imgs]
        inputs = torch.stack([preprocess(p) for p in pil_batch]).to(device)
        with torch.no_grad():
            feats = model.encode_image(inputs)  # (B, D)
            feats = feats.float().cpu().numpy()
        # l2 normalize
        feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
        all_emb.append(feats)
    all_emb = np.vstack(all_emb)
    return all_emb

def compute_flow_corr(downs, topk_idx):
    # downs: list of small grayscale images (H,W)
    N = len(downs); K = topk_idx.shape[1]
    flow_corr = np.zeros((N, K), dtype=np.float32)
    for i in tqdm(range(N), desc="Flow corr"):
        a = downs[i]
        for k, j in enumerate(topk_idx[i]):
            b = downs[j]
            # compute dense optical flow a->b
            try:
                flow = cv2.calcOpticalFlowFarneback(a, b, None,
                                                    pyr_scale=0.5, levels=2, winsize=15,
                                                    iterations=3, poly_n=5, poly_sigma=1.1, flags=0)
                # magnitude consistency score: high when flow vectors small & coherent
                mag = np.linalg.norm(flow, axis=2)
                # use inverse mean magnitude as proxy (smaller mag -> more likely consecutive)
                score = 1.0 / (1.0 + mag.mean())
            except Exception:
                score = 0.0
            flow_corr[i, k] = float(score)
    # normalize to 0..1
    mn, mx = flow_corr.min(), flow_corr.max()
    if mx - mn > 1e-9:
        flow_corr = (flow_corr - mn) / (mx - mn)
    return flow_corr

def compute_ssim_topk(imgs, topk_idx):
    N, K = topk_idx.shape
    ssim_vals = np.zeros((N, K), dtype=np.float32)
    for i in tqdm(range(N), desc="SSIM topk"):
        a = cv2.resize(imgs[i], (320,180)); a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        for k, j in enumerate(topk_idx[i]):
            b = cv2.resize(imgs[j], (320,180)); b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
            try:
                s = ssim(a,b, data_range=b.max()-b.min()+1e-8)
            except Exception:
                s = 0.0
            ssim_vals[i,k] = float(s)
    # normalize 0..1
    mn, mx = ssim_vals.min(), ssim_vals.max()
    if mx - mn > 1e-9:
        ssim_vals = (ssim_vals - mn) / (mx - mn)
    return ssim_vals

def build_candidate_table(clip_emb, imgs):
    # cosine full matrix (fast via sklearn)
    sim = cosine_similarity(clip_emb)  # normalized already
    np.fill_diagonal(sim, -1.0)
    # top-k prune
    topk_idx = np.argsort(-sim, axis=1)[:, :TOP_K]
    # motion downsamples for flow
    downs = [cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), RESIZE_FLOW) for im in imgs]
    flow_corr = compute_flow_corr(downs, topk_idx)
    ssim_vals = compute_ssim_topk(imgs, topk_idx) if W_SSIM > 0 else np.zeros_like(flow_corr)
    # build candidate lists with combined score
    cand_scores = {}
    for i in range(len(imgs)):
        rows = []
        for pos, j in enumerate(topk_idx[i]):
            clip_s = float((sim[i,j] + 1.0) / 2.0)  # map [-1,1] -> [0,1]
            f_s = float(flow_corr[i,pos])
            s_s = float(ssim_vals[i,pos]) if W_SSIM>0 else 0.0
            score = W_CLIP * clip_s + W_FLOW * f_s + W_SSIM * s_s
            rows.append((int(j), float(score)))
        rows.sort(key=lambda x: -x[1])
        cand_scores[i] = rows
    return cand_scores, sim, topk_idx

def beam_search(cand_scores, sim):
    N = len(cand_scores)
    out_sum = np.array([sum([s for (_,s) in cand_scores[i][:TOP_K]]) for i in range(N)])
    start_cands = list(np.argsort(-out_sum)[:6])
    beams = [ (0.0, [s], set([s])) for s in start_cands ]
    for step in range(1, N):
        new_beams = []
        for cum_score, path, used in beams:
            last = path[-1]
            for j, s in cand_scores[last][:EXTEND_K]:
                if j in used: continue
                new_score = cum_score + s
                new_beams.append((new_score, path+[j], used | {j}))
        if not new_beams: break
        new_beams.sort(key=lambda x: -x[0])
        beams = new_beams[:BEAM_WIDTH]
        if step % 60 == 0 or step < 5:
            print(f"Beam step {step}: {len(beams)} beams, best score {beams[0][0]:.4f}")
    # pick best full-length or extend greedily
    full = [b for b in beams if len(b[1])==N]
    if full:
        return max(full, key=lambda x: x[0])[1]
    # otherwise extend the best partial and greedy-fill
    best = max(beams, key=lambda x: x[0])
    path = best[1]; used = set(path)
    while len(path) < N:
        last = path[-1]; appended=False
        for j, s in cand_scores[last]:
            if j not in used:
                path.append(j); used.add(j); appended=True; break
        if not appended:
            # pick any unused
            for k in range(N):
                if k not in used:
                    path.append(k); used.add(k); break
    return path

def two_opt_refine(path, cand_scores, sim, max_iters=3000):
    N = len(path)
    def total_score(o):
        s = 0.0
        for i in range(N-1):
            a,b = o[i], o[i+1]
            # look up candidate score if available
            found=False
            for (jj, sc) in cand_scores.get(a, []):
                if jj==b:
                    s+=sc; found=True; break
            if not found:
                s+= W_CLIP * ((sim[a,b]+1)/2.0)
        return s
    cur = path[:]; best = total_score(cur)
    it=0; improved=True
    while improved and it < max_iters:
        improved=False; it+=1
        i = np.random.randint(1, N-2)
        j = np.random.randint(i+1, N-1)
        new = cur[:i] + cur[i:j+1][::-1] + cur[j+1:]
        s = total_score(new)
        if s > best + 1e-6:
            cur = new; best = s; improved=True
    print(f"2-opt iterations {it}, best score {best:.4f}")
    return cur

def save_ordered(frames_list, imgs, order, outdir="ordered_clip"):
    os.makedirs(outdir, exist_ok=True)
    for k, idx in enumerate(order):
        src = frames_list[idx]
        dst = os.path.join(outdir, f"{k:04d}.jpg")
        cv2.imwrite(dst, imgs[idx])
    return outdir

def main():
    t0 = time.time()
    frames_list, imgs = load_frames()
    N = len(imgs)
    print("Loaded", N, "frames")
    model, preprocess, device = get_clip_model()
    clip_emb = compute_clip_embeddings(imgs, model, preprocess, device, batch=16)
    cand_scores, sim, topk_idx = build_candidate_table(clip_emb, imgs)
    order = beam_search(cand_scores, sim)
    order = two_opt_refine(order, cand_scores, sim, max_iters=2500)
    order = order[::-1]
    od = save_ordered(frames_list, imgs, order, outdir="ordered_clip")
    # try ffmpeg assembly
    cmd = f'ffmpeg -y -r 30 -f image2 -i {od}/%04d.jpg -c:v libx264 -pix_fmt yuv420p reconstructed_clip.mp4'
    print("Running:", cmd)
    os.system(cmd)
    t1=time.time()
    with open("exec_time_log_clip.txt","w") as f:
        f.write(f"total:{t1-t0:.2f}s\nparams:TOP_K={TOP_K},BEAM={BEAM_WIDTH},EXTEND_K={EXTEND_K}\nweights:{W_CLIP},{W_FLOW},{W_SSIM}\n")
    print("Saved reconstructed_clip.mp4 and exec_time_log_clip.txt")

if __name__ == "__main__":
    main()
