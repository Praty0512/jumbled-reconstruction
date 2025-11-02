# clip_graph_reorder.py
# CLIP embeddings + optical flow correlation + beam search + 2-opt
# Final fixed version (direction + frame integration)

import os, time, cv2, numpy as np, torch
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from skimage.metrics import structural_similarity as ssim

# ---------------- PARAMETERS ----------------
TOP_K = 12
BEAM_WIDTH = 80
EXTEND_K = 6
W_CLIP = 0.55
W_FLOW = 0.35
W_SSIM = 0.10
RESIZE_FLOW = (160, 90)
# --------------------------------------------

def load_frames(frames_dir="data/frames"):
    frames = sorted([f for f in os.listdir(frames_dir) if f.endswith((".jpg",".png"))])
    imgs = []
    for f in frames:
        p = os.path.join(frames_dir, f)
        im = cv2.imread(p)
        if im is None:
            raise RuntimeError(f"Failed to read image: {p}")
        imgs.append(im)
    return frames, imgs

def get_clip_model():
    import clip
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    return model, preprocess, device

def compute_clip_embeddings(imgs, model, preprocess, device, batch=16):
    from PIL import Image
    all_emb = []
    for i in tqdm(range(0, len(imgs), batch), desc="CLIP embed"):
        batch_imgs = imgs[i:i+batch]
        pil_batch = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in batch_imgs]
        inputs = torch.stack([preprocess(p) for p in pil_batch]).to(device)
        with torch.no_grad():
            feats = model.encode_image(inputs).float().cpu().numpy()
        feats /= (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
        all_emb.append(feats)
    return np.vstack(all_emb)

def compute_flow_corr(downs, topk_idx):
    N, K = len(downs), topk_idx.shape[1]
    flow_corr = np.zeros((N, K), dtype=np.float32)
    for i in tqdm(range(N), desc="Flow corr"):
        a = downs[i]
        for k, j in enumerate(topk_idx[i]):
            b = downs[j]
            try:
                flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 2, 15, 3, 5, 1.1, 0)
                mag = np.linalg.norm(flow, axis=2)
                score = 1.0 / (1.0 + float(mag.mean()))
            except Exception:
                score = 0.0
            flow_corr[i, k] = score
    mn, mx = flow_corr.min(), flow_corr.max()
    if mx - mn > 1e-9:
        flow_corr = (flow_corr - mn) / (mx - mn)
    return flow_corr

def compute_ssim_topk(imgs, topk_idx):
    N, K = topk_idx.shape
    ssim_vals = np.zeros((N, K), dtype=np.float32)
    for i in tqdm(range(N), desc="SSIM topk"):
        a = cv2.resize(imgs[i], (320,180))
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        for k, j in enumerate(topk_idx[i]):
            b = cv2.resize(imgs[j], (320,180))
            b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
            try:
                s = ssim(a,b, data_range=b.max()-b.min()+1e-8)
            except Exception:
                s = 0.0
            ssim_vals[i,k] = s
    mn, mx = ssim_vals.min(), ssim_vals.max()
    if mx - mn > 1e-9:
        ssim_vals = (ssim_vals - mn) / (mx - mn)
    return ssim_vals

def build_candidate_table(clip_emb, imgs):
    sim = cosine_similarity(clip_emb)
    np.fill_diagonal(sim, -1.0)
    topk_idx = np.argsort(-sim, axis=1)[:, :TOP_K]
    downs = [cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), RESIZE_FLOW) for im in imgs]
    flow_corr = compute_flow_corr(downs, topk_idx)
    ssim_vals = compute_ssim_topk(imgs, topk_idx)
    cand_scores = {}
    for i in range(len(imgs)):
        rows = []
        for pos, j in enumerate(topk_idx[i]):
            clip_s = (sim[i,j] + 1.0) / 2.0
            f_s = flow_corr[i,pos]
            s_s = ssim_vals[i,pos]
            score = W_CLIP*clip_s + W_FLOW*f_s + W_SSIM*s_s
            rows.append((int(j), float(score)))
        rows.sort(key=lambda x: -x[1])
        cand_scores[i] = rows
    return cand_scores, sim, topk_idx

def beam_search(cand_scores, sim):
    N = len(cand_scores)
    out_sum = np.array([sum(s for _,s in cand_scores[i][:TOP_K]) for i in range(N)])
    start_cands = list(np.argsort(-out_sum)[:6])
    beams = [(0.0, [s], set([s])) for s in start_cands]
    for step in range(1, N):
        new_beams = []
        for cum_score, path, used in beams:
            last = path[-1]
            for j, s in cand_scores[last][:EXTEND_K]:
                if j in used: continue
                new_beams.append((cum_score+s, path+[j], used|{j}))
        if not new_beams: break
        new_beams.sort(key=lambda x: -x[0])
        beams = new_beams[:BEAM_WIDTH]
        if step % 60 == 0 or step < 5:
            print(f"Beam step {step}: {len(beams)} beams, best score {beams[0][0]:.4f}")
    full = [b for b in beams if len(b[1])==N]
    if full: return max(full, key=lambda x:x[0])[1]
    best = max(beams, key=lambda x:x[0])
    path = best[1]; used=set(path)
    while len(path)<N:
        last=path[-1]; added=False
        for j,_ in cand_scores[last]:
            if j not in used:
                path.append(j); used.add(j); added=True; break
        if not added:
            for k in range(N):
                if k not in used:
                    path.append(k); used.add(k); break
    return path

def two_opt_refine(path, cand_scores, sim, max_iters=3000):
    N = len(path)

    def total_score(o):
        s = 0.0
        for i in range(N - 1):
            a, b = o[i], o[i + 1]
            s += max((sim[a, b] + 1) / 2.0, 0)
        return s

    cur = path[:]
    best = total_score(cur)

    for _ in range(max_iters):
        i = np.random.randint(1, N - 2)
        j = np.random.randint(i + 1, N - 1)
        new = cur[:i] + cur[i:j + 1][::-1] + cur[j + 1:]
        s = total_score(new)
        if s > best + 1e-6:
            cur, best = new, s

    print(f"2-opt best score {best:.4f}")
    return cur

def check_temporal_stability(imgs, order):
    gray = [cv2.cvtColor(cv2.resize(im, (160,90)), cv2.COLOR_BGR2GRAY) for im in imgs]
    diffs = [np.mean(cv2.absdiff(gray[order[i]], gray[order[i+1]])) for i in range(len(order)-1)]
    return np.mean(np.diff(diffs))

def integrate_tail(order, imgs):
    gray = [cv2.cvtColor(cv2.resize(im, (160,90)), cv2.COLOR_BGR2GRAY) for im in imgs]
    unused = [i for i in range(len(imgs)) if i not in order]
    for u in unused:
        scores = []
        for k in range(len(order)-1):
            sim_prev = ssim(gray[order[k]], gray[u])
            sim_next = ssim(gray[u], gray[order[k+1]])
            scores.append((k, (sim_prev+sim_next)/2))
        best_idx = max(scores, key=lambda x:x[1])[0]
        order.insert(best_idx+1, u)
    return order

def global_refine(order, imgs, passes=1):
    for _ in range(passes):
        new_order = [order[0]]
        for i in range(1, len(order)):
            last = new_order[-1]
            a = cv2.cvtColor(cv2.resize(imgs[last], (160,90)), cv2.COLOR_BGR2GRAY)
            best_idx, best_sim = None, -1
            for j in order:
                if j in new_order: continue
                b = cv2.cvtColor(cv2.resize(imgs[j], (160,90)), cv2.COLOR_BGR2GRAY)
                val = ssim(a,b)
                if val > best_sim:
                    best_sim, best_idx = val, j
            new_order.append(best_idx)
        order = new_order
    return order

def save_ordered(frames_list, imgs, order, outdir="ordered_clip_final"):
    os.makedirs(outdir, exist_ok=True)
    for k, idx in enumerate(order):
        cv2.imwrite(os.path.join(outdir, f"{k:04d}.jpg"), imgs[idx])
    return outdir

def main():
    t0 = time.time()
    frames_list, imgs = load_frames()
    print(f"Loaded {len(imgs)} frames")

    model, preprocess, device = get_clip_model()
    clip_emb = compute_clip_embeddings(imgs, model, preprocess, device)
    cand_scores, sim, _ = build_candidate_table(clip_emb, imgs)

    order = beam_search(cand_scores, sim)
    order = two_opt_refine(order, cand_scores, sim, max_iters=2000)

    # Direction correction
    stab_fwd = check_temporal_stability(imgs, order)
    stab_rev = check_temporal_stability(imgs, order[::-1])
    print(f"Stability: forward={stab_fwd:.5f}, reversed={stab_rev:.5f}")
    if stab_rev < stab_fwd:
        print("→ Final correction: reversed order chosen (motion stability)")
        order = order[::-1]
    else:
        print("→ Final correction: forward order kept")

    # integrate any missed frames and refine globally
    order = integrate_tail(order, imgs)
    order = global_refine(order, imgs, passes=1)

    od = save_ordered(frames_list, imgs, order)
    os.system(f'ffmpeg -y -r 30 -f image2 -i {od}/%04d.jpg -c:v libx264 -pix_fmt yuv420p reconstructed_clip_final.mp4')

    print(f"Done in {time.time()-t0:.1f}s. Saved reconstructed_clip_final.mp4")

if __name__ == "__main__":
    main()
