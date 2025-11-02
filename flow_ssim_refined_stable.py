import os, cv2, time, numpy as np
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim

TOP_K = 10
BEAM_WIDTH = 60
EXTEND_K = 6
W_FLOW = 0.75
W_SSIM = 0.15
W_MOTION = 0.10
RESIZE = (160, 90)
PREFIX_SSIM_THRESHOLD = 0.96
MAX_PREFIX_TO_CHECK = 12
TAIL_SSIM_THRESHOLD = 0.80
TAIL_REGION = 60  # last ~2 seconds if 30 fps


def load_frames(frames_dir="data/frames"):
    fs = sorted([f for f in os.listdir(frames_dir) if f.endswith((".jpg",".png"))])
    imgs = [cv2.imread(os.path.join(frames_dir,f)) for f in fs]
    return fs, imgs


def motion_signature(im):
    g = cv2.cvtColor(cv2.resize(im, RESIZE), cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5,5), 0)
    m = cv2.moments(g)
    if m["m00"] == 0: return (0,0)
    return (m["m10"]/m["m00"], m["m01"]/m["m00"])


def compute_flow_similarity(imgs):
    N=len(imgs)
    gray=[cv2.cvtColor(cv2.resize(im,RESIZE),cv2.COLOR_BGR2GRAY) for im in imgs]
    motion=[motion_signature(im) for im in imgs]
    sim=np.zeros((N,N),dtype=np.float32)
    for i in tqdm(range(N),desc="Computing similarities"):
        for j in range(i+1,N):
            try:
                flow=cv2.calcOpticalFlowFarneback(gray[i],gray[j],None,0.5,2,15,3,5,1.2,0)
                mag=np.mean(np.linalg.norm(flow,axis=2))
                f_score=1/(1+mag)
                s_score=ssim(gray[i],gray[j],data_range=255)
                dc=np.linalg.norm(np.array(motion[i])-np.array(motion[j]))/(RESIZE[0]/2)
                m_score=max(0,1-dc)
                total=W_FLOW*f_score+W_SSIM*s_score+W_MOTION*m_score
            except Exception: total=0
            sim[i,j]=sim[j,i]=total
    return sim


def build_candidate_table(sim):
    N=len(sim); cand={}
    for i in range(N):
        topk=np.argsort(-sim[i])[:TOP_K]
        cand[i]=[(int(j),float(sim[i,j])) for j in topk if j!=i]
    return cand


def beam_search(cand):
    N=len(cand)
    scores=np.array([sum(s for _,s in cand[i]) for i in range(N)])
    starts=list(np.argsort(-scores)[:5])
    beams=[(0.0,[s],{s}) for s in starts]
    for step in range(1,N):
        new=[]
        for sc,path,used in beams:
            last=path[-1]
            for j,v in cand[last][:EXTEND_K]:
                if j in used: continue
                new.append((sc+v,path+[j],used|{j}))
        if not new: break
        new.sort(key=lambda x:-x[0])
        beams=new[:BEAM_WIDTH]
        if step%60==0 or step<5:
            print(f"Beam step {step}: {len(beams)} beams, best score={beams[0][0]:.4f}")
    best=max(beams,key=lambda x:x[0])
    path=best[1]
    if len(path)<N: print(f"⚠️ Only {len(path)}/{N} frames used; missing ones will be appended later")
    return path


def mean_sequence_ssim(imgs, seq):
    gray=[cv2.cvtColor(cv2.resize(img,RESIZE),cv2.COLOR_BGR2GRAY) for img in imgs]
    vals=[ssim(gray[seq[i]],gray[seq[i+1]],data_range=255) for i in range(len(seq)-1)]
    return float(np.mean(vals)) if vals else 0.0


def detect_bad_start_prefix(order, imgs):
    gray=[cv2.cvtColor(cv2.resize(img,RESIZE),cv2.COLOR_BGR2GRAY) for img in imgs]
    bad=0
    for i in range(min(MAX_PREFIX_TO_CHECK,len(order)-1)):
        v=ssim(gray[order[i]],gray[order[i+1]],data_range=255)
        if v<PREFIX_SSIM_THRESHOLD: bad+=1
        else: break
    return bad


def rotate_prefix_to_end(order, k):
    n=k+1
    return order[n:]+order[:n]


def check_direction_and_fix(imgs, order):
    def mean_flow(seq):
        vals=[]; gray=[cv2.cvtColor(cv2.resize(img,RESIZE),cv2.COLOR_BGR2GRAY) for img in imgs]
        for i in range(len(seq)-1):
            a,b=gray[seq[i]],gray[seq[i+1]]
            f=cv2.calcOpticalFlowFarneback(a,b,None,0.5,3,15,3,5,1.2,0)
            vals.append(np.mean(f[...,0]))
        return np.mean(vals)
    fwd,rev=mean_flow(order),mean_flow(order[::-1])
    print(f"Avg horizontal flow: forward={fwd:.5f}, reversed={rev:.5f}")
    if abs(rev)>abs(fwd):
        print("→ Reversing order (motion direction corrected)")
        order=order[::-1]
    else: print("→ Keeping forward direction")
    return order


def tail_cleanup(order, imgs):
    """Detect disordered tail and repair using local SSIM sorting"""
    gray=[cv2.cvtColor(cv2.resize(img,RESIZE),cv2.COLOR_BGR2GRAY) for img in imgs]
    start=max(0,len(order)-TAIL_REGION)
    tail=order[start:]
    svals=[ssim(gray[tail[i]],gray[tail[i+1]],data_range=255) for i in range(len(tail)-1)]
    avg_tail=np.mean(svals)
    if avg_tail<TAIL_SSIM_THRESHOLD:
        print(f"⚠️ Tail average SSIM={avg_tail:.3f} < {TAIL_SSIM_THRESHOLD}, fixing tail region")
        sub=tail[:]
        improved=[sub[0]]
        for i in range(1,len(sub)):
            last=gray[improved[-1]]
            best=sub[i]; best_s=-1
            for cand in sub:
                if cand in improved: continue
                s=ssim(last,gray[cand],data_range=255)
                if s>best_s: best_s=s; best=cand
            improved.append(best)
        order=order[:start]+improved
    else:
        print(f"Tail continuity ok (avg SSIM={avg_tail:.3f})")
    return order


def save_ordered(fs, imgs, order, outdir="ordered_flow_final"):
    os.makedirs(outdir,exist_ok=True)
    for k,idx in enumerate(order):
        cv2.imwrite(os.path.join(outdir,f"{k:04d}.jpg"),imgs[idx])
    return outdir


def main():
    t0=time.time()
    fs,imgs=load_frames()
    print(f"Loaded {len(imgs)} frames")
    sim=compute_flow_similarity(imgs)
    cand=build_candidate_table(sim)
    order=beam_search(cand)

    bad=detect_bad_start_prefix(order,imgs)
    if bad>0:
        print(f"Detected bad start prefix={bad}")
        orig=mean_sequence_ssim(imgs,order)
        rot=rotate_prefix_to_end(order,bad)
        newscore=mean_sequence_ssim(imgs,rot)
        print(f"SSIM original={orig:.4f}, rotated={newscore:.4f}")
        if newscore>orig:
            print(f"→ Rotating first {bad+1} frames to end")
            order=rot

    order=check_direction_and_fix(imgs,order)
    order=tail_cleanup(order,imgs)

    seen=set(order)
    missing=[i for i in range(len(imgs)) if i not in seen]
    if missing:
        print(f"Appending {len(missing)} missing frames at end")
        order+=missing
    # small final cleanup: fix any single-frame discontinuity at end
    gray = [cv2.cvtColor(cv2.resize(im, RESIZE), cv2.COLOR_BGR2GRAY) for im in imgs]
    worst_idx = None
    worst_ssim = 1.0
    for i in range(len(order) - 1):
        try:
            s = ssim(gray[order[i]], gray[order[i+1]], data_range=255)
            if s < worst_ssim:
                worst_ssim = s
                worst_idx = i
        except Exception:
            continue

    if worst_idx is not None and worst_ssim < 0.95:
        print(f"→ Fixing last bad transition around index {worst_idx} (SSIM={worst_ssim:.3f})")
        # move that single frame toward smoother neighbor
        a = order.pop(worst_idx + 1)
        order.append(a)
        # --- final continuity polish ---
    print("Running final continuity polish...")
    gray = [cv2.cvtColor(cv2.resize(im, RESIZE), cv2.COLOR_BGR2GRAY) for im in imgs]

    def pair_ssim(a, b):
        try:
            return ssim(gray[a], gray[b], data_range=255)
        except Exception:
            return 0.0

    local_ssim = [pair_ssim(order[i], order[i+1]) for i in range(len(order)-1)]
    bad_pairs = sorted([(i, local_ssim[i]) for i in range(len(local_ssim))], key=lambda x: x[1])[:3]

    improved = 0
    for i, s in bad_pairs:
        if i < 2 or i > len(order)-3:
            continue
        a, b, c = order[i-1], order[i], order[i+1]
        s_before = (pair_ssim(a, b) + pair_ssim(b, c)) / 2
        order[i], order[i+1] = order[i+1], order[i]
        s_after = (pair_ssim(a, order[i]) + pair_ssim(order[i], order[i+1])) / 2
        if s_after <= s_before:
            order[i], order[i+1] = order[i+1], order[i]  # revert swap
        else:
            improved += 1

    print(f"→ Auto-fix swapped {improved} low-SSIM transitions for smoother continuity")
    out=save_ordered(fs,imgs,order)
    os.system(f'ffmpeg -y -r 30 -f image2 -i {out}/%04d.jpg -c:v libx264 -pix_fmt yuv420p reconstructed_flow_refined_final.mp4')
    print(f"✅ Done in {time.time()-t0:.1f}s → reconstructed_flow_refined_final.mp4")


if __name__=="__main__":
    main()
