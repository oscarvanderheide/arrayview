"""Download three volunteers from OpenNeuro ds000221 (MPI Leipzig Mind-Brain-Body,
CC0) and build the 5D teaser volume (x, y, z, scan, volunteer): T1w (MP2RAGE
UNI), T2w, T1 map, INV1, INV2 on each volunteer's MP2RAGE grid, each scaled to
its 99.5th percentile, cropped to the head and padded to one shared box.

Also writes heart.npy (frame, y, x): one short-axis slice of the Sunnybrook
cine (CC0, case SCD0000101), if the Sunnybrook DICOMs are given.

    uv run python scripts/teaser/build_data.py <out_dir> [sunnybrook_short_axis.npy]
"""
import os, sys, urllib.request
import numpy as np, nibabel as nib
from nibabel.processing import resample_from_to
from scipy import ndimage as ndi

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SUBJECTS = ["010002", "010003", "010004"]
NAMES = ["acq-mp2rage_T1w", "T2w", "acq-mp2rage_T1map", "inv-1_mp2rage", "inv-2_mp2rage"]


def get(sub, name):
    path = os.path.join(OUT, f"{sub}_{name}.nii.gz")
    if not os.path.exists(path):
        url = f"https://s3.amazonaws.com/openneuro.org/ds000221/sub-{sub}/ses-01/anat/sub-{sub}_ses-01_{name}.nii.gz"
        urllib.request.urlretrieve(url, path)
    return nib.load(path)


def volunteer(sub):
    ref = get(sub, NAMES[0])
    inv2 = get(sub, "inv-2_mp2rage").get_fdata()
    head = inv2 > np.percentile(inv2, 75) * 0.35
    head = ndi.binary_fill_holes(ndi.binary_closing(head, iterations=3))
    lab, _ = ndi.label(head); head = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    vols = []
    for name in NAMES:
        im = get(sub, name)
        if im.shape != ref.shape:
            im = resample_from_to(im, ref, order=3)  # same session: scanner coords line up
        v = im.get_fdata().astype(np.float32); v[v < 0] = 0
        if "mp2rage_T1" in name:  # UNI and T1 map are noise outside the head
            v *= head
        vols.append(np.clip(v / np.percentile(v[head], 99.5), 0, 1))
    a = np.stack(vols, -1)
    idx = np.argwhere(head); lo = np.maximum(idx.min(0) - 4, 0); hi = idx.max(0) + 5
    lo[2] = hi[2] - 190  # the top 190 mm: drops the neck
    return a[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], ref.affine, lo


crops = [volunteer(s) for s in SUBJECTS]
box = np.max([c[0].shape[:3] for c in crops], 0)
out = np.zeros((*box, len(NAMES), len(SUBJECTS)), np.float32)
for j, (a, _, _) in enumerate(crops):
    o = (box - a.shape[:3]) // 2
    o[2] = box[2] - a.shape[2]  # line the tops of the heads up
    out[o[0]:o[0] + a.shape[0], o[1]:o[1] + a.shape[1], o[2]:o[2] + a.shape[2], :, j] = a
_, aff0, lo0 = crops[0]
aff = aff0.copy(); aff[:3, 3] = aff0[:3, :3] @ lo0 + aff0[:3, 3]
nib.save(nib.Nifti1Image(out, aff), os.path.join(OUT, "brains.nii.gz"))
print("brains", out.shape)

if len(sys.argv) > 2:  # Sunnybrook short-axis stack (slice, frame, y, x)
    sa = np.load(sys.argv[2])
    heart = sa[5, :, 50:216, 40:206].astype(np.float32)
    np.save(os.path.join(OUT, "heart.npy"), heart / heart.max())
    print("heart", sa[5].shape)
