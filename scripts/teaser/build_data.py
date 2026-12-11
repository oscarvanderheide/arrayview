"""Download one volunteer from OpenNeuro ds000221 (MPI Leipzig Mind-Brain-Body,
CC0) and build the 4D teaser volume: T1w (MP2RAGE UNI), T2w, T1 map, INV1, INV2
on the MP2RAGE grid, each scaled to its 99.5th percentile, cropped to the head.

    uv run python scripts/teaser/build_data.py <out_dir>
"""
import os, sys, urllib.request
import numpy as np, nibabel as nib
from nibabel.processing import resample_from_to
from scipy import ndimage as ndi

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
BASE = "https://s3.amazonaws.com/openneuro.org/ds000221/sub-010002/ses-01/anat/sub-010002_ses-01_"
NAMES = ["acq-mp2rage_T1w", "T2w", "acq-mp2rage_T1map", "inv-1_mp2rage", "inv-2_mp2rage"]

def get(name):
    path = os.path.join(OUT, name + ".nii.gz")
    if not os.path.exists(path):
        urllib.request.urlretrieve(BASE + name + ".nii.gz", path)
    return nib.load(path)

ref = get(NAMES[0])
inv2 = get("inv-2_mp2rage").get_fdata()
head = inv2 > np.percentile(inv2, 75) * 0.35
head = ndi.binary_fill_holes(ndi.binary_closing(head, iterations=3))
lab, _ = ndi.label(head); head = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)

vols = []
for name in NAMES:
    im = get(name)
    if im.shape != ref.shape:
        im = resample_from_to(im, ref, order=3)  # same session: scanner coords line up
    v = im.get_fdata().astype(np.float32); v[v < 0] = 0
    if "mp2rage_T1" in name:  # UNI and T1 map are noise outside the head
        v *= head
    vols.append(np.clip(v / np.percentile(v[head], 99.5), 0, 1))
a = np.stack(vols, -1)

idx = np.argwhere(head); lo = np.maximum(idx.min(0) - 4, 0); hi = idx.max(0) + 5
lo[2] += 55  # drop the neck
a = a[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
aff = ref.affine.copy(); aff[:3, 3] = ref.affine[:3, :3] @ lo + ref.affine[:3, 3]
nib.save(nib.Nifti1Image(a.astype(np.float32), aff), os.path.join(OUT, "brain.nii.gz"))
print(a.shape)
