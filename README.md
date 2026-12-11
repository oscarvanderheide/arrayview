# <img src="docs/logo.png" height="36"> arrayview

_This is my array viewer. There are many like it, but this one is mine._ 

<img src="docs/teaser.avif" alt="ArrayView on a brain MRI: scrolling slices, three planes, switching between five scans, side by side, colormaps, and window/level" width="900">

<sub>Data: one volunteer from the MPI Leipzig Mind-Brain-Body dataset (OpenNeuro ds000221, CC0).</sub>

Arrayview lets you scroll through multi-dimensional arrays.

Open it from the shell, from Python, Julia, or Matlab, or inside a Jupyter notebook. Use it locally or over SSH. 

If you work in VS Code, you can open arrays directly from the explorer — click an
array file, or right-click a folder and choose **Open Folder in ArrayView** to
review a DICOM series or a whole directory of arrays as one stack. With Remote
SSH or a tunnel, it works the same way.

It is meant to feel simple but there's more to it than meets the eye. 

Curious? Give it a try with
```bash
uvx arrayview your_array.npy
uvx arrayview path/to/dicom-series/
```

Check the [docs](https://oscarvanderheide.github.io/arrayview/) to learn more. 

**Warning**: Arrayview is still under active development. Things may break or change without warning.
