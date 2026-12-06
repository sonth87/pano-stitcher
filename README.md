# Pano Stitcher

A **100% client-side panorama stitcher** built with pure TypeScript, Vite, Web Workers, and WebGL — zero runtime dependencies, no server uploads, and no file size limits.

Drop 2 or more overlapping photos into the browser, stitch them into a seamless spherical panorama, inspect the result in an interactive **3D Sphere** or **2D Flat** viewer, and export as **WebP**, **JPEG**, or **PNG**.

## Features

- **100% Client-Side & Private** — All image processing runs locally in your browser inside a dedicated Web Worker with transferable buffers so the UI stays responsive.
- **Zero Runtime Dependencies** — The entire computer-vision pipeline and WebGL viewer are implemented from scratch in TypeScript.
- **Interactive Dual Viewer**:
  - **3D Sphere (WebGL)** — Smoothly blends rectilinear projection (straight lines at normal FOV) into stereographic projection for wide zoom, rendered inside a gridded dome with a horizon ring.
  - **2D Flat** — Pan-and-zoom inspection of the equirectangular output.
- **Tunable Stitch Settings**:
  - **Lens Horizontal FOV** — Automatic focal length estimation from homographies, or manual slider with quick presets (`1x Portrait`, `1x Landscape`, `0.5x Portrait`, `0.5x Wide`).
  - **Match Confidence** — Adjustable RANSAC inlier confidence threshold.
  - **Working Resolution** — `900 px` (Fast), `1200 px` (Balanced), or `1600 px` (High Detail).
  - **Max Output Width** — `2800 px`, `4096 px` (4K), or Full Resolution.
  - **Blending** — Multi-band Laplacian pyramid blending or faster distance feathering.
  - **Post-Processing Toggles** — Auto-crop black borders, per-channel exposure balancing, and horizon straightening.
- **Direct Export** — Download the stitched panorama as `WebP`, `JPEG`, or `PNG`.

## Stitching Pipeline

The core engine in `src/stitcher.ts` implements an OpenCV-inspired spherical stitching pipeline:

1. **Feature Detection & Description** — Multi-scale, rotation-invariant keypoint detection with 9×9 rotated patch descriptors.
2. **Pairwise Matching** — Normalized DLT homography estimation with RANSAC and confidence-based match filtering.
3. **Focal Length Estimation** — Automatic focal length recovery from pairwise homographies (when Auto-FOV is enabled).
4. **Global Alignment & Bundle Adjustment** — Spanning-tree initialization refined with Levenberg-Marquardt bundle adjustment in SO(3), followed by PCA wave correction to straighten the horizon.
5. **Spherical Projection** — Equirectangular warping of each source image onto a shared spherical canvas.
6. **Exposure Compensation** — Per-channel RGB gain balancing across overlapping regions.
7. **Seam Finding** — Distance transform and graph-cut seam optimization to minimize visible transitions.
8. **Blending** — Fast ROI multi-band Laplacian pyramid blending (or distance-weighted feathering).
9. **Auto-Crop** — Eroded exterior flood-fill to trim irregular black borders cleanly.

## Project Structure

```text
pano-stitcher/
├── index.html          # App layout and stitch controls
├── src/
│   ├── main.ts         # UI state, file handling, worker orchestration, 2D pan/zoom, export
│   ├── stitcher.ts     # Pure TypeScript panorama stitching pipeline
│   ├── worker.ts       # Web Worker entry point
│   ├── sphereViewer.ts # Custom WebGL 3D spherical panorama viewer
│   └── style.css       # Application styles
├── vite.config.ts      # Vite configuration (ES2022 target, ES module workers)
├── tsconfig.json       # TypeScript configuration
└── vercel.json         # Vercel deployment configuration
```

## Getting Started

### Prerequisites

- Node.js 18+ and npm

### Installation & Development

```bash
npm install
npm run dev
```

Open the local URL printed by Vite in your browser.

### Build & Preview

```bash
npm run build
npm run preview
```

## Deployment

The project outputs static files to `dist/` and includes a `vercel.json` config, so it can be deployed directly to Vercel or any static hosting provider (Cloudflare Pages, Netlify, GitHub Pages, etc.).

## Tips for Best Results

- Overlap adjacent shots by **25–40%**.
- Rotate the camera around its lens (nodal point) rather than stepping sideways to reduce parallax.
- Keep lighting and zoom consistent across shots; enable **Balance exposure** if brightness shifts between frames.
- Leave **Auto-estimate FOV** enabled unless you know the exact horizontal field of view of your lens.
