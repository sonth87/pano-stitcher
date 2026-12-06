import './style.css';
import type { RawImageData, StitchOptions, StitchProgress, StitchResult } from './stitcher';
import { SphereViewer } from './sphereViewer';
import StitchWorker from './worker?worker';

interface LoadedFile {
  id: string;
  file: File;
  url: string;
}

type ViewMode = 'sphere' | 'flat';

const files: LoadedFile[] = [];
let worker: Worker | null = null;
let lastResult: StitchResult | null = null;
let viewMode: ViewMode = 'sphere';
let sphereViewer: SphereViewer | null = null;

// Pan / zoom state
let scale = 1;
let panX = 0;
let panY = 0;
let isPanning = false;
let panStartX = 0;
let panStartY = 0;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const fileInput = $<HTMLInputElement>('fileInput');
const dropzone = $<HTMLLabelElement>('dropzone');
const thumbs = $<HTMLDivElement>('thumbs');
const clearBtn = $<HTMLButtonElement>('clearBtn');
const fovRange = $<HTMLInputElement>('fovRange');
const fovVal = $<HTMLSpanElement>('fovVal');
const autoFovChk = $<HTMLInputElement>('autoFov');
const manualFovWrap = $<HTMLDivElement>('manualFovWrap');
const confidenceRange = $<HTMLInputElement>('confidenceRange');
const confidenceVal = $<HTMLSpanElement>('confidenceVal');
const workWidthSel = $<HTMLSelectElement>('workWidth');
const maxWidthSel = $<HTMLSelectElement>('maxWidth');
const blendModeSel = $<HTMLSelectElement>('blendMode');
const autoCropChk = $<HTMLInputElement>('autoCrop');
const exposureChk = $<HTMLInputElement>('exposureComp');
const straightenChk = $<HTMLInputElement>('straighten');
const stitchBtn = $<HTMLButtonElement>('stitchBtn');

const meta = $<HTMLSpanElement>('meta');
const exportGroup = $<HTMLDivElement>('exportGroup');
const exportFormat = $<HTMLSelectElement>('exportFormat');
const downloadBtn = $<HTMLButtonElement>('downloadBtn');

const viewport = $<HTMLElement>('viewport');
const emptyState = $<HTMLDivElement>('emptyState');
const progressWrap = $<HTMLDivElement>('progressWrap');
const progressStage = $<HTMLDivElement>('progressStage');
const progressBar = $<HTMLDivElement>('progressBar');
const errorBanner = $<HTMLDivElement>('errorBanner');
const canvasStage = $<HTMLDivElement>('canvasStage');
const resultCanvas = $<HTMLCanvasElement>('resultCanvas');
const sphereCanvas = $<HTMLCanvasElement>('sphereCanvas');
const viewSphereBtn = $<HTMLButtonElement>('viewSphereBtn');
const viewFlatBtn = $<HTMLButtonElement>('viewFlatBtn');
const zoomLabel = $<HTMLSpanElement>('zoomLabel');
const zoomResetBtn = $<HTMLButtonElement>('zoomResetBtn');

function showError(msg: string | null) {
  if (!msg) {
    errorBanner.hidden = true;
    errorBanner.textContent = '';
  } else {
    errorBanner.hidden = false;
    errorBanner.textContent = msg;
  }
}

function renderThumbs() {
  thumbs.innerHTML = '';
  for (const item of files) {
    const el = document.createElement('div');
    el.className = 'thumb';
    const img = document.createElement('img');
    img.src = item.url;
    img.alt = item.file.name;
    const rm = document.createElement('button');
    rm.type = 'button';
    rm.className = 'thumb-rm';
    rm.textContent = '×';
    rm.title = `Remove ${item.file.name}`;
    rm.addEventListener('click', () => {
      const idx = files.findIndex((f) => f.id === item.id);
      if (idx >= 0) {
        URL.revokeObjectURL(files[idx].url);
        files.splice(idx, 1);
        renderThumbs();
      }
    });
    el.append(img, rm);
    thumbs.append(el);
  }
  clearBtn.hidden = files.length === 0;
  stitchBtn.disabled = files.length < 2;
}

function addFiles(list: FileList | File[]) {
  showError(null);
  const incoming = Array.from(list).filter((f) => f.type.startsWith('image/'));
  incoming.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  for (const file of incoming) {
    files.push({
      id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
      file,
      url: URL.createObjectURL(file),
    });
  }
  renderThumbs();
}

fileInput.addEventListener('change', () => {
  if (fileInput.files) addFiles(fileInput.files);
  fileInput.value = '';
});

dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropzone.classList.add('dragover');
});
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('dragover');
  if (e.dataTransfer?.files) addFiles(e.dataTransfer.files);
});

clearBtn.addEventListener('click', () => {
  for (const f of files) URL.revokeObjectURL(f.url);
  files.length = 0;
  renderThumbs();
  showError(null);
});

function updateFovLabel() {
  const isAuto = autoFovChk.checked;
  manualFovWrap.hidden = isAuto;
  fovVal.textContent = isAuto ? 'Auto' : `${fovRange.value}°`;
}

fovRange.addEventListener('input', () => {
  updateFovLabel();
});

autoFovChk.addEventListener('change', updateFovLabel);
updateFovLabel();

confidenceRange.addEventListener('input', () => {
  confidenceVal.textContent = Number(confidenceRange.value).toFixed(2);
});

document.querySelectorAll<HTMLButtonElement>('.chip').forEach((btn) => {
  btn.addEventListener('click', () => {
    const v = btn.dataset.fov;
    if (v) {
      fovRange.value = v;
      autoFovChk.checked = false;
      updateFovLabel();
    }
  });
});

/** Lightweight EXIF parser to read FocalLengthIn35mmFilm (tag 0xA405) from JPEG for initial FOV hint */
async function readExifFovDeg(file: File, width: number, height: number): Promise<number | null> {
  try {
    const buf = await file.slice(0, 65536).arrayBuffer();
    const view = new DataView(buf);
    if (view.byteLength < 12 || view.getUint16(0, false) !== 0xffd8) return null;
    let off = 2;
    while (off + 4 < view.byteLength) {
      const marker = view.getUint16(off, false);
      const len = view.getUint16(off + 2, false);
      if (marker === 0xffe1 && off + 10 < view.byteLength) {
        if (view.getUint32(off + 4, false) === 0x45786966) {
          const tiff = off + 10;
          const isLE = view.getUint16(tiff, false) === 0x4949;
          const ifd0 = tiff + view.getUint32(tiff + 4, isLE);
          if (ifd0 + 2 >= view.byteLength) return null;
          const n0 = view.getUint16(ifd0, isLE);
          let exifIfd = 0;
          for (let i = 0; i < n0; i++) {
            const e = ifd0 + 2 + i * 12;
            if (e + 12 > view.byteLength) break;
            if (view.getUint16(e, isLE) === 0x8769) {
              exifIfd = tiff + view.getUint32(e + 8, isLE);
              break;
            }
          }
          if (exifIfd && exifIfd + 2 < view.byteLength) {
            const ne = view.getUint16(exifIfd, isLE);
            for (let i = 0; i < ne; i++) {
              const e = exifIfd + 2 + i * 12;
              if (e + 12 > view.byteLength) break;
              if (view.getUint16(e, isLE) === 0xa405) {
                const f35 = view.getUint16(e + 8, isLE);
                if (f35 >= 10 && f35 <= 200) {
                  // Compute horizontal sensor width on 35mm-equiv frame (diagonal 43.27mm)
                  const aspect = width / Math.max(1, height);
                  const sensorW = 43.2666 * (aspect / Math.hypot(aspect, 1));
                  const hFov = (2 * Math.atan(sensorW / (2 * f35)) * 180) / Math.PI;
                  return Math.round(Math.max(35, Math.min(105, hFov)));
                }
              }
            }
          }
        }
        break;
      }
      if (len < 2) break;
      off += 2 + len;
    }
  } catch {
    // Ignore malformed EXIF
  }
  return null;
}

async function decodeToRaw(file: File, workWidth: number): Promise<RawImageData> {
  const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
  const scaleRatio = bmp.width > workWidth ? workWidth / bmp.width : 1;
  const w = Math.max(2, Math.round(bmp.width * scaleRatio));
  const h = Math.max(2, Math.round(bmp.height * scaleRatio));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(bmp, 0, 0, w, h);
  bmp.close();
  const imgData = ctx.getImageData(0, 0, w, h);
  return { width: w, height: h, data: imgData.data, name: file.name };
}

function ensureSphereViewer(): SphereViewer | null {
  if (sphereViewer) return sphereViewer;
  try {
    sphereViewer = new SphereViewer(sphereCanvas, (fovDeg) => {
      if (viewMode === 'sphere') {
        zoomLabel.textContent = `${Math.round(fovDeg)}°`;
      }
    });
    return sphereViewer;
  } catch {
    return null;
  }
}

function setViewMode(mode: ViewMode) {
  if (mode === 'sphere' && !ensureSphereViewer()) {
    mode = 'flat';
  }
  viewMode = mode;
  const isSphere = mode === 'sphere';
  sphereCanvas.hidden = !isSphere;
  resultCanvas.hidden = isSphere;
  viewSphereBtn.classList.toggle('active', isSphere);
  viewFlatBtn.classList.toggle('active', !isSphere);
  zoomResetBtn.textContent = isSphere ? 'Reset' : 'Fit';

  if (isSphere && sphereViewer) {
    sphereViewer.resize();
    zoomLabel.textContent = `${Math.round(sphereViewer.fovDeg)}°`;
  } else {
    fitToViewport();
  }
}

viewSphereBtn.addEventListener('click', () => setViewMode('sphere'));
viewFlatBtn.addEventListener('click', () => setViewMode('flat'));

function updateTransform() {
  resultCanvas.style.transform = `translate(calc(-50% + ${panX}px), calc(-50% + ${panY}px)) scale(${scale})`;
  if (viewMode === 'flat') {
    zoomLabel.textContent = `${Math.round(scale * 100)}%`;
  }
}

function fitToViewport() {
  if (!lastResult) return;
  const rect = viewport.getBoundingClientRect();
  const pad = 40;
  scale = Math.max(0.05, Math.min(1, (rect.width - pad) / lastResult.width, (rect.height - pad) / lastResult.height));
  panX = 0;
  panY = 0;
  updateTransform();
}

canvasStage.addEventListener('wheel', (e) => {
  if (viewMode !== 'flat') return;
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
  scale = Math.max(0.1, Math.min(4, scale * factor));
  updateTransform();
}, { passive: false });

canvasStage.addEventListener('pointerdown', (e) => {
  if (viewMode !== 'flat') return;
  if ((e.target as HTMLElement).closest('.zoom-controls, .view-toggle')) return;
  isPanning = true;
  panStartX = e.clientX - panX;
  panStartY = e.clientY - panY;
  canvasStage.classList.add('panning');
  canvasStage.setPointerCapture(e.pointerId);
});

canvasStage.addEventListener('pointermove', (e) => {
  if (!isPanning) return;
  panX = e.clientX - panStartX;
  panY = e.clientY - panStartY;
  updateTransform();
});

canvasStage.addEventListener('pointerup', () => {
  isPanning = false;
  canvasStage.classList.remove('panning');
});

$('zoomInBtn').addEventListener('click', () => {
  if (viewMode === 'sphere' && sphereViewer) {
    sphereViewer.setFov(sphereViewer.fovDeg - 8);
  } else {
    scale = Math.min(4, scale * 1.25);
    updateTransform();
  }
});
$('zoomOutBtn').addEventListener('click', () => {
  if (viewMode === 'sphere' && sphereViewer) {
    sphereViewer.setFov(sphereViewer.fovDeg + 8);
  } else {
    scale = Math.max(0.1, scale / 1.25);
    updateTransform();
  }
});
zoomResetBtn.addEventListener('click', () => {
  if (viewMode === 'sphere' && sphereViewer) {
    sphereViewer.resetView();
  } else {
    fitToViewport();
  }
});

window.addEventListener('resize', () => {
  if (!lastResult) return;
  if (viewMode === 'sphere' && sphereViewer) {
    sphereViewer.resize();
  } else {
    fitToViewport();
  }
});

stitchBtn.addEventListener('click', async () => {
  if (files.length < 2) return;
  showError(null);
  stitchBtn.disabled = true;
  progressWrap.hidden = false;
  progressStage.textContent = 'Decoding & resizing photos...';
  progressBar.style.width = '5%';

  try {
    const workW = Number(workWidthSel.value);
    const decoded: RawImageData[] = [];
    for (let i = 0; i < files.length; i++) {
      decoded.push(await decodeToRaw(files[i].file, workW));
      progressBar.style.width = `${Math.round(5 + ((i + 1) / files.length) * 10)}%`;
    }

    let initFov = Number(fovRange.value);
    if (autoFovChk.checked && decoded.length > 0) {
      const exifFov = await readExifFovDeg(files[0].file, decoded[0].width, decoded[0].height);
      if (exifFov !== null) {
        initFov = exifFov;
        fovRange.value = String(exifFov);
        updateFovLabel();
      }
    }

    const options: StitchOptions = {
      fovDeg: initFov,
      autoFov: autoFovChk.checked,
      confidence: Number(confidenceRange.value),
      maxWidth: Number(maxWidthSel.value),
      autoCrop: autoCropChk.checked,
      exposureComp: exposureChk.checked,
      straighten: straightenChk.checked,
      blendMode: blendModeSel.value as 'multiband' | 'feather',
    };

    if (worker) worker.terminate();
    const activeWorker = new StitchWorker();
    worker = activeWorker;

    activeWorker.onmessage = (e: MessageEvent<{ type: string; progress?: StitchProgress; result?: StitchResult; message?: string }>) => {
      const msg = e.data;
      if (msg.type === 'progress' && msg.progress) {
        progressStage.textContent = msg.progress.stage;
        progressBar.style.width = `${msg.progress.percent}%`;
      } else if (msg.type === 'done' && msg.result) {
        const res = msg.result;
        lastResult = res;
        resultCanvas.width = res.width;
        resultCanvas.height = res.height;
        const ctx = resultCanvas.getContext('2d')!;
        const imgData = new ImageData(new Uint8ClampedArray(res.data), res.width, res.height);
        ctx.putImageData(imgData, 0, 0);

        emptyState.hidden = true;
        canvasStage.hidden = false;
        exportGroup.hidden = false;
        progressWrap.hidden = true;
        stitchBtn.disabled = false;

        const aspect = (res.width / Math.max(1, res.height)).toFixed(2);
        meta.textContent = `${res.width} × ${res.height} (${aspect}:1) · ${res.usedCount}/${files.length} photos · FOV ${res.estimatedFovDeg}° · ${(res.elapsedMs / 1000).toFixed(2)}s`;

        const viewer = ensureSphereViewer();
        if (viewer) {
          viewer.setTexture(resultCanvas, res.bounds);
        }
        setViewMode(viewMode);
      } else if (msg.type === 'error') {
        progressWrap.hidden = true;
        stitchBtn.disabled = false;
        showError(msg.message ?? 'Stitching failed.');
      }
    };

    activeWorker.onerror = (err) => {
      progressWrap.hidden = true;
      stitchBtn.disabled = false;
      showError(err.message || 'Worker error during stitching.');
    };

    activeWorker.onmessageerror = () => {
      progressWrap.hidden = true;
      stitchBtn.disabled = false;
      showError('Failed to receive stitched panorama from worker.');
    };

    const transfers = decoded.map((d) => d.data.buffer);
    activeWorker.postMessage({ images: decoded, options }, transfers);
  } catch (err) {
    progressWrap.hidden = true;
    stitchBtn.disabled = false;
    showError(err instanceof Error ? err.message : String(err));
  }
});

downloadBtn.addEventListener('click', () => {
  if (!lastResult) return;
  const mime = exportFormat.value;
  const ext = mime === 'image/webp' ? 'webp' : mime === 'image/png' ? 'png' : 'jpg';
  resultCanvas.toBlob(
    (blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `panorama_${lastResult!.width}x${lastResult!.height}.${ext}`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    },
    mime,
    0.92,
  );
});
