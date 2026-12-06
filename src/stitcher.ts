export interface RawImageData {
  width: number;
  height: number;
  data: Uint8ClampedArray;
  name: string;
}

export interface StitchOptions {
  fovDeg: number;
  autoFov?: boolean;
  confidence?: number;
  maxWidth?: number;
  autoCrop: boolean;
  exposureComp: boolean;
  straighten: boolean;
  blendMode: 'multiband' | 'feather';
}

export interface StitchProgress {
  stage: string;
  percent: number;
}

export interface SphericalBounds {
  minTheta: number;
  maxTheta: number;
  minPhi: number;
  maxPhi: number;
}

export interface StitchResult {
  width: number;
  height: number;
  data: Uint8ClampedArray;
  rawWidth: number;
  rawHeight: number;
  usedCount: number;
  elapsedMs: number;
  estimatedFovDeg: number;
  bounds: SphericalBounds;
}

interface WarpedTile {
  x0: number;
  y0: number;
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  mask: Uint8Array;
}

interface Keypoint {
  x: number; // full-image x
  y: number; // full-image y
  cx: number; // centered x = x - fullW/2
  cy: number; // centered y = y - fullH/2
  angle: number;
  octave: number;
}

interface ImageFeatures {
  kps: Keypoint[];
  desc: Float32Array; // flat kps.length * DESC_LEN
  fullW: number;
  fullH: number;
}

interface InlierPair {
  ax: number; // centered in image A
  ay: number;
  bx: number; // centered in image B
  by: number;
}

interface PairMatch {
  a: number;
  b: number;
  H: Float64Array; // 3x3 homography mapping centered B -> centered A
  inliers: InlierPair[];
  confidence: number;
}

const PATCH_R = 4; // 9x9 rotated descriptor patch
const PATCH_DIM = PATCH_R * 2 + 1;
const DESC_LEN = PATCH_DIM * PATCH_DIM; // 81

// ---------- 3x3 Matrix & SO(3) Helpers ----------

function mat3Identity(): Float64Array {
  return new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
}

function mat3Mul(A: Float64Array, B: Float64Array): Float64Array {
  const C = new Float64Array(9);
  for (let r = 0; r < 3; r++) {
    const r3 = r * 3;
    const a0 = A[r3], a1 = A[r3 + 1], a2 = A[r3 + 2];
    C[r3] = a0 * B[0] + a1 * B[3] + a2 * B[6];
    C[r3 + 1] = a0 * B[1] + a1 * B[4] + a2 * B[7];
    C[r3 + 2] = a0 * B[2] + a1 * B[5] + a2 * B[8];
  }
  return C;
}

function mat3Transpose(A: Float64Array): Float64Array {
  return new Float64Array([
    A[0], A[3], A[6],
    A[1], A[4], A[7],
    A[2], A[5], A[8],
  ]);
}

function mat3Det(M: Float64Array): number {
  return (
    M[0] * (M[4] * M[8] - M[5] * M[7]) -
    M[1] * (M[3] * M[8] - M[5] * M[6]) +
    M[2] * (M[3] * M[7] - M[4] * M[6])
  );
}

function mat3Inv(M: Float64Array): Float64Array | null {
  const c00 = M[4] * M[8] - M[5] * M[7];
  const c01 = -(M[3] * M[8] - M[5] * M[6]);
  const c02 = M[3] * M[7] - M[4] * M[6];
  const det = M[0] * c00 + M[1] * c01 + M[2] * c02;
  if (Math.abs(det) < 1e-14) return null;
  const invDet = 1 / det;
  const out = new Float64Array(9);
  out[0] = c00 * invDet;
  out[1] = -(M[1] * M[8] - M[2] * M[7]) * invDet;
  out[2] = (M[1] * M[5] - M[2] * M[4]) * invDet;
  out[3] = c01 * invDet;
  out[4] = (M[0] * M[8] - M[2] * M[6]) * invDet;
  out[5] = -(M[0] * M[5] - M[2] * M[3]) * invDet;
  out[6] = c02 * invDet;
  out[7] = -(M[0] * M[7] - M[1] * M[6]) * invDet;
  out[8] = (M[0] * M[4] - M[1] * M[3]) * invDet;
  return out;
}

/**
 * Project a 3x3 matrix onto SO(3) using Newton polar decomposition.
 */
function projectSO3(M: Float64Array): Float64Array {
  let normSq = 0;
  for (let i = 0; i < 9; i++) normSq += M[i] * M[i];
  if (normSq < 1e-12) return mat3Identity();

  const scale = Math.sqrt(normSq / 3);
  const R = new Float64Array(9);
  for (let i = 0; i < 9; i++) R[i] = M[i] / scale;

  if (mat3Det(R) < 0) {
    for (let i = 0; i < 9; i++) R[i] = -R[i];
  }

  for (let iter = 0; iter < 10; iter++) {
    const inv = mat3Inv(R);
    if (!inv) return mat3Identity();
    R[0] = 0.5 * (R[0] + inv[0]);
    R[1] = 0.5 * (R[1] + inv[3]);
    R[2] = 0.5 * (R[2] + inv[6]);
    R[3] = 0.5 * (R[3] + inv[1]);
    R[4] = 0.5 * (R[4] + inv[4]);
    R[5] = 0.5 * (R[5] + inv[7]);
    R[6] = 0.5 * (R[6] + inv[2]);
    R[7] = 0.5 * (R[7] + inv[5]);
    R[8] = 0.5 * (R[8] + inv[8]);
  }
  return R;
}

/** Rodrigues exponential map: so(3) vector w -> SO(3) rotation matrix */
function rodrigues(wx: number, wy: number, wz: number): Float64Array {
  const theta = Math.hypot(wx, wy, wz);
  if (theta < 1e-10) {
    return new Float64Array([
      1, -wz, wy,
      wz, 1, -wx,
      -wy, wx, 1,
    ]);
  }
  const kx = wx / theta, ky = wy / theta, kz = wz / theta;
  const c = Math.cos(theta), s = Math.sin(theta), t = 1 - c;
  return new Float64Array([
    c + kx * kx * t, kx * ky * t - kz * s, kx * kz * t + ky * s,
    ky * kx * t + kz * s, c + ky * ky * t, ky * kz * t - kx * s,
    kz * kx * t - ky * s, kz * ky * t + kx * s, c + kz * kz * t,
  ]);
}

/** Symmetric 3x3 smallest eigenvector via Jacobi rotations (for PCA wave correction) */
function smallestEigenvectorSym3(M: Float64Array): [number, number, number] {
  const A = new Float64Array(M);
  const V = mat3Identity();
  for (let iter = 0; iter < 24; iter++) {
    // Find largest off-diagonal element
    const pairs: [number, number][] = [[0, 1], [0, 2], [1, 2]];
    let p = 0, q = 1, maxOff = Math.abs(A[1]);
    for (const [i, j] of pairs) {
      const v = Math.abs(A[i * 3 + j]);
      if (v > maxOff) {
        maxOff = v;
        p = i;
        q = j;
      }
    }
    if (maxOff < 1e-12) break;
    const app = A[p * 3 + p], aqq = A[q * 3 + q], apq = A[p * 3 + q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    A[p * 3 + p] = app - t * apq;
    A[q * 3 + q] = aqq + t * apq;
    A[p * 3 + q] = 0;
    A[q * 3 + p] = 0;
    const r = 3 - p - q;
    const arp = A[r * 3 + p], arq = A[r * 3 + q];
    A[r * 3 + p] = A[p * 3 + r] = c * arp - s * arq;
    A[r * 3 + q] = A[q * 3 + r] = s * arp + c * arq;

    for (let k = 0; k < 3; k++) {
      const vkp = V[k * 3 + p], vkq = V[k * 3 + q];
      V[k * 3 + p] = c * vkp - s * vkq;
      V[k * 3 + q] = s * vkp + c * vkq;
    }
  }
  let minIdx = 0;
  if (A[4] < A[minIdx * 4]) minIdx = 1;
  if (A[8] < A[minIdx * 4]) minIdx = 2;
  return [V[minIdx], V[3 + minIdx], V[6 + minIdx]];
}

/** Solve dense linear system A * x = b (Gaussian elimination with partial pivoting) */
function solveLinearSystem(A: Float64Array, b: Float64Array, n: number): Float64Array | null {
  const M = new Float64Array(A);
  const rhs = new Float64Array(b);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    let maxVal = Math.abs(M[col * n + col]);
    for (let row = col + 1; row < n; row++) {
      const v = Math.abs(M[row * n + col]);
      if (v > maxVal) {
        maxVal = v;
        pivot = row;
      }
    }
    if (maxVal < 1e-12) return null;
    if (pivot !== col) {
      for (let k = col; k < n; k++) {
        const tmp = M[col * n + k];
        M[col * n + k] = M[pivot * n + k];
        M[pivot * n + k] = tmp;
      }
      const tb = rhs[col];
      rhs[col] = rhs[pivot];
      rhs[pivot] = tb;
    }
    const diag = M[col * n + col];
    for (let row = col + 1; row < n; row++) {
      const f = M[row * n + col] / diag;
      if (f === 0) continue;
      for (let k = col + 1; k < n; k++) {
        M[row * n + k] -= f * M[col * n + k];
      }
      rhs[row] -= f * rhs[col];
    }
  }
  const x = new Float64Array(n);
  for (let row = n - 1; row >= 0; row--) {
    let s = rhs[row];
    for (let k = row + 1; k < n; k++) s -= M[row * n + k] * x[k];
    x[row] = s / M[row * n + row];
  }
  return x;
}

function focalLengthForImage(w: number, fovDeg: number): number {
  const halfFovRad = (fovDeg * Math.PI) / 360;
  return (w * 0.5) / Math.tan(halfFovRad);
}

function fovDegFromFocal(w: number, f: number): number {
  return (2 * Math.atan((w * 0.5) / Math.max(1e-3, f)) * 180) / Math.PI;
}

// ---------- Multi-Scale Rotation-Invariant Feature Detection ----------

function downsampleGrayArea(img: RawImageData, maxDim = 640): { gray: Float32Array; w: number; h: number; scale: number } {
  const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
  const w = Math.max(32, Math.round(img.width * scale));
  const h = Math.max(32, Math.round(img.height * scale));
  const gray = new Float32Array(w * h);

  const rx = img.width / w;
  const ry = img.height / h;
  const data = img.data;
  const iw = img.width;
  const ih = img.height;

  for (let y = 0; y < h; y++) {
    const sy0 = Math.floor(y * ry);
    const sy1 = Math.min(ih, Math.max(sy0 + 1, Math.ceil((y + 1) * ry)));
    for (let x = 0; x < w; x++) {
      const sx0 = Math.floor(x * rx);
      const sx1 = Math.min(iw, Math.max(sx0 + 1, Math.ceil((x + 1) * rx)));
      let sum = 0;
      let cnt = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        const row = sy * iw;
        for (let sx = sx0; sx < sx1; sx++) {
          const o = (row + sx) * 4;
          sum += 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2];
          cnt++;
        }
      }
      gray[y * w + x] = sum / cnt;
    }
  }
  return { gray, w, h, scale };
}

function blurGray5(src: Float32Array, w: number, h: number): Float32Array {
  const tmp = new Float32Array(w * h);
  const dst = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const xm2 = x >= 2 ? x - 2 : 0;
      const xm1 = x >= 1 ? x - 1 : 0;
      const xp1 = x + 1 < w ? x + 1 : w - 1;
      const xp2 = x + 2 < w ? x + 2 : w - 1;
      tmp[row + x] =
        0.0625 * src[row + xm2] +
        0.25 * src[row + xm1] +
        0.375 * src[row + x] +
        0.25 * src[row + xp1] +
        0.0625 * src[row + xp2];
    }
  }
  for (let y = 0; y < h; y++) {
    const ym2 = (y >= 2 ? y - 2 : 0) * w;
    const ym1 = (y >= 1 ? y - 1 : 0) * w;
    const y0 = y * w;
    const yp1 = (y + 1 < h ? y + 1 : h - 1) * w;
    const yp2 = (y + 2 < h ? y + 2 : h - 1) * w;
    for (let x = 0; x < w; x++) {
      dst[y0 + x] =
        0.0625 * tmp[ym2 + x] +
        0.25 * tmp[ym1 + x] +
        0.375 * tmp[y0 + x] +
        0.25 * tmp[yp1 + x] +
        0.0625 * tmp[yp2 + x];
    }
  }
  return dst;
}

function decimateGray2(src: Float32Array, w: number, h: number): { gray: Float32Array; w: number; h: number } {
  const nw = Math.max(16, Math.floor(w / 2));
  const nh = Math.max(16, Math.floor(h / 2));
  const out = new Float32Array(nw * nh);
  for (let y = 0; y < nh; y++) {
    const sy = y * 2;
    for (let x = 0; x < nw; x++) {
      out[y * nw + x] = src[sy * w + x * 2];
    }
  }
  return { gray: out, w: nw, h: nh };
}

function sampleBilinearGray(gray: Float32Array, w: number, h: number, x: number, y: number): number {
  const x0 = Math.max(0, Math.min(w - 2, Math.floor(x)));
  const y0 = Math.max(0, Math.min(h - 2, Math.floor(y)));
  const fx = Math.max(0, Math.min(1, x - x0));
  const fy = Math.max(0, Math.min(1, y - y0));
  const i00 = y0 * w + x0;
  return (
    gray[i00] * (1 - fx) * (1 - fy) +
    gray[i00 + 1] * fx * (1 - fy) +
    gray[i00 + w] * (1 - fx) * fy +
    gray[i00 + w + 1] * fx * fy
  );
}

function detectOctaveFeatures(
  gray: Float32Array,
  w: number,
  h: number,
  octave: number,
  scaleToFull: number,
  fullW: number,
  fullH: number,
  gridN: number,
  perCell: number,
  kpsOut: Keypoint[],
  descsOut: Float32Array[],
): void {
  const ix = new Float32Array(w * h);
  const iy = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const i = row + x;
      ix[i] =
        -gray[i - w - 1] + gray[i - w + 1]
        - 2 * gray[i - 1] + 2 * gray[i + 1]
        - gray[i + w - 1] + gray[i + w + 1];
      iy[i] =
        -gray[i - w - 1] - 2 * gray[i - w] - gray[i - w + 1]
        + gray[i + w - 1] + 2 * gray[i + w] + gray[i + w + 1];
    }
  }

  const score = new Float32Array(w * h);
  const patchStep = 1.5;
  const margin = Math.ceil(PATCH_R * patchStep * 1.45) + 3;
  for (let y = margin; y < h - margin; y++) {
    for (let x = margin; x < w - margin; x++) {
      let sxx = 0, syy = 0, sxy = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const r = (y + dy) * w + x;
        for (let dx = -1; dx <= 1; dx++) {
          const gx = ix[r + dx];
          const gy = iy[r + dx];
          sxx += gx * gx;
          syy += gy * gy;
          sxy += gx * gy;
        }
      }
      const det = sxx * syy - sxy * sxy;
      const tr = sxx + syy;
      const rVal = det - 0.04 * tr * tr;
      if (rVal > 800) score[y * w + x] = rVal;
    }
  }

  const cellW = w / gridN;
  const cellH = h / gridN;
  const cxFull = fullW * 0.5;
  const cyFull = fullH * 0.5;

  for (let cy = 0; cy < gridN; cy++) {
    const y0 = Math.max(margin, Math.floor(cy * cellH));
    const y1 = Math.min(h - margin, Math.floor((cy + 1) * cellH));
    for (let cx = 0; cx < gridN; cx++) {
      const x0 = Math.max(margin, Math.floor(cx * cellW));
      const x1 = Math.min(w - margin, Math.floor((cx + 1) * cellW));

      const cands: { x: number; y: number; s: number }[] = [];
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const s = score[y * w + x];
          if (s <= 0) continue;
          if (
            s >= score[(y - 1) * w + x - 1] && s >= score[(y - 1) * w + x] && s >= score[(y - 1) * w + x + 1] &&
            s >= score[y * w + x - 1] && s > score[y * w + x + 1] &&
            s > score[(y + 1) * w + x - 1] && s > score[(y + 1) * w + x] && s > score[(y + 1) * w + x + 1]
          ) {
            cands.push({ x, y, s });
          }
        }
      }
      cands.sort((a, b) => b.s - a.s);

      let kept = 0;
      for (let k = 0; k < cands.length && kept < perCell; k++) {
        const pt = cands[k];

        // Dominant orientation from 7x7 Gaussian-weighted gradient sum
        let gxSum = 0, gySum = 0;
        for (let dy = -3; dy <= 3; dy++) {
          const r = (pt.y + dy) * w + pt.x;
          for (let dx = -3; dx <= 3; dx++) {
            const wgt = Math.exp(-(dx * dx + dy * dy) / 8);
            gxSum += ix[r + dx] * wgt;
            gySum += iy[r + dx] * wgt;
          }
        }
        const angle = Math.atan2(gySum, gxSum);
        const ca = Math.cos(angle);
        const sa = Math.sin(angle);

        // Sample rotated 9x9 patch with spacing 1.5px
        const desc = new Float32Array(DESC_LEN);
        let mean = 0;
        let p = 0;
        for (let dy = -PATCH_R; dy <= PATCH_R; dy++) {
          const ly = dy * patchStep;
          for (let dx = -PATCH_R; dx <= PATCH_R; dx++) {
            const lx = dx * patchStep;
            const sx = pt.x + ca * lx - sa * ly;
            const sy = pt.y + sa * lx + ca * ly;
            const v = sampleBilinearGray(gray, w, h, sx, sy);
            desc[p++] = v;
            mean += v;
          }
        }
        mean /= DESC_LEN;
        let normSq = 0;
        for (let i = 0; i < DESC_LEN; i++) {
          desc[i] -= mean;
          normSq += desc[i] * desc[i];
        }
        if (normSq < 1e-3) continue;
        const invNorm = 1 / Math.sqrt(normSq);
        for (let i = 0; i < DESC_LEN; i++) desc[i] *= invNorm;

        // Sub-pixel Harris peak refinement via 1D parabolic fit in X and Y
        const sC = score[pt.y * w + pt.x];
        const sL = score[pt.y * w + pt.x - 1];
        const sR = score[pt.y * w + pt.x + 1];
        const sU = score[(pt.y - 1) * w + pt.x];
        const sD = score[(pt.y + 1) * w + pt.x];
        const denX = sL - 2 * sC + sR;
        const denY = sU - 2 * sC + sD;
        const subX = Math.abs(denX) > 1e-6 ? Math.max(-0.5, Math.min(0.5, 0.5 * (sL - sR) / denX)) : 0;
        const subY = Math.abs(denY) > 1e-6 ? Math.max(-0.5, Math.min(0.5, 0.5 * (sU - sD) / denY)) : 0;

        const fx = (pt.x + subX + 0.5) * scaleToFull;
        const fy = (pt.y + subY + 0.5) * scaleToFull;
        kpsOut.push({
          x: fx,
          y: fy,
          cx: fx - cxFull,
          cy: fy - cyFull,
          angle,
          octave,
        });
        descsOut.push(desc);
        kept++;
      }
    }
  }
}

function detectFeatures(img: RawImageData): ImageFeatures {
  const { gray: g0Raw, w: w0, h: h0, scale: s0 } = downsampleGrayArea(img, 760);
  const g0 = blurGray5(g0Raw, w0, h0);
  const { gray: g1Raw, w: w1, h: h1 } = decimateGray2(g0, w0, h0);
  const g1 = blurGray5(g1Raw, w1, h1);

  const kps: Keypoint[] = [];
  const descs: Float32Array[] = [];

  detectOctaveFeatures(g0, w0, h0, 0, 1 / s0, img.width, img.height, 16, 3, kps, descs);
  detectOctaveFeatures(g1, w1, h1, 1, 2 / s0, img.width, img.height, 10, 2, kps, descs);

  const flatDesc = new Float32Array(kps.length * DESC_LEN);
  for (let i = 0; i < descs.length; i++) {
    flatDesc.set(descs[i], i * DESC_LEN);
  }
  return { kps, desc: flatDesc, fullW: img.width, fullH: img.height };
}

// ---------- Homography DLT + RANSAC + OpenCV Confidence Matching ----------

/** Solve 3x3 homography H mapping (bx, by) -> (ax, ay) from 4+ point pairs via normalized DLT */
function solveHomographyDLT(pts: InlierPair[]): Float64Array | null {
  const n = pts.length;
  if (n < 4) return null;

  // Hartley normalization for numerical stability
  let mAx = 0, mAy = 0, mBx = 0, mBy = 0;
  for (let i = 0; i < n; i++) {
    mAx += pts[i].ax; mAy += pts[i].ay;
    mBx += pts[i].bx; mBy += pts[i].by;
  }
  mAx /= n; mAy /= n; mBx /= n; mBy /= n;

  let dA = 0, dB = 0;
  for (let i = 0; i < n; i++) {
    dA += Math.hypot(pts[i].ax - mAx, pts[i].ay - mAy);
    dB += Math.hypot(pts[i].bx - mBx, pts[i].by - mBy);
  }
  if (dA < 1e-6 || dB < 1e-6) return null;
  const sA = (Math.SQRT2 * n) / dA;
  const sB = (Math.SQRT2 * n) / dB;

  // Solve 8x8 linear system (setting h22 = 1 in normalized frame) via normal equations A^T A h = A^T b
  const ATA = new Float64Array(64);
  const ATb = new Float64Array(8);
  const row1 = new Float64Array(8);
  const row2 = new Float64Array(8);

  for (let i = 0; i < n; i++) {
    const x = (pts[i].bx - mBx) * sB;
    const y = (pts[i].by - mBy) * sB;
    const u = (pts[i].ax - mAx) * sA;
    const v = (pts[i].ay - mAy) * sA;

    row1[0] = x; row1[1] = y; row1[2] = 1; row1[3] = 0; row1[4] = 0; row1[5] = 0; row1[6] = -u * x; row1[7] = -u * y;
    row2[0] = 0; row2[1] = 0; row2[2] = 0; row2[3] = x; row2[4] = y; row2[5] = 1; row2[6] = -v * x; row2[7] = -v * y;

    for (let r = 0; r < 8; r++) {
      const r1 = row1[r], r2 = row2[r];
      ATb[r] += r1 * u + r2 * v;
      const r8 = r * 8;
      for (let c = r; c < 8; c++) {
        ATA[r8 + c] += r1 * row1[c] + r2 * row2[c];
      }
    }
  }
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < r; c++) ATA[r * 8 + c] = ATA[c * 8 + r];
    ATA[r * 8 + r] += 1e-9;
  }

  const h8 = solveLinearSystem(ATA, ATb, 8);
  if (!h8) return null;

  const Hn = new Float64Array([
    h8[0], h8[1], h8[2],
    h8[3], h8[4], h8[5],
    h8[6], h8[7], 1,
  ]);

  // Denormalize: H = T_A^-1 * Hn * T_B
  const invTA = new Float64Array([
    1 / sA, 0, mAx,
    0, 1 / sA, mAy,
    0, 0, 1,
  ]);
  const TB = new Float64Array([
    sB, 0, -sB * mBx,
    0, sB, -sB * mBy,
    0, 0, 1,
  ]);
  const H = mat3Mul(invTA, mat3Mul(Hn, TB));
  if (Math.abs(H[8]) > 1e-10) {
    const inv = 1 / H[8];
    for (let i = 0; i < 9; i++) H[i] *= inv;
  }
  return H;
}

function matchPair(
  aIdx: number,
  bIdx: number,
  fa: ImageFeatures,
  fb: ImageFeatures,
  confidenceThresh: number,
): PairMatch | null {
  const ka = fa.kps;
  const kb = fb.kps;
  const na = ka.length;
  const nb = kb.length;
  if (na < 10 || nb < 10) return null;

  const daAll = fa.desc;
  const dbAll = fb.desc;

  // Forward matching with Lowe's ratio test (distance^2 = 2*(1 - dot))
  const raw: InlierPair[] = [];
  const bestForB = new Map<number, { idx: number; dot: number }>();

  for (let i = 0; i < na; i++) {
    const oa = i * DESC_LEN;
    let best = -2;
    let second = -2;
    let bestJ = -1;

    for (let j = 0; j < nb; j++) {
      const ob = j * DESC_LEN;
      let dot = 0;
      for (let k = 0; k < DESC_LEN; k++) {
        dot += daAll[oa + k] * dbAll[ob + k];
      }
      if (dot > best) {
        second = best;
        best = dot;
        bestJ = j;
      } else if (dot > second) {
        second = dot;
      }
    }

    if (bestJ >= 0 && best > 0.62 && (1 - best) < 0.72 * (1 - second)) {
      const prev = bestForB.get(bestJ);
      if (!prev || best > prev.dot) {
        bestForB.set(bestJ, { idx: i, dot: best });
      }
    }
  }

  for (const [j, entry] of bestForB.entries()) {
    const pa = ka[entry.idx];
    const pb = kb[j];
    raw.push({ ax: pa.cx, ay: pa.cy, bx: pb.cx, by: pb.cy });
  }

  const m = raw.length;
  if (m < 10) return null;

  // Homography RANSAC (tight threshold matching OpenCV ~3px at 600px scale)
  const fullDim = Math.max(fa.fullW, fa.fullH, fb.fullW, fb.fullH);
  const threshPx = Math.max(5, fullDim * 0.005);
  const threshSq = threshPx * threshPx;

  let seed = (aIdx * 73856093) ^ (bIdx * 19349663) ^ 0x5f3759df;
  const nextRand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed;
  };

  let bestH: Float64Array | null = null;
  let bestInliers = 0;
  const sample4: InlierPair[] = new Array(4);
  const maxTrials = Math.min(800, Math.max(250, m * 8));

  for (let t = 0; t < maxTrials; t++) {
    const i0 = nextRand() % m;
    const i1 = nextRand() % m;
    const i2 = nextRand() % m;
    const i3 = nextRand() % m;
    if (i0 === i1 || i0 === i2 || i0 === i3 || i1 === i2 || i1 === i3 || i2 === i3) continue;

    sample4[0] = raw[i0];
    sample4[1] = raw[i1];
    sample4[2] = raw[i2];
    sample4[3] = raw[i3];

    const H = solveHomographyDLT(sample4);
    if (!H) continue;
    const det = mat3Det(H);
    if (Math.abs(det) < 1e-6 || !Number.isFinite(det)) continue;

    let cnt = 0;
    for (let k = 0; k < m; k++) {
      const p = raw[k];
      const w = H[6] * p.bx + H[7] * p.by + H[8];
      if (w <= 1e-4) continue;
      const px = (H[0] * p.bx + H[1] * p.by + H[2]) / w;
      const py = (H[3] * p.bx + H[4] * p.by + H[5]) / w;
      const ex = px - p.ax;
      const ey = py - p.ay;
      if (ex * ex + ey * ey <= threshSq) cnt++;
    }

    if (cnt > bestInliers) {
      bestInliers = cnt;
      bestH = H;
      if (bestInliers > m * 0.85 && t > 80) break;
    }
  }

  if (!bestH || bestInliers < 10) return null;

  // Refine H on inliers (2 passes: coarse -> tight)
  let H = bestH;
  let inliers: InlierPair[] = [];
  for (const mult of [1.0, 0.6]) {
    const tSq = (threshPx * mult) * (threshPx * mult);
    const nextInliers: InlierPair[] = [];
    for (let k = 0; k < m; k++) {
      const p = raw[k];
      const w = H[6] * p.bx + H[7] * p.by + H[8];
      if (w <= 1e-4) continue;
      const px = (H[0] * p.bx + H[1] * p.by + H[2]) / w;
      const py = (H[3] * p.bx + H[4] * p.by + H[5]) / w;
      const ex = px - p.ax;
      const ey = py - p.ay;
      if (ex * ex + ey * ey <= tSq) nextInliers.push(p);
    }
    if (nextInliers.length < 10) return null;
    const refined = solveHomographyDLT(nextInliers);
    if (!refined) return null;
    H = refined;
    inliers = nextInliers;
  }

  // OpenCV BestOf2NearestMatcher probabilistic confidence score:
  // conf = num_inliers / (8 + 0.3 * num_overlap_matches)
  const halfWa = fa.fullW * 0.55;
  const halfHa = fa.fullH * 0.55;
  let overlapMatches = 0;
  for (let k = 0; k < m; k++) {
    const p = raw[k];
    const w = H[6] * p.bx + H[7] * p.by + H[8];
    if (w <= 1e-4) continue;
    const px = (H[0] * p.bx + H[1] * p.by + H[2]) / w;
    const py = (H[3] * p.bx + H[4] * p.by + H[5]) / w;
    if (Math.abs(px) <= halfWa && Math.abs(py) <= halfHa) overlapMatches++;
  }
  const denom = 8 + 0.3 * Math.max(inliers.length, overlapMatches);
  const confidence = inliers.length / denom;
  if (confidence < confidenceThresh) return null;

  return { a: aIdx, b: bIdx, H, inliers, confidence };
}

// ---------- Focal Length Estimation from Homographies (OpenCV focalsFromHomography) ----------

function estimateInitialFocal(
  images: RawImageData[],
  matches: PairMatch[],
  fallbackFovDeg: number,
  autoFov: boolean,
): number {
  const avgW = images.reduce((acc, im) => acc + im.width, 0) / images.length;
  const fallbackF = focalLengthForImage(avgW, fallbackFovDeg);
  if (!autoFov || matches.length === 0) return fallbackF;

  const minF = focalLengthForImage(avgW, 120);
  const maxF = focalLengthForImage(avgW, 24);
  const estimates: number[] = [];

  for (const m of matches) {
    const h = m.H;
    const d1 = h[6] * h[7];
    const d2 = (h[7] - h[6]) * (h[7] + h[6]);
    const v1 = -(h[0] * h[1] + h[3] * h[4]);
    const v2 = h[0] * h[0] + h[3] * h[3] - h[1] * h[1] - h[4] * h[4];

    let f0ok = false, f1ok = false;
    let f0 = 0, f1 = 0;

    if (Math.abs(d1) > 1e-7 && v1 / d1 > 0) {
      f1 = Math.sqrt(v1 / d1);
      f1ok = f1 >= minF && f1 <= maxF;
    }
    if (Math.abs(d2) > 1e-7 && v2 / d2 > 0) {
      f0 = Math.sqrt(v2 / d2);
      f0ok = f0 >= minF && f0 <= maxF;
    }

    if (f0ok && f1ok) {
      estimates.push(Math.sqrt(f0 * f1));
    } else if (f1ok) {
      estimates.push(f1);
    } else if (f0ok) {
      estimates.push(f0);
    }
  }

  if (estimates.length < 2) return fallbackF;
  estimates.sort((a, b) => a - b);
  return estimates[Math.floor(estimates.length / 2)];
}

function rotationFromHomography(H: Float64Array, f: number): Float64Array {
  // R = K^-1 * H * K with K = diag(f, f, 1)
  const invF = 1 / f;
  const M = new Float64Array([
    H[0], H[1], H[2] * invF,
    H[3], H[4], H[5] * invF,
    H[6] * f, H[7] * f, H[8],
  ]);
  return projectSO3(M);
}

// ---------- Global Alignment + Levenberg-Marquardt Bundle Adjustment + PCA Wave Correction ----------

function solveGlobalAlignment(
  n: number,
  images: RawImageData[],
  matches: PairMatch[],
  initFocal: number,
  autoFov: boolean,
  straighten: boolean,
): { rotations: Float64Array[]; focals: number[]; connected: boolean[] } {
  interface Edge {
    a: number;
    b: number;
    R: Float64Array; // ray_a = R * ray_b
    weight: number;
  }

  const adj: Edge[][] = Array.from({ length: n }, () => []);
  for (const m of matches) {
    const R = rotationFromHomography(m.H, initFocal);
    const w = m.inliers.length * m.confidence;
    adj[m.a].push({ a: m.a, b: m.b, R, weight: w });
    adj[m.b].push({ a: m.b, b: m.a, R: mat3Transpose(R), weight: w });
  }

  // Largest connected component
  const visited = new Array<boolean>(n).fill(false);
  let bestComp: number[] = [];
  let bestCompWeight = -1;

  for (let start = 0; start < n; start++) {
    if (visited[start] || adj[start].length === 0) continue;
    const comp: number[] = [];
    const queue = [start];
    visited[start] = true;
    let compW = 0;
    while (queue.length > 0) {
      const u = queue.shift()!;
      comp.push(u);
      for (const e of adj[u]) {
        compW += e.weight;
        if (!visited[e.b]) {
          visited[e.b] = true;
          queue.push(e.b);
        }
      }
    }
    if (comp.length > bestComp.length || (comp.length === bestComp.length && compW > bestCompWeight)) {
      bestComp = comp;
      bestCompWeight = compW;
    }
  }

  const rotations: Float64Array[] = Array.from({ length: n }, () => mat3Identity());
  const connected = new Array<boolean>(n).fill(false);
  if (bestComp.length < 2) return { rotations, focals: new Array<number>(n).fill(initFocal), connected };

  // Root = most connected image in component
  let root = bestComp[0];
  let bestDeg = -1;
  for (const i of bestComp) {
    const deg = adj[i].reduce((acc, e) => acc + e.weight, 0);
    if (deg > bestDeg) {
      bestDeg = deg;
      root = i;
    }
  }

  // Maximum Spanning Tree initialization
  connected[root] = true;
  for (let step = 0; step < bestComp.length - 1; step++) {
    let bestEdge: Edge | null = null;
    for (const i of bestComp) {
      if (!connected[i]) continue;
      for (const e of adj[i]) {
        if (!connected[e.b] && (!bestEdge || e.weight > bestEdge.weight)) {
          bestEdge = e;
        }
      }
    }
    if (!bestEdge) break;
    connected[bestEdge.b] = true;
    rotations[bestEdge.b] = projectSO3(mat3Mul(rotations[bestEdge.a], bestEdge.R));
  }

  // Coarse SO(3) rotation averaging warm-start
  for (let iter = 0; iter < 16; iter++) {
    for (const i of bestComp) {
      if (!connected[i] || i === root) continue;
      const acc = new Float64Array(9);
      let sw = 0;
      for (const e of adj[i]) {
        if (!connected[e.b]) continue;
        const pred = mat3Mul(rotations[e.b], mat3Transpose(e.R));
        for (let k = 0; k < 9; k++) acc[k] += pred[k] * e.weight;
        sw += e.weight;
      }
      if (sw > 0) rotations[i] = projectSO3(acc);
    }
  }

  // Levenberg-Marquardt Bundle Adjustment (OpenCV BundleAdjusterRay with per-camera focal lengths)
  const active = bestComp.filter((i) => connected[i]);
  const camParamIdx = new Map<number, number>();
  const fParamMap = new Map<number, number>();
  let pCount = 0;
  for (const i of active) {
    if (i !== root) {
      camParamIdx.set(i, pCount);
      pCount += 3;
    }
    if (autoFov) {
      fParamMap.set(i, pCount);
      pCount += 1;
    }
  }

  // Subsample up to 160 inliers per active pair for tight sub-pixel LM
  const baPairs: { a: number; b: number; pts: InlierPair[] }[] = [];
  for (const m of matches) {
    if (!connected[m.a] || !connected[m.b]) continue;
    const step = Math.max(1, Math.floor(m.inliers.length / 160));
    const pts: InlierPair[] = [];
    for (let k = 0; k < m.inliers.length; k += step) pts.push(m.inliers[k]);
    baPairs.push({ a: m.a, b: m.b, pts });
  }

  const focals = new Array<number>(n).fill(initFocal);
  const avgW = images.reduce((acc, im) => acc + im.width, 0) / images.length;
  const minF = focalLengthForImage(avgW, 120);
  const maxF = focalLengthForImage(avgW, 24);
  const huberDelta = 0.003; // ~0.17 deg, tight sub-pixel BA suppressing parallax outliers
  const focalRegWeight = 0.45; // strong consistency across frames of the same lens

  const computeCost = (rots: Float64Array[], fVals: number[]): number => {
    let cost = 0;
    for (const pair of baPairs) {
      const Ra = rots[pair.a];
      const Rb = rots[pair.b];
      const fa = fVals[pair.a];
      const fb = fVals[pair.b];
      for (const p of pair.pts) {
        const invLa = 1 / Math.hypot(p.ax, p.ay, fa);
        const lax = p.ax * invLa, lay = p.ay * invLa, laz = fa * invLa;
        const rax = Ra[0] * lax + Ra[1] * lay + Ra[2] * laz;
        const ray = Ra[3] * lax + Ra[4] * lay + Ra[5] * laz;
        const raz = Ra[6] * lax + Ra[7] * lay + Ra[8] * laz;

        const invLb = 1 / Math.hypot(p.bx, p.by, fb);
        const lbx = p.bx * invLb, lby = p.by * invLb, lbz = fb * invLb;
        const rbx = Rb[0] * lbx + Rb[1] * lby + Rb[2] * lbz;
        const rby = Rb[3] * lbx + Rb[4] * lby + Rb[5] * lbz;
        const rbz = Rb[6] * lbx + Rb[7] * lby + Rb[8] * lbz;

        const ex = rax - rbx, ey = ray - rby, ez = raz - rbz;
        const e = Math.hypot(ex, ey, ez);
        cost += e <= huberDelta ? 0.5 * e * e : huberDelta * (e - 0.5 * huberDelta);
      }
    }
    if (autoFov && active.length > 1) {
      let meanLogF = 0;
      for (const i of active) meanLogF += Math.log(fVals[i]);
      meanLogF /= active.length;
      for (const i of active) {
        const d = Math.log(fVals[i]) - meanLogF;
        cost += 0.5 * focalRegWeight * d * d;
      }
    }
    return cost;
  };

  if (pCount > 0 && baPairs.length > 0) {
    let curCost = computeCost(rotations, focals);
    let lambda = 1e-3;
    const JTJ = new Float64Array(pCount * pCount);
    const JTr = new Float64Array(pCount);

    for (let iter = 0; iter < 25; iter++) {
      JTJ.fill(0);
      JTr.fill(0);

      for (const pair of baPairs) {
        const Ra = rotations[pair.a];
        const Rb = rotations[pair.b];
        const fa = focals[pair.a];
        const fb = focals[pair.b];
        const idxA = camParamIdx.get(pair.a) ?? -1;
        const idxB = camParamIdx.get(pair.b) ?? -1;
        const fIdxA = fParamMap.get(pair.a) ?? -1;
        const fIdxB = fParamMap.get(pair.b) ?? -1;

        for (const p of pair.pts) {
          const laSq = p.ax * p.ax + p.ay * p.ay + fa * fa;
          const invLa = 1 / Math.sqrt(laSq);
          const lax = p.ax * invLa, lay = p.ay * invLa, laz = fa * invLa;
          const rax = Ra[0] * lax + Ra[1] * lay + Ra[2] * laz;
          const ray = Ra[3] * lax + Ra[4] * lay + Ra[5] * laz;
          const raz = Ra[6] * lax + Ra[7] * lay + Ra[8] * laz;

          const lbSq = p.bx * p.bx + p.by * p.by + fb * fb;
          const invLb = 1 / Math.sqrt(lbSq);
          const lbx = p.bx * invLb, lby = p.by * invLb, lbz = fb * invLb;
          const rbx = Rb[0] * lbx + Rb[1] * lby + Rb[2] * lbz;
          const rby = Rb[3] * lbx + Rb[4] * lby + Rb[5] * lbz;
          const rbz = Rb[6] * lbx + Rb[7] * lby + Rb[8] * lbz;

          const ex = rax - rbx, ey = ray - rby, ez = raz - rbz;
          const errNorm = Math.hypot(ex, ey, ez);
          const w = errNorm > huberDelta ? huberDelta / errNorm : 1.0;

          const slots: number[] = [];
          const jx: number[] = [];
          const jy: number[] = [];
          const jz: number[] = [];

          if (idxA >= 0) {
            slots.push(idxA, idxA + 1, idxA + 2);
            jx.push(0, raz, -ray);
            jy.push(-raz, 0, rax);
            jz.push(ray, -rax, 0);
          }
          if (idxB >= 0) {
            slots.push(idxB, idxB + 1, idxB + 2);
            jx.push(0, -rbz, rby);
            jy.push(rbz, 0, -rbx);
            jz.push(-rby, rbx, 0);
          }
          if (fIdxA >= 0) {
            const dalx = -lax * laz * laz;
            const daly = -lay * laz * laz;
            const dalz = laz * (1 - laz * laz);
            slots.push(fIdxA);
            jx.push(Ra[0] * dalx + Ra[1] * daly + Ra[2] * dalz);
            jy.push(Ra[3] * dalx + Ra[4] * daly + Ra[5] * dalz);
            jz.push(Ra[6] * dalx + Ra[7] * daly + Ra[8] * dalz);
          }
          if (fIdxB >= 0) {
            const dblx = -lbx * lbz * lbz;
            const dbly = -lby * lbz * lbz;
            const dblz = lbz * (1 - lbz * lbz);
            slots.push(fIdxB);
            jx.push(-(Rb[0] * dblx + Rb[1] * dbly + Rb[2] * dblz));
            jy.push(-(Rb[3] * dblx + Rb[4] * dbly + Rb[5] * dblz));
            jz.push(-(Rb[6] * dblx + Rb[7] * dbly + Rb[8] * dblz));
          }

          const sc = slots.length;
          for (let r = 0; r < sc; r++) {
            const pr = slots[r];
            const jrx = jx[r], jry = jy[r], jrz = jz[r];
            JTr[pr] += w * (jrx * ex + jry * ey + jrz * ez);
            const rowOff = pr * pCount;
            for (let c = r; c < sc; c++) {
              const pc = slots[c];
              const val = w * (jrx * jx[c] + jry * jy[c] + jrz * jz[c]);
              JTJ[rowOff + pc] += val;
              if (pc !== pr) JTJ[pc * pCount + pr] += val;
            }
          }
        }
      }

      // Soft regularization keeping per-camera focal lengths close to their mean
      if (autoFov && active.length > 1) {
        let meanLogF = 0;
        for (const i of active) meanLogF += Math.log(focals[i]);
        meanLogF /= active.length;
        for (const i of active) {
          const fi = fParamMap.get(i)!;
          const d = Math.log(focals[i]) - meanLogF;
          JTr[fi] += focalRegWeight * d;
          JTJ[fi * pCount + fi] += focalRegWeight;
        }
      }

      // Apply LM damping
      const A = new Float64Array(JTJ);
      const negB = new Float64Array(pCount);
      for (let i = 0; i < pCount; i++) {
        const d = A[i * pCount + i];
        A[i * pCount + i] = d + lambda * Math.max(d, 1e-4);
        negB[i] = -JTr[i];
      }

      const delta = solveLinearSystem(A, negB, pCount);
      if (!delta) {
        lambda *= 10;
        continue;
      }

      const candRots: Float64Array[] = rotations.map((R) => new Float64Array(R));
      for (const [camIdx, pIdx] of camParamIdx.entries()) {
        const dR = rodrigues(delta[pIdx], delta[pIdx + 1], delta[pIdx + 2]);
        candRots[camIdx] = projectSO3(mat3Mul(dR, rotations[camIdx]));
      }
      const candFocals = focals.slice();
      for (const [camIdx, fIdx] of fParamMap.entries()) {
        candFocals[camIdx] = Math.max(
          minF,
          Math.min(maxF, focals[camIdx] * Math.exp(Math.max(-0.2, Math.min(0.2, delta[fIdx])))),
        );
      }

      const candCost = computeCost(candRots, candFocals);
      if (candCost < curCost) {
        for (let i = 0; i < n; i++) {
          rotations[i] = candRots[i];
          focals[i] = candFocals[i];
        }
        const relImprove = (curCost - candCost) / Math.max(curCost, 1e-12);
        curCost = candCost;
        lambda = Math.max(1e-6, lambda * 0.35);
        if (relImprove < 1e-6) break;
      } else {
        lambda = Math.min(1e6, lambda * 4);
      }
    }
  }

  // PCA Wave Correction (OpenCV waveCorrect) + Centering
  let zx = 0, zy = 0, zz = 0;
  let yx = 0, yy = 0, yz = 0;
  const covX = new Float64Array(9);

  for (const i of active) {
    const R = rotations[i];
    // Column 0 = camera right (+X), Column 1 = camera down (+Y), Column 2 = camera forward (+Z)
    const cx = R[0], cy = R[3], cz = R[6];
    covX[0] += cx * cx; covX[1] += cx * cy; covX[2] += cx * cz;
    covX[3] += cy * cx; covX[4] += cy * cy; covX[5] += cy * cz;
    covX[6] += cz * cx; covX[7] += cz * cy; covX[8] += cz * cz;

    yx += R[1]; yy += R[4]; yz += R[7];
    zx += R[2]; zy += R[5]; zz += R[8];
  }

  const zLen = Math.hypot(zx, zy, zz);
  if (zLen > 1e-4) {
    zx /= zLen; zy /= zLen; zz /= zLen;
    let upX: number, upY: number, upZ: number;

    if (straighten && active.length >= 3) {
      // PCA smallest eigenvector of camera X-axes is the global vertical axis
      const [ex, ey, ez] = smallestEigenvectorSym3(covX);
      const sign = ex * yx + ey * yy + ez * yz >= 0 ? 1 : -1;
      upX = ex * sign;
      upY = ey * sign;
      upZ = ez * sign;
    } else if (straighten) {
      upX = yx; upY = yy; upZ = yz;
    } else {
      upX = rotations[root][1];
      upY = rotations[root][4];
      upZ = rotations[root][7];
    }

    // worldX = normalize(worldY x worldZ) (right-handed: X right, Y down, Z forward)
    let xx = upY * zz - upZ * zy;
    let xy = upZ * zx - upX * zz;
    let xz = upX * zy - upY * zx;
    const xLen = Math.hypot(xx, xy, xz);
    if (xLen > 1e-4) {
      xx /= xLen; xy /= xLen; xz /= xLen;
      const wyx = zy * xz - zz * xy;
      const wyy = zz * xx - zx * xz;
      const wyz = zx * xy - zy * xx;
      const Ralign = new Float64Array([
        xx, xy, xz,
        wyx, wyy, wyz,
        zx, zy, zz,
      ]);
      for (const i of active) {
        rotations[i] = projectSO3(mat3Mul(Ralign, rotations[i]));
      }
    }
  }

  return { rotations, focals, connected };
}

// ---------- Spherical (Equirectangular) Projection ----------

function computeSphericalCanvas(
  images: RawImageData[],
  rotations: Float64Array[],
  active: number[],
  focals: number[],
): {
  minTheta: number;
  maxTheta: number;
  minPhi: number;
  maxPhi: number;
  fOut: number;
  outW: number;
  outH: number;
  boxes: Map<number, { x0: number; y0: number; x1: number; y1: number }>;
} {
  let minTheta = Infinity, maxTheta = -Infinity;
  let minPhi = Infinity, maxPhi = -Infinity;

  const perImgAngles = new Map<number, { t0: number; t1: number; p0: number; p1: number }>();

  for (const idx of active) {
    const img = images[idx];
    const R = rotations[idx];
    const f = focals[idx];
    const cx = img.width * 0.5;
    const cy = img.height * 0.5;

    let t0 = Infinity, t1 = -Infinity, p0 = Infinity, p1 = -Infinity;
    const steps = 16;
    for (let s = 0; s <= steps; s++) {
      const frac = s / steps;
      const pts: [number, number][] = [
        [frac * img.width, 0],
        [frac * img.width, img.height - 1],
        [0, frac * img.height],
        [img.width - 1, frac * img.height],
      ];
      for (const [u, v] of pts) {
        const dx = u - cx, dy = v - cy, dz = f;
        const inv = 1 / Math.hypot(dx, dy, dz);
        const rx = dx * inv, ry = dy * inv, rz = dz * inv;
        const wx = R[0] * rx + R[1] * ry + R[2] * rz;
        const wy = R[3] * rx + R[4] * ry + R[5] * rz;
        const wz = R[6] * rx + R[7] * ry + R[8] * rz;
        const theta = Math.atan2(wx, wz);
        const phi = Math.asin(Math.max(-1, Math.min(1, wy)));
        if (theta < t0) t0 = theta;
        if (theta > t1) t1 = theta;
        if (phi < p0) p0 = phi;
        if (phi > p1) p1 = phi;
      }
    }
    if (t1 - t0 > Math.PI * 1.5) {
      t0 = -Math.PI;
      t1 = Math.PI;
    }
    perImgAngles.set(idx, { t0, t1, p0, p1 });
    if (t0 < minTheta) minTheta = t0;
    if (t1 > maxTheta) maxTheta = t1;
    if (p0 < minPhi) minPhi = p0;
    if (p1 > maxPhi) maxPhi = p1;
  }

  minTheta = Math.max(-Math.PI, minTheta);
  maxTheta = Math.min(Math.PI, maxTheta);
  minPhi = Math.max(-1.42, minPhi);
  maxPhi = Math.min(1.42, maxPhi);

  const sortedF = active.map((i) => focals[i]).sort((a, b) => a - b);
  let fOut = sortedF[Math.floor(sortedF.length / 2)];
  let outW = Math.max(2, Math.ceil((maxTheta - minTheta) * fOut));
  let outH = Math.max(2, Math.ceil((maxPhi - minPhi) * fOut));

  const MAX_PIXELS = 16_000_000;
  const MAX_DIM = 8_000;
  let downscale = 1;
  if (outW * outH > MAX_PIXELS) {
    downscale = Math.min(downscale, Math.sqrt(MAX_PIXELS / (outW * outH)));
  }
  if (outW > MAX_DIM) downscale = Math.min(downscale, MAX_DIM / outW);
  if (outH > MAX_DIM) downscale = Math.min(downscale, MAX_DIM / outH);
  if (downscale < 1) {
    fOut *= downscale;
    outW = Math.max(2, Math.ceil((maxTheta - minTheta) * fOut));
    outH = Math.max(2, Math.ceil((maxPhi - minPhi) * fOut));
  }

  const boxes = new Map<number, { x0: number; y0: number; x1: number; y1: number }>();
  for (const idx of active) {
    const a = perImgAngles.get(idx)!;
    const x0 = Math.max(0, Math.floor((a.t0 - minTheta) * fOut) - 2);
    const y0 = Math.max(0, Math.floor((a.p0 - minPhi) * fOut) - 2);
    const x1 = Math.min(outW, Math.ceil((a.t1 - minTheta) * fOut) + 2);
    const y1 = Math.min(outH, Math.ceil((a.p1 - minPhi) * fOut) + 2);
    boxes.set(idx, { x0, y0, x1, y1 });
  }

  return { minTheta, maxTheta, minPhi, maxPhi, fOut, outW, outH, boxes };
}

function warpImageToSphere(
  img: RawImageData,
  R: Float64Array,
  focal: number,
  minTheta: number,
  minPhi: number,
  fOut: number,
  box: { x0: number; y0: number; x1: number; y1: number },
): WarpedTile {
  const tw = Math.max(1, box.x1 - box.x0);
  const th = Math.max(1, box.y1 - box.y0);
  const rgba = new Uint8ClampedArray(tw * th * 4);
  const mask = new Uint8Array(tw * th);

  const w = img.width;
  const h = img.height;
  const cx = w * 0.5;
  const cy = h * 0.5;
  const data = img.data;

  const sinT = new Float64Array(tw);
  const cosT = new Float64Array(tw);
  for (let x = 0; x < tw; x++) {
    const theta = minTheta + (box.x0 + x) / fOut;
    sinT[x] = Math.sin(theta);
    cosT[x] = Math.cos(theta);
  }

  const r00 = R[0], r01 = R[3], r02 = R[6];
  const r10 = R[1], r11 = R[4], r12 = R[7];
  const r20 = R[2], r21 = R[5], r22 = R[8];

  for (let y = 0; y < th; y++) {
    const phi = minPhi + (box.y0 + y) / fOut;
    const sinP = Math.sin(phi);
    const cosP = Math.cos(phi);
    const rowOut = y * tw;

    const c0y = r01 * sinP;
    const c1y = r11 * sinP;
    const c2y = r21 * sinP;

    for (let x = 0; x < tw; x++) {
      const dx = cosP * sinT[x];
      const dz = cosP * cosT[x];

      const cz = r20 * dx + c2y + r22 * dz;
      if (cz <= 0.05) continue;
      const invZ = focal / cz;
      const sx = (r00 * dx + c0y + r02 * dz) * invZ + cx;
      const sy = (r10 * dx + c1y + r12 * dz) * invZ + cy;

      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      if (x0 < 0 || y0 < 0 || x0 >= w - 1 || y0 >= h - 1) continue;

      const fx = sx - x0;
      const fy = sy - y0;
      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const i00 = (y0 * w + x0) * 4;
      const i10 = i00 + 4;
      const i01 = i00 + w * 4;
      const i11 = i01 + 4;

      const o = (rowOut + x) * 4;
      rgba[o] = data[i00] * w00 + data[i10] * w10 + data[i01] * w01 + data[i11] * w11;
      rgba[o + 1] = data[i00 + 1] * w00 + data[i10 + 1] * w10 + data[i01 + 1] * w01 + data[i11 + 1] * w11;
      rgba[o + 2] = data[i00 + 2] * w00 + data[i10 + 2] * w10 + data[i01 + 2] * w01 + data[i11 + 2] * w11;
      rgba[o + 3] = 255;
      mask[rowOut + x] = 1;
    }
  }

  return { x0: box.x0, y0: box.y0, width: tw, height: th, rgba, mask };
}

// ---------- Per-Channel RGB Exposure Compensation (OpenCV ChannelsCompensator) ----------

function solveExposureGainsRGB(tiles: Map<number, WarpedTile>, active: number[]): Map<number, [number, number, number]> {
  const gains = new Map<number, [number, number, number]>();
  for (const idx of active) gains.set(idx, [1, 1, 1]);

  interface OverlapRatio {
    a: number;
    b: number;
    rR: number;
    rG: number;
    rB: number;
    w: number;
  }

  const ratios: OverlapRatio[] = [];
  for (let ai = 0; ai < active.length; ai++) {
    const i = active[ai];
    const ta = tiles.get(i)!;
    for (let bi = ai + 1; bi < active.length; bi++) {
      const j = active[bi];
      const tb = tiles.get(j)!;
      const ox0 = Math.max(ta.x0, tb.x0);
      const oy0 = Math.max(ta.y0, tb.y0);
      const ox1 = Math.min(ta.x0 + ta.width, tb.x0 + tb.width);
      const oy1 = Math.min(ta.y0 + ta.height, tb.y0 + tb.height);
      if (ox1 - ox0 < 16 || oy1 - oy0 < 16) continue;

      let sAR = 0, sAG = 0, sAB = 0;
      let sBR = 0, sBG = 0, sBB = 0;
      let cnt = 0;
      const step = 4;
      for (let y = oy0; y < oy1; y += step) {
        const ya = y - ta.y0, yb = y - tb.y0;
        for (let x = ox0; x < ox1; x += step) {
          const xa = x - ta.x0, xb = x - tb.x0;
          const ia = ya * ta.width + xa;
          const ib = yb * tb.width + xb;
          if (!ta.mask[ia] || !tb.mask[ib]) continue;
          const oa = ia * 4, ob = ib * 4;
          const rA = ta.rgba[oa], gA = ta.rgba[oa + 1], bA = ta.rgba[oa + 2];
          const rB = tb.rgba[ob], gB = tb.rgba[ob + 1], bB = tb.rgba[ob + 2];
          const lA = 0.299 * rA + 0.587 * gA + 0.114 * bA;
          const lB = 0.299 * rB + 0.587 * gB + 0.114 * bB;
          if (lA > 10 && lA < 245 && lB > 10 && lB < 245) {
            sAR += rA; sAG += gA; sAB += bA;
            sBR += rB; sBG += gB; sBB += bB;
            cnt++;
          }
        }
      }
      if (cnt > 80 && sAR > 0 && sAG > 0 && sAB > 0 && sBR > 0 && sBG > 0 && sBB > 0) {
        ratios.push({ a: i, b: j, rR: sAR / sBR, rG: sAG / sBG, rB: sAB / sBB, w: cnt });
      }
    }
  }

  const solveChannel = (getRatio: (e: OverlapRatio) => number): Map<number, number> => {
    const logG = new Map<number, number>();
    for (const idx of active) logG.set(idx, 0);
    for (let iter = 0; iter < 24; iter++) {
      for (const i of active) {
        let num = 0;
        let den = 250;
        for (const e of ratios) {
          if (e.a === i) {
            num += (logG.get(e.b)! - Math.log(getRatio(e))) * e.w;
            den += e.w;
          } else if (e.b === i) {
            num += (logG.get(e.a)! + Math.log(getRatio(e))) * e.w;
            den += e.w;
          }
        }
        logG.set(i, Math.max(-0.38, Math.min(0.38, num / den)));
      }
    }
    const res = new Map<number, number>();
    for (const i of active) res.set(i, Math.exp(logG.get(i)!));
    return res;
  };

  const gL = solveChannel((e) => (0.299 * e.rR + 0.587 * e.rG + 0.114 * e.rB));

  for (const i of active) {
    const g = gL.get(i)!;
    gains.set(i, [g, g, g]);
  }
  return gains;
}

// ---------- Distance Transform & Graph-Cut Seam Finder ----------

function distanceTransform(mask: Uint8Array, w: number, h: number): Float32Array {
  const dist = new Float32Array(w * h);
  const INF = 1e6;
  for (let i = 0; i < w * h; i++) dist[i] = mask[i] ? INF : 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (dist[i] === 0) continue;
      let d = dist[i];
      if (x > 0) d = Math.min(d, dist[i - 1] + 1);
      if (y > 0) d = Math.min(d, dist[i - w] + 1);
      if (x === 0 || y === 0 || x === w - 1 || y === h - 1) d = Math.min(d, 1);
      dist[i] = d;
    }
  }
  for (let y = h - 1; y >= 0; y--) {
    for (let x = w - 1; x >= 0; x--) {
      const i = y * w + x;
      if (dist[i] === 0) continue;
      let d = dist[i];
      if (x < w - 1) d = Math.min(d, dist[i + 1] + 1);
      if (y < h - 1) d = Math.min(d, dist[i + w] + 1);
      dist[i] = d;
    }
  }
  return dist;
}

/**
 * Min-cost seam finder (low-res pairwise Dinic graph-cut over overlapping tiles,
 * similar to OpenCV's GraphCutSeamFinder) so seams avoid cutting across cables/objects.
 */
function findOptimalSeams(
  tiles: Map<number, WarpedTile>,
  gains: Map<number, [number, number, number]>,
  active: number[],
  outW: number,
  outH: number,
): Int16Array {
  // Build low-res grid (~420px max dim for crisp seam boundaries)
  const scale = Math.min(1, 420 / Math.max(outW, outH));
  const sw = Math.max(32, Math.round(outW * scale));
  const sh = Math.max(32, Math.round(outH * scale));
  const sN = sw * sh;

  // Downsample each tile's RGB, Sobel (gx, gy), and full mask onto the low-res grid
  const lowRGB = new Map<number, Float32Array>();
  const lowGx = new Map<number, Float32Array>();
  const lowGy = new Map<number, Float32Array>();
  const seamMask = new Map<number, Uint8Array>();

  for (const idx of active) {
    const tile = tiles.get(idx)!;
    const [gR, gG, gB] = gains.get(idx) ?? [1, 1, 1];
    const rgb = new Float32Array(sN * 3);
    const luma = new Float32Array(sN);
    const msk = new Uint8Array(sN);

    for (let y = 0; y < sh; y++) {
      const fy = Math.min(outH - 1, Math.floor((y + 0.5) / scale));
      const ty = fy - tile.y0;
      if (ty < 0 || ty >= tile.height) continue;
      for (let x = 0; x < sw; x++) {
        const fx = Math.min(outW - 1, Math.floor((x + 0.5) / scale));
        const tx = fx - tile.x0;
        if (tx < 0 || tx >= tile.width) continue;
        const ti = ty * tile.width + tx;
        if (!tile.mask[ti]) continue;
        const si = y * sw + x;
        const to = ti * 4;
        const r = Math.min(255, tile.rgba[to] * gR);
        const g = Math.min(255, tile.rgba[to + 1] * gG);
        const b = Math.min(255, tile.rgba[to + 2] * gB);
        rgb[si * 3] = r;
        rgb[si * 3 + 1] = g;
        rgb[si * 3 + 2] = b;
        luma[si] = 0.299 * r + 0.587 * g + 0.114 * b;
        msk[si] = 1;
      }
    }

    const gxArr = new Float32Array(sN);
    const gyArr = new Float32Array(sN);
    for (let y = 1; y < sh - 1; y++) {
      const row = y * sw;
      for (let x = 1; x < sw - 1; x++) {
        const i = row + x;
        if (!msk[i] || !msk[i - 1] || !msk[i + 1] || !msk[i - sw] || !msk[i + sw]) continue;
        gxArr[i] = luma[i + 1] - luma[i - 1];
        gyArr[i] = luma[i + sw] - luma[i - sw];
      }
    }

    lowRGB.set(idx, rgb);
    lowGx.set(idx, gxArr);
    lowGy.set(idx, gyArr);
    seamMask.set(idx, msk);
  }

  // OpenCV GraphCutSeamFinder (progressive pairwise min-cut starting from FULL masks, not Voronoi)
  const cutPair = (a: number, b: number) => {
    const mA = seamMask.get(a)!;
    const mB = seamMask.get(b)!;
    const rgbA = lowRGB.get(a)!;
    const rgbB = lowRGB.get(b)!;
    const gxA = lowGx.get(a)!;
    const gyA = lowGy.get(a)!;
    const gxB = lowGx.get(b)!;
    const gyB = lowGy.get(b)!;

    let x0 = sw, y0 = sh, x1 = 0, y1 = 0;
    let overlapCount = 0;
    for (let y = 0; y < sh; y++) {
      const row = y * sw;
      for (let x = 0; x < sw; x++) {
        const i = row + x;
        if (mA[i] && mB[i]) {
          overlapCount++;
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
        }
      }
    }
    if (overlapCount < 4) return;

    // Pad by 2px so non-overlapping anchor pixels (mA && !mB, mB && !mA) are included
    x0 = Math.max(0, x0 - 2);
    y0 = Math.max(0, y0 - 2);
    x1 = Math.min(sw - 1, x1 + 2);
    y1 = Math.min(sh - 1, y1 + 2);
    const rw = x1 - x0 + 1;
    const rh = y1 - y0 + 1;
    const V = rw * rh + 2;
    const SRC = rw * rh;
    const SNK = rw * rh + 1;

    const head = new Int32Array(V).fill(-1);
    const maxEdges = rw * rh * 12 + 32;
    const to = new Int32Array(maxEdges);
    const cap = new Float64Array(maxEdges);
    const next = new Int32Array(maxEdges);
    let edgeCnt = 0;

    const addEdge = (u: number, v: number, c: number) => {
      to[edgeCnt] = v; cap[edgeCnt] = c; next[edgeCnt] = head[u]; head[u] = edgeCnt++;
      to[edgeCnt] = u; cap[edgeCnt] = 0; next[edgeCnt] = head[v]; head[v] = edgeCnt++;
    };
    const addUndirected = (u: number, v: number, c: number) => {
      to[edgeCnt] = v; cap[edgeCnt] = c; next[edgeCnt] = head[u]; head[u] = edgeCnt++;
      to[edgeCnt] = u; cap[edgeCnt] = c; next[edgeCnt] = head[v]; head[v] = edgeCnt++;
    };

    const INF = 1e12;
    const pixelCost = new Float64Array(rw * rh);
    let hasSrc = false;
    let hasSnk = false;

    for (let y = 0; y < rh; y++) {
      const gy = y0 + y;
      for (let x = 0; x < rw; x++) {
        const gx = x0 + x;
        const gi = gy * sw + gx;
        const u = y * rw + x;

        const inA = mA[gi] === 1;
        const inB = mB[gi] === 1;
        if (!inA && !inB) continue;

        if (inA && !inB) {
          addEdge(SRC, u, INF);
          hasSrc = true;
        } else if (inB && !inA) {
          addEdge(u, SNK, INF);
          hasSnk = true;
        } else {
          // OpenCV COST_COLOR_GRAD: color mismatch + gradient vector mismatch
          const dr = rgbA[gi * 3] - rgbB[gi * 3];
          const dg = rgbA[gi * 3 + 1] - rgbB[gi * 3 + 1];
          const db = rgbA[gi * 3 + 2] - rgbB[gi * 3 + 2];
          const dgx = gxA[gi] - gxB[gi];
          const dgy = gyA[gi] - gyB[gi];
          pixelCost[u] = (dr * dr + dg * dg + db * db) + 2.5 * (dgx * dgx + dgy * dgy) + 2.0;
        }
      }
    }

    if (!hasSrc && !hasSnk) return;
    if (!hasSrc) {
      // A is completely contained inside B: let B own the overlap
      for (let y = 0; y < rh; y++) {
        const gy = y0 + y;
        for (let x = 0; x < rw; x++) {
          const gi = gy * sw + (x0 + x);
          if (mA[gi] && mB[gi]) mA[gi] = 0;
        }
      }
      return;
    }
    if (!hasSnk) {
      // B is completely contained inside A: let A own the overlap
      for (let y = 0; y < rh; y++) {
        const gy = y0 + y;
        for (let x = 0; x < rw; x++) {
          const gi = gy * sw + (x0 + x);
          if (mA[gi] && mB[gi]) mB[gi] = 0;
        }
      }
      return;
    }

    for (let y = 0; y < rh; y++) {
      const gy = y0 + y;
      for (let x = 0; x < rw; x++) {
        const gx = x0 + x;
        const gi = gy * sw + gx;
        if (!mA[gi] && !mB[gi]) continue;
        const u = y * rw + x;

        if (x + 1 < rw) {
          const giR = gy * sw + (gx + 1);
          if (mA[giR] || mB[giR]) {
            const v = u + 1;
            const w = pixelCost[u] + pixelCost[v] + 1.0;
            addUndirected(u, v, w);
          }
        }
        if (y + 1 < rh) {
          const giD = (gy + 1) * sw + gx;
          if (mA[giD] || mB[giD]) {
            const v = u + rw;
            const w = pixelCost[u] + pixelCost[v] + 1.0;
            addUndirected(u, v, w);
          }
        }
      }
    }

    // Exact Dinic max-flow
    const level = new Int32Array(V);
    const ptr = new Int32Array(V);
    const queue = new Int32Array(V);

    const bfs = (): boolean => {
      level.fill(-1);
      level[SRC] = 0;
      let qh = 0, qt = 0;
      queue[qt++] = SRC;
      while (qh < qt) {
        const u = queue[qh++];
        for (let e = head[u]; e !== -1; e = next[e]) {
          const v = to[e];
          if (level[v] === -1 && cap[e] > 1e-6) {
            level[v] = level[u] + 1;
            if (v === SNK) return true;
            queue[qt++] = v;
          }
        }
      }
      return level[SNK] !== -1;
    };

    const dfs = (u: number, pushed: number): number => {
      if (u === SNK || pushed <= 1e-6) return pushed;
      for (let e = ptr[u]; e !== -1; e = next[e]) {
        ptr[u] = e;
        const v = to[e];
        if (level[v] === level[u] + 1 && cap[e] > 1e-6) {
          const tr = dfs(v, Math.min(pushed, cap[e]));
          if (tr > 1e-6) {
            cap[e] -= tr;
            cap[e ^ 1] += tr;
            return tr;
          }
        }
      }
      return 0;
    };

    let iterGuard = 0;
    while (bfs() && iterGuard++ < 2000) {
      ptr.set(head);
      while (dfs(SRC, INF) > 1e-6) { /* push flow */ }
    }

    // Extract S-side of min-cut
    const reach = new Uint8Array(V);
    let qh = 0, qt = 0;
    reach[SRC] = 1;
    queue[qt++] = SRC;
    while (qh < qt) {
      const u = queue[qh++];
      for (let e = head[u]; e !== -1; e = next[e]) {
        const v = to[e];
        if (!reach[v] && cap[e] > 1e-6) {
          reach[v] = 1;
          queue[qt++] = v;
        }
      }
    }

    for (let y = 0; y < rh; y++) {
      const gy = y0 + y;
      for (let x = 0; x < rw; x++) {
        const gx = x0 + x;
        const gi = gy * sw + gx;
        if (mA[gi] && mB[gi]) {
          if (reach[y * rw + x]) mB[gi] = 0;
          else mA[gi] = 0;
        }
      }
    }
  };

  // Sort pairs by initial overlap area descending (like OpenCV PairwiseSeamFinder)
  const pairs: { a: number; b: number; area: number }[] = [];
  for (let ai = 0; ai < active.length; ai++) {
    const a = active[ai];
    const mA = seamMask.get(a)!;
    for (let bi = ai + 1; bi < active.length; bi++) {
      const b = active[bi];
      const mB = seamMask.get(b)!;
      let area = 0;
      for (let i = 0; i < sN; i++) if (mA[i] && mB[i]) area++;
      if (area >= 4) pairs.push({ a, b, area });
    }
  }
  pairs.sort((p, q) => q.area - p.area);

  for (const p of pairs) {
    cutPair(p.a, p.b);
  }

  // Convert mutually-exclusive seamMasks into lowOwner
  const lowOwner = new Int16Array(sN).fill(-1);
  for (const idx of active) {
    const m = seamMask.get(idx)!;
    for (let i = 0; i < sN; i++) {
      if (m[i]) lowOwner[i] = idx;
    }
  }

  // Upsample seam labels to full resolution, respecting exact full-res tile masks
  const fullOwner = new Int16Array(outW * outH).fill(-1);
  for (let y = 0; y < outH; y++) {
    const sy = Math.min(sh - 1, Math.floor(y * scale));
    const rowOut = y * outW;
    const rowLow = sy * sw;
    for (let x = 0; x < outW; x++) {
      const sx = Math.min(sw - 1, Math.floor(x * scale));
      const cand = lowOwner[rowLow + sx];
      if (cand >= 0) {
        const tile = tiles.get(cand)!;
        const tx = x - tile.x0;
        const ty = y - tile.y0;
        if (tx >= 0 && ty >= 0 && tx < tile.width && ty < tile.height && tile.mask[ty * tile.width + tx]) {
          fullOwner[rowOut + x] = cand;
        }
      }
    }
  }

  // Fill any 1-2px border pixels where low-res seam missed a valid full-res tile
  for (const idx of active) {
    const tile = tiles.get(idx)!;
    for (let y = 0; y < tile.height; y++) {
      const dy = tile.y0 + y;
      if (dy < 0 || dy >= outH) continue;
      const rowOut = dy * outW;
      const rowTile = y * tile.width;
      for (let x = 0; x < tile.width; x++) {
        const dx = tile.x0 + x;
        if (dx < 0 || dx >= outW) continue;
        if (tile.mask[rowTile + x] && fullOwner[rowOut + dx] < 0) {
          fullOwner[rowOut + dx] = idx;
        }
      }
    }
  }

  return fullOwner;
}

// ---------- Pyramid Helpers & Fast ROI Multi-Band Laplacian Blending ----------

function blurSeparable(src: Float32Array, w: number, h: number, channels: number): Float32Array {
  const tmp = new Float32Array(w * h * channels);
  const dst = new Float32Array(w * h * channels);

  if (channels === 1) {
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const xm2 = x >= 2 ? x - 2 : 0;
        const xm1 = x >= 1 ? x - 1 : 0;
        const xp1 = x + 1 < w ? x + 1 : w - 1;
        const xp2 = x + 2 < w ? x + 2 : w - 1;
        tmp[row + x] =
          0.0625 * src[row + xm2] +
          0.25 * src[row + xm1] +
          0.375 * src[row + x] +
          0.25 * src[row + xp1] +
          0.0625 * src[row + xp2];
      }
    }
    for (let y = 0; y < h; y++) {
      const ym2 = (y >= 2 ? y - 2 : 0) * w;
      const ym1 = (y >= 1 ? y - 1 : 0) * w;
      const y0 = y * w;
      const yp1 = (y + 1 < h ? y + 1 : h - 1) * w;
      const yp2 = (y + 2 < h ? y + 2 : h - 1) * w;
      for (let x = 0; x < w; x++) {
        dst[y0 + x] =
          0.0625 * tmp[ym2 + x] +
          0.25 * tmp[ym1 + x] +
          0.375 * tmp[y0 + x] +
          0.25 * tmp[yp1 + x] +
          0.0625 * tmp[yp2 + x];
      }
    }
    return dst;
  }

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const xm2 = (row + (x >= 2 ? x - 2 : 0)) * 3;
      const xm1 = (row + (x >= 1 ? x - 1 : 0)) * 3;
      const x0 = (row + x) * 3;
      const xp1 = (row + (x + 1 < w ? x + 1 : w - 1)) * 3;
      const xp2 = (row + (x + 2 < w ? x + 2 : w - 1)) * 3;
      tmp[x0] = 0.0625 * src[xm2] + 0.25 * src[xm1] + 0.375 * src[x0] + 0.25 * src[xp1] + 0.0625 * src[xp2];
      tmp[x0 + 1] = 0.0625 * src[xm2 + 1] + 0.25 * src[xm1 + 1] + 0.375 * src[x0 + 1] + 0.25 * src[xp1 + 1] + 0.0625 * src[xp2 + 1];
      tmp[x0 + 2] = 0.0625 * src[xm2 + 2] + 0.25 * src[xm1 + 2] + 0.375 * src[x0 + 2] + 0.25 * src[xp1 + 2] + 0.0625 * src[xp2 + 2];
    }
  }
  for (let y = 0; y < h; y++) {
    const ym2 = (y >= 2 ? y - 2 : 0) * w;
    const ym1 = (y >= 1 ? y - 1 : 0) * w;
    const y0 = y * w;
    const yp1 = (y + 1 < h ? y + 1 : h - 1) * w;
    const yp2 = (y + 2 < h ? y + 2 : h - 1) * w;
    for (let x = 0; x < w; x++) {
      const i0 = (y0 + x) * 3;
      const im2 = (ym2 + x) * 3;
      const im1 = (ym1 + x) * 3;
      const ip1 = (yp1 + x) * 3;
      const ip2 = (yp2 + x) * 3;
      dst[i0] = 0.0625 * tmp[im2] + 0.25 * tmp[im1] + 0.375 * tmp[i0] + 0.25 * tmp[ip1] + 0.0625 * tmp[ip2];
      dst[i0 + 1] = 0.0625 * tmp[im2 + 1] + 0.25 * tmp[im1 + 1] + 0.375 * tmp[i0 + 1] + 0.25 * tmp[ip1 + 1] + 0.0625 * tmp[ip2 + 1];
      dst[i0 + 2] = 0.0625 * tmp[im2 + 2] + 0.25 * tmp[im1 + 2] + 0.375 * tmp[i0 + 2] + 0.25 * tmp[ip1 + 2] + 0.0625 * tmp[ip2 + 2];
    }
  }
  return dst;
}

function pyrDown(src: Float32Array, w: number, h: number, channels: number): { data: Float32Array; w: number; h: number } {
  const blurred = blurSeparable(src, w, h, channels);
  const nw = Math.max(1, Math.ceil(w / 2));
  const nh = Math.max(1, Math.ceil(h / 2));
  const out = new Float32Array(nw * nh * channels);
  for (let y = 0; y < nh; y++) {
    const sy = Math.min(h - 1, y * 2);
    for (let x = 0; x < nw; x++) {
      const sx = Math.min(w - 1, x * 2);
      const si = (sy * w + sx) * channels;
      const di = (y * nw + x) * channels;
      for (let c = 0; c < channels; c++) out[di + c] = blurred[si + c];
    }
  }
  return { data: out, w: nw, h: nh };
}

function pyrUp(src: Float32Array, sw: number, sh: number, dw: number, dh: number, channels: number): Float32Array {
  const out = new Float32Array(dw * dh * channels);
  const ry = sh / dh;
  const rx = sw / dw;
  for (let y = 0; y < dh; y++) {
    const fy = (y + 0.5) * ry - 0.5;
    const y0 = Math.max(0, Math.min(sh - 1, Math.floor(fy)));
    const y1 = Math.min(sh - 1, y0 + 1);
    const wy = Math.max(0, Math.min(1, fy - y0));
    const wy0 = 1 - wy;
    for (let x = 0; x < dw; x++) {
      const fx = (x + 0.5) * rx - 0.5;
      const x0 = Math.max(0, Math.min(sw - 1, Math.floor(fx)));
      const x1 = Math.min(sw - 1, x0 + 1);
      const wx = Math.max(0, Math.min(1, fx - x0));
      const wx0 = 1 - wx;

      const i00 = (y0 * sw + x0) * channels;
      const i10 = (y0 * sw + x1) * channels;
      const i01 = (y1 * sw + x0) * channels;
      const i11 = (y1 * sw + x1) * channels;
      const w00 = wx0 * wy0;
      const w10 = wx * wy0;
      const w01 = wx0 * wy;
      const w11 = wx * wy;
      const o = (y * dw + x) * channels;
      for (let c = 0; c < channels; c++) {
        out[o + c] = src[i00 + c] * w00 + src[i10 + c] * w10 + src[i01 + c] * w01 + src[i11 + c] * w11;
      }
    }
  }
  return out;
}

function blendFeather(
  tiles: Map<number, WarpedTile>,
  gains: Map<number, [number, number, number]>,
  active: number[],
  outW: number,
  outH: number,
): Uint8ClampedArray {
  const totalPx = outW * outH;
  const accR = new Float32Array(totalPx);
  const accG = new Float32Array(totalPx);
  const accB = new Float32Array(totalPx);
  const accW = new Float32Array(totalPx);

  for (const idx of active) {
    const tile = tiles.get(idx)!;
    const dist = distanceTransform(tile.mask, tile.width, tile.height);
    const [gR, gG, gB] = gains.get(idx) ?? [1, 1, 1];
    for (let y = 0; y < tile.height; y++) {
      const dy = tile.y0 + y;
      if (dy < 0 || dy >= outH) continue;
      for (let x = 0; x < tile.width; x++) {
        const dx = tile.x0 + x;
        if (dx < 0 || dx >= outW) continue;
        const si = y * tile.width + x;
        if (!tile.mask[si]) continue;
        const w = dist[si] * dist[si];
        const di = dy * outW + dx;
        const o = si * 4;
        accR[di] += tile.rgba[o] * gR * w;
        accG[di] += tile.rgba[o + 1] * gG * w;
        accB[di] += tile.rgba[o + 2] * gB * w;
        accW[di] += w;
      }
    }
  }

  const out = new Uint8ClampedArray(totalPx * 4);
  for (let i = 0; i < totalPx; i++) {
    const w = accW[i];
    if (w <= 0) continue;
    const o = i * 4;
    out[o] = Math.min(255, Math.max(0, Math.round(accR[i] / w)));
    out[o + 1] = Math.min(255, Math.max(0, Math.round(accG[i] / w)));
    out[o + 2] = Math.min(255, Math.max(0, Math.round(accB[i] / w)));
    out[o + 3] = 255;
  }
  return out;
}

function blendMultiband(
  tiles: Map<number, WarpedTile>,
  gains: Map<number, [number, number, number]>,
  owner: Int16Array,
  active: number[],
  outW: number,
  outH: number,
): Uint8ClampedArray {
  const LEVELS = 6;
  const ALIGN = 1 << (LEVELS - 1); // 32px alignment for exact ROI pyramid placement
  const totalPx = outW * outH;

  const dims: { w: number; h: number }[] = [{ w: outW, h: outH }];
  for (let l = 1; l < LEVELS; l++) {
    dims.push({ w: Math.max(1, Math.ceil(dims[l - 1].w / 2)), h: Math.max(1, Math.ceil(dims[l - 1].h / 2)) });
  }
  const pyrRGB = dims.map((d) => new Float32Array(d.w * d.h * 3));
  const pyrW = dims.map((d) => new Float32Array(d.w * d.h));

  // Process each tile strictly within its aligned padded ROI (4-6x faster than full canvas)
  for (const idx of active) {
    const tile = tiles.get(idx)!;
    const [gR, gG, gB] = gains.get(idx) ?? [1, 1, 1];

    const rx0 = Math.max(0, Math.floor((tile.x0 - ALIGN) / ALIGN) * ALIGN);
    const ry0 = Math.max(0, Math.floor((tile.y0 - ALIGN) / ALIGN) * ALIGN);
    const rx1 = Math.min(outW, Math.ceil((tile.x0 + tile.width + ALIGN) / ALIGN) * ALIGN);
    const ry1 = Math.min(outH, Math.ceil((tile.y0 + tile.height + ALIGN) / ALIGN) * ALIGN);
    const rw = rx1 - rx0;
    const rh = ry1 - ry0;
    if (rw < 2 || rh < 2) continue;

    const roiN = rw * rh;
    const imgRGB = new Float32Array(roiN * 3);
    const imgValid = new Float32Array(roiN);
    const imgSeam = new Float32Array(roiN);

    for (let y = 0; y < tile.height; y++) {
      const gy = tile.y0 + y;
      if (gy < ry0 || gy >= ry1) continue;
      const ly = gy - ry0;
      const rowTile = y * tile.width;
      const rowRoi = ly * rw;
      const rowGlobal = gy * outW;
      for (let x = 0; x < tile.width; x++) {
        const gx = tile.x0 + x;
        if (gx < rx0 || gx >= rx1) continue;
        const si = rowTile + x;
        if (!tile.mask[si]) continue;
        const ri = rowRoi + (gx - rx0);
        const o = si * 4;
        imgRGB[ri * 3] = Math.min(255, tile.rgba[o] * gR);
        imgRGB[ri * 3 + 1] = Math.min(255, tile.rgba[o + 1] * gG);
        imgRGB[ri * 3 + 2] = Math.min(255, tile.rgba[o + 2] * gB);
        imgValid[ri] = 1;
        if (owner[rowGlobal + gx] === idx) imgSeam[ri] = 1;
      }
    }

    const rDims: { w: number; h: number; x0: number; y0: number }[] = [{ w: rw, h: rh, x0: rx0, y0: ry0 }];
    const gRGB: Float32Array[] = [imgRGB];
    const gValid: Float32Array[] = [imgValid];
    const gMask: Float32Array[] = [imgSeam];

    for (let l = 1; l < LEVELS; l++) {
      const prev = rDims[l - 1];
      const downRGB = pyrDown(gRGB[l - 1], prev.w, prev.h, 3);
      const downVal = pyrDown(gValid[l - 1], prev.w, prev.h, 1);
      const downMask = pyrDown(gMask[l - 1], prev.w, prev.h, 1);

      const curN = downRGB.w * downRGB.h;
      const normVal = new Float32Array(curN);
      const dRGB = downRGB.data;
      const dVal = downVal.data;
      for (let i = 0; i < curN; i++) {
        const v = dVal[i];
        if (v > 1e-4) {
          const inv = 1 / v;
          dRGB[i * 3] *= inv;
          dRGB[i * 3 + 1] *= inv;
          dRGB[i * 3 + 2] *= inv;
          normVal[i] = 1;
        } else {
          dRGB[i * 3] = 0;
          dRGB[i * 3 + 1] = 0;
          dRGB[i * 3 + 2] = 0;
        }
      }
      rDims.push({ w: downRGB.w, h: downRGB.h, x0: prev.x0 >> 1, y0: prev.y0 >> 1 });
      gRGB.push(dRGB);
      gValid.push(normVal);
      gMask.push(downMask.data);
    }

    for (let l = 0; l < LEVELS; l++) {
      const rd = rDims[l];
      const gd = dims[l];
      const wArr = gMask[l];
      const vArr = gValid[l];
      const dstRGB = pyrRGB[l];
      const dstW = pyrW[l];

      const up = l === LEVELS - 1
        ? null
        : pyrUp(gRGB[l + 1], rDims[l + 1].w, rDims[l + 1].h, rd.w, rd.h, 3);
      const cur = gRGB[l];

      for (let y = 0; y < rd.h; y++) {
        const gy = rd.y0 + y;
        if (gy >= gd.h) continue;
        const rRow = y * rd.w;
        const gRow = gy * gd.w;
        for (let x = 0; x < rd.w; x++) {
          const gx = rd.x0 + x;
          if (gx >= gd.w) continue;
          const ri = rRow + x;
          if (vArr[ri] <= 0) continue;
          const wt = wArr[ri];
          if (wt <= 1e-5) continue;
          const gi = gRow + gx;
          if (up) {
            dstRGB[gi * 3] += (cur[ri * 3] - up[ri * 3]) * wt;
            dstRGB[gi * 3 + 1] += (cur[ri * 3 + 1] - up[ri * 3 + 1]) * wt;
            dstRGB[gi * 3 + 2] += (cur[ri * 3 + 2] - up[ri * 3 + 2]) * wt;
          } else {
            dstRGB[gi * 3] += cur[ri * 3] * wt;
            dstRGB[gi * 3 + 1] += cur[ri * 3 + 1] * wt;
            dstRGB[gi * 3 + 2] += cur[ri * 3 + 2] * wt;
          }
          dstW[gi] += wt;
        }
      }
    }
  }

  for (let l = 0; l < LEVELS; l++) {
    const { w, h } = dims[l];
    const rgb = pyrRGB[l];
    const wt = pyrW[l];
    for (let i = 0; i < w * h; i++) {
      if (wt[i] > 1e-5) {
        const inv = 1 / wt[i];
        rgb[i * 3] *= inv;
        rgb[i * 3 + 1] *= inv;
        rgb[i * 3 + 2] *= inv;
      }
    }
  }

  let cur: Float32Array = pyrRGB[LEVELS - 1];
  for (let l = LEVELS - 2; l >= 0; l--) {
    const up = pyrUp(cur, dims[l + 1].w, dims[l + 1].h, dims[l].w, dims[l].h, 3);
    const lap = pyrRGB[l];
    for (let i = 0; i < up.length; i++) up[i] += lap[i];
    cur = up;
  }

  const out = new Uint8ClampedArray(totalPx * 4);
  for (let i = 0; i < totalPx; i++) {
    if (owner[i] < 0) continue;
    const o = i * 4;
    out[o] = Math.min(255, Math.max(0, Math.round(cur[i * 3])));
    out[o + 1] = Math.min(255, Math.max(0, Math.round(cur[i * 3 + 1])));
    out[o + 2] = Math.min(255, Math.max(0, Math.round(cur[i * 3 + 2])));
    out[o + 3] = 255;
  }
  return out;
}

// ---------- Eroded Exterior Flood-Fill Auto-Crop (matches stitch_outside.py) ----------

function cropTransparentBorders(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  margin = 4,
): { width: number; height: number; x0: number; y0: number; data: Uint8ClampedArray } {
  // 1. Exterior flood-fill on padded alpha mask so interior dark pixels are preserved
  const pw = w + 2;
  const ph = h + 2;
  const visited = new Uint8Array(pw * ph);
  const queue = new Int32Array(pw * ph);
  let qh = 0, qt = 0;

  visited[0] = 1;
  queue[qt++] = 0;
  while (qh < qt) {
    const cur = queue[qh++];
    const cx = cur % pw;
    const cy = (cur - cx) / pw;

    const tryPush = (nx: number, ny: number) => {
      if (nx < 0 || ny < 0 || nx >= pw || ny >= ph) return;
      const ni = ny * pw + nx;
      if (visited[ni]) return;
      if (nx >= 1 && nx <= w && ny >= 1 && ny <= h) {
        const a = rgba[((ny - 1) * w + (nx - 1)) * 4 + 3];
        if (a > 200) return;
      }
      visited[ni] = 1;
      queue[qt++] = ni;
    };

    tryPush(cx - 1, cy);
    tryPush(cx + 1, cy);
    tryPush(cx, cy - 1);
    tryPush(cx, cy + 1);
  }

  // 2. Valid mask + square erosion by `margin` (like cv2.erode(9x9))
  const rawValid = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      rawValid[y * w + x] = visited[(y + 1) * pw + (x + 1)] ? 0 : 1;
    }
  }
  const dist = distanceTransform(rawValid, w, h);

  // 3. Largest axis-aligned interior rectangle
  const heights = new Int32Array(w);
  let bestArea = 0;
  let bx0 = 0, by0 = 0, bx1 = w, by1 = h;
  const minDist = Math.max(1, margin);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      heights[x] = dist[row + x] > minDist ? heights[x] + 1 : 0;
    }
    const stack: [number, number][] = [];
    for (let x = 0; x <= w; x++) {
      const ch = x < w ? heights[x] : 0;
      let start = x;
      while (stack.length > 0 && stack[stack.length - 1][1] > ch) {
        const [sx, sh] = stack.pop()!;
        const area = sh * (x - sx);
        if (area > bestArea) {
          bestArea = area;
          bx0 = sx;
          by0 = y - sh + 1;
          bx1 = x;
          by1 = y + 1;
        }
        start = sx;
      }
      stack.push([start, ch]);
    }
  }

  const cw = Math.max(2, bx1 - bx0);
  const ch = Math.max(2, by1 - by0);
  const cropped = new Uint8ClampedArray(cw * ch * 4);
  for (let y = 0; y < ch; y++) {
    const srcStart = ((by0 + y) * w + bx0) * 4;
    cropped.set(rgba.subarray(srcStart, srcStart + cw * 4), y * cw * 4);
  }
  return { width: cw, height: ch, x0: bx0, y0: by0, data: cropped };
}

function resizeRGBA(
  src: Uint8ClampedArray,
  sw: number,
  sh: number,
  dw: number,
  dh: number,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(dw * dh * 4);
  const rx = sw / dw;
  const ry = sh / dh;
  for (let y = 0; y < dh; y++) {
    const sy0 = Math.floor(y * ry);
    const sy1 = Math.min(sh, Math.max(sy0 + 1, Math.ceil((y + 1) * ry)));
    for (let x = 0; x < dw; x++) {
      const sx0 = Math.floor(x * rx);
      const sx1 = Math.min(sw, Math.max(sx0 + 1, Math.ceil((x + 1) * rx)));
      let r = 0, g = 0, b = 0, a = 0, cnt = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        const row = sy * sw;
        for (let sx = sx0; sx < sx1; sx++) {
          const o = (row + sx) * 4;
          r += src[o]; g += src[o + 1]; b += src[o + 2]; a += src[o + 3];
          cnt++;
        }
      }
      const di = (y * dw + x) * 4;
      out[di] = Math.round(r / cnt);
      out[di + 1] = Math.round(g / cnt);
      out[di + 2] = Math.round(b / cnt);
      out[di + 3] = Math.round(a / cnt);
    }
  }
  return out;
}

// ---------- Main Stitch Pipeline ----------

export function stitchPanorama(
  images: RawImageData[],
  options: StitchOptions,
  onProgress?: (p: StitchProgress) => void,
): StitchResult {
  const t0 = performance.now();
  const n = images.length;
  if (n < 2) throw new Error('Need at least 2 photos to stitch.');

  const autoFov = options.autoFov ?? true;
  const confidenceThresh = options.confidence ?? 0.85;
  const maxWidth = options.maxWidth ?? 0;

  onProgress?.({ stage: 'Detecting multi-scale oriented keypoints...', percent: 15 });
  const features = images.map((img) => detectFeatures(img));

  onProgress?.({ stage: 'Matching pairs & estimating homographies (RANSAC)...', percent: 32 });
  const matches: PairMatch[] = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const m = matchPair(i, j, features[i], features[j], confidenceThresh);
      if (m) matches.push(m);
    }
  }
  if (matches.length === 0) {
    throw new Error('Could not find enough overlapping features between photos. Try lowering Confidence or ensuring 30%+ overlap.');
  }

  onProgress?.({ stage: 'Estimating focal length & bundle adjustment (LM)...', percent: 50 });
  const initFocal = estimateInitialFocal(images, matches, options.fovDeg, autoFov);
  const { rotations, focals, connected } = solveGlobalAlignment(
    n,
    images,
    matches,
    initFocal,
    autoFov,
    options.straighten,
  );

  const active: number[] = [];
  for (let i = 0; i < n; i++) if (connected[i]) active.push(i);
  if (active.length < 2) {
    throw new Error('Could not align at least 2 photos together.');
  }

  const sortedActiveF = active.map((idx) => focals[idx]).sort((a, b) => a - b);
  const medianFocal = sortedActiveF[Math.floor(sortedActiveF.length / 2)];
  const avgW = active.reduce((acc, idx) => acc + images[idx].width, 0) / active.length;
  const estimatedFovDeg = Math.round(fovDegFromFocal(avgW, medianFocal) * 10) / 10;

  onProgress?.({ stage: 'Projecting frames onto spherical canvas...', percent: 62 });
  const { minTheta, minPhi, fOut, outW, outH, boxes } = computeSphericalCanvas(
    images,
    rotations,
    active,
    focals,
  );

  const tiles = new Map<number, WarpedTile>();
  for (const idx of active) {
    tiles.set(
      idx,
      warpImageToSphere(images[idx], rotations[idx], focals[idx], minTheta, minPhi, fOut, boxes.get(idx)!),
    );
  }

  onProgress?.({ stage: 'Balancing exposure across frames...', percent: 72 });
  const gains = options.exposureComp
    ? solveExposureGainsRGB(tiles, active)
    : new Map<number, [number, number, number]>(active.map((i) => [i, [1, 1, 1]]));

  let blended: Uint8ClampedArray;
  if (options.blendMode === 'multiband') {
    onProgress?.({ stage: 'Finding minimum-cost seams (Graph-Cut)...', percent: 78 });
    const owner = findOptimalSeams(tiles, gains, active, outW, outH);
    onProgress?.({ stage: 'Multi-band Laplacian blending...', percent: 85 });
    blended = blendMultiband(tiles, gains, owner, active, outW, outH);
  } else {
    onProgress?.({ stage: 'Distance-feather blending...', percent: 82 });
    blended = blendFeather(tiles, gains, active, outW, outH);
  }

  let finalW = outW;
  let finalH = outH;
  let finalData = blended;
  let bounds: SphericalBounds = {
    minTheta,
    maxTheta: minTheta + outW / fOut,
    minPhi,
    maxPhi: minPhi + outH / fOut,
  };

  if (options.autoCrop) {
    onProgress?.({ stage: 'Cropping exterior borders...', percent: 94 });
    const c = cropTransparentBorders(blended, outW, outH, 4);
    finalW = c.width;
    finalH = c.height;
    finalData = c.data;
    bounds = {
      minTheta: minTheta + c.x0 / fOut,
      maxTheta: minTheta + (c.x0 + c.width) / fOut,
      minPhi: minPhi + c.y0 / fOut,
      maxPhi: minPhi + (c.y0 + c.height) / fOut,
    };
  }

  if (maxWidth > 0 && finalW > maxWidth) {
    const nh = Math.max(2, Math.round((finalH * maxWidth) / finalW));
    finalData = resizeRGBA(finalData, finalW, finalH, maxWidth, nh);
    finalW = maxWidth;
    finalH = nh;
  }

  onProgress?.({ stage: 'Done', percent: 100 });
  return {
    width: finalW,
    height: finalH,
    data: finalData,
    rawWidth: outW,
    rawHeight: outH,
    usedCount: active.length,
    elapsedMs: Math.round(performance.now() - t0),
    estimatedFovDeg,
    bounds,
  };
}
