import type { SphericalBounds } from './stitcher';

const VERT_SRC = `
attribute vec2 aPos;
varying vec2 vNdc;
void main() {
  vNdc = aPos;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

const FRAG_SRC = `
precision highp float;

varying vec2 vNdc;

uniform sampler2D uTex;
uniform float uYaw;
uniform float uPitch;
uniform float uFovRad;
uniform float uAspect;
uniform vec4 uBounds; // (minTheta, maxTheta, minPhi, maxPhi)
uniform float uHasTex;

const float PI = 3.14159265358979323846;

vec3 sphereGridColor(float theta, float phi) {
  // Subtle dark dome gradient
  float elev = clamp(-phi / (PI * 0.5), -1.0, 1.0);
  vec3 base = mix(vec3(0.055, 0.06, 0.08), vec3(0.09, 0.10, 0.13), elev * 0.5 + 0.5);

  // 15-degree latitude & longitude lines on the inside of the sphere
  float degStep = PI / 12.0;
  float gLon = abs(fract(theta / degStep + 0.5) - 0.5) * degStep * max(0.15, cos(phi));
  float gLat = abs(fract(phi / degStep + 0.5) - 0.5) * degStep;
  float lineLon = 1.0 - smoothstep(0.0022, 0.0055, gLon);
  float lineLat = 1.0 - smoothstep(0.0022, 0.0055, gLat);
  float grid = max(lineLon, lineLat);

  // Slightly brighter horizon ring (phi = 0)
  float horizon = 1.0 - smoothstep(0.003, 0.008, abs(phi));
  vec3 col = mix(base, vec3(0.18, 0.20, 0.26), grid * 0.65);
  col = mix(col, vec3(0.95, 0.70, 0.24), horizon * 0.35);
  return col;
}

void main() {
  float cp = cos(uPitch);
  float sp = sin(uPitch);
  float cy = cos(uYaw);
  float sy = sin(uYaw);

  // Camera basis in world frame (+X right, +Y down, +Z forward)
  vec3 forward = vec3(cp * sy, sp, cp * cy);
  vec3 right   = vec3(cy, 0.0, -sy);
  vec3 up      = vec3(sp * sy, -cp, sp * cy);

  // Smoothly blend rectilinear (straight lines at normal FOV) -> stereographic (clean wide zoom up to 160 deg)
  float tanHalf = tan(min(uFovRad * 0.5, 1.35));
  vec3 rectDir = normalize(
    forward +
    right * (vNdc.x * tanHalf * uAspect) +
    up * (vNdc.y * tanHalf)
  );

  float tanQuarter = tan(uFovRad * 0.25);
  float sx = vNdc.x * tanQuarter * uAspect;
  float syS = vNdc.y * tanQuarter;
  float r2 = sx * sx + syS * syS;
  float invDen = 1.0 / (1.0 + r2);
  vec3 stereoDir = normalize(
    forward * ((1.0 - r2) * invDen) +
    right * (2.0 * sx * invDen) +
    up * (2.0 * syS * invDen)
  );

  float blend = smoothstep(1.48, 2.0, uFovRad); // ~85 deg -> ~115 deg
  vec3 dir = normalize(mix(rectDir, stereoDir, blend));

  float theta = atan(dir.x, dir.z);
  float phi = asin(clamp(dir.y, -1.0, 1.0));

  vec3 bg = sphereGridColor(theta, phi);
  if (uHasTex < 0.5) {
    gl_FragColor = vec4(bg, 1.0);
    return;
  }

  float u = (theta - uBounds.x) / max(1e-5, uBounds.y - uBounds.x);
  float v = (phi - uBounds.z) / max(1e-5, uBounds.w - uBounds.z);

  if (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0) {
    vec4 tex = texture2D(uTex, vec2(u, v));
    // Soft edge mask inside [0,1] to avoid 1px seam clamp artifacts
    float edgeU = min(u, 1.0 - u);
    float edgeV = min(v, 1.0 - v);
    float edgeFade = smoothstep(0.0, 0.002, min(edgeU, edgeV));
    float alpha = tex.a * edgeFade;
    gl_FragColor = vec4(mix(bg, tex.rgb, alpha), 1.0);
  } else {
    gl_FragColor = vec4(bg, 1.0);
  }
}
`;

export class SphereViewer {
  private canvas: HTMLCanvasElement;
  private gl: WebGLRenderingContext;
  private program: WebGLProgram;
  private texture: WebGLTexture | null = null;
  private hasTex = false;

  private uTexLoc: WebGLUniformLocation | null;
  private uYawLoc: WebGLUniformLocation | null;
  private uPitchLoc: WebGLUniformLocation | null;
  private uFovRadLoc: WebGLUniformLocation | null;
  private uAspectLoc: WebGLUniformLocation | null;
  private uBoundsLoc: WebGLUniformLocation | null;
  private uHasTexLoc: WebGLUniformLocation | null;

  private bounds: SphericalBounds = {
    minTheta: -Math.PI,
    maxTheta: Math.PI,
    minPhi: -Math.PI / 2,
    maxPhi: Math.PI / 2,
  };

  public yaw = 0;
  public pitch = 0;
  public fovDeg = 72;

  private dragging = false;
  private lastX = 0;
  private lastY = 0;
  private onViewChange?: (fovDeg: number) => void;

  constructor(canvas: HTMLCanvasElement, onViewChange?: (fovDeg: number) => void) {
    this.canvas = canvas;
    this.onViewChange = onViewChange;

    const gl = canvas.getContext('webgl', { antialias: true, alpha: false, preserveDrawingBuffer: false });
    if (!gl) {
      throw new Error('WebGL is not supported in this browser.');
    }
    this.gl = gl;

    const vs = this.compileShader(gl.VERTEX_SHADER, VERT_SRC);
    const fs = this.compileShader(gl.FRAGMENT_SHADER, FRAG_SRC);
    const program = gl.createProgram()!;
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(`WebGL link error: ${gl.getProgramInfoLog(program)}`);
    }
    this.program = program;
    gl.useProgram(program);

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
      gl.STATIC_DRAW,
    );
    const aPos = gl.getAttribLocation(program, 'aPos');
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

    this.uTexLoc = gl.getUniformLocation(program, 'uTex');
    this.uYawLoc = gl.getUniformLocation(program, 'uYaw');
    this.uPitchLoc = gl.getUniformLocation(program, 'uPitch');
    this.uFovRadLoc = gl.getUniformLocation(program, 'uFovRad');
    this.uAspectLoc = gl.getUniformLocation(program, 'uAspect');
    this.uBoundsLoc = gl.getUniformLocation(program, 'uBounds');
    this.uHasTexLoc = gl.getUniformLocation(program, 'uHasTex');

    this.bindEvents();
  }

  private compileShader(type: number, src: string): WebGLShader {
    const gl = this.gl;
    const shader = gl.createShader(type)!;
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(`WebGL shader error: ${gl.getShaderInfoLog(shader)}`);
    }
    return shader;
  }

  private bindEvents() {
    this.canvas.addEventListener('pointerdown', (e) => {
      this.dragging = true;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this.canvas.classList.add('panning');
      this.canvas.setPointerCapture(e.pointerId);
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (!this.dragging) return;
      const dx = e.clientX - this.lastX;
      const dy = e.clientY - this.lastY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;

      const radPerPx = (this.fovDeg * Math.PI) / 180 / Math.max(200, this.canvas.clientHeight);
      this.yaw -= dx * radPerPx;
      this.pitch = Math.max(-1.48, Math.min(1.48, this.pitch - dy * radPerPx));
      this.render();
    });

    const endDrag = () => {
      this.dragging = false;
      this.canvas.classList.remove('panning');
    };
    this.canvas.addEventListener('pointerup', endDrag);
    this.canvas.addEventListener('pointercancel', endDrag);

    this.canvas.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        const delta = e.deltaY > 0 ? 4 : -4;
        this.setFov(this.fovDeg + delta);
      },
      { passive: false },
    );
  }

  public setFov(deg: number) {
    this.fovDeg = Math.max(20, Math.min(160, deg));
    this.onViewChange?.(this.fovDeg);
    this.render();
  }

  public setTexture(sourceCanvas: HTMLCanvasElement, bounds: SphericalBounds) {
    const gl = this.gl;
    this.bounds = bounds;

    // Respect GPU MAX_TEXTURE_SIZE
    const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
    let uploadCanvas: HTMLCanvasElement = sourceCanvas;
    if (sourceCanvas.width > maxTex || sourceCanvas.height > maxTex) {
      const ratio = Math.min(maxTex / sourceCanvas.width, maxTex / sourceCanvas.height);
      const tmp = document.createElement('canvas');
      tmp.width = Math.max(2, Math.floor(sourceCanvas.width * ratio));
      tmp.height = Math.max(2, Math.floor(sourceCanvas.height * ratio));
      tmp.getContext('2d')!.drawImage(sourceCanvas, 0, 0, tmp.width, tmp.height);
      uploadCanvas = tmp;
    }

    if (!this.texture) {
      this.texture = gl.createTexture();
    }
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, uploadCanvas);

    this.hasTex = true;
    this.resetView();
  }

  public resetView() {
    this.yaw = (this.bounds.minTheta + this.bounds.maxTheta) * 0.5;
    this.pitch = (this.bounds.minPhi + this.bounds.maxPhi) * 0.5;
    this.fovDeg = 72;
    this.onViewChange?.(this.fovDeg);
    this.resize();
  }

  public resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.gl.viewport(0, 0, w, h);
    this.render();
  }

  public render() {
    const gl = this.gl;
    if (this.canvas.width === 0 || this.canvas.height === 0) return;

    gl.useProgram(this.program);
    gl.uniform1i(this.uTexLoc, 0);
    gl.uniform1f(this.uYawLoc, this.yaw);
    gl.uniform1f(this.uPitchLoc, this.pitch);
    gl.uniform1f(this.uFovRadLoc, (this.fovDeg * Math.PI) / 180);
    gl.uniform1f(this.uAspectLoc, this.canvas.width / Math.max(1, this.canvas.height));
    gl.uniform4f(
      this.uBoundsLoc,
      this.bounds.minTheta,
      this.bounds.maxTheta,
      this.bounds.minPhi,
      this.bounds.maxPhi,
    );
    gl.uniform1f(this.uHasTexLoc, this.hasTex ? 1.0 : 0.0);

    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }
}
