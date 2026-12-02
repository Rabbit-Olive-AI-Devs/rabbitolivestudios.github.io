/**
 * Hard gate for Long Drift art (DECISIONS #109). A picture that is padded with a
 * flat matte, a letterbox, or a streaky rectangular border must never be cropped
 * into a panel, and a file whose shape is not the panel's must not be cropped
 * by guessing the centre. Full-bleed night and space scenes stay legal: a dark
 * sky has variance (stars, gradient, nebula) and no inset rectangle on all four
 * sides, which is what these checks actually measure.
 */

import type { RGBImage } from "./art";

export type Side = "top" | "bottom" | "left" | "right";

/** Wider than this fraction of the side's dimension is a matte band, not an antialiased edge. */
const FLAT_BAND = 0.02;
/** A rectangular frame must sit at least this far inside every side. */
const FRAME_INSET = 0.03;
/** Search no deeper than this: a border is an edge treatment, not the subject. */
const FRAME_LIMIT = 0.4;
/** A file may differ from its panel's aspect by this much without an explicit focus. */
export const ASPECT_TOLERANCE = 0.08;

const FLAT_STD = 6;
const FLAT_MEAN_SPAN = 10;
const SHARP_MEAN = 14;
const SHARP_STD = 12;
/** Share of the centre that may still wear the border colour before it is "the picture", not a pad. */
const CENTRE_MATCH = 0.38;
const MATCH_DELTA = 12;
const FRAME_MEAN = 22;
const FRAME_COHERENCE = 0.58;
const FRAME_ISOLATION = 0.65;

export interface FrameInset {
  top: number;
  bottom: number;
  left: number;
  right: number;
}

export interface ArtAssessment {
  flatSides: Side[];
  /** Pixel thickness of each flat band that qualified, for the content fraction. */
  flatPx: Record<Side, number>;
  frame: FrameInset | null;
  contentFraction: number;
  /** Empty when the picture passes. */
  summary: string;
}

export function focusExplicit(focus?: [number, number] | null): focus is [number, number] {
  return Array.isArray(focus) && focus.length === 2 && Number.isFinite(focus[0]) && Number.isFinite(focus[1]);
}

/** |artRatio / panelRatio - 1|. Zero when either side is degenerate. */
export function aspectDrift(imgW: number, imgH: number, panelW: number, panelH: number): number {
  if (imgW <= 0 || imgH <= 0 || panelW <= 0 || panelH <= 0) return 1;
  return Math.abs(imgW / imgH / (panelW / panelH) - 1);
}

function luma(img: RGBImage): Uint8Array {
  const n = img.w * img.h;
  const out = new Uint8Array(n);
  const rgb = img.rgb;
  for (let i = 0; i < n; i++) {
    out[i] = Math.round((rgb[i * 3] * 299 + rgb[i * 3 + 1] * 587 + rgb[i * 3 + 2] * 114) / 1000);
  }
  return out;
}

function lineStats(yBuf: Uint8Array, w: number, h: number, vertical: boolean, index: number): { mean: number; std: number } {
  const n = vertical ? h : w;
  let sum = 0;
  let sq = 0;
  if (vertical) {
    for (let y = 0; y < h; y++) {
      const v = yBuf[y * w + index];
      sum += v;
      sq += v * v;
    }
  } else {
    const o = index * w;
    for (let x = 0; x < w; x++) {
      const v = yBuf[o + x];
      sum += v;
      sq += v * v;
    }
  }
  const mean = sum / n;
  return { mean, std: Math.sqrt(Math.max(0, sq / n - mean * mean)) };
}

/**
 * How many lines in from `side` are one flat colour, ending in a sharp step
 * into a picture that is not that colour. Zero when the edge is the picture
 * (stars, a gradient, stripes that repeat, a blank frame with no interior).
 */
function flatBand(yBuf: Uint8Array, w: number, h: number, side: Side): number {
  const vertical = side === "left" || side === "right";
  const dim = vertical ? w : h;
  const fromEnd = side === "bottom" || side === "right";
  const stats: { mean: number; std: number }[] = [];
  for (let i = 0; i < dim; i++) stats.push(lineStats(yBuf, w, h, vertical, fromEnd ? dim - 1 - i : i));

  const edgeMean = stats[0].mean;
  let width = 0;
  let meanSum = 0;
  for (let i = 0; i < dim; i++) {
    const s = stats[i];
    if (s.std > FLAT_STD || Math.abs(s.mean - edgeMean) > FLAT_MEAN_SPAN) break;
    meanSum += s.mean;
    width++;
  }
  // No interior, or a hairline: not a pad around a picture.
  if (width >= dim || width / dim <= FLAT_BAND) return 0;
  const bandMean = meanSum / width;
  const next = stats[width];
  const sharp = Math.abs(next.mean - bandMean) >= SHARP_MEAN || next.std >= SHARP_STD;
  if (!sharp) return 0;
  // A stripe or a barcode repeats the edge colour a few bands in. A matte does not.
  const look = Math.min(dim, width + width * 4);
  for (let i = width + 1; i < look; i++) {
    const s = stats[i];
    if (s.std <= FLAT_STD && Math.abs(s.mean - bandMean) <= FLAT_MEAN_SPAN) return 0;
  }
  if (centreMatch(yBuf, w, h, bandMean) > CENTRE_MATCH) return 0;
  return width;
}

/** Fraction of the middle of the picture that is still the border colour. */
function centreMatch(yBuf: Uint8Array, w: number, h: number, bandMean: number): number {
  const x0 = Math.floor(w * 0.3);
  const x1 = Math.ceil(w * 0.7);
  const y0 = Math.floor(h * 0.3);
  const y1 = Math.ceil(h * 0.7);
  let n = 0;
  let hit = 0;
  for (let y = y0; y < y1; y += 2) {
    const o = y * w;
    for (let x = x0; x < x1; x += 2) {
      n++;
      if (Math.abs(yBuf[o + x] - bandMean) <= MATCH_DELTA) hit++;
    }
  }
  return n === 0 ? 1 : hit / n;
}

interface Profile {
  mean: Float64Array;
  coh: Float64Array;
}

function horizontalProfile(yBuf: Uint8Array, w: number, h: number): Profile {
  const mean = new Float64Array(h);
  const coh = new Float64Array(h);
  for (let y = 1; y < h; y++) {
    let sum = 0;
    let n = 0;
    const o = y * w;
    const p = o - w;
    for (let x = 0; x < w; x++) {
      const d = Math.abs(yBuf[o + x] - yBuf[p + x]);
      sum += d;
      if (d >= 18) n++;
    }
    mean[y] = sum / w;
    coh[y] = n / w;
  }
  return { mean, coh };
}

function verticalProfile(yBuf: Uint8Array, w: number, h: number): Profile {
  const mean = new Float64Array(w);
  const coh = new Float64Array(w);
  for (let x = 1; x < w; x++) {
    let sum = 0;
    let n = 0;
    for (let y = 0; y < h; y++) {
      const o = y * w;
      const d = Math.abs(yBuf[o + x] - yBuf[o + x - 1]);
      sum += d;
      if (d >= 18) n++;
    }
    mean[x] = sum / h;
    coh[x] = n / h;
  }
  return { mean, coh };
}

/**
 * The single straight edge in [lo, hi], or null when the band is a grid,
 * noise, or has no edge that runs most of the way across.
 */
function isolatedPeak(profile: Profile, lo: number, hi: number, dim: number): number | null {
  let best = -1;
  let bestScore = 0;
  const last = profile.mean.length - 1;
  const a = Math.max(1, lo);
  const b = Math.min(last, hi);
  for (let i = a; i <= b; i++) {
    if (profile.mean[i] < FRAME_MEAN || profile.coh[i] < FRAME_COHERENCE) continue;
    if (profile.mean[i] < profile.mean[i - 1]) continue;
    if (i < last && profile.mean[i] < profile.mean[i + 1]) continue;
    const score = profile.mean[i] * profile.coh[i];
    if (score > bestScore) {
      bestScore = score;
      best = i;
    }
  }
  if (best < 0) return null;
  const gap = Math.max(2, Math.round(dim * 0.02));
  for (let i = a; i <= b; i++) {
    if (Math.abs(i - best) <= gap) continue;
    if (profile.mean[i] < FRAME_MEAN || profile.coh[i] < FRAME_COHERENCE) continue;
    if (profile.mean[i] * profile.coh[i] > bestScore * FRAME_ISOLATION) return null;
  }
  return best;
}

function innerFrame(yBuf: Uint8Array, w: number, h: number): FrameInset | null {
  const hProf = horizontalProfile(yBuf, w, h);
  const vProf = verticalProfile(yBuf, w, h);
  const top = isolatedPeak(hProf, Math.floor(h * FRAME_INSET), Math.floor(h * FRAME_LIMIT), h);
  const bottomEdge = isolatedPeak(hProf, Math.ceil(h * (1 - FRAME_LIMIT)), Math.ceil(h * (1 - FRAME_INSET)), h);
  const left = isolatedPeak(vProf, Math.floor(w * FRAME_INSET), Math.floor(w * FRAME_LIMIT), w);
  const rightEdge = isolatedPeak(vProf, Math.ceil(w * (1 - FRAME_LIMIT)), Math.ceil(w * (1 - FRAME_INSET)), w);
  if (top === null || bottomEdge === null || left === null || rightEdge === null) return null;
  const bottom = h - bottomEdge;
  const right = w - rightEdge;
  if (top / h < FRAME_INSET - 1e-9 || bottom / h < FRAME_INSET - 1e-9) return null;
  if (left / w < FRAME_INSET - 1e-9 || right / w < FRAME_INSET - 1e-9) return null;
  if (top + bottom >= h || left + right >= w) return null;
  return { top, bottom, left, right };
}

function contentFraction(w: number, h: number, flatPx: Record<Side, number>, frame: FrameInset | null): number {
  const top = Math.max(flatPx.top, frame?.top ?? 0);
  const bottom = Math.max(flatPx.bottom, frame?.bottom ?? 0);
  const left = Math.max(flatPx.left, frame?.left ?? 0);
  const right = Math.max(flatPx.right, frame?.right ?? 0);
  const cw = Math.max(0, w - left - right);
  const ch = Math.max(0, h - top - bottom);
  if (w === 0 || h === 0) return 0;
  return cw * ch / (w * h);
}

function pct(px: number, dim: number): string {
  return `${Math.round(px / dim * 100)}%`;
}

export function assessRgb(img: RGBImage): ArtAssessment {
  const yBuf = luma(img);
  const flatPx: Record<Side, number> = { top: 0, bottom: 0, left: 0, right: 0 };
  const flatSides: Side[] = [];
  for (const side of ["top", "bottom", "left", "right"] as const) {
    const px = flatBand(yBuf, img.w, img.h, side);
    flatPx[side] = px;
    if (px > 0) flatSides.push(side);
  }
  const frame = innerFrame(yBuf, img.w, img.h);
  const fraction = contentFraction(img.w, img.h, flatPx, frame);
  const parts: string[] = [];
  if (flatSides.length) {
    const bits = flatSides.map((s) => {
      const dim = s === "left" || s === "right" ? img.w : img.h;
      return `the ${s} (${pct(flatPx[s], dim)} of the ${s === "left" || s === "right" ? "width" : "height"})`;
    });
    parts.push(`has a flat matte along ${bits.join(" and ")}`);
  }
  if (frame) {
    parts.push(
      `has a rectangular border ${pct(frame.top, img.h)} inside the top, ${pct(frame.bottom, img.h)} inside the bottom, ${pct(frame.left, img.w)} inside the left and ${pct(frame.right, img.w)} inside the right`,
    );
  }
  return { flatSides, flatPx, frame, contentFraction: fraction, summary: parts.join("; ") };
}

export interface ArtRect { x: number; y: number; w: number; h: number }

function paperFraction(yBuf: Uint8Array, imgW: number, r: ArtRect): number {
  let n = 0;
  let paper = 0;
  const y1 = Math.min(yBuf.length / imgW, r.y + r.h);
  const x1 = Math.min(imgW, r.x + r.w);
  for (let y = r.y; y < y1; y += 2) {
    const o = y * imgW;
    for (let x = r.x; x < x1; x += 2) {
      n++;
      if (yBuf[o + x] >= 248) paper++;
    }
  }
  return n === 0 ? 0 : paper / n;
}

/**
 * The picture rectangle inside a finished 800×480 page. Wide, split and strip
 * share the narration strip; panel-text keeps its column of paper; splash is
 * the full frame under the top bar. Anything else is treated as the whole image.
 */
export function seriesArtRect(img: RGBImage): ArtRect {
  if (img.w !== 800 || img.h !== 480) return { x: 0, y: 0, w: img.w, h: img.h };
  const yBuf = luma(img);
  const column = paperFraction(yBuf, img.w, { x: 510, y: 60, w: 270, h: 360 });
  const left = paperFraction(yBuf, img.w, { x: 20, y: 60, w: 440, h: 280 });
  if (column > 0.72 && left < 0.55) return { x: 12, y: 46, w: 476, h: 426 };
  const strip = paperFraction(yBuf, img.w, { x: 0, y: 408, w: 800, h: 68 });
  if (strip > 0.72) return { x: 12, y: 46, w: 776, h: 346 };
  return { x: 0, y: 37, w: 800, h: 443 };
}

export function cropRgb(img: RGBImage, r: ArtRect): RGBImage {
  const rgb = new Uint8Array(r.w * r.h * 3);
  for (let y = 0; y < r.h; y++) {
    const s = ((r.y + y) * img.w + r.x) * 3;
    rgb.set(img.rgb.subarray(s, s + r.w * 3), y * r.w * 3);
  }
  return { w: r.w, h: r.h, rgb };
}

export interface MatteReport {
  page: string;
  contentFraction: number;
  flat: boolean;
  frame: boolean;
}

export interface MatteManifest {
  matteChecked: true;
  minContentFraction: number;
  pageDims: { width: number; height: number };
  matteFlags: string[];
  borderFlags: string[];
}

export function manifestFields(reports: MatteReport[], pageDims: { width: number; height: number }): MatteManifest {
  const fractions = reports.map((r) => r.contentFraction);
  const minContentFraction = fractions.length
    ? Math.round(Math.min(...fractions) * 10000) / 10000
    : 1;
  return {
    matteChecked: true,
    minContentFraction,
    pageDims,
    matteFlags: reports.filter((r) => r.flat).map((r) => r.page),
    borderFlags: reports.filter((r) => r.frame).map((r) => r.page),
  };
}

/** Why approve must stop, or null when this revision has no matte or border flag. */
export function matteApprovalBlock(fields: { matteFlags?: string[]; borderFlags?: string[] } | null | undefined): string | null {
  const matte = fields?.matteFlags ?? [];
  const border = fields?.borderFlags ?? [];
  if (matte.length === 0 && border.length === 0) return null;
  const listed = [...matte.map((p) => `${p} matte`), ...border.map((p) => `${p} border`)];
  return `refusing approval: matte/border flags on ${listed.join(", ")}`;
}
