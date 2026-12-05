/** 展示层格式化（页面与 API 共用）。 */

export const KIND_LABELS: Record<string, string> = {
  video: '视频',
  audio: '音频',
  image: '图片',
};

export const KIND_BADGE: Record<string, string> = {
  video: 'badge--video',
  audio: 'badge--audio',
  image: 'badge--image',
};

/** 秒 -> m:ss（超过一小时用 h:mm:ss）。 */
export function fmtClock(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || Number.isNaN(seconds)) return '—';
  const total = Math.max(0, Math.round(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const pad = (n: number) => String(n).padStart(2, '0');
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
}

/** 单元时间区间：0:03–0:12；无时间轴（图片）返回 null。 */
export function fmtRange(start: number | null | undefined, end: number | null | undefined): string | null {
  if (start === null || start === undefined || end === null || end === undefined) return null;
  return `${fmtClock(start)}–${fmtClock(end)}`;
}

/** 时长：<1 分钟用秒，否则用 m:ss。 */
export function fmtDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || Number.isNaN(seconds)) return '—';
  if (seconds < 60) return `${seconds.toFixed(seconds < 10 ? 1 : 0)}s`;
  return fmtClock(seconds);
}

export function fmtBytes(bytes: number | null | undefined): string {
  if (!bytes || bytes <= 0) return '—';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let value = bytes;
  let i = 0;
  while (value >= 1024 && i < units.length - 1) {
    value /= 1024;
    i += 1;
  }
  return `${value.toFixed(value >= 10 || i === 0 ? 0 : 1)} ${units[i]}`;
}

export function fmtNumber(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return value.toFixed(digits);
}

/** 技术特征展示：只显示有值的项，中文标签 + 格式化。 */
const FEATURE_LABELS: [key: string, label: string, digits?: number][] = [
  ['brightness', '亮度', 0],
  ['saturation', '饱和度', 0],
  ['sharpness', '清晰度', 0],
  ['motion', '运动量', 1],
  ['text_score', '文字密度', 3],
  ['face_ratio', '人脸占比', 2],
  ['bpm', 'BPM', 0],
  ['loudness_db', '响度 dB', 1],
  ['peak_db', '峰值 dB', 1],
  ['silence_ratio', '静音占比', 2],
  ['spectral_centroid', '谱质心', 0],
  ['spectral_flatness', '谱平坦度', 3],
  ['onset_rate', '起音率', 1],
  ['fade_in', '淡入 s', 2],
  ['fade_out', '淡出 s', 2],
];

export function pickFeatures(raw: Record<string, unknown> | null | undefined): { label: string; value: string }[] {
  if (!raw) return [];
  const out: { label: string; value: string }[] = [];
  for (const [key, label, digits] of FEATURE_LABELS) {
    const value = raw[key];
    if (typeof value === 'number' && Number.isFinite(value)) {
      out.push({ label, value: value.toFixed(digits ?? 0) });
    }
  }
  return out;
}
