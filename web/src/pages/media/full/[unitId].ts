import type { APIRoute } from 'astro';
import { unitMedia } from '../../../lib/queries.ts';
import { jsonError, mimeFor, resolveMediaFile, streamFile } from '../../../lib/media.ts';

export const prerender = false;

/** 图片单元原图（按 Range 流式，大图也不会一次性读进内存）。 */
export const GET: APIRoute = ({ params, request }) => {
  const unitId = Number(params.unitId);
  if (!Number.isFinite(unitId) || unitId <= 0) return jsonError(400, '非法单元 id');

  try {
    const unit = unitMedia(unitId);
    if (!unit) return jsonError(404, '单元不存在');
    if (unit.asset_kind !== 'image') return jsonError(415, '只有图片资产可以查看原图');
    const file = resolveMediaFile(unit.asset_path);
    if (!file) return jsonError(404, '源图片不可读', '外接盘可能被拔出，或文件已被移动。');
    return streamFile(file, request, {
      cacheControl: 'private, max-age=3600',
      contentType: unit.asset_mime || mimeFor(file),
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return jsonError(500, '读取图片失败', message);
  }
};
