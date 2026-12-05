import type { APIRoute } from 'astro';
import { assetMedia } from '../../../lib/queries.ts';
import { jsonError, mimeFor, resolveMediaFile, streamFile } from '../../../lib/media.ts';

export const prerender = false;

/** 源文件字节流：视频播放 / 整首音频试听。路径只来自库内记录。 */
export const GET: APIRoute = ({ params, request }) => {
  const id = Number(params.id);
  if (!Number.isFinite(id) || id <= 0) return jsonError(400, '非法资产 id');

  try {
    const asset = assetMedia(id);
    if (!asset) return jsonError(404, '资产不存在');
    const file = resolveMediaFile(asset.path);
    if (!file) return jsonError(404, '源文件不可读', '外接盘可能被拔出，或文件已被移动。');
    return streamFile(file, request, {
      cacheControl: 'private, max-age=0, must-revalidate',
      contentType: asset.mime || mimeFor(file),
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return jsonError(500, '读取源文件失败', message);
  }
};
