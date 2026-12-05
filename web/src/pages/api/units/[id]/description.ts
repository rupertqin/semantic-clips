import type { APIRoute } from 'astro';
import { DbBusyError } from '../../../../lib/db.ts';
import { getUnit } from '../../../../lib/queries.ts';
import { updateUserDescription, WriteError } from '../../../../lib/write.ts';

export const prerender = false;

function json(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' },
  });
}

/** 写人工描述：body { description }。 */
export const PATCH: APIRoute = async ({ params, request }) => {
  const unitId = Number(params.id);
  if (!Number.isFinite(unitId) || unitId <= 0) return json({ error: '非法单元 id' }, 400);

  let description = '';
  try {
    const body = (await request.json()) as { description?: unknown };
    description = typeof body.description === 'string' ? body.description : '';
  } catch {
    return json({ error: '请求体不是合法 JSON' }, 400);
  }

  try {
    const result = updateUserDescription(unitId, description);
    return json({ ...result, unit: getUnit(unitId) });
  } catch (error) {
    if (error instanceof WriteError) return json({ error: error.message }, error.status);
    if (error instanceof DbBusyError) {
      return json({ error: '数据库正被其他进程写入', hint: '等 analyze/retag 跑完再试。' }, 409);
    }
    const message = error instanceof Error ? error.message : String(error);
    return json({ error: '保存失败', hint: message }, 500);
  }
};
