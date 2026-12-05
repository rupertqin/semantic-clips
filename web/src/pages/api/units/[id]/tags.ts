import type { APIRoute } from 'astro';
import { DbBusyError } from '../../../../lib/db.ts';
import { getUnit } from '../../../../lib/queries.ts';
import { addUserTag, removeUserTag, WriteError } from '../../../../lib/write.ts';

export const prerender = false;

function json(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' },
  });
}

function fail(error: unknown): Response {
  if (error instanceof WriteError) {
    return json({ error: error.message, hint: error.hint }, error.status);
  }
  if (error instanceof DbBusyError) {
    return json({ error: '数据库正被其他进程写入', hint: '等 analyze/retag 跑完再试。' }, 409);
  }
  const message = error instanceof Error ? error.message : String(error);
  return json({ error: '写入失败', hint: message }, 500);
}

/** 加人工标签：body { name }。 */
export const POST: APIRoute = async ({ params, request }) => {
  const unitId = Number(params.id);
  if (!Number.isFinite(unitId) || unitId <= 0) return json({ error: '非法单元 id' }, 400);

  let name = '';
  try {
    const body = (await request.json()) as { name?: unknown };
    name = typeof body.name === 'string' ? body.name : '';
  } catch {
    return json({ error: '请求体不是合法 JSON' }, 400);
  }

  try {
    const result = addUserTag(unitId, name);
    const unit = getUnit(unitId);
    return json({ ...result, unit });
  } catch (error) {
    return fail(error);
  }
};

/** 删人工标签：?name=xxx（机器标签 403，不存在 404）。 */
export const DELETE: APIRoute = ({ params, request }) => {
  const unitId = Number(params.id);
  if (!Number.isFinite(unitId) || unitId <= 0) return json({ error: '非法单元 id' }, 400);

  const name = new URL(request.url).searchParams.get('name') ?? '';
  if (!name.trim()) return json({ error: '缺少 name 参数' }, 400);

  try {
    const result = removeUserTag(unitId, name);
    if (result.reason === 'machine') {
      return json({ error: '机器生成的标签不能删除', hint: '只能删除 source=user 的标签。' }, 403);
    }
    if (!result.removed) return json({ error: '该标签不存在' }, 404);
    return json({ ...result, unit: getUnit(unitId) });
  } catch (error) {
    return fail(error);
  }
};
