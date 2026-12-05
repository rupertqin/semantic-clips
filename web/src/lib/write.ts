/**
 * 人工标注写入（标签 / 描述）+ FTS 同步。
 *
 * 口径对齐 Python 侧 db.py：
 * - 加标签沿用 add_unit_tags 的 upsert 保护（`source NOT IN ('user','ocr')` 才覆盖）；
 * - 删标签只删 `source='user'`，机器标签不可删；
 * - 描述写 `description_source='user'`，机器重跑不会再覆盖。
 * 唯一的差异：Python 的 update_unit_description 在已是 user 描述时会直接 return
 * （防止机器覆盖人工）；网页端就是人工在改，所以允许人工改人工。
 */
import { all, one, run, withImmediateTx } from './db.ts';
import { tagTokensText, tokensText } from './search.ts';

export class WriteError extends Error {
  readonly status: number;
  readonly hint?: string;

  constructor(status: number, message: string, hint?: string) {
    super(message);
    this.name = 'WriteError';
    this.status = status;
    this.hint = hint;
  }
}

function nowIso(): string {
  return new Date().toISOString();
}

/** 按 Python `_sync_fts` 的规则重建该单元的检索索引。 */
export function syncFts(unitId: number): void {
  const row = one<{ description: string | null; ocr_text: string | null }>(
    'SELECT description, ocr_text FROM units WHERE id = ?',
    unitId,
  );
  if (!row) return;

  const descTokens = tokensText(row.description ?? '');
  const ocrTokens = tokensText(row.ocr_text ?? '');
  const names = all<{ name: string }>(
    `SELECT t.name FROM unit_tags ut JOIN tags t ON t.id = ut.tag_id
      WHERE ut.unit_id = ? ORDER BY t.name`,
    unitId,
  ).map((item) => item.name);

  run('UPDATE units SET description_tokens = ?, ocr_tokens = ? WHERE id = ?', descTokens, ocrTokens, unitId);
  run('DELETE FROM units_fts WHERE unit_id = ?', unitId);
  run(
    'INSERT INTO units_fts(unit_id, description_tokens, tags_text, ocr_tokens) VALUES (?, ?, ?, ?)',
    unitId,
    descTokens,
    tagTokensText(names),
    ocrTokens,
  );
}

function ensureUnit(unitId: number): void {
  const row = one<{ id: number }>('SELECT id FROM units WHERE id = ?', unitId);
  if (!row) throw new WriteError(404, '单元不存在');
}

export interface AddTagResult {
  tagId: number;
  created: boolean;
  source: string;
}

/** 加人工标签（同名标签已存在时按 upsert 保护处理）。 */
export function addUserTag(unitId: number, rawName: string): AddTagResult {
  const name = (rawName ?? '').trim();
  if (!name) throw new WriteError(400, '标签不能为空');
  if (name.length > 32) throw new WriteError(400, '标签过长（最多 32 字）');

  return withImmediateTx(() => {
    ensureUnit(unitId);

    const existing = one<{ id: number; category: string | null }>(
      'SELECT id, category FROM tags WHERE name = ?',
      name,
    );

    let tagId: number;
    let created = false;
    if (existing) {
      tagId = Number(existing.id);
    } else {
      const result = run('INSERT INTO tags(name, category) VALUES (?, ?)', name, '其他');
      tagId = result.lastInsertRowid;
      created = true;
    }

    const before = one<{ source: string | null }>(
      'SELECT source FROM unit_tags WHERE unit_id = ? AND tag_id = ?',
      unitId,
      tagId,
    );

    const upsert = run(
      `INSERT INTO unit_tags(unit_id, tag_id, source, status) VALUES (?, ?, 'user', 'detected')
       ON CONFLICT(unit_id, tag_id) DO UPDATE SET
         source = 'user', score = NULL, confidence = NULL,
         model_name = '', model_version = '', status = 'detected'
       WHERE unit_tags.source IS NULL OR unit_tags.source NOT IN ('user', 'ocr')`,
      unitId,
      tagId,
    );

    syncFts(unitId);

    const after = one<{ source: string | null }>(
      'SELECT source FROM unit_tags WHERE unit_id = ? AND tag_id = ?',
      unitId,
      tagId,
    );

    return {
      tagId,
      created: created || upsert.changes > 0,
      source: after?.source ?? before?.source ?? 'user',
    };
  });
}

export interface RemoveTagResult {
  removed: boolean;
  reason?: 'machine' | 'missing';
}

/** 只删人工标签；机器/广告标签返回 reason='machine'。 */
export function removeUserTag(unitId: number, rawName: string): RemoveTagResult {
  const name = (rawName ?? '').trim();
  if (!name) throw new WriteError(400, '标签不能为空');

  return withImmediateTx(() => {
    ensureUnit(unitId);
    const tag = one<{ id: number }>('SELECT id FROM tags WHERE name = ?', name);
    if (!tag) return { removed: false, reason: 'missing' };
    const row = one<{ source: string | null }>(
      'SELECT source FROM unit_tags WHERE unit_id = ? AND tag_id = ?',
      unitId,
      Number(tag.id),
    );
    if (!row) return { removed: false, reason: 'missing' };
    if (row.source !== 'user') return { removed: false, reason: 'machine' };

    run('DELETE FROM unit_tags WHERE unit_id = ? AND tag_id = ?', unitId, Number(tag.id));
    syncFts(unitId);
    return { removed: true };
  });
}

/** 写人工描述（允许人工改人工）。 */
export function updateUserDescription(unitId: number, rawDescription: string): { description: string } {
  const description = (rawDescription ?? '').trim();
  if (description.length > 8000) throw new WriteError(400, '描述过长（最多 8000 字）');

  return withImmediateTx(() => {
    ensureUnit(unitId);
    if (!description) {
      // 清空描述 = 交回给机器（下次 caption 能补），而不是钉成一条空的人工描述。
      run(
        `UPDATE units SET description = NULL, description_source = NULL,
                description_model = NULL, description_at = NULL
          WHERE id = ?`,
        unitId,
      );
    } else {
      run(
        `UPDATE units SET description = ?, description_source = 'user',
                description_model = NULL, description_at = ?
          WHERE id = ?`,
        description,
        nowIso(),
        unitId,
      );
    }
    syncFts(unitId);
    return { description };
  });
}
