/** 全局外壳交互：⌘K 聚焦搜索、移动端筛选抽屉、toast 工具函数。 */

export interface ToastKind {
  kind?: 'ok' | 'error';
  timeout?: number;
}

export function toast(message: string, options: ToastKind = {}): void {
  const wrap = document.getElementById('toast-wrap');
  if (!wrap) return;
  const el = document.createElement('div');
  el.className = 'toast' + (options.kind ? ` toast--${options.kind}` : '');
  el.textContent = message;
  wrap.appendChild(el);
  const ttl = options.timeout ?? 3000;
  window.setTimeout(() => {
    el.classList.add('is-out');
    window.setTimeout(() => el.remove(), 240);
  }, ttl);
}

const searchInput = document.querySelector<HTMLInputElement>('[data-search-input], .search input');

// 检索页关键词：停手 250ms 自动提交；中文输入法组合期间不抢跑。
let searchTimer: number | undefined;
document.querySelectorAll<HTMLInputElement>('[data-debounce-search]').forEach((input) => {
  const schedule = () => {
    window.clearTimeout(searchTimer);
    searchTimer = window.setTimeout(() => input.closest('form')?.requestSubmit(), 250);
  };
  input.addEventListener('compositionstart', () => {
    input.dataset.composing = '1';
  });
  input.addEventListener('compositionend', () => {
    delete input.dataset.composing;
    schedule();
  });
  input.addEventListener('input', () => {
    if (!input.dataset.composing) schedule();
  });
});

document.addEventListener('keydown', (event) => {
  const isMac = navigator.platform.toLowerCase().includes('mac');
  const mod = isMac ? event.metaKey : event.ctrlKey;
  if (mod && event.key.toLowerCase() === 'k') {
    event.preventDefault();
    searchInput?.focus();
    searchInput?.select();
  }
});

const sidebar = document.querySelector<HTMLElement>('.sidebar');
const toggle = document.querySelector<HTMLElement>('[data-sidebar-toggle]');

toggle?.addEventListener('click', (event) => {
  event.stopPropagation();
  sidebar?.classList.toggle('is-open');
});

document.addEventListener('click', (event) => {
  if (!sidebar?.classList.contains('is-open')) return;
  const target = event.target as Node | null;
  if (sidebar.contains(target)) return;
  if (toggle?.contains(target)) return;
  sidebar.classList.remove('is-open');
});

// 复制按钮（资产详情里的路径）
document.addEventListener('click', async (event) => {
  const btn = (event.target as HTMLElement | null)?.closest<HTMLElement>('[data-copy]');
  if (!btn) return;
  const text = btn.getAttribute('data-copy') || '';
  try {
    await navigator.clipboard.writeText(text);
    toast('路径已复制', { kind: 'ok' });
  } catch {
    toast('复制失败，请手动选择文本', { kind: 'error' });
  }
});

// 表单里的数字/文本输入：回车即提交（筛选面板没有提交按钮）
document.addEventListener('keydown', (event) => {
  const input = event.target as HTMLElement | null;
  if (!input || event.key !== 'Enter') return;
  if (!input.closest('[data-autosubmit]')) return;
  (input.closest('form') as HTMLFormElement | null)?.requestSubmit();
});
