import React, { useMemo, useState } from 'react';
import { Check, MessageSquare, PanelLeftClose, Pencil, Plus, Search, Trash2, X } from 'lucide-react';

export function SessionList({
  sessions,
  active,
  onSelect,
  onCreate,
  onRename,
  onDelete,
  onCollapse = undefined,
  busyId,
}) {
  const [filter, setFilter] = useState('');
  const [editingId, setEditingId] = useState(null);
  const [draftTitle, setDraftTitle] = useState('');

  const filtered = useMemo(() => {
    const q = filter.trim().toLowerCase();
    if (!q) return sessions;
    return sessions.filter((s) => (s.title || '').toLowerCase().includes(q));
  }, [sessions, filter]);

  const startEdit = (s) => {
    setEditingId(s.id);
    setDraftTitle(s.title || '');
  };

  const submitEdit = async (e, id) => {
    e.preventDefault();
    const trimmed = draftTitle.trim();
    if (!trimmed) return;
    await onRename?.(id, trimmed);
    setEditingId(null);
  };

  return (
    <aside className="sessions" data-testid="session-list-panel">
      <div className="sessions-header">
        <h2>会话列表</h2>
        <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
          {onCollapse && (
            <button
              type="button"
              className="iconbtn"
              title="收起会话列表"
              aria-label="收起会话列表"
              data-testid="collapse-sessions-btn"
              onClick={onCollapse}
            >
              <PanelLeftClose size={16} />
            </button>
          )}
        </div>
      </div>
      <button type="button" className="button primary new-session" onClick={onCreate}>
        <Plus size={16} /> 新建会话
      </button>
      <div className="session-search">
        <Search size={14} />
        <input
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          placeholder="搜索历史会话"
          aria-label="搜索历史会话"
        />
      </div>
      <div className="session-caption">
        <span>最近会话</span>
        <span>{filtered.length}</span>
      </div>
      <div className="session-list">
        {filtered.length ? (
          filtered.map((s) => (
            <div key={s.id} className={`session-row ${active === s.id ? 'is-active' : ''}`}>
              {editingId === s.id ? (
                <form className="session-rename-form" onSubmit={(e) => submitEdit(e, s.id)}>
                  <input
                    value={draftTitle}
                    onChange={(e) => setDraftTitle(e.target.value)}
                    aria-label="编辑会话标题"
                    autoFocus
                  />
                  <button type="submit" className="iconbtn" title="保存">
                    <Check size={13} />
                  </button>
                  <button
                    type="button"
                    className="iconbtn"
                    title="取消"
                    onClick={() => setEditingId(null)}
                  >
                    <X size={13} />
                  </button>
                </form>
              ) : (
                <>
                  <button
                    type="button"
                    className="session-select"
                    onClick={() => onSelect(s.id)}
                  >
                    <MessageSquare size={14} />
                    <span>{s.title}</span>
                  </button>
                  <div className="session-actions">
                    <button
                      type="button"
                      className="iconbtn"
                      title="重命名会话"
                      aria-label={`重命名会话 ${s.title}`}
                      onClick={() => startEdit(s)}
                    >
                      <Pencil size={13} />
                    </button>
                    <button
                      type="button"
                      className="iconbtn"
                      title="删除会话"
                      aria-label={`删除会话 ${s.title}`}
                      disabled={busyId === s.id}
                      onClick={() => onDelete(s)}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                </>
              )}
            </div>
          ))
        ) : (
          <p className="session-empty">
            {sessions.length ? '无匹配会话' : '新建一个会话开始提问'}
          </p>
        )}
      </div>
    </aside>
  );
}
