import React, { useCallback, useEffect, useState } from 'react';
import { Activity, BookOpen, Database, FileText, GitBranch, Network } from 'lucide-react';
import { endpoints } from './api/endpoints';
import { ErrorBoundary } from './components/ErrorBoundary';
import { ChatWorkspace } from './features/chat/ChatWorkspace';
import { DocumentsPage } from './features/documents/DocumentsPage';
import { GraphWorkspace } from './features/graph/GraphWorkspace';
import { GovernancePage } from './features/governance/GovernancePage';
import { StatusPage } from './features/status/StatusPage';

const NAV_ITEMS = [
  { key: 'documents', label: '文档管理', Icon: FileText },
  { key: 'chat', label: '知识问答', Icon: BookOpen },
  { key: 'graph', label: '知识图谱', Icon: Network },
  { key: 'governance', label: '同义治理', Icon: GitBranch },
  { key: 'status', label: '系统状态', Icon: Activity },
];

export function App() {
  const [page, setPage] = useState('chat');
  const [readySummary, setReadySummary] = useState(null);

  const checkHealth = useCallback(async () => {
    try {
      const rz = await endpoints.getReadyz();
      setReadySummary(rz);
    } catch {
      setReadySummary({ status: 'error', error_code: 'INTERNAL_ERROR' });
    }
  }, []);

  useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  const active = NAV_ITEMS.find((n) => n.key === page) || NAV_ITEMS[1];
  const ActiveIcon = active.Icon;
  const isReady = readySummary?.status === 'ready';

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brandmark">
            <Network size={22} />
          </div>
          <div>
            领域GraphRAG
            <small>知识工作台</small>
          </div>
        </div>
        <nav>
          {NAV_ITEMS.map(({ key, label, Icon }) => (
            <button
              type="button"
              key={key}
              className={page === key ? 'active' : ''}
              data-nav={key}
              onClick={() => setPage(key)}
            >
              <Icon size={18} />
              <span>{label}</span>
            </button>
          ))}
        </nav>
        <div className="sidefoot">
          <Database size={18} />
          <div>
            本地领域知识库
            <small>部门级工作空间</small>
          </div>
        </div>
      </aside>

      <div className="workspace">
        <header className="topbar">
          <div className="header-title">
            <ActiveIcon size={20} />
            <strong>{active.label}</strong>
            <span>面向领域知识的图谱增强工作台</span>
          </div>
          <div className="topbar-right">
            <button
              type="button"
              className={`health-pill ${isReady ? 'is-ready' : readySummary ? 'is-degraded' : ''}`}
              data-testid="topbar-health-pill"
              onClick={() => setPage('status')}
            >
              <span className="dot" />
              {readySummary
                ? isReady
                  ? '系统就绪 (/readyz)'
                  : `未就绪: ${readySummary.error_code || readySummary.status}`
                : '检测中…'}
            </button>
            <div className="local">
              <Database size={15} /> 本地知识库
            </div>
          </div>
        </header>

        <main>
          <ErrorBoundary key={page} onReset={checkHealth}>
            <div style={{ display: page === 'chat' ? 'block' : 'none' }}>
              <ChatWorkspace onNavigate={setPage} />
            </div>
            {page === 'documents' && (
              <DocumentsPage active={page === 'documents'} onNavigate={setPage} />
            )}
            {page === 'graph' && <GraphWorkspace onNavigate={setPage} />}
            {page === 'governance' && <GovernancePage onNavigate={setPage} />}
            {page === 'status' && <StatusPage onHealthChange={setReadySummary} />}
          </ErrorBoundary>
        </main>
      </div>
    </div>
  );
}
