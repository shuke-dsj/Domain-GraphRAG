import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { endpoints } from '../../api/endpoints';
import { streamAsk } from '../../api/sse';
import { ApiClientError } from '../../api/client';
import { useConfirm } from '../../components/ConfirmDialog';
import { useToast } from '../../components/Toast';
import { SessionList } from './SessionList';
import { ChatView } from './ChatView';
import { EvidencePanel } from './EvidencePanel';

function readBoolStorage(key, fallback) {
  try {
    const val = localStorage.getItem(key);
    if (val === 'true') return true;
    if (val === 'false') return false;
  } catch {
    // ignore storage restriction
  }
  return fallback;
}

function readNumStorage(key, fallback, min, max) {
  try {
    const num = Number(localStorage.getItem(key));
    if (Number.isFinite(num) && num >= min && num <= max) return num;
  } catch {
    // ignore storage restriction
  }
  return fallback;
}

export function ChatWorkspace({ onNavigate }) {
  const [sessions, setSessions] = useState([]);
  const [active, setActive] = useState(null);
  const [turns, setTurns] = useState([]);
  const [picked, setPicked] = useState(-1);
  const [busyId, setBusyId] = useState(null);
  const [streamingTurn, setStreamingTurn] = useState(null);
  const [failedTurn, setFailedTurn] = useState(null);
  const [error, setError] = useState(null);
  const [evidenceTab, setEvidenceTab] = useState('graph');
  const [highlightedChunkId, setHighlightedChunkId] = useState('');
  const [lastQuestion, setLastQuestion] = useState('');
  const [draftOverride, setDraftOverride] = useState('');

  const [sessionsOpen, setSessionsOpen] = useState(() =>
    readBoolStorage('graphrag_sessions_open', true)
  );
  const [evidenceOpen, setEvidenceOpen] = useState(() =>
    readBoolStorage('graphrag_evidence_open', true)
  );
  const [evidenceRatio, setEvidenceRatio] = useState(() =>
    readNumStorage('graphrag_evidence_ratio', 0.42, 0.25, 0.62)
  );

  const workspaceRef = useRef(null);
  const activeRef = useRef(active);
  activeRef.current = active;
  const abortRef = useRef(null);
  const confirm = useConfirm();
  const { pushToast } = useToast();

  useEffect(() => {
    try {
      localStorage.setItem('graphrag_sessions_open', String(sessionsOpen));
    } catch {}
  }, [sessionsOpen]);

  useEffect(() => {
    try {
      localStorage.setItem('graphrag_evidence_open', String(evidenceOpen));
    } catch {}
  }, [evidenceOpen]);

  useEffect(() => {
    try {
      localStorage.setItem('graphrag_evidence_ratio', String(evidenceRatio));
    } catch {}
  }, [evidenceRatio]);

  const reload = useCallback(async () => {
    const list = await endpoints.listSessions();
    setSessions(list);
    return list;
  }, []);

  useEffect(() => {
    reload()
      .then((list) => {
        if (list.length) setActive(list[0].id);
      })
      .catch((e) => setError(e));
    return () => {
      abortRef.current?.abort();
    };
  }, [reload]);

  useEffect(() => {
    let live = true;
    abortRef.current?.abort();
    abortRef.current = null;
    setBusyId(null);
    setTurns([]);
    setStreamingTurn(null);
    setFailedTurn(null);
    setPicked(-1);
    setError(null);
    setHighlightedChunkId('');

    if (active) {
      endpoints
        .getSession(active)
        .then((x) => {
          if (live) {
            setTurns(x.turns || []);
            setPicked((x.turns?.length || 0) - 1);
          }
        })
        .catch((e) => {
          if (live) setError(e);
        });
    }
    return () => {
      live = false;
    };
  }, [active]);

  const handleSelectSession = (id) => {
    if (id === active) return;
    abortRef.current?.abort();
    setActive(id);
  };

  const handleCreate = async () => {
    try {
      const s = await endpoints.createSession();
      await reload();
      setActive(s.id);
    } catch (e) {
      setError(e);
    }
  };

  const handleRename = async (id, title) => {
    try {
      await endpoints.renameSession(id, title);
      await reload();
    } catch (e) {
      setError(e);
    }
  };

  const handleDelete = async (s) => {
    const ok = await confirm({
      title: '删除会话',
      message: `确认删除会话“${s.title}”？该会话的历史对话记录将被永久移除。`,
      confirmText: '确认删除',
      danger: true,
    });
    if (!ok) return;
    if (active === s.id) abortRef.current?.abort();
    try {
      await endpoints.deleteSession(s.id);
      if (active === s.id) {
        setActive(null);
        setTurns([]);
      }
      await reload();
      pushToast({ title: '已删除会话', message: s.title });
    } catch (e) {
      setError(e);
    }
  };

  const handleStop = () => {
    abortRef.current?.abort();
  };

  const send = async (question) => {
    const id = active;
    if (!id || busyId) return;
    setLastQuestion(question);
    setFailedTurn(null);
    setError(null);
    setBusyId(id);

    const controller = new AbortController();
    abortRef.current = controller;
    const liveResult = {
      answer: '',
      paths: [],
      sources: [],
      retrieval_mode: '',
      reranker_mode: '',
      reranker_degraded: false,
      claims: [],
      metrics: {},
      retrieval_status: 'ok',
    };
    setStreamingTurn({ question, result: { ...liveResult } });
    let streamError = null;

    try {
      await streamAsk({
        question,
        sessionId: id,
        signal: controller.signal,
        onMeta: (data) => {
          liveResult.resolved_query = data.resolved_query;
          liveResult.intent = data.intent;
          liveResult.trace_id = data.trace_id;
          if (activeRef.current === id) {
            setStreamingTurn({ question, result: { ...liveResult } });
          }
        },
        onSources: (data) => {
          liveResult.paths = data.paths || [];
          liveResult.sources = data.sources || [];
          liveResult.retrieval_mode = data.retrieval_mode || '';
          liveResult.reranker_mode = data.reranker_mode || '';
          liveResult.reranker_degraded = Boolean(data.reranker_degraded);
          if (activeRef.current === id) {
            setStreamingTurn({ question, result: { ...liveResult } });
          }
        },
        onDelta: (data) => {
          liveResult.answer += data.text || '';
          if (activeRef.current === id) {
            setStreamingTurn({ question, result: { ...liveResult } });
          }
        },
        onDone: (data) => {
          if (data.answer !== undefined) liveResult.answer = data.answer;
          liveResult.raw_answer = data.raw_answer;
          liveResult.claims = data.claims || [];
          liveResult.metrics = data.metrics || {};
          liveResult.retrieval_status = data.retrieval_status || 'ok';
          liveResult.error_code = data.error_code;
          if (activeRef.current === id) {
            setStreamingTurn({ question, result: { ...liveResult } });
          }
        },
        onErrorEvent: (data) => {
          streamError = new ApiClientError({
            status: 500,
            errorCode: data.error_code || 'INTERNAL_ERROR',
            detail: data.message || '流式生成失败',
            retryable: Boolean(data.retryable),
            traceId: data.trace_id || '',
          });
        },
      });

      if (streamError) throw streamError;

      const detail = await endpoints.getSession(id);
      if (activeRef.current === id) {
        setTurns(detail.turns || []);
        setPicked((detail.turns?.length || 0) - 1);
        setStreamingTurn(null);
        setFailedTurn(null);
      }
      await reload();
    } catch (e) {
      if (e?.name === 'AbortError') {
        if (activeRef.current === id) {
          setTurns((prev) => [
            ...prev,
            {
              question,
              result: {
                ...liveResult,
                answer: liveResult.answer || '（未输出内容即手动中止）',
                retrieval_status: 'aborted',
              },
            },
          ]);
          setPicked((prev) => prev + 1);
          setStreamingTurn(null);
        }
      } else {
        if (activeRef.current === id) {
          setStreamingTurn(null);
          setFailedTurn({ question, error: e });
          setError(null);
        }
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      if (activeRef.current === id) {
        setBusyId(null);
      }
    }
  };

  const handleCiteClick = (turnIndex, chunkId) => {
    if (turnIndex >= 0) setPicked(turnIndex);
    setEvidenceOpen(true);
    setEvidenceTab('sources');
    setHighlightedChunkId('');
    setTimeout(() => setHighlightedChunkId(chunkId), 20);
  };

  const startResize = (e) => {
    e.preventDefault();
    const el = workspaceRef.current;
    if (!el) return;
    const onMove = (ev) => {
      const rect = el.getBoundingClientRect();
      const leftWidth = sessionsOpen ? 245 : 0;
      const available = rect.width - leftWidth - 6;
      if (available <= 200) return;
      const rightWidth = rect.right - ev.clientX;
      const ratio = Math.min(0.62, Math.max(0.25, rightWidth / available));
      setEvidenceRatio(Number(ratio.toFixed(4)));
    };
    const onUp = () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  const gridTemplateColumns = useMemo(() => {
    const mid = `${(1 - evidenceRatio).toFixed(4)}fr`;
    const right = `${evidenceRatio.toFixed(4)}fr`;
    if (sessionsOpen && evidenceOpen) {
      return `245px minmax(340px, ${mid}) 6px minmax(260px, ${right})`;
    }
    if (!sessionsOpen && evidenceOpen) {
      return `minmax(340px, ${mid}) 6px minmax(260px, ${right})`;
    }
    if (sessionsOpen && !evidenceOpen) {
      return '245px minmax(0, 1fr)';
    }
    return 'minmax(0, 1fr)';
  }, [sessionsOpen, evidenceOpen, evidenceRatio]);

  const session = sessions.find((s) => s.id === active);
  const displayedResult = streamingTurn ? streamingTurn.result : turns[picked]?.result;

  return (
    <div
      className="chat-workspace"
      ref={workspaceRef}
      style={{ gridTemplateColumns }}
      data-testid="chat-workspace-root"
    >
      {sessionsOpen && (
        <SessionList
          sessions={sessions}
          active={active}
          onSelect={handleSelectSession}
          onCreate={handleCreate}
          onRename={handleRename}
          onDelete={handleDelete}
          onCollapse={() => setSessionsOpen(false)}
          busyId={busyId}
        />
      )}
      <ChatView
        session={session}
        turns={turns}
        streamingTurn={streamingTurn}
        failedTurn={failedTurn}
        draftOverride={draftOverride}
        onRestoreDraft={(q) => setDraftOverride(`${q}`)}
        busy={Boolean(busyId)}
        error={error}
        onSubmit={send}
        onStop={handleStop}
        onRetryLast={lastQuestion ? () => send(lastQuestion) : null}
        onNavigate={onNavigate}
        selectedTurn={picked}
        onPickTurn={setPicked}
        onCiteClick={handleCiteClick}
        sessionsOpen={sessionsOpen}
        onExpandSessions={() => setSessionsOpen(true)}
        evidenceOpen={evidenceOpen}
        onExpandEvidence={() => setEvidenceOpen(true)}
      />
      {evidenceOpen && (
        <div
          className="split-resizer"
          role="separator"
          aria-orientation="vertical"
          aria-label="调整问答与证据栏比例"
          title="拖拽调整比例，双击恢复默认"
          data-testid="split-resizer"
          onMouseDown={startResize}
          onDoubleClick={() => setEvidenceRatio(0.42)}
        />
      )}
      {evidenceOpen && (
        <EvidencePanel
          result={displayedResult}
          activeTab={evidenceTab}
          onTabChange={setEvidenceTab}
          highlightedChunkId={highlightedChunkId}
          onCollapse={() => setEvidenceOpen(false)}
        />
      )}
    </div>
  );
}
