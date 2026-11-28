import React, { useEffect, useState } from 'react';
import {
  ArrowDown,
  BookOpen,
  Network,
  PanelLeftOpen,
  PanelRightOpen,
  Send,
  Sparkles,
  Square,
} from 'lucide-react';
import { MarkdownAnswer } from '../../components/MarkdownAnswer';
import { ErrorBanner } from '../../components/ErrorBanner';
import { ClaimsAuditPanel } from './ClaimsAuditPanel';
import { useAutoScroll } from '../../hooks/useAutoScroll';

export function ChatView({
  session,
  turns,
  streamingTurn,
  failedTurn = null,
  draftOverride = '',
  onRestoreDraft = undefined,
  busy,
  error,
  onSubmit,
  onStop,
  onRetryLast,
  onNavigate,
  onPickTurn,
  selectedTurn,
  onCiteClick,
  sessionsOpen = true,
  onExpandSessions = undefined,
  evidenceOpen = true,
  onExpandEvidence = undefined,
}) {
  const [question, setQuestion] = useState('');
  const scrollDep = `${turns.length}:${streamingTurn?.result?.answer?.length || 0}:${failedTurn ? 1 : 0}`;
  const { containerRef, handleScroll, showScrollBottom, scrollToBottom } =
    useAutoScroll(scrollDep);

  useEffect(() => {
    setQuestion('');
  }, [session?.id]);

  useEffect(() => {
    if (draftOverride) setQuestion(draftOverride);
  }, [draftOverride]);

  const handleSubmit = (e) => {
    e?.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || busy || !session) return;
    onSubmit(trimmed);
    setQuestion('');
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  return (
    <div className="chat-column">
      <div className="chat-toolbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
          {!sessionsOpen && onExpandSessions && (
            <button
              type="button"
              className="button secondary compact"
              title="展开会话列表"
              data-testid="expand-sessions-btn"
              onClick={onExpandSessions}
            >
              <PanelLeftOpen size={15} /> 会话
            </button>
          )}
          <div style={{ minWidth: 0 }}>
            <strong>{session?.title || '知识问答'}</strong>
            <small>支持 GFM 表格与 KaTeX 公式渲染、引用跳源与双门禁审计</small>
          </div>
        </div>
        {!evidenceOpen && onExpandEvidence && (
          <button
            type="button"
            className="button secondary compact"
            title="展开图谱与知识来源栏"
            data-testid="expand-evidence-btn"
            onClick={onExpandEvidence}
          >
            <PanelRightOpen size={15} /> 图谱与来源
          </button>
        )}
      </div>

      <div
        className="chat-content"
        ref={containerRef}
        onScroll={handleScroll}
        data-testid="chat-scroll-container"
      >
        {!turns.length && !streamingTurn && !failedTurn && !busy ? (
          <div className="chat-intro">
            <div className="intro-symbol">
              <Sparkles size={22} />
            </div>
            <h2>{session ? '从一个工程问题开始' : '开启你的知识探索'}</h2>
            <p>
              {session
                ? '围绕测井曲线、地层物性或文档规范提问，点击回答内引用胶囊可直达原文。'
                : '新建或选择一个会话后，即可开始对话。'}
            </p>
          </div>
        ) : (
          <div className="conversation">
            {turns.map((t, i) => (
              <React.Fragment key={i}>
                <div className="question-row">
                  <div className="avatar user">你</div>
                  <div className="question-bubble">{t.question}</div>
                </div>
                <div
                  className={`answer-row ${selectedTurn === i ? 'answer-selected' : ''}`}
                  onClick={() => onPickTurn(i)}
                >
                  <div className="avatar ai">
                    <Network size={16} />
                  </div>
                  <div className="answer">
                    <div className="answer-header">
                      <span className="answer-label">基于知识库生成的回答</span>
                    </div>
                    <MarkdownAnswer
                      content={t.result.answer}
                      sources={t.result.sources || []}
                      onCiteClick={(cid) => onCiteClick?.(i, cid)}
                    />
                    <ClaimsAuditPanel result={t.result} />
                    {t.result.sources?.length > 0 && (
                      <div className="answer-sources">
                        <BookOpen size={14} /> {t.result.sources.length} 条来源证据
                        <span>点击对应引用标签可高亮定位</span>
                      </div>
                    )}
                  </div>
                </div>
              </React.Fragment>
            ))}

            {streamingTurn && (
              <React.Fragment>
                <div className="question-row">
                  <div className="avatar user">你</div>
                  <div className="question-bubble">{streamingTurn.question}</div>
                </div>
                <div className="answer-row answer-selected" data-testid="streaming-answer-row">
                  <div className="avatar ai">
                    <Network size={16} />
                  </div>
                  <div className="answer">
                    <div className="answer-header">
                      <span className="answer-label">实时流式生成中…</span>
                    </div>
                    {streamingTurn.result.answer ? (
                      <MarkdownAnswer
                        content={streamingTurn.result.answer}
                        sources={streamingTurn.result.sources || []}
                        onCiteClick={(cid) => onCiteClick?.(-1, cid)}
                      />
                    ) : (
                      <div className="muted">正在检索知识图谱与重排证据…</div>
                    )}
                  </div>
                </div>
              </React.Fragment>
            )}

            {failedTurn && (
              <React.Fragment>
                <div className="question-row" data-testid="failed-question-row">
                  <div className="avatar user">你</div>
                  <div className="question-bubble">{failedTurn.question}</div>
                </div>
                <div style={{ marginLeft: 46, marginBottom: 16 }}>
                  <ErrorBanner
                    error={failedTurn.error}
                    onRetry={onRetryLast}
                    onNavigate={onNavigate}
                  />
                  {onRestoreDraft && (
                    <button
                      type="button"
                      className="textbtn"
                      data-testid="restore-question-btn"
                      onClick={() => onRestoreDraft(failedTurn.question)}
                    >
                      填回输入框修改并重发
                    </button>
                  )}
                </div>
              </React.Fragment>
            )}
          </div>
        )}

        {error && (
          <div style={{ padding: '0 18px 12px' }}>
            <ErrorBanner error={error} onRetry={onRetryLast} onNavigate={onNavigate} />
          </div>
        )}

        {showScrollBottom && (
          <button
            type="button"
            className="button secondary compact scroll-bottom-btn"
            onClick={scrollToBottom}
          >
            <ArrowDown size={13} /> 回到底部
          </button>
        )}
      </div>

      <form className="composer" onSubmit={handleSubmit}>
        <Sparkles size={18} style={{ color: '#159782', marginBottom: 6 }} />
        <textarea
          rows={1}
          aria-label="输入问题"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={session ? '输入问题（Enter 发送，Shift+Enter 换行）…' : '请先新建会话'}
          disabled={!session}
        />
        {busy ? (
          <button
            type="button"
            className="button danger"
            data-testid="stop-stream-btn"
            onClick={onStop}
          >
            <Square size={14} /> 停止生成
          </button>
        ) : (
          <button
            type="submit"
            className="button primary"
            disabled={!session || !question.trim()}
          >
            <Send size={15} /> 发送
          </button>
        )}
      </form>
    </div>
  );
}
