import React, { useMemo, useState } from 'react';
import { RichTechnicalContent } from './RichTechnicalContent';

const CITE_REGEX = /\[([a-zA-Z0-9_.:-]+)\]/g;

function CitationPill({ id, source, onCiteClick }) {
  const [hovered, setHovered] = useState(false);
  const snippet = (source?.text || '').slice(0, 120);

  return (
    <span
      className="citation-wrap"
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      <button
        type="button"
        className="citation-pill"
        data-citation-id={id}
        onClick={(e) => {
          e.stopPropagation();
          onCiteClick?.(id);
        }}
        onFocus={() => setHovered(true)}
        onBlur={() => setHovered(false)}
      >
        {id}
      </button>
      {hovered && source && (
        <span className="citation-tooltip" role="tooltip">
          <strong>{source.source_doc || '知识片段'}</strong>
          {source.section_path && <small>{source.section_path}</small>}
          <span>{snippet}{source.text?.length > 120 ? '…' : ''}</span>
        </span>
      )}
    </span>
  );
}

function renderTextWithCitations(text, sourcesById, onCiteClick, keyPrefix) {
  const parts = [];
  let lastIndex = 0;
  let match;
  CITE_REGEX.lastIndex = 0;

  while ((match = CITE_REGEX.exec(text)) !== null) {
    const fullMatch = match[0];
    const cid = match[1];
    const start = match.index;
    if (start > lastIndex) {
      parts.push(text.slice(lastIndex, start));
    }
    const source = sourcesById[cid];
    if (source) {
      parts.push(
        <CitationPill
          key={`${keyPrefix}-${cid}-${start}`}
          id={cid}
          source={source}
          onCiteClick={onCiteClick}
        />
      );
    } else {
      parts.push(fullMatch);
    }
    lastIndex = start + fullMatch.length;
  }

  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }
  return parts.length > 0 ? parts : text;
}

function decorateChildren(children, sourcesById, onCiteClick, prefix = 'c') {
  return React.Children.map(children, (child, idx) => {
    if (typeof child === 'string') {
      return renderTextWithCitations(child, sourcesById, onCiteClick, `${prefix}-${idx}`);
    }
    if (React.isValidElement(child) && child.props?.children) {
      return React.cloneElement(
        child,
        {},
        decorateChildren(child.props.children, sourcesById, onCiteClick, `${prefix}-${idx}`)
      );
    }
    return child;
  });
}

export function MarkdownAnswer({ content = '', sources = [], onCiteClick }) {
  const sourcesById = useMemo(() => {
    const map = {};
    for (const s of sources || []) {
      if (s?.chunk_id) map[s.chunk_id] = s;
    }
    return map;
  }, [sources]);

  const components = useMemo(() => {
    const wrapTag = (Tag) => ({ children, ...rest }) => (
      <Tag {...rest}>{decorateChildren(children, sourcesById, onCiteClick)}</Tag>
    );
    return {
      p: wrapTag('p'),
      li: wrapTag('li'),
      td: wrapTag('td'),
      th: wrapTag('th'),
      blockquote: wrapTag('blockquote'),
      strong: wrapTag('strong'),
    };
  }, [sourcesById, onCiteClick]);

  return <RichTechnicalContent content={content || ''} components={components} />;
}
